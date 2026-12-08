"""Step 3 on hardware: find the cube with the calibrated D415 (cube pose in the robot base frame).

Prerequisites: calibrate.py apply done (config/calib_d415.json), cube edge in config/cell.json cube.edge_m.

  python localize.py                 # arm -> 'observe' pose (out of the camera's view), 5 frames, detect, save overlay
  python localize.py --no-arm        # arm not connected / already out of view (e.g. just checking the camera)
  python localize.py --watch         # repeat every second with a live window (move the cube around; q quits)
  python localize.py --sim           # twin: random cube, reports the error against ground truth
  --speed 10 (default): arm speed cap in deg/s

Writes runs/cube_<time>/{overlay.jpg, det.json} (sim: runs/sim/...). The detection is only trusted if 'ok'
(top face size and height match the cube); grasp code must refuse otherwise.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import cv2

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, Controller  # noqa: E402
from grip_live import cube, rest  # noqa: E402

CALIB = HW / "config" / "calib_d415.json"


def edge_of(cfg):
    return float(cfg.get("cube", {}).get("edge_m", 0.03))


def go_observe(ctrl, cfg):
    q_obs = np.array(cfg["poses"]["observe"])
    if not ctrl.path_ok(q_obs): ctrl.move_to(np.array(cfg["poses"]["ready"]))     # hub routing
    return ctrl.move_to(q_obs)


def open_all(a, cfg):
    """-> (io or None, ctrl or None, cam, T_cam_base, truth or None)"""
    if a.sim:
        sys.path.insert(0, str(HW / "sim")); import twin, mujoco
        from grip_live.io_sim import SimIO, SimCamera
        rng = np.random.default_rng(a.seed); (cx, cy), cyaw = twin.sample_cube(rng)
        m, d = twin.build(cube_xy=(cx, cy)); cq = m.jnt_qposadr[m.joint("cube_free").id]
        d.qpos[cq + 3:cq + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
        io = SimIO(m, d); io.set_q(np.array(cfg["poses"]["ready"])); mujoco.mj_forward(m, d)
        cam = SimCamera(m, d, "d415")
        return io, Controller(io, cfg), cam, cam.true_T_cam_base(), (cx, cy, cyaw)
    if not CALIB.exists(): sys.exit("no config/calib_d415.json: run calibrate.py collect/solve/verify/apply first")
    c = cfg["cameras"]["d415"]
    if not c["serial"]: sys.exit("set cameras.d415.serial in config/cell.json")
    from grip_live.io_real import RealIO, RSCamera
    cam = RSCamera(c["serial"], c["width"], c["height"], c["fps"], depth=True)
    io = None if a.no_arm else RealIO(cfg)
    return io, (Controller(io, cfg) if io else None), cam, np.array(json.loads(CALIB.read_text())["T_cam_base"]), None


def detect_once(cam, T, cfg, io, n_frames, color, save=None):
    frames = []
    for _ in range(n_frames):
        frames.append(cam.read()); time.sleep(0.0 if getattr(io, "simulated", False) else 0.04)
    q5 = io.read()[:5] if io is not None else None
    if save is not None:
        np.savez_compressed(save, rgb=np.stack([f[0] for f in frames]), depth=np.stack([f[1] for f in frames]),
                            K=cam.K, T=T, q5=np.zeros(0) if q5 is None else q5)
    from grip_live.kin import Arm, load_model
    arm = Arm(*load_model()) if q5 is not None else None
    cm = cube.hsv_mask(frames[-1][0], tuple(color[:2]), *color[2:]) if color else None
    det = cube.localize_multi(frames, cam.K, T, edge=edge_of(cfg), arm=arm, q5=q5, color_mask=cm)
    return det, frames[-1][0]


class _Window:
    """Live overlay in a Tk window; q or closing the window quits."""
    def __init__(self):
        import tkinter as tk
        self.tk, self.open = tk, True
        self.root = tk.Tk(); self.root.title("cube (q or close the window to quit)")
        self.lab = tk.Label(self.root); self.lab.pack()
        self.root.protocol("WM_DELETE_WINDOW", self._close); self.root.bind("q", lambda e: self._close())

    def _close(self):
        self.open = False

    def show(self, bgr, wait_s):
        """Shows the image, keeps the window responsive for wait_s seconds; False once the user quit."""
        if not self.open: return False
        ph = self.tk.PhotoImage(data=cv2.imencode(".ppm", bgr)[1].tobytes()); self.lab.configure(image=ph); self.lab.image = ph
        t_end = time.time() + wait_s
        while time.time() < t_end and self.open:
            self.root.update(); time.sleep(0.03)
        if not self.open: self.root.destroy()
        return self.open


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-arm", action="store_true"); ap.add_argument("--watch", action="store_true")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--save-frames", action="store_true", help="save rgb+depth of each detection to frames_<n>.npz (debug; never commit)")
    ap.add_argument("--speed", type=float, default=10.0, help="max joint speed deg/s (capped by robot.max_speed_deg_s)")
    ap.add_argument("--color", type=int, nargs="*", help="optional HSV gate: h_lo h_hi [s_min v_min] (OpenCV hue 0-180)")
    a = ap.parse_args(); cfg = load_cfg()
    cfg["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)   # Controller reads it at init
    io, ctrl, cam, T, truth = open_all(a, cfg)
    out = (HW / "runs" / ("sim" if a.sim else "")) / time.strftime("cube_%Y%m%d_%H%M%S"); out.mkdir(parents=True)
    moved, exc, win, nsave = False, None, None, 0
    try:
        if ctrl is not None:
            if not a.sim and input("Arm unfolds from its rest pose and moves to 'observe' (pans ~80 deg to its left); "
                                   "it parks back in rest at the end. Clear? type 'go': ").strip() != "go":
                sys.exit("aborted, nothing moved")
            if not a.sim:
                moved = True; rest.leave_rest(ctrl, cfg)
            go_observe(ctrl, cfg)
        while True:
            nsave += 1
            det, rgb = detect_once(cam, T, cfg, io, a.frames, a.color, save=(out / f"frames_{nsave:03d}.npz") if a.save_frames else None)
            img = cube.draw(rgb, det, cam.K, T, edge_of(cfg))
            cv2.imwrite(str(out / "overlay.jpg"), img)
            rec = dict(time=time.strftime("%H:%M:%S"), det=det.as_dict() if det else None, edge_m=edge_of(cfg))
            if det is None: print("no cube found (is it inside the workspace, 10-36 cm from the base, and is the arm out of view?)")
            else:
                print(f"cube x {det.x * 1000:.1f} y {det.y * 1000:.1f} z {det.z * 1000:.1f} mm  yaw {np.degrees(det.yaw):+.1f} deg  "
                      f"face {det.edge_xy[0] * 1000:.0f}x{det.edge_xy[1] * 1000:.0f} mm  table {det.table_offset * 1000:+.1f} mm  "
                      f"{'OK' if det.ok else 'NOT OK: ' + det.why}")
                if det.depth_xyyaw:
                    dx, dy, dw = det.depth_xyyaw
                    print(f"   (depth blob alone: x {dx * 1000:.1f} y {dy * 1000:.1f} yaw {np.degrees(dw):+.1f}; colour fit moved it "
                          f"{np.hypot(det.x - dx, det.y - dy) * 1000:.1f} mm)")
            if truth is not None and det is not None:
                cx, cy, cyaw = truth; dy = (det.yaw - cyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
                rec["truth"] = dict(x=cx, y=cy, yaw=cyaw); rec["err_xy_mm"] = 1000 * float(np.hypot(det.x - cx, det.y - cy))
                print(f"sim truth x {cx * 1000:.1f} y {cy * 1000:.1f} yaw {np.degrees(cyaw):+.1f} -> error {rec['err_xy_mm']:.1f} mm, {np.degrees(abs(dy)):.1f} deg")
            with open(out / "det.json", "a") as f: f.write(json.dumps(rec) + "\n")
            if not a.watch: break
            if win is None: win = _Window()          # Tk: this laptop's OpenCV build has no GUI (imshow fails)
            if not win.show(img, 1.0): break
        print("wrote", out)
    except rest.RestRefused:
        moved = False; raise                                          # refused before any motion: do not park
    except BaseException as e:
        exc = e; raise
    finally:
        try:
            if moved: rest.finish(ctrl, cfg, exc)
        finally:
            if io is not None: io.close()
            cam.close()


if __name__ == "__main__":
    main()
