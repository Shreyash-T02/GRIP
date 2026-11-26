"""Step 1 on hardware: verify the LeRobot <-> sim joint mapping BEFORE any absolute motion.

  python joint_check.py            # real arm (+ D415 snapshots if its serial is in config/cell.json)
  python joint_check.py --sim      # dry run in the MuJoCo twin (answers itself from sim ground truth)

Before running on hardware: arm powered, torque off, place it BY HAND in a raised pose (gripper >= 10 cm above
the table, nothing within 15 cm). Keep a hand near the power switch.

What it does (nothing moves by more than 8 deg, at <= 8 deg/s, relative to where the arm is):
  1. reads the joints and shows the sim model in the same pose next to a D415 photo -> gross mismatch check
  2. for each joint (wrist_roll -> shoulder_pan): moves +8 deg and back; you confirm the direction against the
     printed expectation (computed from the sim model assuming sign +1) -> sign
  3. gripper: +25 units and back; you say whether it OPENED -> which end of 0..100 is closed
  4. writes signs / gripper ends to config/cell.json (backup kept), marks jointmap verified
Outputs: runs/joint_check_<time>/ (images, log.json)
"""
import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np
import cv2

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, save_cfg, JointMap, CFG, G_LO, G_HI  # noqa: E402
from grip_live.kin import Arm, load_model, ARM  # noqa: E402

STEP_DEG, SPEED_DEG_S = 8.0, 8.0
VIEW = "seen from BEHIND the robot (looking along its forward direction)"


def describe(dp):
    """Tip displacement (base frame: x forward, y left, z up) in words."""
    names = [("forward", "back"), ("left", "right"), ("up", "down")]
    parts = [f"{abs(v) * 100:.1f} cm {names[i][0] if v > 0 else names[i][1]}" for i, v in enumerate(dp) if abs(v) > 0.004]
    return ", ".join(parts) if parts else "almost no tip translation (rotation only)"


def expected_motion(arm, j, step=np.radians(STEP_DEG), ref=(0.0, -1.2, 1.2, 0.6, 0.0)):
    """What +step on joint j does, in terms that do NOT depend on the other joints' (possibly wrong) readings.
    Computed once from the model at a reference reaching pose."""
    import mujoco
    m = arm.m; d = mujoco.MjData(m); q = np.array(ref, float)

    def pts(qq):
        d.qpos[arm.qadr] = qq; mujoco.mj_kinematics(m, d)
        P = {b: d.xpos[m.body(b).id].copy() for b in ["upper_arm", "lower_arm", "wrist"]}
        P["tip"] = d.site_xpos[arm.site].copy(); P["R"] = d.site_xmat[arm.site].reshape(3, 3).copy()
        P["axis"] = {n: d.xaxis[m.joint(n).id].copy() for n in ARM}; return P

    def elbow_angle(P):
        u, v = P["upper_arm"] - P["lower_arm"], P["wrist"] - P["lower_arm"]
        return np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))

    P0 = pts(q); q1 = q.copy(); q1[j] += step; P1 = pts(q1)
    fold_e = 1.0 if elbow_angle(pts(q + np.eye(5)[2] * step)) < elbow_angle(P0) else -1.0
    if j == 0:
        return f"the whole arm swings to the {'LEFT' if (P1['tip'] - P0['tip'])[1] > 0 else 'RIGHT'} ({VIEW})"
    if j == 1:
        return f"the upper arm tilts toward the {'FRONT' if (P1['lower_arm'] - P0['lower_arm']) @ [np.cos(q[0]), np.sin(q[0]), 0] > 0 else 'BACK'} of the robot (the front = the side the arm reaches toward)"
    if j == 2:
        return f"the elbow {'FOLDS (forearm closes toward the upper arm)' if fold_e > 0 else 'OPENS (arm straightens)'}"
    if j == 3:
        same = P0["axis"]["wrist_flex"] @ (fold_e * P0["axis"]["elbow_flex"]) > 0
        return f"the gripper bends at the wrist in the {'SAME' if same else 'OPPOSITE'} direction the elbow folds ({'curling inward, like making a fist' if same else 'curling outward'})"
    a0, a1 = P0["R"][:, 2], P1["R"][:, 2]; sgn = np.sign(np.cross(a0, a1) @ P0["R"][:, 0])
    return f"the gripper ROTATES about its own long axis, {'clockwise' if sgn > 0 else 'counter-clockwise'} when looking from the wrist toward the fingertips"


def render_sim(m, d, q6, cam_pos, cam_target, w=480, h=360):
    import mujoco
    r = mujoco.Renderer(m, h, w); c = mujoco.MjvCamera()
    p, t = np.array(cam_pos), np.array(cam_target); v = p - t
    c.lookat[:] = t; c.distance = float(np.linalg.norm(v))
    c.azimuth = float(np.degrees(np.arctan2(v[1], v[0]))); c.elevation = float(-np.degrees(np.arcsin(v[2] / np.linalg.norm(v))))
    d.qpos[:6] = q6; mujoco.mj_kinematics(m, d); r.update_scene(d, c); im = r.render().copy(); r.close(); return im


def slow_relative(io, deg0, g0, j, delta, fps=30):
    """Move raw joint j (LeRobot degrees; j==5 -> gripper units) by delta and back, at SPEED_DEG_S."""
    n = max(2, int(abs(delta) / SPEED_DEG_S * fps))
    def go(a, b):
        for s in np.linspace(0, 1, n):
            deg, g = deg0.copy(), g0
            if j < 5: deg[j] = a + (b - a) * s
            else: g = a + (b - a) * s
            io.write_raw(deg, g); io.sleep(1 / fps)
        io.sleep(0.4)
    base = deg0[j] if j < 5 else g0
    go(base, base + delta); after = io.read_raw(); go(base + delta, base)
    return after


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true")
    ap.add_argument("--sim-flip", default="", help="sim test: comma-separated joint indices whose sign is wrong")
    a = ap.parse_args()
    cfg = load_cfg(); out = HW / "runs" / ("sim" if a.sim else "") / time.strftime("joint_check_%Y%m%d_%H%M%S"); out.mkdir(parents=True)
    m, d = load_model(); arm = Arm(m, d)
    cam_pos = cfg["cameras"]["d415"].get("nominal_pos", [0.30, -0.42, 0.32])
    cam_tgt = cfg["cameras"]["d415"].get("nominal_target", [0.18, 0.0, 0.06])
    cam = None
    if a.sim:
        from sim_harness import make_sim_raw_io
        io, cam = make_sim_raw_io(cfg, [int(x) for x in a.sim_flip.split(",") if x])
    else:
        from grip_live.io_real import RealIO, RSCamera
        io = RealIO(cfg)
        if cfg["cameras"]["d415"]["serial"]:
            c = cfg["cameras"]["d415"]; cam = RSCamera(c["serial"], c["width"], c["height"], c["fps"], depth=False)
    log = dict(time=time.ctime(), sim=a.sim, steps=[])
    try:
        deg0, g0 = io.read_raw(); jm = JointMap(cfg["jointmap"]); q6 = jm.to_sim(deg0, g0)
        tip, _ = arm.fk(q6[:5])
        print("\nLeRobot reading (deg):", dict(zip(ARM, np.round(deg0, 1))), " gripper", round(g0, 1))
        print("sim pose (deg):", np.degrees(q6).round(1), " -> fingertip at", (tip * 100).round(1), "cm (x fwd, y left, z up)")
        if tip[2] < 0.08: print("!! the model thinks the fingertip is below 8 cm. Raise the arm by hand first (or the mapping is off).")
        sim_im = render_sim(m, d, q6, cam_pos, cam_tgt)
        row = [sim_im] + ([cv2.resize(cam.read()[0], (480, 360))] if cam is not None else [])
        cv2.imwrite(str(out / "00_pose_sim_vs_real.jpg"), cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
        print(f"\nCompare {out / '00_pose_sim_vs_real.jpg'}: left = model, right = D415. Same overall shape?")
        if not a.sim:
            log["initial_pose_match"] = input("Does the model pose roughly match the real arm? [y/n] ").strip().lower()
            if log["initial_pose_match"] != "y": print("OK - a sign error would explain that; the joint test below finds it.")
        signs = list(cfg["jointmap"]["sign"])
        for j in [4, 3, 2, 1, 0]:
            exp = expected_motion(arm, j)
            print(f"\n[{ARM[j]}] will move +{STEP_DEG:.0f} deg and back. EXPECTED if sign is right: {exp}")
            if not a.sim: input("  press Enter to move (Ctrl+C aborts) ")
            imgs = [cam.read()[0]] if cam is not None else []
            after = slow_relative(io, deg0, g0, j, STEP_DEG)
            moved = after[0][j] - deg0[j]
            if cam is not None: imgs.append(cam.read()[0])
            if a.sim: ans = "y" if io.true_sign(j) * signs[j] > 0 else "n"; print("  (sim answer)", ans)
            else: ans = input("  Did it move as EXPECTED? [y = yes / n = opposite / r = repeat-skip] ").strip().lower()
            if ans == "n": signs[j] = -signs[j]
            log["steps"].append(dict(joint=ARM[j], expected=exp, answer=ans, measured_delta_deg=float(moved)))
            if abs(moved - STEP_DEG) > 3: print(f"  !! encoder moved {moved:.1f} deg for an {STEP_DEG} deg command (load / limit?)")
            if imgs: cv2.imwrite(str(out / f"j{j}_{ARM[j]}.jpg"), cv2.cvtColor(np.concatenate([cv2.resize(i, (480, 360)) for i in imgs], 1), cv2.COLOR_RGB2BGR))
        print("\n[gripper] will move +25 units (of 0..100) and back.")
        if not a.sim: input("  press Enter to move ")
        slow_relative(io, deg0, g0, 5, 25.0 if g0 < 75 else -25.0)
        if a.sim: opened = io.true_grip_opens_with_increase(); print("  (sim answer)", "y" if opened else "n")
        else: opened = input("  Did the gripper OPEN (then close back)? [y/n] ").strip().lower() == "y"
        if g0 >= 75: opened = not opened
        gc, go = (0.0, 100.0) if opened else (100.0, 0.0)
        log.update(signs=signs, gripper_closed=gc, gripper_open=go)
        shutil.copy(CFG, out / "cell.before.json")
        cfg["jointmap"].update(sign=signs, gripper_closed=gc, gripper_open=go, verified=True)
        if not a.sim: save_cfg(cfg)
        jm2 = JointMap(cfg["jointmap"]); dnow, gnow = io.read_raw(); q_new = jm2.to_sim(dnow, gnow)
        row = [render_sim(m, d, q_new, cam_pos, cam_tgt)] + ([cv2.resize(cam.read()[0], (480, 360))] if cam is not None else [])
        cv2.imwrite(str(out / "99_pose_after_fix.jpg"), cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
        print(f"\nWith the corrected mapping the model should now match the arm: {out / '99_pose_after_fix.jpg'}")
        print("\nRESULT signs:", dict(zip(ARM, signs)), " gripper closed at", gc, "->", "saved to config/cell.json" if not a.sim else "(sim: config not changed)")
    finally:
        json.dump(log, open(out / "log.json", "w"), indent=1)
        io.close()
        if cam is not None: cam.close()
    return log


if __name__ == "__main__":
    main()
