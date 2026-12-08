"""D415 TILT viewer: aim the camera so the calibration workspace and the grasp area sit inside the image.
READ-ONLY: reads the arm joints once at start (torque untouched); the arm must lie folded in its rest pose.

Live, from the marker on the resting gripper (ArUco PnP; marker placement on the gripper and joint corrections from
a solved real run, default collect 3) + the depth table plane (picks the right PnP solution), it estimates the camera
pose in the robot base frame and shows:
  calib poses visible   how many safe calibration poses (tip >= 8 cm, reach <= 25 cm, gravity load limits) would put
                        the marker >= 35 px inside the image, >= 26 px big, view angle <= 60 deg    target >= 60
  camera roll           sideways tilt of the image vs the table                                     target |roll| <= 3 deg
  grasp area in view    table rectangle x 15-28 cm, y -10..10 cm (cube spot 22, 0) >= 20 px inside   target yes
  marker seen           last 30 frames                                                              target >= 80 %
Overlay: green/red dots = marker centre of each calibration pose (visible / not), blue box = grasp area,
cross = robot base, arrow = which way to aim. Frame turns green with ALL OK.
Saves tilt_last.jpg and tilt_cam.json (camera pose estimate, for calibrate.py plan --cam-pose) every 2 s and prints
one status line per second.
Usage: python tilt_viewer.py [--run RUN_DIR] [--no-arm] [--test N]
  --no-arm  use config poses.rest_down instead of reading the joints (if the bus is busy/off)"""
import sys, time, json, argparse
from pathlib import Path
import numpy as np, cv2, pyrealsense2 as rs, mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).parent; HW = HERE.parents[1]; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, Controller  # noqa: E402
from grip_live.kin import Arm, load_model, ARM  # noqa: E402
from grip_live.calib import RealModel, marker_obj  # noqa: E402
from grip_live.io_sim import build_with_marker, SimIO  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", default=str(HW / "runs" / "calib_20261206_170447"))
ap.add_argument("--no-arm", action="store_true"); ap.add_argument("--test", type=int, default=0); a = ap.parse_args()
cfg = load_cfg(); W, H = 640, 480
N_NEED, MARGIN, SIDE_MIN, ANG_MAX, ROLL_MAX = 60, 35.0, 26.0, 60.0, 3.0
GRASP = np.array([[0.15, -0.10, 0], [0.28, -0.10, 0], [0.28, 0.10, 0], [0.15, 0.10, 0]])

# ---------------------------------------------------------------- rest pose of the arm (read once)
if a.no_arm:
    q_rest = np.array(cfg["poses"]["rest_down"]); src = "config rest_down"
else:
    from grip_live.jointmap import JointMap
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    cal = (HW / cfg["robot"]["calibration_dir"]).resolve()
    r = SO101Follower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"], calibration_dir=cal, use_degrees=True))
    bus = r.bus; bus.connect()
    try:
        S = []
        for _ in range(10):
            p_ = bus.sync_read("Present_Position"); S.append([p_[m] for m in ARM] + [p_["gripper"]]); time.sleep(0.02)
    finally:
        bus.disconnect(disable_torque=False)
    S = np.median(np.array(S), 0); q_rest = JointMap(cfg["jointmap"]).to_sim(S[:5], S[5]); src = "arm joints"
print("rest pose (sim deg) from", src, np.degrees(q_rest).round(1).tolist())

gm, gd = load_model(); arm = Arm(gm, gd); rm = RealModel(arm, a.run)
obj = marker_obj(cfg["marker"]["size_m"])


def T_base_marker(q):
    p, R = arm.fk(np.asarray(q[:5]) + rm.dq, body="gripper"); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T @ rm.Tgm


Tbm_rest = T_base_marker(q_rest)

# ---------------------------------------------------------------- calibration pose candidates (cached)
CACHE = HERE / "tilt_cands.npz"
if CACHE.exists() and np.load(CACHE)["run"] == rm.run:
    TBM = np.load(CACHE)["TBM"]
else:
    print("building calibration pose candidates (once, ~1 min)...", flush=True)
    m_, d_ = build_with_marker(cfg); ctrl = Controller(SimIO(m_, d_), cfg)
    dofs = [gm.jnt_dofadr[gm.joint(n).id] for n in ("shoulder_lift", "elbow_flex")]
    rng = np.random.default_rng(0); lo = np.array([-0.55, -0.7, -0.9, -0.4, -0.7]); hi = np.array([0.55, 0.6, 1.3, 1.5, 0.7])
    L = []
    for _ in range(40000):
        q = np.r_[rng.uniform(lo, hi), 0.6]
        try: tip = ctrl.safety.check(q)
        except Exception: continue
        if tip[2] < 0.08 or np.hypot(tip[0], tip[1]) > 0.25: continue
        gd.qpos[:] = 0; gd.qpos[arm.qadr] = q[:5]; gd.qvel[:] = 0; mujoco.mj_forward(gm, gd); tau = np.abs(gd.qfrc_bias[dofs])
        if tau[0] > 0.40 or tau[1] > 0.46: continue
        L.append(T_base_marker(q))
    TBM = np.array(L); np.savez(CACHE, TBM=TBM, run=rm.run)
print(f"{len(TBM)} safe calibration pose candidates", flush=True)
OBJ_H = np.c_[obj, np.ones(4)]
CORN_B = np.einsum("nij,kj->nki", TBM, OBJ_H)[..., :3]            # (N,4,3) marker corners in base
CTR_B = TBM[:, :3, 3]; NRM_B = TBM[:, :3, 2]


def project(Tcb, Pb, K):
    Pc = Pb @ Tcb[:3, :3].T + Tcb[:3, 3]; z = Pc[..., 2]
    uv = np.stack([K[0, 0] * Pc[..., 0] / z + K[0, 2], K[1, 1] * Pc[..., 1] / z + K[1, 2]], -1)
    return uv, z


def evaluate(Tcb, K):
    uv, z = project(Tcb, CORN_B, K)
    side = np.linalg.norm(uv[:, 0] - uv[:, 1], axis=-1)
    marg = np.minimum.reduce([uv[..., 0].min(1), uv[..., 1].min(1), W - uv[..., 0].max(1), H - uv[..., 1].max(1)])
    ctr_c = CTR_B @ Tcb[:3, :3].T + Tcb[:3, 3]; nrm_c = NRM_B @ Tcb[:3, :3].T
    ang = np.degrees(np.arccos(np.clip(-(nrm_c * ctr_c).sum(1) / np.linalg.norm(ctr_c, axis=1), -1, 1)))
    ok = (z.min(1) > 0.05) & (side >= SIDE_MIN) & (marg >= MARGIN) & (ang <= ANG_MAX)
    cuv, _ = project(Tcb, CTR_B, K)
    return ok, cuv


# ---------------------------------------------------------------- camera
def start_pipe():
    while True:
        try:
            p = rs.pipeline(); c = rs.config(); c.enable_device(cfg["cameras"]["d415"]["serial"])
            c.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30); c.enable_stream(rs.stream.depth, W, H, rs.format.z16, 30)
            return p, p.start(c)
        except RuntimeError as e:
            print(f"D415 not available ({e}); retrying in 2 s", flush=True); time.sleep(2)


p, prof = start_pipe(); scale = prof.get_device().first_depth_sensor().get_depth_scale(); align = rs.align(rs.stream.color)
it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1.0]]); dist = np.array(it.coeffs[:5], float)
dp = cv2.aruco.DetectorParameters(); dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["marker"]["dict"])), dp)
rng = np.random.default_rng(0); vv, uu = np.mgrid[0:H:8, 0:W:8]


def table_up(dep):
    """RANSAC table plane -> up normal in camera coordinates (or None)."""
    z = dep[vv, uu]; m = (z > 0.15) & (z < 2.0)
    if m.sum() < 300: return None
    P = np.stack([(uu[m] - K[0, 2]) * z[m] / K[0, 0], (vv[m] - K[1, 2]) * z[m] / K[1, 1], z[m]], 1); best = (0, None)
    for _ in range(150):
        A, B, C = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(B - A, C - A); nn = np.linalg.norm(n)
        if nn < 1e-6: continue
        n /= nn; n = -n if n[1] > 0 else n
        if -n[1] < 0.35 or n[2] > 0: continue          # table: up in the image AND towards the camera (not the bed side)
        inl = np.abs((P - A) @ n) < 0.01
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    if best[1] is None or best[0] < 150: return None
    Q = P[best[1]]; n = np.linalg.svd(Q - Q.mean(0))[2][2]; return -n if n[1] > 0 else n


def cam_from_marker(uv, up):
    """Both IPPE solutions -> T_cam_base; pick the one whose base z axis agrees with the table normal."""
    _, rvs, ts, errs = cv2.solvePnPGeneric(obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    best = None
    for rv, t, e in zip(rvs, ts, np.ravel(errs)):
        Tcm = np.eye(4); Tcm[:3, :3] = cv2.Rodrigues(rv)[0]; Tcm[:3, 3] = t.ravel()
        Tcb = Tcm @ np.linalg.inv(Tbm_rest)
        score = np.degrees(np.arccos(np.clip(Tcb[:3, 2] @ up, -1, 1))) if up is not None else float(e)
        if best is None or score < best[0]: best = (score, Tcb, Tcm)
    score, Tcb, Tcm = best
    if up is not None:
        # 2026-12-08: one 36 mm marker seen steeply gives a poor PnP ROTATION (camera estimated 28 cm below the
        # table, roll -30 deg) while its TRANSLATION stays good. Tilt/roll come from the depth table plane instead:
        # rotate minimally so the base z axis equals the table normal, keep the marker centre where PnP put it.
        a_, b_ = Tcb[:3, 2], np.asarray(up, float); v = np.cross(a_, b_); s, c = np.linalg.norm(v), float(a_ @ b_)
        if s > 1e-9:
            Rc = Rot.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()
            R2 = Rc @ Tcb[:3, :3]; T2 = np.eye(4); T2[:3, :3] = R2
            T2[:3, 3] = Tcm[:3, 3] - R2 @ Tbm_rest[:3, 3]; Tcb = T2
    return Tcb, score


def col(ok, warn=False): return (0, 200, 0) if ok else ((0, 200, 255) if warn else (0, 0, 255))


hist, seen, up, t_print, t_save, k = [], [], None, 0, 0, 0
root = None
if not a.test:
    import tkinter as tk
    root = tk.Tk(); root.title("D415 tilt viewer (close window to quit)"); lab = tk.Label(root); lab.pack()
    alive = [True]; root.protocol("WM_DELETE_WINDOW", lambda: alive.__setitem__(0, False))
try:
    while (a.test and k < a.test) or (not a.test and alive[0]):
        try:
            fs = align.process(p.wait_for_frames(5000)); k += 1
        except RuntimeError as e:
            print(f"D415 disconnected ({e}); reconnecting...", flush=True)
            try: p.stop()
            except Exception: pass
            p, prof = start_pipe(); hist, seen = [], []; continue
        img = np.asanyarray(fs.get_color_frame().get_data()).copy()
        if k % 10 == 1:
            u_ = table_up(np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale)
            up = u_ if u_ is not None else up
        cs, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        mid = cfg["marker"]["id"]; uvm = cs[list(ids.ravel()).index(mid)][0] if ids is not None and mid in ids.ravel() else None
        seen = (seen + [uvm is not None])[-30:]
        if uvm is not None:
            Tcb, _ = cam_from_marker(uvm.astype(float), up)
            hist = (hist + [(Rot.from_matrix(Tcb[:3, :3]).as_rotvec(), Tcb[:3, 3])])[-10:]
        disp = img.copy(); lines = []; allok = False
        rate = 100 * sum(seen) / max(1, len(seen))
        if hist:
            Tcb = np.eye(4); Tcb[:3, :3] = Rot.from_rotvec(np.array([h[0] for h in hist])).mean().as_matrix()
            Tcb[:3, 3] = np.mean([h[1] for h in hist], 0)
            ok, cuv = evaluate(Tcb, K); n_ok = int(ok.sum())
            roll = float(np.degrees(np.arcsin(np.clip(Tcb[0, 2], -1, 1))))
            g_uv, g_z = project(Tcb, GRASP, K)
            g_m = float(min(g_uv[:, 0].min(), g_uv[:, 1].min(), W - g_uv[:, 0].max(), H - g_uv[:, 1].max())) if (g_z > 0).all() else -999
            cam = -Tcb[:3, :3].T @ Tcb[:3, 3]
            for (u, v), o in zip(cuv, ok):
                if -50 < u < W + 50 and -50 < v < H + 50: cv2.circle(disp, (int(u), int(v)), 2, (0, 200, 0) if o else (0, 0, 255), -1)
            cv2.polylines(disp, [g_uv.astype(int)], True, (255, 120, 0), 2)
            b_uv, _ = project(Tcb, np.zeros((1, 3)), K); bu, bv = b_uv[0].astype(int)
            cv2.drawMarker(disp, (int(bu), int(bv)), (255, 255, 255), cv2.MARKER_CROSS, 22, 2)
            # aim hint: where is the centre of all candidate marker positions vs the image centre
            cm = np.median(cuv, 0); du, dv = cm[0] - W / 2, cm[1] - H / 2
            hint = []
            if dv < -40: hint.append("tilt camera UP")
            if dv > 40: hint.append("tilt camera DOWN")
            if du < -60: hint.append("pan camera LEFT")
            if du > 60: hint.append("pan camera RIGHT")
            if abs(roll) > ROLL_MAX: hint.append(f"level the camera (roll {roll:+.0f} -> 0)")
            cv2.arrowedLine(disp, (W // 2, H // 2), (int(W / 2 + np.clip(du, -200, 200)), int(H / 2 + np.clip(dv, -200, 200))),
                            (0, 255, 255), 2, tipLength=0.15)
            lines = [(f"calib poses visible {n_ok}  (>= {N_NEED})", col(n_ok >= N_NEED, n_ok >= N_NEED // 2)),
                     (f"camera roll {roll:+.1f} deg  (|r| <= {ROLL_MAX:.0f})", col(abs(roll) <= ROLL_MAX, abs(roll) <= 2 * ROLL_MAX)),
                     (f"grasp area in view {'yes' if g_m >= 20 else 'NO'}  ({g_m:.0f} px)", col(g_m >= 20, g_m >= 0)),
                     (f"marker seen {rate:.0f}%  (>= 80)", col(rate >= 80, rate >= 50)),
                     (f"cam at {100 * cam[0]:.0f}, {100 * cam[1]:.0f}, {100 * cam[2]:.0f} cm" + ("" if up is not None else "  (no table plane)"),
                      (220, 220, 220))]
            allok = all(c_ == (0, 200, 0) for _, c_ in lines[:4])
            if allok: hint = []
            elif not hint: hint = ["almost: small moves"]
            est = dict(T_cam_base=Tcb.round(5).tolist(), cam_pos_in_base=cam.round(4).tolist(), roll_deg=round(roll, 2),
                       calib_poses_visible=n_ok, all_ok=allok, run=rm.run, rest_q=q_rest.round(4).tolist(),
                       time=time.strftime("%Y-%m-%d %H:%M:%S"))
        else:
            lines = [(f"marker not seen ({rate:.0f}%) - arm folded at rest? marker clean and in view?", (0, 0, 255))]; hint = []
        disp = cv2.resize(disp, (960, 720))
        cv2.rectangle(disp, (0, 0), (560, 18 + 30 * len(lines)), (0, 0, 0), -1)
        for i, (s, c_) in enumerate(lines): cv2.putText(disp, s, (10, 28 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, c_, 2)
        fc = (0, 200, 0) if allok else (0, 0, 255); cv2.rectangle(disp, (0, 0), (959, 719), fc, 18)
        banner = "ALL OK - clamp it" if allok else "NOT YET"
        (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        cv2.rectangle(disp, (945 - tw - 20, 20), (945, 40 + th + 14), fc, -1)
        cv2.putText(disp, banner, (945 - tw - 10, 40 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        if hint:
            cv2.rectangle(disp, (0, 660), (959, 712), (0, 0, 0), -1)
            cv2.putText(disp, " | ".join(hint), (20, 696), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        now = time.time()
        if now - t_print > 1:
            t_print = now; print(" | ".join(s for s, _ in lines), "|", "ALL OK" if allok else " ; ".join(hint), flush=True)
        if now - t_save > 2:
            t_save = now; cv2.imwrite(str(HERE / "tilt_last.jpg"), disp)
            if hist: (HERE / "tilt_cam.json").write_text(json.dumps(est, indent=1))   # used by calibrate.py plan --cam-pose
        if root:
            ph = tk.PhotoImage(data=cv2.imencode(".ppm", disp)[1].tobytes()); lab.configure(image=ph); lab.image = ph; root.update()
finally:
    try: p.stop()
    except Exception: pass
    if root:
        try: root.destroy()
        except Exception: pass
