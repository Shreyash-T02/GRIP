"""Read-only estimate of the D415 pose in the robot base frame (no motion, torque untouched).
Uses: arm joint readings + FK (marker centre + outward normal, from the sim marker placement),
ArUco PnP (marker centre + normal in the camera), RANSAC table plane from depth (up direction in the camera).
Two direction pairs (table up, marker normal) -> rotation; marker centre -> translation. Accuracy ~ few cm."""
import sys, json
from pathlib import Path
import numpy as np, cv2, pyrealsense2 as rs

HW = Path(r"C:\Users\shrey\grip_work\robot_ws\repos\grip\hardware"); sys.path.insert(0, str(HW))
from grip_live.kin import Arm, load_model
from grip_live.jointmap import JointMap
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

cfg = json.loads((HW / "config" / "cell.json").read_text())
CAL = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z")
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=CAL, use_degrees=True))
bus = r.bus; bus.connect()
try:
    pos = bus.sync_read("Present_Position")
finally:
    bus.disconnect(disable_torque=False)
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
q6 = JointMap(cfg["jointmap"]).to_sim([pos[n] for n in names], pos["gripper"])
m, d = load_model(); arm = Arm(m, d)
pg, Rg = arm.fk(q6[:5], body="gripper")
mk_b = pg + Rg @ np.array([0.0, -0.0295, -0.05]); nm_b = Rg @ np.array([0.0, -1.0, 0.0])
print("joints deg:", {k: round(v, 1) for k, v in pos.items()})
print("marker (base, from FK): pos", mk_b.round(3), "normal", nm_b.round(2))

# --- camera
p = rs.pipeline(); c = rs.config(); c.enable_device(cfg["cameras"]["d415"]["serial"])
c.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30); c.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
prof = p.start(c); scale = prof.get_device().first_depth_sensor().get_depth_scale(); al = rs.align(rs.stream.color)
it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1.0]]); dist = np.array(it.coeffs[:5], float)
dp = cv2.aruco.DetectorParameters(); dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), dp)
C, D = [], []
try:
    for _ in range(30): p.wait_for_frames(3000)
    for _ in range(30):
        fs = al.process(p.wait_for_frames(3000))
        img = np.asanyarray(fs.get_color_frame().get_data()); D.append(np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale)
        cs, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is not None and 7 in ids.ravel(): C.append(cs[list(ids.ravel()).index(7)][0])
finally:
    p.stop()
print(f"marker detected in {len(C)}/30 frames")
if len(C) < 10: sys.exit("marker not seen reliably")
uv = np.median(C, 0); s = cfg["marker"]["size_m"] / 2
obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
_, rvs, ts, errs = cv2.solvePnPGeneric(obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
sols = []
for rv, t, e in zip(rvs, ts, np.ravel(errs)):
    n = cv2.Rodrigues(rv)[0][:, 2]; n = -n if n @ t.ravel() > 0 else n   # outward normal faces the camera
    sols.append((t.ravel(), n, float(e)))
dep = np.median(np.array(D), 0)

# table plane (up normal in camera frame)
rng = np.random.default_rng(0); vv, uu = np.mgrid[0:480:4, 0:640:4]; z = dep[vv, uu]; mm = (z > 0.15) & (z < 1.5)
P = np.stack([(uu[mm] - K[0, 2]) * z[mm] / K[0, 0], (vv[mm] - K[1, 2]) * z[mm] / K[1, 1], z[mm]], 1)
best = (0, None)
for _ in range(400):
    a, b, e = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(b - a, e - a); nn = np.linalg.norm(n)
    if nn < 1e-6: continue
    n /= nn; n = -n if n[1] > 0 else n
    if -n[1] < 0.35: continue
    inl = np.abs((P - a) @ n) < 0.008
    if inl.sum() > best[0]: best = (inl.sum(), inl)
Q = P[best[1]]; cq = Q.mean(0); n_up = np.linalg.svd(Q - cq)[2][2]; n_up = -n_up if n_up[1] > 0 else n_up
h_cam = abs(cq @ n_up)
print(f"table plane: {best[0]} inliers, camera {100 * h_cam:.1f} cm above table, tilt down {np.degrees(np.arcsin(abs(n_up[2]))):.0f} deg")
a_fk = np.degrees(np.arccos(np.clip(nm_b[2], -1, 1)))
for i, (t_, n_, e_) in enumerate(sols):
    print(f"PnP solution {i}: reproj err {e_:.2f} px, angle(up, marker normal) {np.degrees(np.arccos(np.clip(n_up @ n_, -1, 1))):.0f} deg")
mk_c, nm_c, _ = min(sols, key=lambda s_: abs(np.degrees(np.arccos(np.clip(n_up @ s_[1], -1, 1))) - a_fk))
print(f"FK angle(up, marker normal) {a_fk:.0f} deg -> using the PnP solution closest to it")

# rotation base->camera from two direction pairs (Kabsch with an orthogonalised second pair)
def frame(u, v):
    x = u / np.linalg.norm(u); y = v - (v @ x) * x; y /= np.linalg.norm(y); return np.c_[x, y, np.cross(x, y)]
Rcb = frame(n_up, nm_c) @ frame(np.array([0, 0, 1.0]), nm_b).T
cam_b = mk_b - Rcb.T @ mk_c
cam_b_h = np.r_[cam_b[:2], h_cam]                     # height from the depth plane (more reliable)
ax = Rcb.T @ np.array([0, 0, 1.0])                    # optical axis in base
tgt = cam_b_h + ax * (-cam_b_h[2] / ax[2]) if ax[2] < -0.05 else cam_b_h + 0.5 * ax
print("camera position (base) from marker:", cam_b.round(3), " height from plane:", round(h_cam, 3))
print("optical axis hits table at:", tgt.round(3))
print("tape measure:              ", [0.205, -0.52, 0.42])
json.dump(dict(cam_pos=cam_b_h.round(3).tolist(), cam_pos_marker_only=cam_b.round(3).tolist(), target=tgt.round(3).tolist(),
               table_height=round(h_cam, 3), q6=q6.round(4).tolist()), open(Path(__file__).parent / "cam_est.json", "w"), indent=1)
