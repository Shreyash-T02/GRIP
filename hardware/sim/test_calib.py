"""End-to-end calibration test in the twin: inject joint-zero errors, plan poses, collect through the
same Controller / detection code used on hardware, solve, and compare with ground truth."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from grip_live.core import load_cfg, Controller
from grip_live.io_sim import build_with_marker, SimIO, SimCamera
from grip_live.kin import Arm
from grip_live import calib

cfg = load_cfg(); m, d = build_with_marker(cfg)
true_off = np.radians([0.0, 3.0, -2.5, 4.0, 0.0])          # encoder zero errors to recover
io = SimIO(m, d, true_offset=true_off); cam = SimCamera(m, d, "d415")
ctrl = Controller(io, cfg); det = calib.detector(cfg["marker"])
arm_vis = Arm(m, d)


def visible(q6):
    io.set_q(q6); rgb, _ = cam.read(); c = calib.detect(det, rgb, cfg["marker"]["id"])
    if c is None: return False
    side = np.linalg.norm(c[0] - c[1]); return side > 18


t0 = time.time()
poses, ncand = calib.plan_poses(ctrl.arm, ctrl.safety, visible, n=30, n_cand=600)
print(f"planned 30 poses from {ncand} visible candidates ({time.time() - t0:.0f}s)")
io.set_q(poses[0])
data = calib.collect(ctrl, cam, det, cfg["marker"], poses, Path(__file__).parent / "calib_test", verbose=False)
print("detected", int(data["ok"].sum()), "/", len(poses))
out, per_pose = calib.solve(ctrl.arm, data)
Tt = cam.true_T_cam_base(); Te = np.array(out["T_cam_base"])
# camera->base error expressed at workspace points (where the cube will be)
W = np.array([[x, y, 0.015] for x in (0.16, 0.22, 0.28) for y in (-0.1, 0, 0.1)])
err = np.linalg.norm((W @ Tt[:3, :3].T + Tt[:3, 3]) - (W @ Te[:3, :3].T + Te[:3, 3]), axis=1)
print(json.dumps({k: out[k] for k in ["rms_px", "max_pose_px", "cv_median_px", "cv_p95_px", "cv_median_mm",
                                      "joint_offset_deg", "joint_offset_sd_deg", "cam_pos_sd_mm"]}, indent=1))
print("TRUE offsets deg", np.degrees(true_off[1:4]).round(2))
print("workspace point error mm: mean %.2f max %.2f" % (err.mean() * 1000, err.max() * 1000))
print("rotation error deg %.3f" % np.degrees(np.linalg.norm(
    __import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_matrix(Tt[:3, :3].T @ Te[:3, :3]).as_rotvec())))
rgb, dep = cam.read()
n, o, ninl = calib.table_plane(dep, cam.K, Te)
print("table plane normal", n.round(4), "offset mm %.2f" % (o * 1000), "inliers", ninl)
