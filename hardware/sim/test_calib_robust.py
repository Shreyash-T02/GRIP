"""Robustness of the calibration to what real hardware adds. Uses the newest runs/calib_* collected with --sim."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from grip_live.core import load_cfg, Controller
from grip_live.kin import Arm, load_model
from grip_live import calib
from grip_live.io_sim import build_with_marker, SimCamera

HW = Path(__file__).resolve().parents[1]
run = sorted((HW / "runs" / "sim").glob("calib_*"))[-1]; base = dict(np.load(run / "calib_data.npz"))
cfg = load_cfg(); arm = Arm(*load_model())
TRUE = np.array([3.0, -2.5, 4.0])
m, d = build_with_marker(cfg); T_true = SimCamera(m, d, "d415").true_T_cam_base()
W = np.array([[x, y, 0.015] for x in (0.16, 0.22, 0.28) for y in (-0.1, 0, 0.1)])


def ws_err(T):
    return np.linalg.norm((W @ T_true[:3, :3].T + T_true[:3, 3]) - (W @ T[:3, :3].T + T[:3, 3]), axis=1).max() * 1000


FIT_SIZE = '--fit-size' in sys.argv


TRUE_DQ = np.radians([0.0, 3.0, -2.5, 4.0, 0.0])
from grip_live.kin import site_target
GRASPS = [(x, y, yaw) for x in (0.17, 0.22, 0.27) for y in (-0.08, 0.0, 0.08) for yaw in (-0.5, 0.0, 0.5)]


def e2e_err(T_est, dq_est):
    """End-to-end fingertip error [mm] for top-down grasps: cube seen by the TRUE camera, mapped to base with the
    ESTIMATED extrinsics, IK in the calibrated model, executed on the TRUE robot (encoder zeros off by TRUE_DQ)."""
    E = []
    for x, y, yaw in GRASPS:
        X = site_target(np.array([x, y, 0.015]), yaw)
        Xc = T_true[:3, :3] @ X + T_true[:3, 3]                      # what the camera measures
        Ti = np.linalg.inv(T_est); X_est = Ti[:3, :3] @ Xc + Ti[:3, 3]
        q_model, _, _ = arm.ik(X_est, yaw)                         # calibrated model coordinates
        q_true = q_model + (TRUE_DQ - dq_est)                     # what the joints really do
        E.append(np.linalg.norm(arm.fk(q_true)[0] - X))
    return 1000 * np.max(E), 1000 * np.mean(E)


def run_case(data, fit_size=None):
    out, _ = calib.solve(arm, data, folds=2, fit_size=FIT_SIZE if fit_size is None else fit_size)
    off = np.array(list(out["joint_offset_deg"].values()))
    dq = np.zeros(5); dq[1:4] = np.radians(off)
    out["e2e_max_mm"], out["e2e_mean_mm"] = e2e_err(np.array(out["T_cam_base"]), dq)
    return out, np.abs(off - TRUE).max(), ws_err(np.array(out["T_cam_base"]))


# 1) realistic noise: 0.5 px corner noise, encoder noise 0.15 deg + 1-tick (0.088 deg) quantisation
rng = np.random.default_rng(0); R = []
for rep in range(10):
    dd = {k: v.copy() for k, v in base.items()}
    dd["corners"] = dd["corners"] + rng.normal(0, 0.5, dd["corners"].shape)
    q = dd["q"].copy(); q[:, :5] += np.radians(rng.normal(0, 0.15, q[:, :5].shape))
    tick = np.radians(360 / 4096); q[:, :5] = np.round(q[:, :5] / tick) * tick; dd["q"] = q
    out, eo, ew = run_case(dd); R.append((eo, ew, out["rms_px"], out["marker_size_fit_m"] * 1000, out["e2e_max_mm"], out["e2e_mean_mm"]))
R = np.array(R)
print(f"[noise x10] END-TO-END fingertip error (what matters): mean {R[:, 5].mean():.2f} mm, worst {R[:, 4].max():.2f} mm")
print(f"[noise x10] joint-offset error max {R[:, 0].max():.2f} deg (mean {R[:, 0].mean():.2f}); "
      f"workspace error max {R[:, 1].max():.2f} mm (mean {R[:, 1].mean():.2f}); rms {R[:, 2].mean():.2f} px; size {R[:, 3].mean():.1f} mm")
# 2) wrong configured marker size (config says 42 mm, print is 40 mm)
dd = {k: v.copy() for k, v in base.items()}; dd["size"] = np.array(0.042)
out, eo, ew = run_case(dd, fit_size=True)
print(f"[size 42 vs real 40] fitted {out['marker_size_fit_m'] * 1000:.1f} mm -> gate {'FAILS (good)' if abs(out['marker_size_fit_m'] / 0.042 - 1) > 0.03 else 'passes (bad)'}; workspace err {ew:.1f} mm")
# 3) a joint sign wrong (wrist_flex)
dd = {k: v.copy() for k, v in base.items()}; dd["q"] = dd["q"].copy(); dd["q"][:, 3] = -dd["q"][:, 3]
out, eo, ew = run_case(dd)
print(f"[wrist_flex sign wrong] rms {out['rms_px']:.1f} px -> gate {'FAILS (good)' if out['rms_px'] > 1.5 else 'passes (bad)'}")
