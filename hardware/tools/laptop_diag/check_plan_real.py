"""Predict where the marker lands in the REAL D415 image for every pose in config/calib_poses.json, using a solved
real run (grip_live.calib.RealModel: measured T_cam_base, T_gripper_marker, joint zero corrections). Read-only.

Usage: python check_plan_real.py RUN_DIR [--margin 50] [--side-min 26] [--max-view-angle 60] [--validate]
  --validate  also predict RUN_DIR's own collected poses and compare with what the real camera detected"""
import sys, json, argparse
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(HW))
from grip_live.kin import Arm, load_model
from grip_live.calib import RealModel

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--margin", type=float, default=50.0)
ap.add_argument("--side-min", type=float, default=26.0); ap.add_argument("--max-view-angle", type=float, default=60.0)
ap.add_argument("--validate", action="store_true"); a = ap.parse_args()
rm = RealModel(Arm(*load_model()), a.run)

if a.validate:
    data = np.load(Path(a.run) / "calib_data.npz")
    print(f"validate on {rm.run} (collected poses, measured joints):")
    for i, (q, ok) in enumerate(zip(data["q"], data["ok"])):
        c, s, m, ang = rm.predict(q)
        err = f"{np.sqrt(((c - data['corners'][i]) ** 2).sum(-1).mean()):.1f} px" if ok and c is not None else "-"
        if not ok or m < a.margin:
            print(f"  pose {i:2d}: margin {m:5.0f} px, side {s:3.0f} px, view {ang:3.0f} deg, err {err}{'' if ok else '  <- MISSING'}")

D = json.loads((HW / "config" / "calib_poses.json").read_text()); P = np.array(D["poses_sim_rad"])
bad, ms = [], []
for i, q in enumerate(P):
    c, s, m, ang = rm.predict(q)
    if c is None or m < a.margin or s < a.side_min or ang > a.max_view_angle: bad.append((i, round(m), round(s), round(ang)))
    else: ms.append(m)
print(f"planned poses: {len(P) - len(bad)}/{len(P)} predicted OK (>= {a.margin:.0f} px from the edge, >= {a.side_min:.0f} px, "
      f"view <= {a.max_view_angle:.0f} deg)")
for i, m, s, ang in bad: print(f"  pose {i:2d}: margin {m} px, side {s} px, view {ang} deg")
if ms: print(f"OK poses margin px: min {min(ms):.0f}, median {np.median(ms):.0f}")
