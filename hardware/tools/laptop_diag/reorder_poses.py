"""Reorder config/calib_poses.json so the elbow angle never decreases (elbow only moves WITH gravity, never lifts).
Drops poses whose straight joint path from the previous kept pose fails the safety check (so collect never
needs its hub detour, which would lift the elbow). Keeps the same file format; old file backed up by caller."""
import sys, json
from pathlib import Path
import numpy as np

HW = Path(r"C:\Users\shrey\grip_work\robot_ws\repos\grip\hardware"); sys.path.insert(0, str(HW))
from grip_live.core import Safety, SafetyError
from grip_live.kin import Arm, load_model, min_jerk

cfg = json.loads((HW / "config" / "cell.json").read_text())
F = HW / "config" / "calib_poses.json"; D = json.loads(F.read_text())
P = np.array(D["poses_sim_rad"]); P = P[np.argsort(P[:, 2], kind="stable")]
m, d = load_model(); S = Safety(cfg["safety"], Arm(m, d))


def path_ok(a, b):
    try:
        for w in min_jerk(a, b, 40): S.check(w)
        return True
    except SafetyError:
        return False


keep = [P[0]]
for q in P[1:]:
    if path_ok(keep[-1], q): keep.append(q)
K = np.array(keep)
assert np.all(np.diff(K[:, 2]) >= 0)
D["poses_sim_rad"] = K.round(5).tolist()
D["order"] = "elbow_flex non-decreasing (elbow servo cannot lift the forearm, 2026-12-01); reorder_poses.py"
F.write_text(json.dumps(D, indent=1))
step = np.degrees(np.abs(np.diff(K[:, :5], axis=0)).max(1))
print(f"kept {len(K)}/{len(P)} poses; elbow {np.degrees(K[0, 2]):.0f} -> {np.degrees(K[-1, 2]):.0f} deg (sim); "
      f"largest joint move between poses {step.max():.0f} deg, total {step.sum():.0f} deg")
