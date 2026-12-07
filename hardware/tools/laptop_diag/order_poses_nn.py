"""Reorder config/calib_poses.json for the real collect: start at the most compact pose (smallest tip reach
with the tip >= 10 cm up: easy to hand-place, least shoulder load), then always go to the nearest remaining pose
(joint space, wrist_roll weighted 0.3). Prints total joint travel before/after. Backs up the old file.
Usage: python order_poses_nn.py [--dry]"""
import sys, json, shutil, time
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(HW))
from grip_live.kin import Arm, load_model

F = HW / "config" / "calib_poses.json"; D = json.loads(F.read_text())
P = np.array(D["poses_sim_rad"]); m, d = load_model(); arm = Arm(m, d)
tips = np.array([arm.fk(q[:5])[0] for q in P]); reach = np.hypot(tips[:, 0], tips[:, 1])
W = np.array([1, 1, 1, 1, 0.3] + [0.0] * (P.shape[1] - 5))
travel = lambda Q: float(np.degrees(np.abs(np.diff(Q, axis=0)) @ W).sum())
ok = np.where(tips[:, 2] >= 0.10)[0]; start = ok[np.argmin(reach[ok])] if len(ok) else int(np.argmin(reach))
order, left = [start], set(range(len(P))) - {start}
while left:
    cur = P[order[-1]]; nxt = min(left, key=lambda i: np.abs(P[i] - cur) @ W); order.append(nxt); left.remove(nxt)
Q = P[order]
print(f"{len(P)} poses; joint travel {travel(P):.0f} deg -> {travel(Q):.0f} deg")
t0 = tips[start]; print(f"new first pose: tip {100 * t0[0]:.0f} cm fwd, {100 * t0[1]:.0f} cm left, {100 * t0[2]:.0f} cm up, "
                       f"reach {100 * reach[start]:.0f} cm; joints (sim deg) {np.degrees(P[start][:5]).round(0)}")
if "--dry" not in sys.argv:
    bak = F.with_name(f"calib_poses.before_nn_{time.strftime('%H%M%S')}.json"); shutil.copy(F, bak)
    D["poses_sim_rad"] = Q.tolist(); D["_order"] = "order_poses_nn.py: compact start, nearest neighbour"
    F.write_text(json.dumps(D, indent=1)); print("written; backup", bak.name)
