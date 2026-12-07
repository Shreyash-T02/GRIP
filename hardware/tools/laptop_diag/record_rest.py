"""READ-ONLY (torque stays off): record the folded rest pose as config/cell.json poses.rest_down.
Fold the arm by hand into the rest it lies in when torque is off, let go, then run this.
Averages 20 reads, prints the pose, and saves it (old cell.json backed up next to it).
Every real run starts from this pose and parks back into it (grip_live/rest.py).
Usage: python record_rest.py [--dry]"""
import sys, json, time, shutil
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, save_cfg, CFG, Controller  # noqa: E402
from grip_live.jointmap import JointMap  # noqa: E402
from grip_live.kin import ARM  # noqa: E402
from grip_live import rest  # noqa: E402
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402

cfg = load_cfg()
cal = (HW / cfg["robot"]["calibration_dir"]).resolve()
r = SO101Follower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"], calibration_dir=cal, use_degrees=True))
bus = r.bus; bus.connect()
try:
    for m in bus.motors:
        if bus.read("Torque_Enable", m, normalize=False): sys.exit(f"{m} has torque on; refusing (read-only tool)")
    S = []
    for _ in range(20):
        p = bus.sync_read("Present_Position"); S.append([p[m] for m in ARM] + [p["gripper"]]); time.sleep(0.02)
finally:
    bus.disconnect(disable_torque=False)
S = np.array(S); deg, g = np.median(S[:, :5], 0), float(np.median(S[:, 5]))
q6 = JointMap(cfg["jointmap"]).to_sim(deg, g)
print("LeRobot deg:", dict(zip(ARM, deg.round(1))), " gripper", round(g, 1), f" (spread {np.ptp(S, 0).max():.1f})")
print("sim deg    :", np.degrees(q6).round(1).tolist())


class _IO:                                    # lets Controller build arm + safety without hardware
    def read(self): return q6
ctrl = Controller(_IO(), cfg)
tip = ctrl.arm.fk(q6[:5])[0]; print(f"fingertip {tip[0] * 100:.0f} cm fwd, {tip[2] * 100:.1f} cm up")
try:
    rest.corridor_check(ctrl, q6, np.r_[np.array(cfg["poses"]["rest"])[:5], q6[5]])
    print("path rest -> park pose: OK (fingertip only rises, nothing new touches)")
except Exception as e:
    sys.exit(f"path rest -> park pose NOT OK: {e}. Not saved; fold the arm the usual way and retry.")
if "--dry" in sys.argv: sys.exit()
shutil.copy(CFG, CFG.with_name(f"cell.before_rest_{time.strftime('%Y%m%d_%H%M%S')}.json"))
cfg["poses"]["rest_down"] = [round(float(v), 5) for v in q6]
cfg["poses"]["_doc_rest_down"] = (f"Folded rest (arm lying on itself, torque off), measured {time.strftime('%Y-%m-%d %H:%M')} with "
                                   "tools/laptop_diag/record_rest.py. Every real run starts here and parks back here "
                                   "(grip_live/rest.py); 'rest' is the safe park pose just above it.")
save_cfg(cfg); print("saved poses.rest_down to", CFG)
