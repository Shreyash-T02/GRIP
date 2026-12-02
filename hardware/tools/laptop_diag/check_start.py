"""Read-only: is the current (hand-placed) arm pose a valid start for calibrate.py collect?
Checks the current pose against the safety limits (cell.json) and the straight path to planned pose 0."""
import sys, json
from pathlib import Path
import numpy as np

HW = Path(r"C:\Users\shrey\grip_work\robot_ws\repos\grip\hardware"); sys.path.insert(0, str(HW))
from grip_live.core import Safety, SafetyError
from grip_live.kin import Arm, load_model, min_jerk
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
q = JointMap(cfg["jointmap"]).to_sim([pos[n] for n in names], pos["gripper"])
m, d = load_model(); arm = Arm(m, d); S = Safety(cfg["safety"], arm)
PF = HW / "config" / "calib_poses.json"; PD = json.loads(PF.read_text()); PP = np.array(PD["poses_sim_rad"])
if "--trim" in sys.argv and PP[0, 2] < q[2]:
    # drop leading poses that would need the elbow to LIFT from where the user holds it (list is elbow-sorted)
    Kp = PP[PP[:, 2] >= q[2]]
    print(f"trim: elbow held at {np.degrees(q[2]):.0f} deg (sim) -> keeping {len(Kp)}/{len(PP)} poses")
    if len(Kp) >= 25:
        (Path(__file__).parent / "calib_poses.before_trim.json").write_text(PF.read_text())
        PD["poses_sim_rad"] = Kp.round(5).tolist(); PF.write_text(json.dumps(PD, indent=1)); PP = Kp
    else:
        print("trim: too few poses would remain, NOT trimmed; straighten the elbow more")
P0 = PP[0]
tip, _ = arm.fk(q[:5]); wr, _ = arm.fk(q[:5], body="wrist")
print(f"fingertip {100 * tip[2]:.0f} cm above table (need >= {100 * cfg['safety']['tip_z_min']:.0f}), "
      f"wrist {100 * wr[2]:.0f} cm, reach {100 * np.hypot(*tip[:2]):.0f} cm")
ok = True
try:
    S.check(q); print("current pose: OK")
except SafetyError as e:
    ok = False; print("current pose: NOT OK ->", e)
bad = None
for w in min_jerk(q, P0, 40):
    try: S.check(w)
    except SafetyError as e: bad = e; break
print("path to first pose:", "OK" if bad is None else f"NOT OK -> {bad}")
print("joint change to first pose (deg):", dict(zip(names, np.degrees(P0[:5] - q[:5]).round(0))))
de = np.degrees(P0[2] - q[2])
if de < -1:
    ok = False; print(f"elbow: NOT OK -> would have to LIFT {-de:.0f} deg to reach the first pose; straighten the elbow more")
else:
    print(f"elbow: OK (folds {de:.0f} deg to the first pose)")
tip0, _ = arm.fk(P0[:5]); print("first pose: tip %.0f cm forward, %.0f cm up" % (100 * np.hypot(*tip0[:2]), 100 * tip0[2]))
print("READY" if ok and bad is None else "NOT READY")
