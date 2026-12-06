"""Elbow direction test (MOVES THE ELBOW ONLY, 5 deg max, torque limited to 40 %). Arm resting in the folded rest.
Torque on the ELBOW only (other joints stay off and rest folded). Goal = present - 5 deg (unfold a little).
Reports whether the elbow moves TOWARD the goal (direction OK) or AWAY / not at all. Aborts after 2 s or if
the elbow moves more than 3 deg the wrong way. Torque off at the end (the elbow sinks back onto the fold)."""
import time, json
from pathlib import Path
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

CAL = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\newarm_20261206")
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=CAL, use_degrees=True))
bus = r.bus; E = "elbow_flex"; bus.connect()
log = []
try:
    for m in bus.motors:
        if bus.read("Torque_Enable", m, normalize=False): raise SystemExit(f"{m} has torque on; refusing")
    p0 = bus.read("Present_Position", E)
    if p0 < 80: raise SystemExit(f"elbow at {p0:.1f} deg: put the arm in the folded rest first (elbow ~97 deg). Nothing moved.")
    raw0 = bus.read("Present_Position", E, normalize=False)
    bus.write("Torque_Limit", E, 400, normalize=False)              # 40 % (lower than the normal 100 %)
    bus.write("Goal_Position", E, raw0, normalize=False)
    bus.write("Torque_Enable", E, 1, normalize=False)
    goal = p0 - 5.0; bus.write("Goal_Position", E, goal)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        p = bus.read("Present_Position", E); ld = bus.read("Present_Load", E, normalize=False)
        log.append((round(time.time() - t0, 2), round(p, 2), (ld & 1023) * (-1 if ld & 1024 else 1) / 10))
        if p - p0 > 3: break                                        # moving the wrong way
        time.sleep(0.04)
finally:
    try: bus.write("Torque_Enable", E, 0, normalize=False)
    finally:
        try: bus.write("Torque_Limit", E, 1000, normalize=False)
        finally: bus.disconnect(disable_torque=False)
for row in log[::3] + log[-1:]: print("t %.2f  elbow %.2f  load %+.0f %%" % row)
moved = log[-1][1] - p0 if log else 0
print(f"start {p0:.1f}, goal {goal:.1f}, end {log[-1][1]:.1f} -> moved {moved:+.1f} deg")
print("DIRECTION OK" if moved < -2 else ("WRONG WAY" if moved > 1 else "DID NOT MOVE"))
json.dump(log, open(Path(__file__).parent / "elbow_dir_log.json", "w"))
