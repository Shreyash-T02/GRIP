"""READ-ONLY: measure the shoulder_pan offset. Point the arm STRAIGHT FORWARD by hand (torque off), run this.
Model convention: q_sim = sign * radians(lerobot_deg) + radians(offset_deg), and sim pan 0 = straight forward (+x).
So offset_deg(pan) = -sign * (LeRobot pan reading when pointing forward). Prints the value; writes nothing.
Usage: python pan_forward.py   (reads 20 samples, refuses if any joint has torque on)"""
import json, sys, time
from pathlib import Path
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

HW = Path(__file__).resolve().parents[2]
cfg = json.load(open(HW / "config" / "cell.json"))
CAL = (HW / cfg["robot"]["calibration_dir"]).resolve()
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=CAL, use_degrees=True))
bus = r.bus; bus.connect()
try:
    for m in bus.motors:
        if bus.read("Torque_Enable", m, normalize=False): sys.exit(f"{m} has torque on; refusing (read-only tool)")
    s = []
    for _ in range(20):
        s.append(bus.read("Present_Position", "shoulder_pan")); time.sleep(0.02)
    allj = {m: round(bus.read("Present_Position", m), 1) for m in bus.motors}
finally:
    bus.disconnect(disable_torque=False)
pan = float(np.median(s)); sign = cfg["jointmap"]["sign"][0]; old = cfg["jointmap"]["offset_deg"][0]
print("calibration:", CAL.name)
print("all joints (LeRobot deg):", allj)
print(f"shoulder_pan reading when pointing forward: {pan:.1f} deg (spread {np.ptp(s):.1f})")
print(f"-> offset_deg[0] should be {-sign * pan:.1f}   (cell.json now {old:.1f})")
