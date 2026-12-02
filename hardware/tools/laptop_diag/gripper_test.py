"""Gripper-only open/close. Torque is enabled on the GRIPPER motor only; arm joints stay off.
Opens to ~90 % over 3 s, holds 1 s, closes to ~5 % over 3 s, then torque off. Aborts on low voltage."""
import json, time, statistics
from pathlib import Path
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

CAL = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z")
cal = json.loads((CAL / "grip_so101_follower.json").read_text())["gripper"]
lo, hi = cal["range_min"], cal["range_max"]           # joint_check: increasing value OPENS (lo = closed)
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=CAL, use_degrees=True))
bus = r.bus; bus.connect()
G = "gripper"


def volts_ok():
    v = {m: x / 10 for m, x in bus.sync_read("Present_Voltage", normalize=False).items()}
    med = statistics.median(v.values())
    if min(v.values()) < 5.5 or med < 6.5:
        raise RuntimeError(f"voltage abort: {v}")
    return v


def ramp(a, b, secs, fps=30):
    n = max(2, int(secs * fps))
    for i in range(n + 1):
        bus.write("Goal_Position", G, int(round(a + (b - a) * i / n)), normalize=False)
        if i % 3 == 0: volts_ok()
        time.sleep(1 / fps)


try:
    for m in bus.motors:
        if m != G and bus.read("Torque_Enable", m, normalize=False):
            raise RuntimeError(f"{m} has torque on; refusing (expected all off)")
    print("voltages:", volts_ok())
    p0 = bus.read("Present_Position", G, normalize=False)
    bus.write("Goal_Position", G, p0, normalize=False)            # no jump on torque-on
    bus.write("Torque_Enable", G, 1, normalize=False)
    op, cl = int(lo + 0.90 * (hi - lo)), int(lo + 0.05 * (hi - lo))
    print(f"gripper at {100 * (p0 - lo) / (hi - lo):.0f}% -> opening to 90%")
    ramp(p0, op, 3.0); time.sleep(1.0)
    print("closing to 5%")
    ramp(op, cl, 3.0); time.sleep(0.5)
    p1 = bus.read("Present_Position", G, normalize=False)
    print(f"done, gripper at {100 * (p1 - lo) / (hi - lo):.0f}%")
finally:
    try: bus.write("Torque_Enable", G, 0, normalize=False)
    finally: bus.disconnect(disable_torque=False)
    print("gripper torque off")
