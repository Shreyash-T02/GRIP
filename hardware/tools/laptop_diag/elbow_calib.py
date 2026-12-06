"""Elbow-only motor calibration after the servo swap (no motion: torque stays OFF, you move the elbow by hand).
Same steps as lerobot-calibrate (half-turn homing at mid range, then sweep end stop to end stop), but ONLY for
elbow_flex. The other five joints keep the verified 2026-11-28 calibration. Writes a NEW calibration folder
(the verified one is not touched) and the elbow's Homing_Offset / Min / Max registers."""
import json, sys
from pathlib import Path
from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

OLD = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z")
NEW = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\elbowswap_20261201")
E = "elbow_flex"
old = json.loads((OLD / "grip_so101_follower.json").read_text())
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=OLD, use_degrees=True))
bus = r.bus
bus.connect()                                    # handshake: all six IDs must answer
try:
    bus.disable_torque()
    bus.write("Operating_Mode", E, OperatingMode.POSITION.value)
    print("old elbow calibration:", old[E])
    input("\n1) Move ONLY the elbow (by hand) to roughly the MIDDLE of its range, halfway between fully folded\n"
          "   and fully straight. Hold it there and press ENTER... ")
    hom = bus.set_half_turn_homings([E])
    print("   homing offset set:", hom)
    print("\n2) Now move the elbow SLOWLY from end stop to end stop: fully folded, then fully straight (gently, no force).\n"
          "   Press ENTER when done...")
    mins, maxs = bus.record_ranges_of_motion([E])
    span, old_span = maxs[E] - mins[E], old[E]["range_max"] - old[E]["range_min"]
    print(f"   new range {mins[E]}..{maxs[E]} (span {span}), old servo span {old_span}")
    if abs(span - old_span) > 0.15 * old_span:
        sys.exit("REFUSED: new range differs from the old elbow's by > 15 %; sweep again (full fold and full straight). Nothing saved.")
    cal = MotorCalibration(id=3, drive_mode=0, homing_offset=int(hom[E]), range_min=int(mins[E]), range_max=int(maxs[E]))
    bus.write_calibration({E: cal}, cache=False)
    new = dict(old); new[E] = dict(id=3, drive_mode=0, homing_offset=int(hom[E]), range_min=int(mins[E]), range_max=int(maxs[E]))
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / "grip_so101_follower.json").write_text(json.dumps(new, indent=4))
    (NEW / "README.txt").write_text("2026-12-01: elbow_flex servo replaced (was a 1/191 leader servo, now 1/345). Elbow re-calibrated alone "
                                    "with elbow_calib.py; other joints copied from verified_20261128T031737Z.\n")
    print("saved", NEW / "grip_so101_follower.json")
finally:
    bus.disconnect(disable_torque=False)
