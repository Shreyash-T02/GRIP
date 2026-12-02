"""READ-ONLY servo register dump. Connects to the bus only (no configure, no torque enable, no writes).
Disconnects with disable_torque=False so not even a torque-off write is sent."""
import json, sys, time
from pathlib import Path
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

CAL = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z")
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=CAL, use_degrees=True))
bus = r.bus
bus.connect()
REGS = ["Torque_Enable", "Status", "Present_Position", "Goal_Position", "Present_Load", "Present_Current",
        "Present_Temperature", "Present_Voltage", "Moving", "Torque_Limit", "Max_Torque_Limit", "Protection_Current",
        "Overload_Torque", "Protective_Torque", "Protection_Time", "Unloading_Condition", "LED_Alarm_Condition",
        "P_Coefficient", "I_Coefficient", "D_Coefficient", "Minimum_Startup_Force", "Acceleration", "Goal_Velocity",
        "Min_Position_Limit", "Max_Position_Limit", "Homing_Offset", "Operating_Mode"]
out = {}
try:
    for m in bus.motors:
        d = {}
        for reg in REGS:
            try: d[reg] = bus.read(reg, m, normalize=False)
            except Exception as e: d[reg] = f"ERR {type(e).__name__}"
        try: d["position_deg"] = round(float(bus.read("Present_Position", m)), 2)
        except Exception as e: d["position_deg"] = f"ERR {e}"
        out[m] = d
finally:
    bus.disconnect(disable_torque=False)
out["_time_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
dst = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if dst: dst.write_text(json.dumps(out, indent=1))
cols = ["Torque_Enable", "Status", "position_deg", "Goal_Position", "Present_Position", "Present_Load", "Present_Current",
        "Present_Temperature", "Present_Voltage", "Torque_Limit", "Max_Torque_Limit", "Protection_Current", "Overload_Torque",
        "Protective_Torque", "Protection_Time", "Unloading_Condition", "P_Coefficient", "I_Coefficient", "D_Coefficient",
        "Minimum_Startup_Force"]
for c in cols:
    print(f"{c:22s}" + "".join(f"{str(out[m].get(c)):>14s}" for m in bus.motors))
print(" " * 22 + "".join(f"{m:>14s}" for m in bus.motors))
