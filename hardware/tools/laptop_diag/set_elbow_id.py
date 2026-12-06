"""Give a NEW, ALONE-ON-THE-BUS servo the elbow_flex ID (3) at 1 Mbaud. No motion (torque stays off).
Refuses unless exactly one servo answers (so it can never renumber another joint)."""
import sys
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

found = {}
for baud in (1_000_000, 500_000, 250_000, 115_200, 57_600):
    b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
    ids = b.broadcast_ping() or {}
    b.port_handler.closePort()
    if ids: found[baud] = ids
print("servos answering:", found)
allids = [(bd, i) for bd, d in found.items() for i in d]
if len(allids) != 1:
    sys.exit("REFUSED: need exactly ONE servo on the bus (only the new elbow servo plugged into the board). Nothing written.")
baud, sid = allids[0]
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower"))
r.bus.setup_motor("elbow_flex", initial_baudrate=baud, initial_id=sid)
print(f"set: id {sid} @ {baud} -> id {r.bus.motors['elbow_flex'].id} @ 1000000")
b = r.bus
for k in ("ID", "Baud_Rate", "Max_Voltage_Limit", "Max_Temperature_Limit", "Phase", "Protection_Current",
          "Overload_Torque", "Minimum_Startup_Force", "Present_Voltage", "Torque_Enable"):
    try: print(f"  {k:22s}", b.read(k, "elbow_flex", normalize=False))
    except Exception as e: print(f"  {k:22s} ERR {e}")
b.port_handler.closePort()
