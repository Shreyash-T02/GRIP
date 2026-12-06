"""Identify ONE servo and give it the ID of the joint it is mounted in (no motion; EEPROM write only).
Usage: python set_joint_id.py JOINT        JOINT = shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | gripper
       python set_joint_id.py --read       identify only, write nothing
Refuses unless exactly one servo answers (unplug the chain; only this servo's cable goes to the board).
Prints its profile (1/345-like: Phase 12 / Max_Volt 8.0; old 1/191: Phase 76 / Max_Volt 12.0), then sets
ID (pan 1 ... gripper 6) and 1 Mbaud via lerobot's setup_motor. POWER-CYCLE the servos after this, before any motion."""
import sys, json, time
from pathlib import Path
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
arg = sys.argv[1] if len(sys.argv) > 1 else ""
if arg != "--read" and arg not in JOINTS: sys.exit(f"usage: set_joint_id.py {{{'|'.join(JOINTS)}|--read}}")
found = {}
for baud in (1_000_000, 500_000, 250_000, 115_200, 57_600):
    b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
    ids = b.broadcast_ping() or {}; b.port_handler.closePort()
    if ids: found[baud] = ids
allids = [(bd, i) for bd, d in found.items() for i in d]
if len(allids) != 1: sys.exit(f"REFUSED: found {found}; connect exactly ONE servo to the board. Nothing written.")
baud, sid = allids[0]
b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
ph, pk = b.port_handler, b.packet_handler
R1 = lambda a: pk.read1ByteTxRx(ph, sid, a)[0]; R2 = lambda a: pk.read2ByteTxRx(ph, sid, a)[0]
info = dict(id=sid, baud=baud, phase=R1(18), max_volt=R1(14) / 10, p=R1(21), min_startup=R2(24),
            prot_current=R2(28), torque=R1(40), pos=R2(56) & 4095, volt=R1(62) / 10, temp=R1(63))
ph.closePort()
prof = (info["phase"], info["max_volt"])
info["profile"] = "1/345-like" if prof == (12, 8.0) else ("1/191-like (old elbow profile)" if prof == (76, 12.0) else "UNKNOWN")
print("servo:", info)
if info["torque"]: sys.exit("REFUSED: torque is on. Nothing written.")
if arg == "--read": sys.exit()
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower"))
r.bus.setup_motor(arg, initial_baudrate=baud, initial_id=sid)
new_id = r.bus.motors[arg].id
print(f"{arg}: ID {sid} @ {baud} -> ID {new_id} @ 1000000.  POWER-CYCLE before any motion.")
out = Path(__file__).parent / "arm_ids.json"
log = json.loads(out.read_text()) if out.exists() else []
log.append(dict(info, joint=arg, new_id=new_id, time=time.strftime("%Y-%m-%d %H:%M:%S"))); out.write_text(json.dumps(log, indent=1))
