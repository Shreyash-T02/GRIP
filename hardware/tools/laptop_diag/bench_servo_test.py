"""Bench test for ONE loose servo (not mounted in the arm, nothing attached to the horn).
Refuses unless exactly one servo answers. Prints its identity registers, optionally sets ID 3 (--set-id),
then checks the control direction at 30 % torque: goal -100 ticks (~9 deg), then +100 ticks, then back.
PASS = it moves TOWARD each goal. Aborts a step if it moves > 30 ticks the wrong way. Torque off at the end.
Usage:  python bench_servo_test.py            (test only)
        python bench_servo_test.py --set-id   (set ID 3 at 1 Mbaud, then test)"""
import sys, time
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

found = {}
for baud in (1_000_000, 500_000, 250_000, 115_200, 57_600):
    b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
    ids = b.broadcast_ping() or {}; b.port_handler.closePort()
    if ids: found[baud] = ids
allids = [(bd, i) for bd, d in found.items() for i in d]
print("servos answering:", found)
if len(allids) != 1: sys.exit("REFUSED: plug ONLY the servo under test into the board. Nothing written, nothing moved.")
baud, sid = allids[0]
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower"))
bus = r.bus
if "--set-id" in sys.argv:
    bus.setup_motor("elbow_flex", initial_baudrate=baud, initial_id=sid); sid, baud = 3, 1_000_000
    print("ID set to 3 @ 1 Mbaud")
else:
    bus._connect(handshake=False)
bus.set_baudrate(baud)
ph, pk = bus.port_handler, bus.packet_handler
R1 = lambda a: pk.read1ByteTxRx(ph, sid, a)[0]
R2 = lambda a: pk.read2ByteTxRx(ph, sid, a)[0]
W1 = lambda a, v: pk.write1ByteTxRx(ph, sid, a, v)
W2 = lambda a, v: pk.write2ByteTxRx(ph, sid, a, v)
A = dict(ID=5, Max_Voltage_Limit=14, Max_Temperature_Limit=13, Phase=18, Min_Startup=24, P=21, Protection_Current=28,
         Torque_Enable=40, Torque_Limit=48, Present_Position=56, Present_Voltage=62, Present_Temperature=63, Homing_Offset=31)
for k, a in A.items():
    print(f"  {k:20s}", R2(a) if a in (31, 48, 56, 28) else R1(a))
if R1(40): sys.exit("REFUSED: torque already on")
p0 = R2(56) & 4095
if not 300 < p0 < 3795: sys.exit(f"horn at raw {p0}, too close to the 0/4095 rollover: turn the horn ~90 deg by hand and re-run")
tl0 = R2(48)
ok = True
try:
    W2(48, 300); W2(42, p0); W1(40, 1)                  # 30 % torque, hold where it is
    for tgt in (p0 - 100, p0 + 100, p0):
        W2(42, tgt); start = R2(56) & 4095; t0 = time.time(); worst = 0
        while time.time() - t0 < 1.5:
            p = R2(56) & 4095
            wrong = (p - start) * (1 if tgt < start else -1)   # >0 = moved away from the goal
            worst = max(worst, wrong)
            if wrong > 30: break
            time.sleep(0.03)
        p = R2(56) & 4095
        good = abs(tgt - p) < 15 and worst <= 5
        ok &= good
        print(f"  goal {tgt:4d}: from {start:4d} -> {p:4d}  {'OK' if good else ('WRONG WAY' if worst > 30 else 'NOT REACHED')}")
        if worst > 30: break
finally:
    W1(40, 0); W2(48, tl0); ph.closePort()
print("PASS: control direction correct, servo usable" if ok else "FAIL: do not mount this servo")
