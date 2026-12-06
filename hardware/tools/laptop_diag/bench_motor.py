"""Bench-test ONE loose servo at a time (nothing attached to the horn). Usage: python bench_motor.py LABEL
LABEL = whatever you wrote on the motor (tape), e.g. M1. Results are appended to bench_results.json.
1. refuses unless exactly one servo answers; prints its identity (ID, Phase, max voltage, ...)
2. resets its homing offset to 0 and limits to 0..4095 (EEPROM, no motion; calibration redoes this later)
3. at 30 % torque: moves 600 ticks (~53 deg) away from the 0/4095 rollover, then back; PASS only if it
   reaches both goals and never moves > 40 ticks the wrong way or > 150 past the goal
4. measures its free speed during the 600-tick move: at the same 30 % limit a 1/345 servo is the SLOWEST,
   1/191 ~1.8x faster, 1/147 ~2.3x faster (compare motors with each other)
Torque off and torque limit restored at the end. IDs are NOT changed."""
import sys, time, json
from pathlib import Path
from lerobot.motors.feetech import FeetechMotorsBus

LABEL = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
OUT = Path(__file__).parent / "bench_results.json"
found = {}
for baud in (1_000_000, 500_000, 250_000, 115_200, 57_600):
    b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
    ids = b.broadcast_ping() or {}; b.port_handler.closePort()
    if ids: found[baud] = ids
allids = [(bd, i) for bd, d in found.items() for i in d]
if len(allids) != 1: sys.exit(f"REFUSED: found {found}; plug in exactly ONE loose servo. Nothing written, nothing moved.")
baud, sid = allids[0]
from lerobot.motors import Motor, MotorNormMode
bus = FeetechMotorsBus(port="COM8", motors={"m": Motor(sid, "sts3215", MotorNormMode.RANGE_M100_100)})
bus._connect(handshake=False); bus.set_baudrate(baud)
ph, pk = bus.port_handler, bus.packet_handler
R1 = lambda a: pk.read1ByteTxRx(ph, sid, a)[0]; R2 = lambda a: pk.read2ByteTxRx(ph, sid, a)[0]
W1 = lambda a, v: pk.write1ByteTxRx(ph, sid, a, v); W2 = lambda a, v: pk.write2ByteTxRx(ph, sid, a, v)
raw = lambda: R2(56) & 4095
info = dict(label=LABEL, id=sid, baud=baud, phase=R1(18), max_volt=R1(14) / 10, max_temp=R1(13), p=R1(21),
            prot_current=R2(28), min_startup=R2(24), volt=R1(62) / 10, temp=R1(63))
print("identity:", info)
if R1(40): sys.exit("REFUSED: torque already on")
bus.reset_calibration(["m"])          # homing 0 + full limits (servo EEPROM; lerobot unlocks/locks it)
p0 = raw(); d = 600 if p0 < 2048 else -600
if not 150 < p0 < 3945: d = 600 if p0 < 2048 else -600     # rollover side: always move away from it
res = dict(info, start=p0, steps=[])
tl0 = R2(48); ok = True; speed = None
try:
    W2(48, 300); W2(42, p0); W1(40, 1); time.sleep(0.2)
    for tgt in (p0 + d, p0):
        tgt = max(100, min(3995, tgt)); W2(42, tgt); s = raw(); t0 = time.time(); tr = [(0.0, s)]
        while time.time() - t0 < 3.0:
            p = raw(); tr.append((time.time() - t0, p))
            if abs(p - tgt) < 10: break
            if (p - s) * (1 if tgt > s else -1) < -40: break        # wrong way
            if abs(p - s) > abs(tgt - s) + 150: break               # ran past the goal
            time.sleep(0.02)
        time.sleep(0.4); p = raw()
        good = abs(p - tgt) < 15 and min((q - s) * (1 if tgt > s else -1) for _, q in tr) > -40
        mid = [(t, q) for t, q in tr if 0.2 * abs(tgt - s) < abs(q - s) < 0.8 * abs(tgt - s)]
        if speed is None and len(mid) >= 2:
            speed = abs(mid[-1][1] - mid[0][1]) / max(1e-3, mid[-1][0] - mid[0][0])
        res["steps"].append(dict(goal=tgt, start=s, end=p, ok=good)); ok &= good
        print(f"  goal {tgt:4d}: {s:4d} -> {p:4d}  {'OK' if good else 'FAIL'}")
        if not good: break
finally:
    W1(40, 0); W2(48, tl0); ph.closePort()
res.update(passed=bool(ok), free_speed_ticks_s=None if speed is None else round(speed))
print(f"free speed at 30 %: {'n/a' if speed is None else f'{speed:.0f} ticks/s ({speed * 360 / 4096:.0f} deg/s)'}")
print(f"{LABEL}: {'PASS' if ok else 'FAIL - do not use'}")
allres = json.loads(OUT.read_text()) if OUT.exists() else []
allres.append(dict(res, time=time.strftime("%Y-%m-%d %H:%M:%S"))); OUT.write_text(json.dumps(allres, indent=1))
print("\nso far:")
for x in allres:
    print(f"  {x['label']:10s} id {x['id']}  phase {x['phase']:3d}  vmax {x['max_volt']:.1f}  "
          f"{'PASS' if x['passed'] else 'FAIL'}  speed {x['free_speed_ticks_s']}")

