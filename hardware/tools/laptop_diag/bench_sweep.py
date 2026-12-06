"""Sweep ONE loose servo through a raw range to find tight spots (nothing attached to the horn).
Usage: python bench_sweep.py LABEL [LO HI]   (default 1100 1900)
Refuses unless exactly one servo answers. At 30 % torque: goes to LO, then LO->HI, then HI->LO.
Reports the speed in 100-tick bands for both sweep directions; a band much slower than the rest = tight spot.
Aborts a move on 40 ticks the wrong way or 150 past the goal. Torque off and torque limit restored at the end."""
import sys, time, json
from pathlib import Path
from lerobot.motors.feetech import FeetechMotorsBus

LABEL = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
LO, HI = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1100, 1900)
assert 100 <= LO < HI <= 3995
found = {}
for baud in (1_000_000, 500_000, 250_000, 115_200, 57_600):
    b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
    ids = b.broadcast_ping() or {}; b.port_handler.closePort()
    if ids: found[baud] = ids
allids = [(bd, i) for bd, d in found.items() for i in d]
if len(allids) != 1: sys.exit(f"REFUSED: found {found}; plug in exactly ONE loose servo. Nothing moved.")
baud, sid = allids[0]
b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
ph, pk = b.port_handler, b.packet_handler
R1 = lambda a: pk.read1ByteTxRx(ph, sid, a)[0]; R2 = lambda a: pk.read2ByteTxRx(ph, sid, a)[0]
W1 = lambda a, v: pk.write1ByteTxRx(ph, sid, a, v); W2 = lambda a, v: pk.write2ByteTxRx(ph, sid, a, v)
raw = lambda: R2(56) & 4095
if R1(40): sys.exit("REFUSED: torque already on")
print(f"{LABEL}: id {sid}, homing offset {R2(31)}, present raw {raw()}, {R1(62) / 10} V, {R1(63)} C")


def move(tgt, tmax=5.0):
    s = raw(); W2(42, tgt); t0 = time.time(); tr = [(0.0, s)]
    while time.time() - t0 < tmax:
        p = raw(); tr.append((time.time() - t0, p))
        if abs(p - tgt) < 10: break
        if (p - s) * (1 if tgt > s else -1) < -40: break
        if abs(p - s) > abs(tgt - s) + 150: break
        time.sleep(0.01)
    time.sleep(0.3); p = raw()
    return s, p, abs(p - tgt) < 15, tr


def bands(tr, lo, hi):
    out = []
    for a in range(lo, hi, 100):
        pts = [(t, q) for t, q in tr if a <= q < a + 100]
        out.append((a, None if len(pts) < 2 else abs(pts[-1][1] - pts[0][1]) / max(1e-3, pts[-1][0] - pts[0][0])))
    return out


tl0 = R2(48); res = dict(label=LABEL, id=sid, lo=LO, hi=HI, moves=[]); ok = True
try:
    W2(48, 300); W2(42, raw()); W1(40, 1); time.sleep(0.2)
    for name, tgt in (("to LO", LO), ("LO->HI", HI), ("HI->LO", LO)):
        s, p, good, tr = move(tgt)
        print(f"  {name:7s} goal {tgt:4d}: {s:4d} -> {p:4d}  {'OK' if good else 'FAIL'}")
        res["moves"].append(dict(name=name, goal=tgt, start=s, end=p, ok=good)); ok &= good
        if not good:
            print(f"    stuck near raw {p}; last trace {[q for _, q in tr[-8:]]}"); break
        if name != "to LO":
            bs = bands(tr, LO, HI); sp = [v for _, v in bs if v]
            med = sorted(sp)[len(sp) // 2] if sp else 0
            print("    band speeds (ticks/s): " + "  ".join(f"{a}:{'-' if v is None else int(v)}" for a, v in bs))
            slow = [a for a, v in bs[1:-1] if v is not None and v < 0.6 * med]   # ends are accel/decel
            if slow: print(f"    SLOW bands (<60 % of median {med:.0f}): {slow}"); ok = False
            res["moves"][-1]["bands"] = bs
finally:
    W1(40, 0); W2(48, tl0); ph.closePort()
res["passed"] = bool(ok)
print(f"{LABEL} sweep {LO}-{HI}: {'PASS (no tight spot)' if ok else 'FAIL - do not use'}")
out = Path(__file__).parent / "bench_sweeps.json"
allres = json.loads(out.read_text()) if out.exists() else []
allres.append(dict(res, time=time.strftime("%Y-%m-%d %H:%M:%S"))); out.write_text(json.dumps(allres, indent=1))
