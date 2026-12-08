"""Pan undershoot probe (touch/hover runs: pan stops ~4.9 deg short whenever the target is far to the left, +y).

MOVES THE ARM. Starts folded in rest, goes to the touch test's 7 cm poses above L (14, +10), C (17, 0) and
R (14, -10) cm, and holds each for 4 s while re-sending the target and logging the pan servo's goal, present
position, load and current. Then parks in rest. <= 10 deg/s. Ctrl+C parks slowly.

Tells apart:
  - goal register already short of the target   -> software clamp (jointmap / lerobot max_relative_target / limits)
  - goal right, present short, load high        -> something holds the pan back (cable, camera mount, spring)
  - goal right, present short, load ~0          -> servo deadband / gain issue
Usage: python tools/laptop_diag/pan_probe.py [--sim] [--speed 10] [--hold 4]"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg  # noqa: E402
from grip_live import rest  # noqa: E402
from calibrate import open_hw  # noqa: E402

SPOTS = {"L": (0.14, 0.10), "C": (0.17, 0.0), "R": (0.14, -0.10)}
ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true"); ap.add_argument("--speed", type=float, default=10.0)
ap.add_argument("--hold", type=float, default=4.0); a = ap.parse_args()
cfg = load_cfg()

start = np.array(cfg["poses"]["rest_down"]) if a.sim else None
io, ctrl, cam = open_hw(cfg, a.sim, start=start)
cfg_run = json.loads(json.dumps(cfg)); cfg_run["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)
ctrl.cfg = cfg_run; ctrl.vmax = np.radians(cfg_run["robot"]["max_speed_deg_s"])
arm = ctrl.arm
if not a.sim:
    c_ = io.robot.bus.calibration["shoulder_pan"]; mid = (c_.range_min + c_.range_max) / 2
else:
    mid = 0.0
t2d = lambda t: (t - mid) * 360 / 4095                       # raw ticks -> lerobot degrees (use_degrees mode)


def pan_regs():
    if a.sim:
        q = io.read(); return dict(goal=None, present=float(np.degrees(q[0])), load=None, current=None)
    b = io.robot.bus
    return dict(goal=t2d(b.read("Goal_Position", "shoulder_pan", normalize=False)),
                present=t2d(b.read("Present_Position", "shoulder_pan", normalize=False)),
                load=int(b.read("Present_Load", "shoulder_pan", normalize=False)),
                current=int(b.read("Present_Current", "shoulder_pan", normalize=False)))


plan = {}
grip = ctrl.q()[5]
for name, (x, y) in SPOTS.items():
    q5, pe, _ = arm.ik(np.array([x, y, 0.07]), np.arctan2(y, x) + np.pi / 2)
    if pe > 0.003: sys.exit(f"{name}: IK misses by {pe * 1000:.1f} mm; nothing moved")
    q6 = np.r_[q5, grip]; ctrl.safety.check(q6); plan[name] = q6
prev = np.array(cfg["poses"]["rest"])
for name, q6 in plan.items():
    why = ctrl.path_why(q6, q0=prev)
    if why: sys.exit(f"{name}: unsafe path ({why}); nothing moved")
    prev = q6

moved, exc, res = False, None, {}
try:
    if not a.sim:
        print(f"\nThe arm starts FOLDED IN REST, unfolds, holds 7 cm above L, C, R for {a.hold:.0f} s each "
              f"(<= {a.speed:.0f} deg/s), logging the pan servo, then parks in rest. Ctrl+C parks slowly.")
        print("Watch the base at L: does any cable go tight or does the arm touch the camera mount / clamp?")
        print("Hand near the power switch.")
        if input("Type 'go' to start: ").strip() != "go": sys.exit("aborted, nothing moved")
    moved = True; rest.leave_rest(ctrl, cfg_run)
    for name, q6 in plan.items():
        ctrl.move_to(q6)
        target = float(io.jm.to_real(q6)[0][0]) if not a.sim else float(np.degrees(q6[0]))
        log = []; t0 = time.time()
        while time.time() - t0 < a.hold if not a.sim else len(log) < 10:
            io.write(q6); log.append(pan_regs()); io.sleep(0.1)
        pres = np.array([r["present"] for r in log]); goal = [r["goal"] for r in log if r["goal"] is not None]
        loads = [r["load"] for r in log if r["load"] is not None]; cur = [r["current"] for r in log if r["current"] is not None]
        res[name] = dict(target_deg=target, log=log)
        print(f"\n{name}: pan target {target:+.2f} | goal register {np.median(goal) if goal else float('nan'):+.2f} | "
              f"present {pres[0]:+.2f} -> {pres[-1]:+.2f} (error {pres[-1] - target:+.2f} deg) | "
              f"load raw {min(loads) if loads else '-'}..{max(loads) if loads else '-'} | current raw "
              f"{min(cur) if cur else '-'}..{max(cur) if cur else '-'}")
except rest.RestRefused:
    moved = False; raise
except BaseException as e:
    exc = e; raise
finally:
    try:
        if moved: rest.finish(ctrl, cfg_run, exc, ask=not a.sim)
    finally:
        io.close(); cam.close()
        if res:
            out = HW / "runs" / ("sim" if a.sim else "") / time.strftime("panprobe_%Y%m%d_%H%M%S.json")
            out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print("saved", out)
