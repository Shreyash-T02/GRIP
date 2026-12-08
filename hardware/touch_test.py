"""Touch test (H3 step 3): does the arm put its gripper point where the calibrated model says, to < 5 mm in x, y?

MOVES THE ARM. Starts folded in rest, unfolds, and holds the gripper pointing down 2 cm (model) above the table at
5 points (base frame, cm): L (14, +10), R (14, -10), C (17, 0), FL (19, +6), FR (19, -6), each
approached from 7 cm above (reach <= ~20 cm: the 0.40 N m shoulder_lift load limit). At each point it waits while
you MARK THE PAPER directly under the FIXED-jaw tip (the model point; tape a toothpick on that jaw as a pointer). Then it parks back in rest. <= 10 deg/s. Ctrl+C parks slowly.

With the arm parked you measure 6 distances between the pen dots with a ruler (C-L, C-R, C-FL, C-FR, L-R, FL-FR).
The base-frame origin is not on the table, so distances are what a ruler can check: they test the arm's geometry
(link lengths, joint offsets, sag) in the frame the camera is calibrated to. Pass: every distance within 5 mm of
the model distance from the measured joints.

Keep the tape: the dots are base-frame spots for H4 (put the cube on them, compare localize x, y with the json).

Usage: python touch_test.py [--sim] [--speed 10] [--hover 0.02]
       python touch_test.py --measure runs/touch_X.json   # re-enter the distances only, no hardware"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np, mujoco

HW = Path(__file__).resolve().parent; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg  # noqa: E402
from grip_live import rest  # noqa: E402
from calibrate import open_hw  # noqa: E402

POINTS = {"L": (0.14, 0.10), "FL": (0.19, 0.06), "C": (0.17, 0.0), "FR": (0.19, -0.06), "R": (0.14, -0.10)}
PAIRS = [("C", "L"), ("C", "R"), ("C", "FL"), ("C", "FR"), ("L", "R"), ("FL", "FR")]
TOL_MM = 5.0
ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true"); ap.add_argument("--speed", type=float, default=10.0)
ap.add_argument("--hover", type=float, default=0.02)
ap.add_argument("--measure", metavar="JSON", help="re-enter the ruler distances of a saved run (no hardware)")
a = ap.parse_args()
cfg = load_cfg()


def ask_mm(prompt):
    """Accepts '83', '83mm', '8.3cm', '8.3 cm'; Enter = skip (None); asks again on anything else."""
    while True:
        r_ = input(prompt).strip().lower().replace(" ", "")
        try:
            return (None if not r_ else float(r_[:-2]) * 10 if r_.endswith("cm")
                    else float(r_[:-2]) if r_.endswith("mm") else float(r_))
        except ValueError:
            print("  not a number; type e.g. 83 (mm) or 8.3cm")


def report(res, out, ask=True):
    """Ask the ruler distances (correctable), print the table, save into `out`."""
    pairs = [(p, q) for p, q in PAIRS if p in res and q in res]
    tip = lambda k: np.array(res[k]["tip"][:2])
    model = {f"{p}-{q}": np.linalg.norm(tip(p) - tip(q)) * 1000 for p, q in pairs}
    cmd = {f"{p}-{q}": np.linalg.norm(np.array(POINTS[p]) - np.array(POINTS[q])) * 1000 for p, q in pairs}
    ru = {k: None for k in model}
    ask_one = lambda k: ask_mm(f"  {k:5s} distance (model {model[k]:.0f} mm; e.g. 83 or 8.3cm; Enter = skip): ")
    if ask:
        for k in ru: ru[k] = ask_one(k)
    while True:
        ok = True
        print(f"\n{'pair':6s} {'command':>8s} {'model':>8s} {'ruler':>8s} {'ruler-model':>12s}")
        for k in model:
            dr = None if ru[k] is None else ru[k] - model[k]
            if dr is not None and abs(dr) > TOL_MM: ok = False
            rs = "-" if ru[k] is None else f"{ru[k]:.1f}"
            ds = "-" if dr is None else f"{dr:+.1f}"
            print(f"{k:6s} {cmd[k]:8.1f} {model[k]:8.1f} {rs:>8s} {ds:>12s}")
        # sanity: C sits ~2.5 cm in front of the L-R line, so C-L + C-R must exceed L-R by about the model's excess
        if all(ru.get(k) is not None for k in ("C-L", "C-R", "L-R")):
            ex_r = ru["C-L"] + ru["C-R"] - ru["L-R"]; ex_m = model["C-L"] + model["C-R"] - model["L-R"]
            if abs(ex_r - ex_m) > 2 * TOL_MM:
                print(f"  check: C-L + C-R - L-R = {ex_r:.0f} mm by ruler, {ex_m:.0f} mm in the model: a reading is likely off")
        if not ask: break
        k = input("Enter = done, or type a pair to re-measure (e.g. C-R): ").strip().upper()
        if not k: break
        if k in ru: ru[k] = ask_one(k)
        else: print(f"  pairs: {', '.join(ru)}")
    rows = [dict(pair=k, cmd_mm=round(cmd[k], 1), model_mm=round(model[k], 1), ruler_mm=ru[k]) for k in model]
    measured = [r for r in rows if r["ruler_mm"] is not None]
    if measured:
        print(f"\ntouch test: {'PASS' if ok else 'FAIL'} (every |ruler - model| <= {TOL_MM:.0f} mm; {len(measured)}/{len(pairs)} measured)")
    d_ = json.loads(Path(out).read_text()) if Path(out).exists() else dict(points=res, tol_mm=TOL_MM)
    d_.update(distances=rows, passed=(ok if measured else None)); Path(out).write_text(json.dumps(d_, indent=1))
    print("saved", out)


if a.measure:    # re-enter the distances of an earlier run; no hardware
    report(json.loads(Path(a.measure).read_text())["points"], a.measure); sys.exit()


start = np.array(cfg["poses"]["rest_down"]) if a.sim else None
io, ctrl, cam = open_hw(cfg, a.sim, start=start)
cfg_run = json.loads(json.dumps(cfg)); cfg_run["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)
ctrl.cfg = cfg_run; ctrl.vmax = np.radians(cfg_run["robot"]["max_speed_deg_s"])
arm = ctrl.arm; m, d = arm.m, mujoco.MjData(arm.m)
dofs = [m.jnt_dofadr[m.joint(j).id] for j in ("shoulder_lift", "elbow_flex")]

# plan: IK for each point at 7 cm and hover height, safety + load + path checks before anything moves
plan = {}
q_now = ctrl.q(); grip = q_now[5]
for name, (x, y) in POINTS.items():
    yaw = np.arctan2(y, x) + np.pi / 2
    qs = []
    for z in (0.07, a.hover):
        q5, pe, tilt = arm.ik(np.array([x, y, z]), yaw)
        if pe > 0.003: sys.exit(f"{name}: IK misses by {pe * 1000:.1f} mm; nothing moved")
        q6 = np.r_[q5, grip]; ctrl.safety.check(q6)
        d.qpos[:] = 0; d.qpos[arm.qadr] = q5; mujoco.mj_forward(m, d); tau = np.abs(d.qfrc_bias[dofs])
        if tau[0] > 0.40 or tau[1] > 0.46:
            sys.exit(f"{name} z {z * 100:.0f} cm: gravity load lift {tau[0]:.2f} / elbow {tau[1]:.2f} N m above 0.40/0.46; nothing moved")
        qs.append(q6)
        print(f"{name:2s} z {z * 100:4.1f} cm: tilt {np.degrees(tilt):4.1f} deg, gravity load lift {tau[0]:.2f} / elbow {tau[1]:.2f} N m")
    plan[name] = qs
prev = np.array(cfg["poses"]["rest"])
for name, (hi, lo) in plan.items():
    why = ctrl.path_why(hi, q0=prev) or ctrl.path_why(lo, q0=hi)
    if why: sys.exit(f"{name}: unsafe path ({why}); nothing moved")
    prev = hi

moved, exc, res = False, None, {}
try:
    if not a.sim:
        print(f"\nThe arm starts FOLDED IN REST, unfolds, holds the gripper {a.hover * 100:.0f} cm above the table at "
              f"{', '.join(POINTS)} (<= {a.speed:.0f} deg/s, waits for Enter at each), then parks in rest. Ctrl+C parks slowly.")
        print("Tape paper on the table under the grasp area, have a pen ready. Hand near the power switch.")
        if input("Type 'go' to start: ").strip() != "go": sys.exit("aborted, nothing moved")
    moved = True; rest.leave_rest(ctrl, cfg_run)
    for name, (hi, lo) in plan.items():
        ctrl.move_to(hi); q_hi = np.mean([ctrl.q() for _ in range(5)], 0)
        ctrl.move_to(lo); ctrl.io.sleep(1.0)
        qm = np.mean([ctrl.q() for _ in range(10)], 0)
        tip = arm.fk(qm[:5])[0]
        e_hi, e_lo = np.degrees(q_hi[:5] - hi[:5]), np.degrees(qm[:5] - lo[:5])
        load = None
        if not a.sim:    # pan servo load at the low pose (pan undershoot diagnosis; read-only)
            try: load = int(io.robot.bus.read("Present_Load", "shoulder_pan", normalize=False))
            except Exception as e_: load = f"ERR {type(e_).__name__}"
        res[name] = dict(cmd=[*POINTS[name], a.hover], tip=tip.tolist(), q_deg=np.degrees(qm).round(2).tolist(),
                         err_hi_deg=e_hi.round(2).tolist(), err_lo_deg=e_lo.round(2).tolist(), pan_load_lo=load)
        print(f"\n{name}: joint error (deg) at 7 cm {e_hi.round(1).tolist()} | at {a.hover * 100:.0f} cm {e_lo.round(1).tolist()}"
              f" | pan load {load}")
        dxy = (tip[:2] - np.array(POINTS[name])) * 1000
        print(f"\n{name}: model gripper point at {tip[0] * 100:.1f}, {tip[1] * 100:.1f} cm, {tip[2] * 1000:.1f} mm up "
              f"(measured joints; off the command by {dxy[0]:+.1f}, {dxy[1]:+.1f} mm in x, y)")
        if not a.sim:
            input(f"  dot the paper directly under the FIXED-jaw tip (pointer, or look straight down from 2 sides), write '{name}' next to it, then Enter: ")
        ctrl.move_to(hi)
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
    out = HW / "runs" / ("sim" if a.sim else "") / time.strftime("touch_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(points=res, distances=[], tol_mm=TOL_MM, hover_m=a.hover, passed=None), indent=1))
    print("saved the points to", out, "(distances follow)")
    if len(res) == len(POINTS) and not a.sim:
        print("\nThe arm is parked. Measure between the pen-dot centres with a ruler.")
    report(res, out, ask=not a.sim)
