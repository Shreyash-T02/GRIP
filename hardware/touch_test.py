"""Touch test (H3 step 3): does the arm put its gripper point where the calibrated model says, to < 5 mm in x, y?

MOVES THE ARM. Starts folded in rest, unfolds, and holds the gripper pointing down 2 cm (model) above the table at
5 points (base frame, cm): L (14, +10), R (14, -10), C (17, 0), FL (19, +6), FR (19, -6), each
approached from 7 cm above (reach <= ~20 cm: the 0.40 N m shoulder_lift load limit). At each point it waits while
you MARK THE TABLE directly under the lowest gripper point (tape on the table, pen dot, look straight down). Then it parks back in rest. <= 10 deg/s. Ctrl+C parks slowly.

With the arm parked you measure 6 distances between the pen dots with a ruler (C-L, C-R, C-FL, C-FR, L-R, FL-FR).
The base-frame origin is not on the table, so distances are what a ruler can check: they test the arm's geometry
(link lengths, joint offsets, sag) in the frame the camera is calibrated to. Pass: every distance within 5 mm of
the model distance from the measured joints.

Keep the tape: the dots are base-frame spots for H4 (put the cube on them, compare localize x, y with the json).

Usage: python touch_test.py [--sim] [--speed 10] [--hover 0.02]"""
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
ap.add_argument("--hover", type=float, default=0.02); a = ap.parse_args()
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
        ctrl.move_to(hi); ctrl.move_to(lo); ctrl.io.sleep(1.0)
        qm = np.mean([ctrl.q() for _ in range(10)], 0)
        tip = arm.fk(qm[:5])[0]
        res[name] = dict(cmd=[*POINTS[name], a.hover], tip=tip.tolist(), q_deg=np.degrees(qm).round(2).tolist())
        dxy = (tip[:2] - np.array(POINTS[name])) * 1000
        print(f"\n{name}: model gripper point at {tip[0] * 100:.1f}, {tip[1] * 100:.1f} cm, {tip[2] * 1000:.1f} mm up "
              f"(measured joints; off the command by {dxy[0]:+.1f}, {dxy[1]:+.1f} mm in x, y)")
        if not a.sim:
            input("  mark the table directly under the lowest gripper point (look straight down), then Enter: ")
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
    rows, ok = [], True
    if len(res) == len(POINTS) and not a.sim:
        print("\nThe arm is parked. Measure between the pen-dot centres with a ruler.")
    for p, q in PAIRS:
        if p not in res or q not in res: continue
        model = np.linalg.norm(np.array(res[p]["tip"][:2]) - np.array(res[q]["tip"][:2])) * 1000
        cmd = np.linalg.norm(np.array(POINTS[p]) - np.array(POINTS[q])) * 1000
        ru = None if a.sim else ask_mm(f"  {p}-{q} distance (model {model:.0f} mm; e.g. 83 or 8.3cm; Enter = skip): ")
        rows.append(dict(pair=f"{p}-{q}", cmd_mm=round(cmd, 1), model_mm=round(model, 1), ruler_mm=ru))
    print(f"\n{'pair':6s} {'command':>8s} {'model':>8s} {'ruler':>8s} {'ruler-model':>12s}")
    for r in rows:
        dr = None if r["ruler_mm"] is None else r["ruler_mm"] - r["model_mm"]
        if dr is not None and abs(dr) > TOL_MM: ok = False
        rs = "-" if r["ruler_mm"] is None else f"{r['ruler_mm']:.1f}"
        ds = "-" if dr is None else f"{dr:+.1f}"
        print(f"{r['pair']:6s} {r['cmd_mm']:8.1f} {r['model_mm']:8.1f} {rs:>8s} {ds:>12s}")
    measured = [r for r in rows if r["ruler_mm"] is not None]
    if measured:
        print(f"\ntouch test: {'PASS' if ok else 'FAIL'} (every |ruler - model| <= {TOL_MM:.0f} mm; {len(measured)}/{len(PAIRS)} measured)")
    out = HW / "runs" / ("sim" if a.sim else "") / time.strftime("touch_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(points=res, distances=rows, tol_mm=TOL_MM, hover_m=a.hover,
                                   passed=(ok if measured else None)), indent=1))
    print("saved", out)
