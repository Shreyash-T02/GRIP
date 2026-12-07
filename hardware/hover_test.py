"""Hover test: is the table level in the robot's frame? (H3 verify said: table tilted ~3 deg vs the base, from depth.)

MOVES THE ARM. Starts folded in rest, unfolds, and holds the gripper pointing down 4 cm (model) above the table at
3 spots: FRONT (20, 0) cm, LEFT (15, +10) cm, RIGHT (15, -10) cm, each approached from 7 cm above. At each spot it
waits for Enter while you measure, with a ruler, the gap from the table up to the LOWEST point of the gripper.
Then it parks back in rest. <= 10 deg/s. Ctrl+C parks slowly.

Only the DIFFERENCES between the 3 ruler readings matter (the absolute offset of the lowest gripper point cancels).
The script prints, per spot, the model height of the gripper point from the MEASURED joints (sag included) and what
the ruler differences should be if (a) the table is level in the robot frame, (b) the depth tilt from verify is real.

Usage: python hover_test.py [--sim] [--speed 10] [--hover 0.04]"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np, mujoco

HW = Path(__file__).resolve().parent; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg  # noqa: E402
from grip_live import rest  # noqa: E402
from calibrate import open_hw  # noqa: E402

SPOTS = {"FRONT": (0.20, 0.0), "LEFT": (0.15, 0.10), "RIGHT": (0.15, -0.10)}
ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true"); ap.add_argument("--speed", type=float, default=10.0)
ap.add_argument("--hover", type=float, default=0.04); a = ap.parse_args()
cfg = load_cfg()

# depth-tilt hypothesis from the latest real verify
vs = sorted((HW / "runs").glob("calib_*/verify.json"))
v = json.loads(vs[-1].read_text()) if vs else None
n = np.array(v["table_normal"]) if v else np.array([0, 0, 1.0]); n = n if n[2] > 0 else -n
z_table = lambda x, y: (v["table_offset_mm"] / 1000 if v else 0.0) - (n[0] * x + n[1] * y) / n[2]
print(f"depth tilt from {vs[-1].parent.name if vs else '-'}: normal {n.round(4).tolist()}")

start = np.array(cfg["poses"]["rest_down"]) if a.sim else None
io, ctrl, cam = open_hw(cfg, a.sim, start=start)
cfg_run = json.loads(json.dumps(cfg)); cfg_run["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)
ctrl.cfg = cfg_run; ctrl.vmax = np.radians(cfg_run["robot"]["max_speed_deg_s"])
arm = ctrl.arm; m, d = arm.m, mujoco.MjData(arm.m)
dofs = [m.jnt_dofadr[m.joint(j).id] for j in ("shoulder_lift", "elbow_flex")]

# plan: IK for each spot at hover height and 10 cm, safety + path checks before anything moves
plan = {}
q_now = ctrl.q(); grip = q_now[5]
for name, (x, y) in SPOTS.items():
    yaw = np.arctan2(y, x) + np.pi / 2
    qs = []
    for z in (0.07, a.hover):          # top-down is reachable up to ~8 cm at these spots
        q5, pe, tilt = arm.ik(np.array([x, y, z]), yaw)
        if pe > 0.003: sys.exit(f"{name}: IK misses by {pe * 1000:.1f} mm; nothing moved")
        q6 = np.r_[q5, grip]; ctrl.safety.check(q6)
        d.qpos[:] = 0; d.qpos[arm.qadr] = q5; mujoco.mj_forward(m, d); tau = np.abs(d.qfrc_bias[dofs])
        qs.append(q6)
        print(f"{name:5s} z {z * 100:4.1f} cm: tilt {np.degrees(tilt):4.1f} deg, gravity load lift {tau[0]:.2f} / elbow {tau[1]:.2f} N m"
              + ("  (above the collect limits 0.40/0.46: expect some sag)" if tau[0] > 0.40 or tau[1] > 0.46 else ""))
    plan[name] = qs
for name, (hi, lo) in plan.items():
    why = ctrl.path_why(lo, q0=hi) or ctrl.path_why(hi, q0=np.array(cfg["poses"]["rest"]))
    if why: sys.exit(f"{name}: unsafe path ({why}); nothing moved")

moved, exc, res = False, None, {}
try:
    if not a.sim:
        print("\nThe arm starts FOLDED IN REST, unfolds, hovers 4 cm above the table at FRONT, LEFT, RIGHT "
              f"(<= {a.speed:.0f} deg/s, waits for Enter at each), then parks in rest. Ctrl+C parks slowly.")
        print("Have a ruler ready. Hand near the power switch.")
        if input("Type 'go' to start: ").strip() != "go": sys.exit("aborted, nothing moved")
    moved = True; rest.leave_rest(ctrl, cfg_run)
    for name, (hi, lo) in plan.items():
        ctrl.move_to(hi); ctrl.move_to(lo); ctrl.io.sleep(1.0)
        qm = np.mean([ctrl.q() for _ in range(10)], 0)
        tip = arm.fk(qm[:5])[0]; res[name] = dict(tip=tip.tolist(), q_deg=np.degrees(qm).round(2).tolist())
        print(f"\n{name}: model gripper point at {tip[0] * 100:.1f}, {tip[1] * 100:.1f} cm, {tip[2] * 1000:.1f} mm above the base plane "
              f"(measured joints; commanded {a.hover * 1000:.0f} mm)")
        if not a.sim:
            while True:   # accepts "40", "40mm", "4cm", "4.0 cm"; asks again on anything else
                r_ = input("  measure table -> lowest gripper point (e.g. 38 or 3.8cm; Enter = skip): ").strip().lower().replace(" ", "")
                try:
                    res[name]["ruler_mm"] = (None if not r_ else float(r_[:-2]) * 10 if r_.endswith("cm")
                                             else float(r_[:-2]) if r_.endswith("mm") else float(r_)); break
                except ValueError:
                    print("  not a number; type e.g. 38 (mm) or 3.8cm")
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
            ref = "FRONT"; t0 = np.array(res[ref]["tip"])
            print(f"\nexpected ruler reading minus {ref}'s (mm):   level table | depth tilt real   | your ruler")
            for k_, r in res.items():
                t = np.array(r["tip"]); lv = (t[2] - t0[2]) * 1000
                dt = ((t[2] - z_table(t[0], t[1])) - (t0[2] - z_table(t0[0], t0[1]))) * 1000
                ru = (r.get("ruler_mm") - res[ref]["ruler_mm"]) if r.get("ruler_mm") is not None and res[ref].get("ruler_mm") is not None else None
                print(f"  {k_:5s}  {lv:+11.1f} | {dt:+15.1f}   | {'-' if ru is None else f'{ru:+.1f}'}")
            out = HW / "runs" / ("sim" if a.sim else "") / time.strftime("hover_%Y%m%d_%H%M%S.json")
            out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(dict(res=res, normal=n.tolist()), indent=1))
            print("saved", out)
