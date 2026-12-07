"""Sim test of grip_live/rest.py and its use in calibrate.py collect (no hardware).
Uses a stand-in rest_down (the folded rest measured on the new arm by check_start, 2026-12-06)."""
import sys, types
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parent; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, Controller, SafetyError
from grip_live import rest
from sim_harness import make_sim_raw_io

cfg = load_cfg()
cfg["poses"]["rest_down"] = np.radians([1.1, -104.8, 99.2, 52.5, 11.2, -9.0]).tolist()
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name); fails += not cond


# 1. refuses when not at rest, nothing moves
io, _ = make_sim_raw_io(cfg, start=np.array(cfg["poses"]["ready"])); ctrl = Controller(io, cfg)
q0 = io.read()
try:
    rest.leave_rest(ctrl, cfg); check("refuse when not at rest", False)
except rest.RestRefused as e:
    check("refuse when not at rest: " + str(e)[:70], np.allclose(io.read(), q0, atol=1e-3))

# 2. leave rest -> collect-style move -> park
io, _ = make_sim_raw_io(cfg, start=np.array(cfg["poses"]["rest_down"])); ctrl = Controller(io, cfg)
check("at_rest at start", rest.at_rest(io.read(), cfg))
q = rest.leave_rest(ctrl, cfg)
check("reached park pose", np.degrees(np.abs(q[:5] - np.array(cfg["poses"]["rest"])[:5])).max() < 3)
ctrl.move_to(np.array(cfg["poses"]["observe"]))
q = rest.park(ctrl, cfg)
near = lambda q: np.degrees(np.abs(q[:5] - np.array(cfg["poses"]["rest_down"])[:5])).max() <= 10.0   # twin stops at its model limits
check("parked back near rest_down", near(q))

# 3. finish(): Ctrl-C parks; a fault without a prompt does NOT move
io, _ = make_sim_raw_io(cfg, start=np.array(cfg["poses"]["rest_down"])); ctrl = Controller(io, cfg)
rest.leave_rest(ctrl, cfg); ctrl.move_to(np.array(cfg["poses"]["ready"]))
q1 = io.read(); rest.finish(ctrl, cfg, SafetyError("tracking error (test)"), ask=False)
check("fault: no automatic park", np.degrees(np.abs(io.read()[:5] - q1[:5])).max() < 1.5)
rest.finish(ctrl, cfg, KeyboardInterrupt(), ask=False)
check("Ctrl-C: parked", near(io.read()))

# 3b. the real arm at park, elbow sagged 5.4 deg (rest_test 2026-12-06): safe with the 1.5 cm floor, and parks
sag = np.radians([-0.2, -88.7, 91.3, 45.4, 2.3, -8.0])
io, _ = make_sim_raw_io(cfg, start=sag); ctrl = Controller(io, cfg)
try: ctrl.safety.check(io.read()); check(f"sagged park pose safe (tip_z_min {cfg['safety']['tip_z_min']})", True)
except SafetyError as e: check(f"sagged park pose safe: {e}", False)
P0 = np.array(__import__("json").loads((HW / "config" / "calib_poses.json").read_text())["poses_sim_rad"][0])
check(f"path sagged park -> calib pose 0: {ctrl.path_why(P0) or 'OK'}", ctrl.path_ok(P0))
rest.park(ctrl, cfg); check("sagged park pose: parked", near(io.read()))

# 4. full calibrate.py collect in sim, starting from rest
import calibrate
a = types.SimpleNamespace(sim=True, speed=30.0, n=60, n_cand=3000, seed=0, run=None, force=False)
calibrate.cmd_collect(a, cfg)
run = calibrate.latest_run(True); d = np.load(run / "calib_data.npz")
check(f"collect from rest: marker in {int(d['ok'].sum())}/{len(d['ok'])} poses", d["ok"].sum() >= 55)
sys.exit(1 if fails else 0)
