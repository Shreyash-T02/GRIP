"""MOVES THE ARM (10 deg/s): rest -> park pose -> report -> back to rest. Nothing else.
Prints the measured pose at park, the safety result there, and why the paths to 'ready' and to calibration
pose 0 are or are not safe. Ctrl-C parks; any fault holds and asks (grip_live/rest.py)."""
import sys, json
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, Controller, SafetyError  # noqa: E402
from grip_live.io_real import RealIO  # noqa: E402
from grip_live import rest  # noqa: E402

cfg = load_cfg(); io = RealIO(cfg); ctrl = Controller(io, cfg)
ctrl.vmax = np.radians(min(cfg["robot"]["max_speed_deg_s"], cfg["robot"].get("rest_speed_deg_s", 10.0)))
moved, exc = False, None
try:
    q = ctrl.q(); print("at start (sim deg):", np.degrees(q).round(1).tolist(), " at_rest:", rest.at_rest(q, cfg))
    if input("Arm unfolds to the park pose (fingertip ~5 cm up), reports, then folds back. Type 'go': ").strip() != "go":
        sys.exit("aborted, nothing moved")
    moved = True
    try:
        rest.leave_rest(ctrl, cfg)
    except SafetyError as e:
        print("leave_rest:", e)
    q = ctrl.q(); print("measured at park (sim deg):", np.degrees(q).round(1).tolist())
    try: ctrl.safety.check(q); print("safety check here: OK")
    except SafetyError as e: print("safety check here: FAIL ->", e)
    P = json.loads((HW / "config" / "calib_poses.json").read_text())["poses_sim_rad"]
    for name, t in [("ready", cfg["poses"]["ready"]), ("calib pose 0", P[0])]:
        print(f"path to {name}: {ctrl.path_why(np.array(t)) or 'OK'}")
except rest.RestRefused:
    moved = False; raise
except BaseException as e:
    exc = e; raise
finally:
    try:
        if moved: rest.finish(ctrl, cfg, exc)
    finally:
        io.close()
