"""calibrate.py plan, but candidates must clear the cell.json tip floor by an extra MARGIN (planning only; the safety
limits used during collect are unchanged). Reason: the elbow sags a few degrees below the commanded pose, and a
measured pose below the floor blocks every later path. Writes config/calib_poses.json in the same format."""
import sys, json, time
from pathlib import Path
import numpy as np

HW = Path(r"C:\Users\shrey\grip_work\robot_ws\repos\grip\hardware"); sys.path.insert(0, str(HW)); sys.path.insert(0, str(HW / "sim"))
import calibrate as C
from grip_live import calib
from grip_live.core import Controller, SafetyError
from grip_live.io_sim import build_with_marker, SimIO, SimCamera

MARGIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.03
N_CAND = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
cfg = json.loads((HW / "config" / "cell.json").read_text())
pos, tgt = C.nominal_cam(cfg)
m, d = build_with_marker(cfg, scene_cam_pos=pos, scene_cam_target=tgt)
io = SimIO(m, d); cam = SimCamera(m, d, "d415"); ctrl = Controller(io, cfg); det = calib.detector(cfg["marker"])
floor = cfg["safety"]["tip_z_min"] + MARGIN


GMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 9.9      # max elbow gravity torque [N m] (weak elbow)
import mujoco
_gm, _gd = ctrl.arm.m, mujoco.MjData(ctrl.arm.m); _ea = ctrl.arm.dadr[2]


def g_elbow(q):
    _gd.qpos[:] = 0; _gd.qpos[ctrl.arm.qadr] = q[:5]; _gd.qvel[:] = 0; mujoco.mj_forward(_gm, _gd)
    return abs(_gd.qfrc_bias[_ea])


class Strict:
    def check(self, q):
        tip = ctrl.safety.check(q)
        if tip[2] < floor: raise SafetyError("below planning floor")
        if g_elbow(q) > GMAX: raise SafetyError("elbow gravity load")
        return tip


def visible(q6):
    io.set_q(q6); c = calib.detect(det, cam.read()[0], cfg["marker"]["id"])
    if c is None: return False
    side = np.linalg.norm(c[0] - c[1]); mg = min(c[:, 0].min(), c[:, 1].min(), cam.w - c[:, 0].max(), cam.h - c[:, 1].max())
    return side > 22 and mg > 40


t0 = time.time()
poses, ncand = calib.plan_poses(ctrl.arm, Strict(), visible, n=40, n_cand=N_CAND, seed=1)
C.POSES.write_text(json.dumps(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), nominal_cam_pos=pos, nominal_cam_target=tgt,
                                   marker=cfg["marker"], n_candidates_visible=ncand, planning_tip_floor=floor,
                                   poses_sim_rad=poses.round(5).tolist()), indent=1))
z = [ctrl.arm.fk(q[:5])[0][2] for q in poses]
print(f"{len(poses)} poses from {ncand} candidates ({time.time() - t0:.0f}s); planned tip z {100 * min(z):.1f}..{100 * max(z):.1f} cm")
