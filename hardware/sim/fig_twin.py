"""Report figure: the MuJoCo twin of the GRIP-Live cell, rendered from a free 3D camera.

  MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/fig_twin.py   -> results/figures/fig_twin.pdf

Left: overview of the cell (SO-101 follower, cube, scene camera D415 marked) at the start of a trial.
Right: close-ups of two scripted grasps (twin.grasp_trial, the controller the hardware pipeline mirrors) at the end
of each phase: nominal pose (held) and a 14 mm offset along the jaw axis (not held). Labels are the twin's
physics outcome (cube bottom > 2 cm above the table after the hold).
"""
import sys
from pathlib import Path
import numpy as np, mujoco
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import twin  # noqa: E402

CUBE_XY, YAW = (0.22, 0.02), 0.15
PHASES = ["pregrasp", "descend", "close", "lift", "hold"]


class Free:
    cams = ("free",)

    def __init__(self, m, d, lookat, dist, az, el, w=640, h=480):
        self.r = mujoco.Renderer(m, h, w); self.d = d
        self.c = mujoco.MjvCamera(); self.c.lookat[:] = lookat; self.c.distance = dist; self.c.azimuth = az; self.c.elevation = el

    def __call__(self, cam):
        self.r.update_scene(self.d, camera=self.c); return self.r.render()


def hook(s):                                        # allow large offscreen renders
    s.visual.global_.offwidth = 1280; s.visual.global_.offheight = 960


def trial(pert):
    m, d = twin.build(cube_xy=CUBE_XY, spec_hook=hook)
    rend = Free(m, d, lookat=[CUBE_XY[0], CUBE_XY[1], 0.065], dist=0.30, az=90, el=-18)
    out = twin.grasp_trial(m, d, CUBE_XY, YAW, pert, render=rend)
    ph = out["log"]["phase"]; F = out["log"]["frames"]["free"]
    return [F[max(i for i, x in enumerate(ph) if x == p)] for p in PHASES], out["held"]


def overview():
    m, d = twin.build(cube_xy=CUBE_XY, spec_hook=hook); mujoco.mj_forward(m, d)
    cq = m.jnt_qposadr[m.joint("cube_free").id]; d.qpos[cq + 3:cq + 7] = [np.cos(YAW / 2), 0, 0, np.sin(YAW / 2)]
    ar = twin.Arm(m, d) if hasattr(twin, "Arm") else None
    if ar is not None:
        q = np.zeros(5); q[1], q[2], q[3] = -1.2, 1.2, 0.6; d.qpos[ar.qadr] = q
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 720, 960); c = mujoco.MjvCamera()
    c.lookat[:] = [0.11, 0.0, 0.11]; c.distance = 0.52; c.azimuth = 125; c.elevation = -24
    opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True
    r.update_scene(d, camera=c, scene_option=opt); return r.render()


def main():
    A, held_a = trial(dict(dx=0.0, dy=0.0, dz=0.0, dyaw=0.0))
    B, held_b = trial(dict(dx=0.014, dy=0.004, dz=0.004, dyaw=np.radians(4)))
    print("held A", held_a, "held B", held_b)
    fig = plt.figure(figsize=(13, 3.6)); gs = fig.add_gridspec(2, 1 + len(PHASES), width_ratios=[2.0] + [1] * len(PHASES), wspace=0.03, hspace=0.03)
    a = fig.add_subplot(gs[:, 0]); a.imshow(overview()); a.set_xticks([]); a.set_yticks([])
    a.set_title("MuJoCo twin of the GRIP-Live cell", fontsize=10)
    for row, (F, held, name) in enumerate([(A, held_a, "nominal"), (B, held_b, "offset 14 mm")]):
        for j, f in enumerate(F):
            a = fig.add_subplot(gs[row, j + 1]); a.imshow(f); a.set_xticks([]); a.set_yticks([])
            if row == 0: a.set_title(PHASES[j], fontsize=10)
            if j == 0: a.text(0.03, 0.05, f"{name}: {'held' if held else 'not held'}", transform=a.transAxes, fontsize=8, color="w",
                              bbox=dict(facecolor="k", alpha=0.6, pad=2))
    out = ROOT / "results/figures/fig_twin.pdf"
    out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, bbox_inches="tight"); fig.savefig(out.with_suffix(".png"), dpi=75, bbox_inches="tight"); print("wrote", out)


if __name__ == "__main__":
    main()
