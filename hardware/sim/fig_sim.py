"""Report figure for Appendix 'Learned-Policy Rollouts in Simulation': four ACT closes from the MuJoCo twin.

  MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/fig_sim.py   # -> results/figures/fig_sim_examples.pdf

Rows: a held grasp, a clear miss, a false positive the geometry oracle gets right, one it gets wrong (decided at
contact). Columns: 3D view at t_p, the two GRIP inputs at t_p (wrist, scene), 3D view 1.3 s after the close.
Episodes are re-rendered from their recorded states; p values are the registered out-of-fold predictions.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, mujoco
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import twin  # noqa: E402
from grip_live.kin import Arm  # noqa: E402

ROOT = Path.home() / "grip"; RES = ROOT / "results/v2/sim_policy"; ROLL = ROOT / "datasets/sim_policy/rollouts"
OUT = ROOT / "results/figures/fig_sim_examples.pdf"; OUT.parent.mkdir(parents=True, exist_ok=True)
ROWS = [("act100_c20000_s2_e004_k0", "Held, predicted held"),
        ("act100_c20000_s2_e010_k0", "Miss, predicted fail"),
        ("act100_c20000_s2_e114_k0", "False positive,\nvisible in geometry"),
        ("act100_c20000_s2_e110_k0", "False positive,\ndecided at contact")]
AFTER = 40

cl = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("closes_*.csv"))]).set_index("attempt_id")
oof = pd.read_csv(RES / "oof.csv").set_index("attempt_id")
m, d = twin.build(); arm = Arm(m, d)
cq = m.jnt_qposadr[m.joint("cube_free").id]; gq = m.jnt_qposadr[m.joint("gripper").id]
big = mujoco.Renderer(m, 360, 480); cam = mujoco.Renderer(m, 240, 320)
fc = mujoco.MjvCamera(); fc.distance = 0.30; fc.azimuth = 150; fc.elevation = -28


def state(z, t):
    d.qpos[arm.qadr] = z["q"][t, :5]; d.qpos[gq] = z["q"][t, 5]; d.qpos[cq:cq + 7] = z["cube"][t]; mujoco.mj_forward(m, d)


def view(z, t, look):
    state(z, t); fc.lookat[:] = look; big.update_scene(d, camera=fc); return big.render()


def camimg(z, t, c):
    state(z, t); cam.update_scene(d, camera=c); return cam.render()


plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(len(ROWS), 4, figsize=(6.75, 1.42 * len(ROWS)), gridspec_kw=dict(wspace=0.03, hspace=0.06))
for i, (aid, name) in enumerate(ROWS):
    r = cl.loc[aid]; z = np.load(ROLL / r.rollout / f"ep_{r.episode:03d}.npz"); tc = int(r.t_close); tp = tc - 15
    look = [z["cube"][tp, 0], z["cube"][tp, 1], 0.03]
    ims = [view(z, tp, look), camimg(z, tp, "d435"), camimg(z, tp, "d415"), view(z, tc + AFTER, look)]
    for j, im in enumerate(ims):
        ax[i, j].imshow(im); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        for s in ax[i, j].spines.values(): s.set_linewidth(0.4)
    p, po = oof.loc[aid, "tmv_h0.5"], oof.loc[aid, "oracle_h0.5"]
    ax[i, 0].set_ylabel(name, fontsize=7.5)
    ax[i, 3].text(0.03, 0.05, f"{'held' if r.y == 1 else 'not held'}", transform=ax[i, 3].transAxes, fontsize=7.5,
                  color="white", bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.5))
    ax[i, 1].text(0.03, 0.05, f"GRIP {p:.2f}   oracle {po:.2f}", transform=ax[i, 1].transAxes, fontsize=7.5,
                  color="white", bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.5))
for j, t in enumerate(["3D view at $t_p$", "Wrist camera at $t_p$", "Scene camera at $t_p$", "1.3 s after the close"]):
    ax[0, j].set_title(t, fontsize=8)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
print("wrote", OUT)
