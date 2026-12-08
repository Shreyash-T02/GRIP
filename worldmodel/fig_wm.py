"""Report figure for the world-model section: real vs imagined future (zero-shot Visionary, interim K=1 run).

  hardware/.venv-lr/bin/python -I worldmodel/fig_wm.py [RUN=zs_real_k1]   -> results/figures/fig_wm_examples.pdf
Two closes picked at random (seed 467) among held and not-held closes. Rows per close: real and imagined
top camera. Columns: the frame at t_p, then future steps +0.4 ... +2.0 s.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "pipeline"))
import data as D  # noqa: E402

run = sys.argv[1] if len(sys.argv) > 1 else "zs_real_k1"
imag = HERE / "cache/imag" / run
if not imag.exists(): imag = HERE / "cache/imag/zs_real"
lab = pd.read_csv(ROOT / "splits/folds_v2.csv")
lab = lab[lab.attempt_id.isin([p.stem for p in imag.glob("*.npz")])]
rng = np.random.default_rng(467)
picks = [rng.choice(lab[lab.y == 1].attempt_id.values), rng.choice(lab[lab.y == 0].attempt_id.values)]
closes = D.alkatt_closes().set_index("attempt_id")
steps = [1, 3, 5, 7, 9]                                   # future frame index -> +0.4 ... +2.0 s
CAMS = ["top"]
fig, ax = plt.subplots(4 * len(CAMS) // 2 * 1 if False else 2 * 2 * len(CAMS), 1 + len(steps), figsize=(10.5, 2 * 2 * len(CAMS) * 1.33 + 0.4))
for b, aid in enumerate(picks):
    r = closes.loc[aid]; src = D.AlkattSource(r.set, int(r.episode_index))
    s = D.build(src, r.t_close, eval_future=True)
    im = np.load(imag / f"{aid}.npz")["frames"][0]           # (2, G, H, W, 3)
    for c, cam in enumerate(CAMS):
        for kind, row in [("real", 2 * len(CAMS) * b + 2 * c), ("imagined", 2 * len(CAMS) * b + 2 * c + 1)]:
            ax[row, 0].imshow(s["frames"][c, -1]); ax[row, 0].set_ylabel(f"{'held' if b == 0 else 'not held'}\n{kind}", fontsize=9)
            for j, k in enumerate(steps):
                ax[row, j + 1].imshow(s["eval_future"][c, k] if kind == "real" else im[c, k])
for j, t in enumerate(["$t_p$"] + [f"+{0.2 * (k + 1):.1f} s" for k in steps]): ax[0, j].set_title(t, fontsize=10)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.subplots_adjust(wspace=0.03, hspace=0.06)
out = ROOT / "results/figures/fig_wm_examples.pdf"; out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, bbox_inches="tight"); fig.savefig(out.with_suffix(".png"), dpi=70, bbox_inches="tight")
print("wrote", out, picks)
