"""Figures for the final report (round v2). python -I pipeline/figures_v2.py -> results/figures/*.pdf + *.png

Palette: reference categorical order (blue, orange, aqua) + neutral gray for baselines; text in text inks.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import train_v2 as T

ROOT = Path.home() / "grip"; RES = ROOT / "results" / "v2"; OUT = ROOT / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
C = {"tmv": "#257de0", "logreg_mv": "#f47230", "logreg_mid": "#00b894"}
NAME = {"tmv": "Temporal multi-view (ours)", "logreg_mv": "Multi-view LogReg", "logreg_mid": "Midterm LogReg (causal)",
        "mlp_mid": "Midterm MLP (causal)", "constant": "Constant"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 220})

M = pd.read_csv(RES / "metrics.csv").set_index("run")
GOLD = pd.read_csv(T.ANN / "gold_v2.csv")
GOLD = GOLD[GOLD.label.isin(["success", "fail"])].set_index("attempt_id")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig); print("wrote", name)


def oof(run): return pd.read_csv(RES / "runs" / f"{run}.csv")


def gold_auc(run):
    o = oof(run).set_index("attempt_id").join(GOLD[["label", "group"]], how="inner", rsuffix="_g")
    y = (o.label == "success").astype(int).values
    lo, hi = T.boot(y, o.p.values, o.group.values)
    return roc_auc_score(y, o.p), lo, hi


def fig_main():
    models = ["constant", "mlp_mid", "logreg_mid", "logreg_mv", "tmv"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, m in enumerate(models):
        r = M.loc[f"{m}_h0.5"]; g = gold_auc(f"{m}_h0.5")
        ax.plot([r.auroc_lo, r.auroc_hi], [i + 0.13] * 2, color="#257de0", lw=2, solid_capstyle="round")
        ax.plot(r.auroc, i + 0.13, "o", ms=7, color="#257de0", mec="white", mew=1.5, label="Automatic labels, all eligible closes (n=1400)" if i == 0 else None)
        ax.plot([g[1], g[2]], [i - 0.13] * 2, color="#f47230", lw=2, solid_capstyle="round")
        ax.plot(g[0], i - 0.13, "D", ms=6.5, color="#f47230", mec="white", mew=1.5, label="Human labels, real attempts (n=144)" if i == 0 else None)
        ax.text(1.005, i, f"{r.auroc:.2f} / {g[0]:.2f}", va="center", fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=BASE, lw=1, ls="--", zorder=0)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([NAME[m] for m in models]); ax.grid(axis="y", visible=False)
    ax.set_xlim(0.3, 1.0); ax.set_xlabel("AUROC (out-of-fold, 95% group-bootstrap CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=8)
    save(fig, "fig_main_h05")


def fig_horizon():
    hs = [0.25, 0.5, 1.0, 1.5, 2.0]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for m in ["tmv", "logreg_mv", "logreg_mid"]:
        r = M.loc[[f"{m}_h{h}" for h in hs]]
        ax.fill_between(hs, r.auroc_lo, r.auroc_hi, color=C[m], alpha=0.12, lw=0)
        ax.plot(hs, r.auroc, color=C[m], lw=2, marker="o", ms=5, mec="white", mew=1, label=NAME[m])
    ax.axhline(0.5, color=BASE, lw=1, ls="--", zorder=0); ax.text(2.0, 0.51, "chance", fontsize=7.5, color=INK2, ha="right")
    ax.set_xticks(hs); ax.set_xlabel("Prediction lead time h before the close (s)"); ax.set_ylabel("AUROC (automatic labels)")
    ax.set_ylim(0.45, 1.0); ax.set_xlim(0.15, 2.1)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=7.5)
    save(fig, "fig_horizon")


def fig_ablation():
    rows = [("Full model (3 cams, DINOv2, 8 frames, + joints)", "tmv_h0.5", "ref"),
            ("Wrist camera only", "tmv_h0.5_cams2", "cams"), ("Side camera only", "tmv_h0.5_cams1", "cams"),
            ("Top camera only", "tmv_h0.5_cams0", "cams"), ("Top + side (no wrist)", "tmv_h0.5_cams01", "cams"),
            ("ResNet18 encoder", "tmv_h0.5_resnet", "enc"), ("1 frame (no history)", "tmv_h0.5_W1", "time"),
            ("4 frames", "tmv_h0.5_W4", "time"), ("Images only (no joints/commands)", "tmv_h0.5_noprop", "mod"),
            ("Joints/commands only (no images)", "tmv_h0.5_noimg", "mod"), ("50% of training groups", "tmv_h0.5_frac0.5", "data"),
            ("25% of training groups", "tmv_h0.5_frac0.25", "data"), ("Shuffled labels (control)", "tmv_h0.5_shuffled", "ctrl")]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ref = M.loc["tmv_h0.5", "auroc"]
    for i, (lab, run, k) in enumerate(rows):
        r = M.loc[run]; col = "#257de0" if k == "ref" else (INK2 if k != "ctrl" else BASE)
        ax.plot([r.auroc_lo, r.auroc_hi], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.auroc, i, "o", ms=6.5, color=col, mec="white", mew=1.3)
        ax.text(1.005, i, f"{r.auroc:.3f}", va="center", fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
    ax.axvline(ref, color="#257de0", lw=1, ls=":", zorder=0); ax.axvline(0.5, color=BASE, lw=1, ls="--", zorder=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    for y in [0.5, 4.5, 5.5, 7.5, 9.5, 11.5]: ax.axhline(y, color=GRID, lw=0.8)
    ax.set_xlim(0.4, 1.0); ax.set_xlabel("AUROC at h = 0.5 s (automatic labels, 95% group-bootstrap CI)")
    save(fig, "fig_ablation")


def fig_roc_calib():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for m in ["tmv", "logreg_mv", "logreg_mid"]:
        o = oof(f"{m}_h0.5"); f, t, _ = roc_curve(o.y, o.p)
        a1.plot(f, t, color=C[m], lw=2, label=f"{NAME[m]} ({roc_auc_score(o.y, o.p):.2f})")
    a1.plot([0, 1], [0, 1], color=BASE, lw=1, ls="--"); a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate")
    a1.legend(loc="lower right", fontsize=7); a1.set_title("ROC, h = 0.5 s", fontsize=9)
    for m in ["tmv", "logreg_mv"]:
        o = oof(f"{m}_h0.5"); b = pd.cut(o.p, np.linspace(0, 1, 11), include_lowest=True)
        c = o.groupby(b, observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        a2.plot(c.p, c.y, color=C[m], lw=2, marker="o", ms=5, mec="white", mew=1, label=NAME[m])
    a2.plot([0, 1], [0, 1], color=BASE, lw=1, ls="--"); a2.set_xlabel("Mean predicted probability"); a2.set_ylabel("Observed fraction held")
    a2.set_title("Reliability (10 bins)", fontsize=9); a2.legend(loc="upper left", fontsize=7)
    fig.tight_layout(); save(fig, "fig_roc_calibration")


def fig_label_audit():
    names = {"gripper": "Gripper-stall rule", "vision": "Wrist-camera rule", "timing": "Episode-timing rule", "label_auto": "Combined (Dawid-Skene)"}
    fig, ax = plt.subplots(figsize=(5.6, 2.3))
    for j, (sp, col, mk) in enumerate([("dev", "#00b894", "s"), ("holdout", "#257de0", "o")]):
        a = json.load(open(ROOT / "results" / "label_audit" / f"audit_{sp}.json"))["all_eligible"]
        for i, k in enumerate(names):
            ax.plot(a[k]["kappa"], i + (0.12 if j == 0 else -0.12), mk, ms=7, color=col, mec="white", mew=1.3,
                    label=(f"{'Design half (dev)' if sp == 'dev' else 'Held-out half'}") if i == 0 else None)
            if sp == "holdout":
                ax.text(1.02, i, f"κ {a[k]['kappa']:.2f} · acc {a[k]['accuracy']:.3f} · cov {a[k]['coverage']:.2f}", va="center", fontsize=7.5,
                        color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(4)); ax.set_yticklabels(list(names.values())); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1); ax.set_xlabel("Cohen's κ vs human labels (held vs not, all eligible gold clips)")
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "fig_label_audit")


if __name__ == "__main__":
    fig_main(); fig_horizon(); fig_ablation(); fig_roc_calib(); fig_label_audit()


def fig_errors():
    """Qualitative errors: wrist view at prediction time t_p and 1 s after the close."""
    import grip_video as gv
    att = pd.read_csv(T.ANN / "alkatt_attempts.csv").set_index("attempt_id")
    o = oof("tmv_h0.5").set_index("attempt_id")
    cases = [("act100U_e128_a0", "FP: slips at close"), ("actU_e129_a0", "FP: pushed away"), ("smolS_e053_a1", "FP: not pinched"),
             ("actS_e023_a2", "FN: late correction"), ("smolS_e057_a2", "FN: late correction"), ("act100U_e075_a1", "FN: label error?")]
    fig, axs = plt.subplots(2, 6, figsize=(7.2, 2.05), gridspec_kw=dict(hspace=0.04, wspace=0.04))
    for j, (aid, cap) in enumerate(cases):
        a = att.loc[aid]
        idx = [max(0, int(round(a.t_close - 0.5 * 30))), min(int(a.ep_len) - 1, int(round(a.t_close + 1.0 * 30)))]
        fr = gv.frames(a.set, "camera3", int(a.episode_index), idx)
        for i, k in enumerate(idx):
            ax = axs[i, j]; ax.imshow(fr[k]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values(): s.set_visible(False)
        axs[0, j].set_title(f"{cap}\np = {o.loc[aid, 'p']:.2f}, y = {int(o.loc[aid, 'y'])}", fontsize=6.5, pad=3)
    axs[0, 0].set_ylabel("$t_p$ (input)", fontsize=7.5); axs[1, 0].set_ylabel("close + 1 s", fontsize=7.5)
    save(fig, "fig_errors")


if __name__ == "__main__":
    fig_errors()


# ------------------------------------------------------------------ addendum figures
ADD = RES / "addendum"


def fig_generalization():
    g = pd.read_csv(ADD / "a4_generalization.csv")
    splits = list(dict.fromkeys(g.split)); models = ["tmv", "logreg_mv", "logreg_mid"]; off = {"tmv": 0.22, "logreg_mv": 0, "logreg_mid": -0.22}
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for m in models:
        x = g[g.model == m].set_index("split").loc[splits]
        for i, (s, r) in enumerate(x.iterrows()):
            y = i + off[m]
            ax.plot([r.lo, r.hi], [y, y], color=C[m], lw=2, solid_capstyle="round")
            ax.plot(r.auroc, y, "o", ms=6.5, color=C[m], mec="white", mew=1.3, label=NAME[m] if i == 0 else None)
            ax.plot(r.in_dist_auroc, y, "|", ms=9, mew=1.8, color=INK, label="Same test rows, in-distribution CV" if (i == 0 and m == "tmv") else None)
    ax.axvline(0.5, color=BASE, lw=1, ls="--", zorder=0)
    lab = [f"{s}\n(test n={int(g[g.split == s].n.iloc[0])}, held {int(g[g.split == s].pos.iloc[0])})" for s in splits]
    ax.set_yticks(range(len(splits))); ax.set_yticklabels(lab, fontsize=8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0.2, 1.0); ax.set_xlabel("AUROC on the held-out policy / positions (95% group-bootstrap CI)")
    ax.legend(loc="lower left", fontsize=7, ncol=1)
    save(fig, "fig_generalization")


def fig_label_quality():
    a = pd.read_csv(ADD / "a5_label_quality.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for m in ["tmv", "logreg_mv"]:
        x = a[a.model == m]; rows = [("Q_auto_all", 0)] + [(f"Q_auto_all_noise{r}", r) for r in (5, 10, 20, 30)]
        xs = [r for _, r in rows]; v = [x.set_index("condition").loc[c] for c, _ in rows]
        a1.fill_between(xs, [r.gold_real_lo for r in v], [r.gold_real_hi for r in v], color=C[m], alpha=0.12, lw=0)
        a1.plot(xs, [r.gold_real for r in v], color=C[m], lw=2, marker="o", ms=5, mec="white", mew=1, label=NAME[m])
    a1.set_xlabel("Training labels flipped (%)"); a1.set_ylabel("AUROC vs human labels\n(real attempts, n=144)"); a1.set_xticks([0, 5, 10, 20, 30])
    a1.set_ylim(0.55, 1.0); a1.legend(loc="lower left", fontsize=7); a1.set_title("Label noise", fontsize=9)
    conds = [("Q_human_gold", "Human labels\n346 clips"), ("Q_auto_gold", "Auto labels\nsame 346 clips"), ("Q_auto_all", "Auto labels\nall 1400")]
    for m, dx in [("tmv", 0.12), ("logreg_mv", -0.12)]:
        x = a[a.model == m].set_index("condition")
        for i, (c, _) in enumerate(conds):
            r = x.loc[c]; a2.plot([i + dx] * 2, [r.gold_real_lo, r.gold_real_hi], color=C[m], lw=2, solid_capstyle="round")
            a2.plot(i + dx, r.gold_real, "o", ms=6, color=C[m], mec="white", mew=1.2)
    a2.set_xticks(range(3)); a2.set_xticklabels([c[1] for c in conds], fontsize=7.5); a2.grid(axis="x", visible=False)
    a2.set_ylim(0.55, 1.0); a2.set_title("Label source and quantity", fontsize=9); a2.set_yticklabels([])
    fig.tight_layout(); save(fig, "fig_label_quality")


def fig_saliency():
    z = np.load(ADD / "a6_saliency.npz"); meta = json.load(open(ADD / "a6_saliency.json"))
    from PIL import Image
    def up(m): return np.array(Image.fromarray(m.astype(np.float32)).resize((224, 224), Image.BILINEAR))
    names = ["TP0", "TP1", "TN0", "TN1", "FP0", "FP1", "FN0", "FN1"]
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.15), gridspec_kw=dict(hspace=0.25, wspace=0.05))
    ax = axs[0, 0]; ax.imshow(z["case_TP0_img"]); mm = up(z["mean_abs_map"]); ax.imshow(mm, cmap="Blues", alpha=0.6, vmin=0)
    ax.set_title(f"Mean |Δlogit|\n{meta['n_mean']} test attempts", fontsize=7)
    axs[1, 0].axis("off")
    for k, nme in enumerate(names):
        ax = axs[k // 4, 1 + k % 4]; ax.imshow(z[f"case_{nme}_img"]); m = up(z[f"case_{nme}_map"]); v = np.abs(m).max() + 1e-6
        ax.imshow(m, cmap="RdBu", alpha=0.55, vmin=-v, vmax=v)
        c = meta["cases"][nme]; ax.set_title(f"{nme[:2]}  p={c['p']:.2f}, y={c['y']}", fontsize=7)
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
    save(fig, "fig_saliency")


def fig_utility():
    u = pd.read_csv(ADD / "a7_utility.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for sub, col, lab in [("all_eligible", "#257de0", "All eligible closes (n=1400)"), ("gold_real_attempts", "#f47230", "Human real attempts (n=144)")]:
        x = u[u.subset == sub].sort_values("tau")
        ax.plot(x.held_wrongly_aborted * 100, x.fails_caught * 100, color=col, lw=2, marker="o", ms=5, mec="white", mew=1, label=lab)
        for _, r in x.iterrows():
            if r.tau in (0.05, 0.2, 0.5):
                ax.annotate(f"τ={r.tau:g}", (r.held_wrongly_aborted * 100, r.fails_caught * 100), textcoords="offset points", xytext=(6, -10), fontsize=7, color=INK2)
    ax.set_xlabel("Held grasps wrongly aborted (%)"); ax.set_ylabel("Failed closes caught early (%)")
    ax.set_xlim(-1, 40); ax.set_ylim(0, 100); ax.legend(loc="lower right", fontsize=7)
    save(fig, "fig_utility")


def fig_calibration_fix():
    o = pd.read_csv(ADD / "runs" / "tmv_h0.5_cal.csv"); a2 = pd.read_csv(ADD / "a2_calibration.csv").set_index(["subset", "probs"])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for col, c, lab in [("p", "#9c9c9c", "Raw"), ("p_cal", "#257de0", "Platt-calibrated")]:
        b = pd.cut(o[col], np.linspace(0, 1, 11), include_lowest=True)
        g = o.groupby(b, observed=True).agg(p=(col, "mean"), y=("y", "mean"))
        e = a2.loc[("auto_all", col), "ece"]
        ax.plot(g.p, g.y, color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=f"{lab} (ECE {e:.3f})")
    ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls="--"); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction held")
    ax.legend(loc="upper left", fontsize=7); ax.set_title("Calibration, h = 0.5 s", fontsize=9)
    save(fig, "fig_calibration_fix")


if __name__ == "__main__":
    fig_generalization(); fig_label_quality(); fig_saliency(); fig_utility(); fig_calibration_fix()
