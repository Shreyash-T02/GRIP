"""GRIP-FINAL-2 step 9: figures, LaTeX tables, provenance and SHA-256 bundle -> exports/core/. Rerun after the error review to include it.
Only reads results; recomputes the headline metrics from oof.csv and aborts if they differ from metrics.csv.
Usage: python -I pipeline/export_core.py"""
import hashlib, importlib.metadata as md, json, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.ticker
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score as bacc, cohen_kappa_score, f1_score, roc_auc_score

R = Path(__file__).resolve().parents[1]; RUN = R / "runs/core"; OUT = R / "exports/core"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
for sub in ("data", "splits", "results", "code"): (OUT / sub).mkdir(exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAMES = {"constant": "Constant baseline", "logreg": "LogReg", "logreg_noimg": "LogReg, no image", "mlp": "MLP", "mlp_noimg": "MLP, no image"}
BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e5e4e0"

oof = pd.read_csv(RUN / "oof.csv"); met = pd.read_csv(RUN / "metrics.csv"); dif = pd.read_csv(RUN / "paired_diffs.csv")
lab = pd.read_csv(R / "annotations/labels_final.csv"); ini = pd.read_csv(R / "annotations/labels_initial.csv")
aud = pd.read_csv(R / "annotations/relabel_audit.csv"); fol = pd.read_csv(R / "splits/folds.csv")
sanity = json.loads((RUN / "sanity.json").read_text()); val = json.loads((R / "splits/folds_validation.json").read_text())
oof["y"] = (oof.label == "success").astype(int); oof["h"] = (oof.p_success >= 0.5).astype(int)

# --- integrity: results must follow from the frozen inputs
assert sanity["all_pass"] and val["all_pass"]
assert sanity["folds_sha256"] == sha(R / "splits/folds.csv") == val["folds_sha256"]
assert sanity["labels_sha256"] == sha(R / "annotations/labels_final.csv") == val["labels_sha256"]
assert sha(R / "splits/protocol.json") == (R / "splits/protocol.sha256").read_text().split()[0]
for m, g in oof.groupby("model"):
    v = met[met.model == m].set_index("metric").value
    assert abs(bacc(g.y, g.h) - v["bacc"]) < 1e-9 and abs(np.mean((g.p_success - g.y) ** 2) - v["brier"]) < 1e-9
    assert abs(f1_score(g.y, g.h, zero_division=0) - v["f1_success"]) < 1e-9
assert len(fol) == oof.groupby("model").size().iloc[0] == (lab.label != "exclude").sum()
print("integrity OK: metrics recomputed from oof.csv match metrics.csv")

# --- exploratory (post hoc, not in the protocol)
base = oof[oof.model == "constant"].copy()
for f in sorted(base.outer_fold.unique()):
    base.loc[base.outer_fold == f, "ps"] = base[base.outer_fold == f].set.map(base[base.outer_fold != f].groupby("set").y.mean())
fold_b = {m: [round(bacc(x.y, x.h), 3) for _, x in g.groupby("outer_fold")] for m, g in oof.groupby("model")}
auc = {m: round(roc_auc_score(g.y, g.p_success), 3) for m, g in oof.groupby("model") if m != "constant"}
expl = dict(note="POST HOC. Not in the protocol; descriptive only; no selection or tuning used it.",
            set_rate_predictor=dict(bacc=round(bacc(base.y, base.ps >= 0.5), 3), auc=round(roc_auc_score(base.y, base.ps), 3)),
            per_fold_bacc=fold_b, roc_auc=auc,
            success_by_set={k: dict(success=int(g.y.sum()), n=int(len(g))) for k, g in base.groupby("set")})
(OUT / "results/exploratory_posthoc.json").write_text(json.dumps(expl, indent=1))

# --- figures (single series, static, for print)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})
def finish(fig, ax, name):
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(OUT / f"figures/{name}.{e}", dpi=220, facecolor="white")
    plt.close(fig)

order = ["logreg", "mlp", "logreg_noimg", "mlp_noimg"]
b = met[met.metric == "bacc"].set_index("model")
fig, ax = plt.subplots(figsize=(5.2, 2.2))
for i, m in enumerate(order[::-1]):
    ax.plot([b.ci_lo[m], b.ci_hi[m]], [i, i], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(b.value[m], i, s=52, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(0.665, i, f"{b.value[m]:.3f}", va="center", ha="right", color=INK)
ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1); ax.text(0.503, 3.62, "chance / constant = 0.500", ha="left", color=MUTED, fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels([NAMES[m] for m in order[::-1]]); ax.set_xlim(0.4, 0.67); ax.set_ylim(-0.5, 3.9)
ax.set_xlabel("Balanced accuracy with 95% CI, pooled out-of-fold")
finish(fig, ax, "fig_bacc_ci")

s = base.groupby("set").y.agg(["sum", "size"]); s["r"] = s["sum"] / s["size"]; s = s.sort_values("r")
fig, ax = plt.subplots(figsize=(5.2, 1.9))
ax.barh(range(len(s)), s.r, color=BLUE, height=0.5)
for i, r in enumerate(s.itertuples()): ax.text(r.r + 0.012, i, f"{r.sum} of {r.size}  ({r.r:.0%})", va="center", color=INK)
ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index); ax.set_xlim(0, 0.85); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Successes among final success/fail labels")
finish(fig, ax, "fig_success_by_set")

# --- label stats
hum = ini[ini.source == "human"]
eps_labeled = hum.groupby(["set", "episode_index"]).ngroups
A, B = aud.label_initial, aud.label_recheck
agree, kappa = float(aud.agree.mean()), float(cohen_kappa_score(A, B))
log = [json.loads(l) for l in (R / "annotations/label_log.jsonl").read_text().splitlines()]
def latest(mode):
    d = {}
    for r in log:
        if r.get("kind") == "label" and r["mode"] == mode: d[r["anon"]] = r
    return d
rev = latest("review"); lb = latest("label"); adj = latest("adjudicate")
cut = min(r["ts"] for r in lb.values() if r.get("reason") == "not_attempt")
late = [r for r in lb.values() if r["ts"] >= cut and (r["label"] == "fail" or r.get("reason") == "not_attempt")]
stats = dict(episodes_total=520, episodes_labeled=eps_labeled, attempts_total=len(pd.read_csv(R / "annotations/alkatt_attempts.csv")), human_labeled=len(hum),
             auto_excluded=int((ini.source == "auto_rule").sum()), final=lab.label.value_counts().to_dict(), final_by_source=lab.groupby(["source", "label"]).size().reset_index(name="n").to_dict("records"),
             final_exclude_reasons=lab[lab.label == "exclude"].reason.fillna("").value_counts().to_dict(), usable_episodes=fol.groupby(["set", "episode_index"]).ngroups, groups=fol.group.nunique(),
             recheck=dict(n=len(aud), agree=int(aud.agree.sum()), agreement=round(agree, 3), cohen_kappa_3class=round(kappa, 3), confusion=pd.crosstab(A, B).to_dict(), compared_with="labels after the A2 review (column label_initial in relabel_audit.csv)"),
             adjudicated=len(adj), review_A2=dict(n=len(rev), not_attempt=sum(r["label"] == "exclude" for r in rev.values()), answered_before_red_border=sum((r.get("video_t") or 0) < 2 for r in rev.values())),
             later_clips_not_attempt=dict(not_attempt=sum(r.get("reason") == "not_attempt" for r in late), n=len(late)))
(OUT / "results/label_stats.json").write_text(json.dumps(stats, indent=1, default=str))

# --- LaTeX tables (booktabs)
def fm(m, k, ci=True):
    r = met[(met.model == m) & (met.metric == k)].iloc[0]
    return f"{r.value:.3f}" + (f" ({r.ci_lo:.3f}--{r.ci_hi:.3f})" if ci and m != "constant" else "")
T = [r"% Generated by pipeline/export_core.py. Requires \usepackage{booktabs}. CIs: 2,000 group-bootstrap resamples; they treat out-of-fold predictions as fixed.", "",
     r"\begin{table}[t]\centering\small", r"\caption{Pooled out-of-fold results (" + f"{len(fol)} attempts, {fol.group.nunique()} cube positions, 5 grouped folds" + r"). 95\% CIs bootstrap over positions.}\label{tab:metrics}",
     r"\begin{tabular}{lccc}\toprule Model & Balanced acc. & Success F1 & Brier \\\midrule"]
for m in ["constant"] + order: T.append(f"{NAMES[m]} & {fm(m,'bacc')} & {fm(m,'f1_success')} & {fm(m,'brier')} \\\\")
T += [r"\bottomrule\end{tabular}\end{table}", "", r"\begin{table}[t]\centering\small", r"\caption{Paired differences, balanced accuracy (same resampled positions).}\label{tab:paired}", r"\begin{tabular}{lcc}\toprule Comparison & Difference & 95\% CI \\\midrule"]
for x, y in [("logreg", "constant"), ("mlp", "constant"), ("logreg", "logreg_noimg"), ("mlp", "mlp_noimg")]:
    r = dif[(dif.model == x) & (dif.vs == y) & (dif.metric == "bacc")].iloc[0]
    T.append(f"{NAMES[x]} vs {NAMES[y]} & {r['diff']:+.3f} & {r.ci_lo:+.3f} to {r.ci_hi:+.3f} \\\\")
T += [r"\bottomrule\end{tabular}\end{table}", "", r"\begin{table}[t]\centering\small", r"\caption{Confusion counts, threshold 0.5 (true label by predicted label).}\label{tab:confusion}", r"\begin{tabular}{lcccc}\toprule Model & Fail$\to$fail & Fail$\to$success & Success$\to$fail & Success$\to$success \\\midrule"]
for m in ["constant"] + order:
    g = oof[oof.model == m]; T.append(f"{NAMES[m]} & {((g.y==0)&(g.h==0)).sum()} & {((g.y==0)&(g.h==1)).sum()} & {((g.y==1)&(g.h==0)).sum()} & {((g.y==1)&(g.h==1)).sum()} \\\\")
T += [r"\bottomrule\end{tabular}\end{table}"]
(OUT / "tables.tex").write_text("\n".join(T) + "\n")

# --- bundle
copies = {"data": ["annotations/labels_initial.csv", "annotations/labels_final.csv", "annotations/labels_pilot.csv", "annotations/relabel_audit.csv", "annotations/label_log.jsonl", "annotations/alkatt_attempts.csv", "annotations/alkatt_positions.csv"],
          "splits": ["splits/protocol.json", "splits/protocol.sha256", "splits/amendment_A2.json", "splits/amendment_A3.json", "splits/grouping_audit.csv", "splits/class_by_group.csv", "splits/folds.csv", "splits/folds_meta.json", "splits/folds_validation.json"],
          "code": ["pipeline/segment_alkatt.py", "pipeline/segment_megamix.py", "pipeline/label_tool.py", "pipeline/features.py", "pipeline/train_core.py", "pipeline/validate_folds.py", "pipeline/error_review.py", "pipeline/export_core.py", "constraints.txt"]}
missing = []
for d, fs in copies.items():
    for f in fs:
        if (R / f).exists(): shutil.copy2(R / f, OUT / d)
        else: missing.append(f)
review_done = 0
for f in sorted(RUN.iterdir()):
    if f.is_file(): shutil.copy2(f, OUT / "results")
shutil.copy2(R / "features/manifest.json", OUT / "results/features_manifest.json"); shutil.copy2(R / "configs/sources.json", OUT / "results/sources.json")
for f in ("crop_check.png",): shutil.copy2(R / "features" / f, OUT / "figures")
if (RUN / "error_review.jsonl").exists():
    review_done = len({json.loads(l)["attempt_id"] for l in (RUN / "error_review.jsonl").read_text().splitlines() if json.loads(l)["kind"] == "answer"})
draft = RUN / "claude_draft"
if draft.exists():
    shutil.copytree(draft, OUT / "results/claude_draft", dirs_exist_ok=True)

src = json.loads((R / "configs/sources.json").read_text())["sources"]
vers = {p: md.version(p) for p in ("torch", "torchvision", "scikit-learn", "numpy", "pandas", "matplotlib", "lerobot")}
kept = stats["review_A2"]["n"] - stats["review_A2"]["not_attempt"]
P = [f"# GRIP midterm provenance", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by pipeline/export_core.py. Python {sys.version.split()[0]}. " + ", ".join(f"{k} {v}" for k, v in vers.items()) + ".", "",
     "## Data", *[f"- {k}: {v['repo']}@{v['revision'][:8]} (policy {v['policy']}, {v['positions']} positions, license {v.get('license_card')})" for k, v in src.items()], "",
     "## Frozen inputs", f"- protocol.json sha256 {sha(R/'splits/protocol.json')}", f"- labels_final.csv sha256 {sha(R/'annotations/labels_final.csv')}", f"- labels_initial.csv sha256 {sha(R/'annotations/labels_initial.csv')}", f"- folds.csv sha256 {sha(R/'splits/folds.csv')}", f"- oof.csv sha256 {sha(RUN/'oof.csv')}", "",
     "## Counts", f"- Episodes with human-labeled attempts: {eps_labeled} of 520. Attempts human-labeled: {len(hum)}; automatically excluded: {stats['auto_excluded']}.",
     f"- Final labels: {stats['final']}. Training set: {len(fol)} attempts, {stats['usable_episodes']} episodes, {stats['groups']} cube positions, k=5, seed 467.",
     f"- Recheck: {stats['recheck']['agree']} of {stats['recheck']['n']} agree ({agree:.1%}), three-class Cohen's kappa {kappa:.2f}. {len(adj)} disagreements adjudicated.", "",
     "## Deviations and amendments to disclose",
     "- Preprocessing: pad-to-square then resize to 224, not center crop (owner-approved switch allowed by FINAL-2 §8).",
     "- A1: groups merge the same block index across set pairs, confirmed visually; some merged pairs exceed the pose threshold (splits/grouping_audit.csv).",
     f"- A2: `not_attempt` was first used at clip 253. Rule became 'closes at rest, after the drop, or clearly away from the cube', wider than the signed wording. Owner reviewed the {stats['review_A2']['n']} earlier fails: {stats['review_A2']['not_attempt']} not_attempt, {kept} kept. Not fully blind; answers could be given early ({stats['review_A2']['answered_before_red_border']} before the red border).",
     f"- A3: the 52 later fails were not reviewed (owner decision). `not_attempt` rate: {stats['review_A2']['not_attempt']}/{stats['review_A2']['n']} in the review vs {stats['later_clips_not_attempt']['not_attempt']}/{stats['later_clips_not_attempt']['n']} in later clips, and 4 of 4 later fails in the recheck flipped. The fail class likely mixes two thresholds.",
     "- A3: the owner adjudicated all recheck disagreements, and those labels are final. FINAL-2 §5 had the second label decide only for `ambiguous`. Adjudication was not blind. Agreement above is from before adjudication.",
     "- Recheck agreement is computed against labels after the A2 review, in `relabel_audit.csv` column `label_initial`; `labels_initial.csv` holds the raw labels before the review.",
     "- Optional runs (§8 'opt', SEEN to UNSEEN, full-horizon) and Visionary were not run.",
     "- Pose-close positions in different folds: S12/U11 (6.6) and S05/U04 (7.3), threshold about 8; S and U positions are separate by design, so a small leak is possible.",
     "- Post-hoc comparison in results/exploratory_posthoc.json was not in the protocol.",
     "- CIs treat out-of-fold predictions as fixed, excluding retraining and selection variance.",
     "- One lab and one object; labels by one person; groups inferred from arm pose; ±100 units inferred.", "",
     "## Megamix audit wording (FINAL-2 §11)", "An automated audit of all 400 Megamix episodes, based on commanded-gripper events, found no re-grasp attempts. We didn't verify individual attempts on video, so failure coverage wasn't established. We therefore used policy-evaluation recordings.", "",
     f"## Error review\nOwner saved {review_done} of 30 clips (results/error_review.*); these are kept unchanged and the owner's improvement text was a placeholder. A complete pass of all 30 clips and the proposed improvements were written by Claude at the owner's request, from extracted video frames rather than full playback, and have not been verified by the owner (results/claude_draft/). This deviates from FINAL-2 §13, which assigned the review to the owner. No label, fold or model was changed because of it."]
if missing: P += ["", "## Files not found at export", *[f"- {m}" for m in missing]]
(OUT / "PROVENANCE.md").write_text("\n".join(P) + "\n")

files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
(OUT / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in files))
print(f"{len(files)} files -> {OUT}; error review {review_done}/30; missing {missing}")
print(json.dumps({k: stats[k] for k in ("episodes_labeled", "human_labeled", "final", "usable_episodes", "recheck", "review_A2", "later_clips_not_attempt")}, indent=0, default=str))
print(json.dumps(expl["set_rate_predictor"]), auc)
