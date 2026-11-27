"""Compare a reproduction clone (repro/reproduce.sh) with the committed / original outputs.

  ~/lerobot-env/bin/python repro/compare.py ~/grip_repro_home/grip [--ref ~/grip]

Checks, in pipeline order:
  1 segmentation   annotations/alkatt_*.csv identical; protocol params / thresholds / position match identical
  2 labels         every rule output + labels_v2_auto.csv: same label on every attempt (probabilities within 1e-3)
  3 features       frame indices / state / action identical; DINOv2 + ResNet features cosine >= 0.999 per frame
  4 folds          splits/folds_v2.csv identical
  5 results        every numeric CSV under results/: max abs difference per file; headline AUROCs within +-0.005
Writes <clone>/repro_report.md and prints it. Exit 0 only if every PASS criterion holds.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("clone"); ap.add_argument("--ref", default=str(Path(__file__).resolve().parents[1]))
A = ap.parse_args(); C, R = Path(A.clone), Path(A.ref)
lines, ok_all = [], True


def out(s=""): lines.append(s); print(s)


def verdict(name, ok, detail=""):
    global ok_all; ok_all &= bool(ok); out(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")


def same_csv(a, b, key="attempt_id", tol=1e-6):
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or len(x) != len(y): return False, f"shape/cols {x.shape} vs {y.shape}"
    if key in x: x, y = x.sort_values(key).reset_index(drop=True), y.sort_values(key).reset_index(drop=True)
    worst, ndiff = 0.0, 0
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            d = np.nanmax(np.abs(x[c].astype(float).values - y[c].astype(float).values)) if len(x) else 0.0
            if not np.isnan(d): worst = max(worst, d)
            ndiff += int((~np.isclose(x[c].astype(float), y[c].astype(float), atol=tol, equal_nan=True)).sum())
        else:
            ndiff += int((x[c].astype(str) != y[c].astype(str)).sum())
    return ndiff == 0, f"{ndiff} differing cells, max abs diff {worst:.2e}"


out(f"# Reproduction report\n\nclone `{C}` vs reference `{R}` (committed files from the clone's *_ref copies; features from the reference repo)\n")
out("| check | result | detail |\n|---|---|---|")

# 1 segmentation
for f in ("alkatt_attempts.csv", "alkatt_positions.csv", "alkatt_triage.csv"):
    ok, d = same_csv(C / "annotations" / f, C / "annotations_ref" / f, key="attempt_id" if "attempts" in f or "triage" in f else None)
    verdict(f"segment: {f}", ok, d)
pr, pf = json.loads((C / "splits/protocol.regen.json").read_text()), json.loads((C / "splits/protocol.json").read_text())
diffk = [k for k in ("params", "thresholds", "position_match") if json.dumps(pr.get(k), sort_keys=True) != json.dumps(pf.get(k), sort_keys=True)]
verdict("segment: protocol params/thresholds/position match", not diffk, "identical" if not diffk else f"differ: {diffk}")

# 2 labels
for f in ("gripper_rule.csv", "vision_rule.csv", "timing_rule.csv", "labels_v2_auto.csv", "attempt_detector.csv"):
    a, b = C / "annotations" / f, C / "annotations_ref" / f
    if not (a.exists() and b.exists()): verdict(f"labels: {f}", False, "missing"); continue
    x, y = pd.read_csv(a).set_index("attempt_id").sort_index(), pd.read_csv(b).set_index("attempt_id").sort_index()
    lc = [c for c in ("label", "rule", "gripper", "vision", "timing", "is_attempt", "pred") if c in x and c in y]
    nd = sum(int((x[c].astype(str) != y[c].astype(str)).sum()) for c in lc) if x.index.equals(y.index) else -1
    num = [c for c in x.columns if c in y and c not in lc and pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c])]
    md = max([float(np.nanmax(np.abs(x[c].astype(float) - y[c].astype(float)))) for c in num if len(x)] or [0.0])
    verdict(f"labels: {f}", nd == 0 and md < 1e-3, f"label columns {lc}: {nd} differ; numeric max abs diff {md:.1e}")
for f in ("vision_boxes.parquet", "vision_boxes_pre.parquet"):
    x, y = pd.read_parquet(C / "annotations" / f), pd.read_parquet(C / "annotations_ref" / f)
    verdict(f"labels: {f} (OWLv2 boxes, fp16 GPU)", abs(len(x) - len(y)) <= 0.005 * len(y), f"{len(x)} vs {len(y)} boxes")

# 3 features
FC, FR = C / "features_v2", R / "features_v2"
for k in ("frame_idx", "valid", "state", "action"):
    a, b = np.load(FC / f"{k}.npy"), np.load(FR / f"{k}.npy")
    verdict(f"features: {k}", a.shape == b.shape and np.array_equal(a, b), str(a.shape))
for k in ("dino_b14", "resnet18"):
    a, b = np.load(FC / f"{k}.npy").astype(np.float32), np.load(FR / f"{k}.npy").astype(np.float32)
    v = np.load(FR / "valid.npy")[:, None, :].repeat(3, 1)
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1)[v] / (na[v] * nb[v])
    verdict(f"features: {k}", cos.min() >= 0.999, f"cosine per frame: min {cos.min():.5f}, median {np.median(cos):.6f}")

# 4 folds
ok, d = same_csv(C / "splits/folds_v2.csv", C / "splits/folds_v2.ref.csv"); verdict("folds_v2.csv", ok, d)

# 5 results
met, mref = pd.read_csv(C / "results/v2/metrics.csv").set_index("run"), pd.read_csv(C / "results_ref/v2/metrics.csv").set_index("run")
for k in ("tmv_h0.5", "logreg_mv_h0.5", "logreg_mid_h0.5", "mlp_mid_h0.5", "constant_h0.5"):
    d = met.loc[k].auroc - mref.loc[k].auroc
    verdict(f"headline AUROC {k}", abs(d) <= 0.005, f"{met.loc[k].auroc:.4f} vs {mref.loc[k].auroc:.4f} ({d:+.4f})")
common = set(met.index) & set(mref.index); d = (met.loc[sorted(common)].auroc - mref.loc[sorted(common)].auroc).abs()
verdict("all pre-registered runs AUROC within 0.01", d.max() <= 0.01 and len(common) == len(mref),
        f"{len(common)}/{len(mref)} runs, max |diff| {d.max():.4f} ({d.idxmax()}), median {d.median():.4f}")
out("\n## Every numeric result file (max abs difference over numeric cells)\n\n| file | rows | max abs diff | note |\n|---|---|---|---|")
for b in sorted((C / "results_ref").rglob("*.csv")):
    rel = b.relative_to(C / "results_ref"); a = C / "results" / rel
    if "runs" in rel.parts: continue                                  # per-attempt predictions; summarized by metrics
    if not a.exists(): out(f"| {rel} | | | not regenerated ({'exploratory, run by hand' if rel.parts[1] in ('exploratory', 'regress') else 'MISSING'}) |"); continue
    x, y = pd.read_csv(a), pd.read_csv(b)
    num = [c for c in x.columns if c in y and pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c])]
    if len(x) != len(y): out(f"| {rel} | {len(x)} vs {len(y)} | | row count differs |"); continue
    md = max([float(np.nanmax(np.abs(x[c].astype(float).values - y[c].astype(float).values))) for c in num if len(x)] or [0.0])
    out(f"| {rel} | {len(x)} | {md:.4f} | |")
out(f"\n**Overall: {'PASS' if ok_all else 'FAIL'}**")
(C / "repro_report.md").write_text("\n".join(lines) + "\n")
sys.exit(0 if ok_all else 1)
