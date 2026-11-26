"""Audit the automatic labels against the human gold labels (round v2, target = "held").

Gold = every human decision from the midterm (annotations/gold_v2.csv, 353 clips), split by cube-position group into
dev (used to design the rules) and holdout (scored once, after the rules were frozen; splits/labels_v2_freeze.json).
Mapping to the v2 target: human success -> held (1); human fail -> 0; human exclude/not_attempt -> 0;
human exclude/truncated -> not eligible (dropped, same mechanical rule as v2).
For each annotator (gripper, vision, timing) and the combined label: coverage (non-abstain), accuracy and
Cohen's kappa on covered clips, confusion matrix; also restricted to human "real attempts" (success/fail only).
Usage: python -I pipeline/label_audit.py --split dev|holdout
Output: results/label_audit/audit_<split>.json, disagreements_<split>.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; OUT = ROOT / "results" / "label_audit"


def score(y, v):
    m = v.isin(["success", "fail"])
    yy, vv = y[m].values, (v[m] == "success").astype(int).values
    r = {"n": int(len(y)), "covered": int(m.sum()), "coverage": round(float(m.mean()), 4)}
    if m.sum():
        r.update(accuracy=round(float((yy == vv).mean()), 4),
                 kappa=round(float(cohen_kappa_score(yy, vv)), 4) if len(set(yy)) > 1 else None,
                 confusion_true_rows_pred_cols=confusion_matrix(yy, vv, labels=[0, 1]).tolist())
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["dev", "holdout"]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(ANN / "gold_v2.csv"); g = g[g.gold_split == a.split]
    g = g[~((g.label == "exclude") & (g.reason == "truncated"))]
    lab = pd.read_csv(ANN / "labels_v2_auto.csv").set_index("attempt_id")
    d = g.set_index("attempt_id").join(lab[["gripper", "vision", "timing", "label", "p_success"]], rsuffix="_auto")
    assert (d.label_auto != "exclude").all(), "a gold clip is mechanically excluded in v2"
    d["y"] = (d.label == "success").astype(int)
    res = {}
    for subset, sel in [("all_eligible", d.index == d.index), ("real_attempts", d.label.isin(["success", "fail"]))]:
        x = d[sel]
        res[subset] = {k: score(x.y, x[k]) for k in ["gripper", "vision", "timing", "label_auto"]}
        res[subset]["gold_counts"] = x.label.value_counts().to_dict()
    json.dump(res, open(OUT / f"audit_{a.split}.json", "w"), indent=1)
    dis = d[d.label_auto.isin(["success", "fail"]) & ((d.label_auto == "success").astype(int) != d.y)]
    unc = d[d.label_auto == "uncertain"]
    pd.concat([dis.assign(kind="disagree"), unc.assign(kind="uncertain")])[
        ["set", "group", "label", "reason", "source", "gripper", "vision", "timing", "label_auto", "p_success", "kind"]
    ].to_csv(OUT / f"disagreements_{a.split}.csv")
    for s, r in res.items():
        print(f"== {a.split} / {s}  gold {r['gold_counts']}")
        for k in ["gripper", "vision", "timing", "label_auto"]:
            v = r[k]; print(f"  {k:10s} cov {v['coverage']:.3f}  acc {v.get('accuracy')}  kappa {v.get('kappa')}  cm {v.get('confusion_true_rows_pred_cols')}")
    print("disagreements:", len(dis), " uncertain:", len(unc))


if __name__ == "__main__":
    main()
