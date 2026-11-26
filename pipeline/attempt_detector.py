"""Attempt detector (addendum A1): was this close a real attempt at the cube, or a close away from it?

Label-free features per attempt (no outcome information beyond what the rules already use):
  wrist camera BEFORE the close (vision_boxes_pre): min distance of the cube box to the finger gap, number of frames
  with a confident cube, max score, max box width, min distance over the last 0.5 s;
  wrist camera right AFTER the close: min distance in [0, 0.5] s, frames with a confident cube;
  gripper readings (gripper_rule.csv): g_close, g05, gmin, gap05;  timing: attempt index, time since previous close,
  time to next close, time to episode end.
Classifier: StandardScaler + LogisticRegression(C=0.5), trained on gold DEV only (attempt = human success/fail;
not-attempt = human exclude/not_attempt); scored once on gold HOLDOUT. Used ONLY for the sensitivity analysis.
Output: annotations/attempt_detector.csv (p_attempt, is_attempt @0.5), results/v2/addendum/a1_detector.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; OUT = ROOT / "results" / "v2" / "addendum"
GAP = (0.555, 0.62)


def boxes(f):
    b = pd.read_parquet(ANN / f); b = b[(b["query"] == "a white cube") & (b.score >= 0.10) & ~b.clamped].copy()
    for c in ["x0", "x1", "y0", "y1"]: b[c] /= 640
    b["w"] = b.x1 - b.x0; b["dgap"] = np.hypot((b.x0 + b.x1) / 2 - GAP[0], (b.y0 + b.y1) / 2 - GAP[1])
    return b


def features():
    pre = boxes("vision_boxes_pre.parquet"); post = boxes("vision_boxes.parquet"); pw = post[post.cam == "camera3"]
    a = pd.read_csv(ANN / "alkatt_attempts.csv").sort_values(["set", "episode_index", "attempt_k"])
    g = a.groupby(["set", "episode_index"]).t_close
    a["prev_gap"] = ((a.t_close - g.shift(1)) / 30).fillna(30).clip(upper=30)
    a["gap_s"] = ((g.shift(-1) - a.t_close) / 30).fillna(30).clip(upper=30)
    a["tail_s"] = (a.ep_len - a.t_close) / 30
    X = a.set_index("attempt_id")[["attempt_k", "prev_gap", "gap_s", "tail_s"]].astype(float)
    X["pre_mind"] = pre.groupby("attempt_id").dgap.min()
    X["pre_nvis"] = pre[pre.score >= .2].groupby("attempt_id").off.nunique()
    X["pre_maxs"] = pre.groupby("attempt_id").score.max(); X["pre_maxw"] = pre.groupby("attempt_id").w.max()
    X["pre_mind_last"] = pre[pre.off >= -0.5].groupby("attempt_id").dgap.min()
    X["post_mind0"] = pw[pw.off <= 0.5].groupby("attempt_id").dgap.min()
    X["post_nvis"] = pw[pw.score >= .2].groupby("attempt_id").off.nunique()
    X = X.join(pd.read_csv(ANN / "gripper_rule.csv").set_index("attempt_id")[["g_close", "g05", "gmin", "gap05"]])
    for c in ["pre_mind", "pre_mind_last", "post_mind0"]: X[c] = X[c].fillna(1.5)
    return X.fillna(0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X = features(); gold = pd.read_csv(ANN / "gold_v2.csv")
    gold = gold[~((gold.label == "exclude") & (gold.reason == "truncated"))]
    y = (gold.label != "exclude").astype(int).values
    dev = (gold.gold_split == "dev").values
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(X.loc[gold.attempt_id[dev]], y[dev])
    ph = m.predict_proba(X.loc[gold.attempt_id[~dev]])[:, 1]
    res = dict(n_dev=int(dev.sum()), n_holdout=int((~dev).sum()), holdout_auroc=roc_auc_score(y[~dev], ph),
               holdout_bacc=balanced_accuracy_score(y[~dev], ph >= 0.5),
               holdout_confusion=pd.crosstab(y[~dev], ph >= 0.5).values.tolist(),
               coef=dict(zip(X.columns, np.round(m[-1].coef_[0], 3).tolist())))
    out = pd.DataFrame({"attempt_id": X.index, "p_attempt": m.predict_proba(X)[:, 1]})
    out["is_attempt"] = out.p_attempt >= 0.5
    out.to_csv(ANN / "attempt_detector.csv", index=False)
    lab = pd.read_csv(ANN / "labels_v2_auto.csv"); el = out[out.attempt_id.isin(lab[lab.label.isin(["success", "fail"])].attempt_id)]
    res["eligible_predicted_attempts"] = int(el.is_attempt.sum()); res["eligible"] = len(el)
    json.dump(res, open(OUT / "a1_detector.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
