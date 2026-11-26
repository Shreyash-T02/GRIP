"""Wrist-camera hold rule: a label-free annotator from OWLv2 detections (round v2).

Physics: camera3 is mounted on the gripper, so a cube held between the fingers always appears in the same spot of
the wrist image. On the DEV half of the gold labels only (splits/gold_v2_split.json), held cubes sit at
cx 0.55-0.57, bottom edge y1 0.61-0.74, width 0.18-0.26 (fractions of the 640-px padded frame); the zone below is
a margin around that, fixed before the holdout half was scored.
  in_hand(frame) = some "a white cube" box with score >= 0.15, cx in [0.50, 0.61], y1 in [0.58, 0.78], w in [0.15, 0.30]
  run            = longest run of consecutive in-hand frames over t_close + 0, 0.25, ..., 4.0 s
Rule (target v2 = "held": the close ends with the cube held for >= 1 s within 4 s):
  success    if run >= 5   (5 frames 0.25 s apart = held for >= 1.0 s)
  fail       if run <= 1
  uncertain  otherwise
Limits (reported): does not check that the cube cleared the table, only that it stays between the fingers.
A detector miss in a single frame breaks the run, so it can only under-call success.
Output: annotations/vision_rule.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"
SCORE, CX, Y1, W = 0.15, (0.50, 0.61), (0.58, 0.78), (0.15, 0.30)
RUN_SUCC, RUN_FAIL = 5, 1
OFFS = np.round(np.arange(0, 4.0001, 0.25), 2)


def longest(row):
    m = c = 0
    for v in row:
        c = c + 1 if v else 0; m = max(m, c)
    return m


def main():
    att = pd.read_csv(ANN / "alkatt_attempts.csv")
    b = pd.read_parquet(ANN / "vision_boxes.parquet")
    w = b[(b.cam == "camera3") & (b["query"] == "a white cube") & (b.score >= SCORE) & ~b.clamped].copy()
    for c in ["x0", "x1", "y0", "y1"]: w[c] /= 640
    cx, wd = (w.x0 + w.x1) / 2, w.x1 - w.x0
    w["in_hand"] = cx.between(*CX) & w.y1.between(*Y1) & wd.between(*W)
    F = (w.groupby(["attempt_id", "off"]).in_hand.any().unstack()
         .reindex(index=att.attempt_id, columns=OFFS).astype("boolean").fillna(False).astype(bool))
    out = att[["attempt_id", "set"]].copy()
    out["run"] = F.apply(longest, axis=1).values
    out["n_in_hand"] = F.sum(1).values
    out["rule"] = np.where(out.run >= RUN_SUCC, "success", np.where(out.run <= RUN_FAIL, "fail", "uncertain"))
    out.to_csv(ANN / "vision_rule.csv", index=False)
    print(out.rule.value_counts().to_dict())


if __name__ == "__main__":
    main()
