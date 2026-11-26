"""Gripper-stall rule: an automatic, label-free annotator for every Alkatt attempt (final report, round v2).

Physics: when the SO-101 gripper closes on the ~3 cm cube, the measured gripper position stalls partly open
(about 8 units); on a miss it closes fully (about 0.3). Measured position = observation.state[:, 5].

Rule (frozen 2026-11-20; thresholds were chosen by looking at the 148 midterm labels, which is stated in the report):
  g05  = measured gripper at t_close + 0.5 s
  gmin = min measured gripper over [t_close, t_close + 2.0 s]
  rule = success   if  LO <= g05 <= HI  and  LO <= gmin <= HI       (stalled on an object and kept it)
         fail      if  g05 < FAIL_HI and gmin < FAIL_HI               (closed fully: nothing between the fingers)
         uncertain otherwise                                         (partial stall, re-open, very wide reading, ...)
  LO, HI, FAIL_HI = 5.0, 12.0, 2.0
Limits (reported): cannot tell a real miss from a close nowhere near the cube (both close fully -> "fail"), and
does not check that the cube cleared the table. So it is a second annotator, not ground truth.

Output: annotations/gripper_rule.csv (one row per attempt in alkatt_attempts.csv) with the raw readings.
Usage: nice python -I pipeline/gripper_rule.py
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import grip_video as gv

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"
FPS, LO, HI, FAIL_HI = 30, 5.0, 12.0, 2.0


def main():
    att = pd.read_csv(ANN / "alkatt_attempts.csv")
    out = []
    for s in att.set.unique():
        files = sorted(glob.glob(str(ROOT / "datasets" / gv.DIRS[s] / "data/chunk-*/*.parquet")))
        d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"]) for f in files])
        eps = {e: g.sort_values("frame_index") for e, g in d.groupby("episode_index")}
        for r in att[att.set == s].itertuples():
            g = eps[r.episode_index]; st = np.stack(g["observation.state"].values)[:, 5]; ac = np.stack(g["action"].values)[:, 5]
            n, tc = len(st), int(r.t_close)
            k = lambda dt: min(n - 1, tc + int(round(dt * FPS)))
            g05, gmin = st[k(0.5)], st[tc:k(2.0) + 1].min()
            avail = (n - 1 - tc) / FPS
            if LO <= g05 <= HI and LO <= gmin <= HI: rule = "success"
            elif g05 < FAIL_HI and gmin < FAIL_HI: rule = "fail"
            else: rule = "uncertain"
            out.append(dict(attempt_id=r.attempt_id, set=s, g_close=st[tc], g05=g05, g10=st[k(1.0)], g15=st[k(1.5)], gmin=gmin,
                            gap05=g05 - ac[k(0.5)], post_window_s=round(avail, 2), rule=rule if avail >= 2.0 else "uncertain"))
    o = pd.DataFrame(out).set_index("attempt_id").loc[att.attempt_id].reset_index()
    o.round(3).to_csv(ANN / "gripper_rule.csv", index=False)
    print("gripper_rule.csv:", o.rule.value_counts().to_dict())
    m = pd.read_csv(ANN / "labels_final.csv")[["attempt_id", "label"]].merge(o, on="attempt_id")
    m = m[m.label.isin(["success", "fail"])]
    print("vs midterm labels (n=%d):" % len(m)); print(pd.crosstab(m.label, m.rule))


if __name__ == "__main__": main()
