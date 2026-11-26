"""Episode-timing rule: a label-free annotator from when the policy closes next and when the episode ends (round v2).

Physics/protocol: in Alkatt CubeToBowl, a recording ends shortly after the cube lands in the bowl, and after the
drop the gripper usually re-closes once at rest. A failed grasp is followed by a re-approach and a new close.
  gap_s  = time from this close to the next close in the same episode (inf if none)
  tail_s = time from this close to the end of the episode
Rule (thresholds fixed from the DEV half of the gold labels only; see splits/gold_v2_split.json):
  success    if tail_s <= TAIL_SUCC                         (episode ends soon after: task completed)
  fail       if tail_s >= TAIL_FAIL and gap_s >= GAP_FAIL   (policy kept going and re-closed later)
  uncertain  otherwise
Limits (reported): it reads task completion, not the 1-s hold rule, so an early release into the bowl counts as
success here; and it cannot see a fail that ends the episode (time-out). It is one vote, not ground truth.
Output: annotations/timing_rule.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; FPS = 30
TAIL_SUCC, TAIL_FAIL, GAP_FAIL = 8.0, 10.0, 4.0


def main():
    a = pd.read_csv(ANN / "alkatt_attempts.csv").sort_values(["set", "episode_index", "attempt_k"])
    nxt = a.groupby(["set", "episode_index"]).t_close.shift(-1)
    a["gap_s"] = ((nxt - a.t_close) / FPS).fillna(np.inf)
    a["tail_s"] = (a.ep_len - a.t_close) / FPS
    a["rule"] = np.where(a.tail_s <= TAIL_SUCC, "success",
                np.where((a.tail_s >= TAIL_FAIL) & (a.gap_s >= GAP_FAIL), "fail", "uncertain"))
    a[["attempt_id", "set", "gap_s", "tail_s", "rule"]].to_csv(ANN / "timing_rule.csv", index=False)
    print(a.rule.value_counts().to_dict())


if __name__ == "__main__":
    main()
