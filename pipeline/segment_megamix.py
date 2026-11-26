"""Find grasp-attempt candidates in Megamix (step 2 of the tonight checklist).

A candidate = an "open" phase of the commanded gripper followed by a close.
t_close = first frame after the close starts where the commanded gripper has settled.
Aperture features (observation.state[gripper] AFTER t0) are for LABEL TRIAGE ONLY (C2):
they are written to a separate column group prefixed `triage_` and must never be model inputs.

Units: Megamix gripper is on the 0-100 scale (~2 = closed empty, 25-66 = open).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "grip"
DS = ROOT / "datasets" / "megamix@c91b7232"
OUT = ROOT / "annotations"
FPS = 30
OPEN_T = 20.0        # commanded gripper above this = open
MIN_OPEN_FR = 5      # ignore open blips shorter than this
SETTLE_WIN = 5       # frames; command considered settled when range < SETTLE_TOL in window
SETTLE_TOL = 1.0
HOLD_DELAY = int(0.3 * FPS)   # aperture measured over [t_close+0.3s, t_close+1.3s]
HOLD_LEN = int(1.0 * FPS)

def settle_index(a, start):
    for i in range(start, len(a) - SETTLE_WIN):
        w = a[i:i + SETTLE_WIN]
        if w.max() - w.min() < SETTLE_TOL and a[i] < OPEN_T:
            return i
    return None

def segment(ep):
    a = np.stack(ep.action.values)[:, 5]
    s = np.stack(ep["observation.state"].values)[:, 5]
    is_open = a > OPEN_T
    # open runs
    runs, i = [], 0
    while i < len(a):
        if is_open[i]:
            j = i
            while j < len(a) and is_open[j]: j += 1
            if j - i >= MIN_OPEN_FR: runs.append((i, j))
            i = j
        else:
            i += 1
    empty_closed = float(np.median(s[:15]))  # rest aperture at episode start (gripper closed, empty)
    rows = []
    for k, (o0, o1) in enumerate(runs):
        if o1 >= len(a):  # still open at episode end: no close
            continue
        tc = settle_index(a, o1)
        if tc is None:
            continue
        h0, h1 = tc + HOLD_DELAY, min(tc + HOLD_DELAY + HOLD_LEN, len(a))
        trunc = h1 - h0 < HOLD_LEN // 2
        hold_obs = float(np.median(s[h0:h1])) if h1 > h0 else np.nan
        hold_act = float(np.median(a[h0:h1])) if h1 > h0 else np.nan
        # was the gripper holding something just before this open phase? (=> this open may be a release)
        pre = s[max(0, o0 - 15):o0]; pre_a = a[max(0, o0 - 15):o0]
        prev_holding = bool(len(pre) and np.median(pre) - np.median(pre_a) > 1.5 and np.median(pre) > empty_closed + 3)
        rows.append(dict(
            episode_index=int(ep.episode_index.iloc[0]), task_index=int(ep.task_index.iloc[0]),
            cand_k=k, n_cand_in_ep=None,
            open_start=o0, close_start=o1, t_close=tc, ep_len=len(a),
            open_peak_cmd=float(a[o0:o1].max()),
            triage_hold_obs=hold_obs, triage_hold_cmd=hold_act,
            triage_gap=hold_obs - hold_act, triage_above_empty=hold_obs - empty_closed,
            triage_prev_holding=prev_holding, triage_hold_truncated=trunc,
        ))
    for r in rows: r["n_cand_in_ep"] = len(rows)
    return rows

def main():
    d = pd.read_parquet(DS / "data/chunk-000/file-000.parquet")
    rows = [r for _, ep in d.groupby("episode_index", sort=True) for r in segment(ep)]
    c = pd.DataFrame(rows)
    # heuristic triage label (NOT ground truth): object in gripper after close?
    c["triage_guess"] = np.where((c.triage_gap > 1.5) | (c.triage_above_empty > 6), "hold", "empty")
    c.loc[c.triage_prev_holding, "triage_guess"] = c.loc[c.triage_prev_holding, "triage_guess"] + "_after_release"
    # terminal close: last candidate, closes within 2 s of episode end -> operator returning to rest, not an attempt
    c["is_terminal_close"] = (c.cand_k == c.n_cand_in_ep - 1) & (c.ep_len - c.t_close < 2 * FPS) & c.triage_guess.str.startswith("empty")
    # re-grasp: an empty close followed by another open in the same episode
    c["triage_regrasp"] = c.triage_guess.str.startswith("empty") & (c.cand_k < c.n_cand_in_ep - 1)
    c.insert(0, "cand_id", [f"mm{e:03d}_c{k}" for e, k in zip(c.episode_index, c.cand_k)])
    OUT.mkdir(exist_ok=True)
    c.to_csv(OUT / "megamix_candidates.csv", index=False)
    print(c.groupby("task_index").agg(eps=("episode_index", "nunique"), cands=("cand_id", "size")).to_string())
    print(c.triage_guess.value_counts().to_string())
    nt = c[~c.is_terminal_close]
    print("non-terminal candidates:", len(nt), "| empty (failure candidates):", nt.triage_guess.str.startswith("empty").sum(),
          "| re-grasp flags:", int(c.triage_regrasp.sum()))
    print("episodes with 0 candidates:", sorted(set(d.episode_index.unique()) - set(c.episode_index)))
    return c

if __name__ == "__main__":
    main()
