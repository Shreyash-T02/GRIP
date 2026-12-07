"""Part B W1: data adapter. Grasp closes -> world-model inputs (Visionary SO-101, PLAN.md sections 2, 4, 5).

One sample per gripper close:
  * context: fixed-camera frames at 5 Hz (30 Hz stride 6), C frames ending exactly at the prediction time
    t_p = t_close - H_PRED (0.5 s), resized to 240x320 like the tokenizer's preprocessor (cv2 INTER_LINEAR);
  * actions: one 6-D action per frame of the C + G sequence, Visionary alignment (frame k is conditioned on the
    action of frame k-1, i.e. 30 Hz index idx[k] - 6), converted to the model's joint convention
    (lift_old = 90 - lift, elbow_old = elbow + 90) and normalised with q01/q99 to [-1, 1];
  * an action cutoff: no action after t_act_end is used. Later steps are filled by the policy `fill`
    ("hold" = repeat the last allowed action, "zero" = 0 in normalised units); `act_real` marks real steps.
    This is the leak guard of PLAN.md section 3.3 (policy rollouts can show the outcome in their actions).
  * optional evaluation-only real future frames (`eval_future`, for the C1 ceiling / video metrics). They are
    never part of a model input and are kept under a separate key.

Causality is enforced by `assert_causal`, which every builder calls before returning a sample.
Sources: `AlkattSource` now; the own-robot exporter will implement the same three methods (frames, actions,
n_frames). Nothing here reads labels, so the adapter can't leak them; folds/labels are joined by the caller.
"""
from __future__ import annotations

import argparse, glob, json, sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path.home() / "grip"
HF = Path.home() / "ext/hf/so101-world-model-v1"
FPS, STRIDE = 30, 6                       # 30 Hz recordings, 5 Hz world model
H_PRED = 15                               # t_p = t_close - 0.5 s (Part A protocol)
SIZE = (240, 320)                         # (H, W) of the tokenizer
MAX_ACT_END_AFTER_CLOSE = 15              # hard cap: never use actions later than t_close + 0.5 s (PLAN 3.3)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


# ---------------------------------------------------------------- conventions / normalisation
def to_wm_convention(a):
    """LeRobot >= 0.5 joint degrees (Alkatt, our robot) -> the pre-PR-#777 convention of the world model's corpus."""
    a = np.array(a, np.float32, copy=True); a[..., 1] = 90.0 - a[..., 1]; a[..., 2] = a[..., 2] + 90.0
    return a


def from_wm_convention(a):
    a = np.array(a, np.float32, copy=True); a[..., 1] = 90.0 - a[..., 1]; a[..., 2] = a[..., 2] - 90.0
    return a


def action_stats(path=HF / "normalizers/so101_action_stats.json"):
    st = json.loads(Path(path).read_text())
    return np.array(st["q01"], np.float32), np.array(st["q99"], np.float32)


def normalise(a_wm, q01, q99):
    """Model-convention degrees -> [-1, 1] (clipped). Returns (normalised, fraction of entries that were clipped)."""
    x = 2 * (np.asarray(a_wm, np.float32) - q01) / (q99 - q01) - 1
    return np.clip(x, -1, 1).astype(np.float32), float(np.mean(np.abs(x) > 1)) if x.size else 0.0


def resize(fr):
    import cv2
    fr = np.asarray(fr)
    if fr.shape[-3:-1] == SIZE: return fr.astype(np.uint8)
    return np.stack([cv2.resize(f, (SIZE[1], SIZE[0]), interpolation=cv2.INTER_LINEAR) for f in fr]).astype(np.uint8)


# ---------------------------------------------------------------- timing
@dataclass(frozen=True)
class Timing:
    """30 Hz frame indices for one close. ctx[-1] == t_p; frame k of the C+G sequence is at seq[k];
    action for frame k is taken at act_idx[k] = seq[k] - STRIDE (Visionary: frame k <- action k-1)."""
    t_close: int
    ctx: int
    gen: int
    t_act_end: int
    t_p: int = field(init=False)
    seq: tuple = field(init=False)

    def __post_init__(self):
        t_p = self.t_close - H_PRED
        object.__setattr__(self, "t_p", t_p)
        object.__setattr__(self, "seq", tuple(t_p + STRIDE * k for k in range(-(self.ctx - 1), self.gen + 1)))

    @property
    def ctx_idx(self): return self.seq[: self.ctx]

    @property
    def fut_idx(self): return self.seq[self.ctx:]

    @property
    def act_idx(self): return tuple(i - STRIDE for i in self.seq)


def timing(t_close, ctx=16, gen=10, act_end_after_close=MAX_ACT_END_AFTER_CLOSE):
    if act_end_after_close > MAX_ACT_END_AFTER_CLOSE:
        raise ValueError(f"action cutoff t_close+{act_end_after_close} exceeds the cap t_close+{MAX_ACT_END_AFTER_CLOSE}")
    return Timing(int(t_close), int(ctx), int(gen), int(t_close) + int(act_end_after_close))


# ---------------------------------------------------------------- sources
class AlkattSource:
    """Alkatt CubeToBowl episodes via the Part A loaders (pipeline/grip_video.py). Fixed cameras only."""
    CAMS = {"top": "camera1", "side": "camera2"}       # camera3 = wrist: the world model never sees it

    def __init__(self, set_, episode):
        sys.path.insert(0, str(ROOT / "pipeline"))
        import grip_video as gv
        self.gv, self.set, self.ep = gv, set_, int(episode)
        self._A = None

    def _load(self):
        if self._A is None:
            import pandas as pd
            d = ROOT / "datasets" / self.gv.DIRS[self.set]
            for f in sorted(glob.glob(str(d / "data/*/*.parquet"))):
                t = pd.read_parquet(f, columns=["episode_index", "frame_index", "action"])
                t = t[t.episode_index == self.ep]
                if len(t):
                    t = t.sort_values("frame_index")
                    assert (t.frame_index.values == np.arange(len(t))).all(), "frame_index not contiguous"
                    self._A = np.stack(t.action.values).astype(np.float32); break
            else:
                raise KeyError((self.set, self.ep))
        return self._A

    def n_frames(self): return len(self._load())

    def actions(self, idx):
        return self._load()[np.asarray(idx, int)]

    def frames(self, cam, idx):
        got = self.gv.frames(self.set, self.CAMS[cam], self.ep, idx)
        return np.stack([got[int(i)] for i in idx])


# ---------------------------------------------------------------- sample
class NotEnoughData(Exception):
    pass


def assert_causal(s):
    """The causality contract of a sample (raises AssertionError)."""
    t = s["timing"]
    assert t.ctx_idx[-1] == t.t_p == t.t_close - H_PRED, "context must end exactly at t_p"
    assert all(i <= t.t_p for i in t.ctx_idx), "context frame after t_p"
    assert t.t_act_end <= t.t_close + MAX_ACT_END_AFTER_CLOSE, "action cutoff beyond the cap"
    used = np.asarray(t.act_idx)[s["act_real"]]
    assert (used <= t.t_act_end).all(), "an action after the cutoff is used"
    assert s["frames"].shape[1] == t.ctx, "model-input frames must be the context only"
    assert set(s) <= ALLOWED_KEYS, f"unexpected keys {set(s) - ALLOWED_KEYS}"


ALLOWED_KEYS = {"timing", "cams", "frames", "actions", "actions_raw", "act_real", "frac_clipped", "eval_future", "meta"}


def build(src, t_close, cams=("top", "side"), ctx=16, gen=10, act_end_after_close=MAX_ACT_END_AFTER_CLOSE,
          fill="hold", eval_future=False, stats=None, meta=None):
    """One world-model sample. frames: (cams, ctx, 240, 320, 3) uint8; actions: (ctx+gen, 6) normalised
    [-1, 1] in the model's convention; actions_raw: same steps in LeRobot degrees (NaN where not real)."""
    t = timing(t_close, ctx, gen, act_end_after_close)
    n = src.n_frames()
    if t.act_idx[0] < 0: raise NotEnoughData(f"context starts before the episode ({t.act_idx[0]})")
    if t.t_act_end >= n: raise NotEnoughData(f"episode ends before the action cutoff ({n} <= {t.t_act_end})")
    real = np.asarray(t.act_idx) <= t.t_act_end
    raw = np.full((len(t.seq), 6), np.nan, np.float32)
    raw[real] = src.actions(np.asarray(t.act_idx)[real])
    q01, q99 = stats if stats is not None else action_stats()
    act, clipped = normalise(to_wm_convention(raw[real]), q01, q99)
    actions = np.zeros((len(t.seq), 6), np.float32); actions[real] = act
    if fill == "hold": actions[~real] = act[-1]
    elif fill != "zero": raise ValueError(fill)
    s = dict(timing=t, cams=tuple(cams), frames=np.stack([resize(src.frames(c, t.ctx_idx)) for c in cams]),
             actions=actions, actions_raw=raw, act_real=real, frac_clipped=clipped, meta=dict(meta or {}, fill=fill))
    if eval_future:
        if t.fut_idx[-1] >= n: raise NotEnoughData("episode ends before the last future frame (eval_future)")
        s["eval_future"] = np.stack([resize(src.frames(c, t.fut_idx)) for c in cams])
    assert_causal(s)
    return s


def alkatt_closes():
    """Eligible Alkatt closes (Part A index joined to the frozen folds; labels are NOT loaded here)."""
    import pandas as pd
    idx = pd.read_csv(ROOT / "features_v2/index.csv")
    folds = pd.read_csv(ROOT / "splits/folds_v2.csv")[["attempt_id", "fold"]]
    return idx.merge(folds, on="attempt_id")


def save(s, path):
    t = s["timing"]
    out = {k: v for k, v in s.items() if k not in ("timing", "meta", "cams")}
    np.savez_compressed(path, **out, seq=np.array(t.seq), t_close=t.t_close, t_p=t.t_p, t_act_end=t.t_act_end,
                        ctx=t.ctx, gen=t.gen, cams=np.array(s["cams"]), meta=json.dumps(s["meta"]))


# ---------------------------------------------------------------- CLI: coverage report / export
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["coverage", "export"])
    ap.add_argument("--ctx", type=int, default=16); ap.add_argument("--gen", type=int, default=10)
    ap.add_argument("--act_end", type=int, default=MAX_ACT_END_AFTER_CLOSE, help="cutoff, frames after t_close")
    ap.add_argument("--fill", default="hold"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "datasets/wm_alkatt"))
    a = ap.parse_args()
    d = alkatt_closes()
    if a.limit: d = d.head(a.limit)
    stats, rows = action_stats(), []
    for r in d.itertuples():
        src = AlkattSource(r.set, r.episode_index)
        t = timing(r.t_close, a.ctx, a.gen, a.act_end); n = src.n_frames()
        row = dict(attempt_id=r.attempt_id, fold=r.fold, n_frames=n, ctx_ok=t.act_idx[0] >= 0, act_ok=t.t_act_end < n,
                   future_ok=t.fut_idx[-1] < n)
        if a.cmd == "export" and row["ctx_ok"] and row["act_ok"]:
            s = build(src, r.t_close, ctx=a.ctx, gen=a.gen, act_end_after_close=a.act_end, fill=a.fill,
                      eval_future=row["future_ok"], stats=stats, meta=dict(attempt_id=r.attempt_id, set=r.set, episode=int(r.episode_index)))
            Path(a.out).mkdir(parents=True, exist_ok=True); save(s, Path(a.out) / f"{r.attempt_id}.npz")
            row["frac_clipped"] = s["frac_clipped"]
        rows.append(row); print(json.dumps(row), flush=True)
    import pandas as pd
    t = pd.DataFrame(rows)
    print(f"closes {len(t)}  ctx_ok {t.ctx_ok.sum()}  act_ok {t.act_ok.sum()}  usable {(t.ctx_ok & t.act_ok).sum()}  "
          f"future_ok {t.future_ok.sum()}  (ctx {a.ctx}, gen {a.gen}, act_end t_close+{a.act_end})")


if __name__ == "__main__":
    main()
