"""Part B data adapter (W1, first version): Alkatt closes -> Visionary inputs.

  hardware/.venv-lr/bin/python -I worldmodel/clips.py --n 4 --out ~/grip/worldmodel/cache/w0_clips.npz

Visionary (hyeonsjung/so101-world-model-v1) runs at 5 Hz on 240x320 fixed-camera video with 6-D absolute joint
actions in degrees (LeRobot names). The 5 Hz stream is the 30 Hz stream with stride 6 (their
save_dynamics_dataset_from_shards.py: frames[::6], actions[::6]); the dynamics model conditions frame k on the
action of frame k-1 (dataset.py: aligned = [prev_action, actions[:-1]]).

For a close at t_close (30 Hz index) with prediction time t_p = t_close - 15 (0.5 s), the 5 Hz grid is anchored
at t_p: context frames t_p - 6*(C-1) ... t_p, future frames t_p + 6 ... t_p + 6*G. Only the context is ever a
model input; the future frames are kept for evaluation (reconstruction / real-future ceiling) only.
Both fixed cameras are extracted (camera1 = top, camera2 = side); camera3 is the wrist camera and is never used
here (Visionary is trained on fixed views only).
"""
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "grip"
sys.path.insert(0, str(ROOT / "pipeline"))
import grip_video as gv  # noqa: E402

STRIDE, H_PRED = 6, 15
FIXED_CAMS = ["camera1", "camera2"]


def actions_30hz(set_, ep):
    d = ROOT / "datasets" / gv.DIRS[set_]
    for f in sorted(glob.glob(str(d / "data/*/*.parquet"))):
        t = pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "observation.state"])
        t = t[t.episode_index == ep]
        if len(t):
            t = t.sort_values("frame_index")
            return np.stack(t.action.values).astype(np.float32), np.stack(t["observation.state"].values).astype(np.float32)
    raise KeyError((set_, ep))


def grid(t_close, C, G):
    tp = t_close - H_PRED
    return tp, [tp - STRIDE * k for k in range(C - 1, -1, -1)], [tp + STRIDE * k for k in range(1, G + 1)]


def extract(row, C=4, G=10):
    """Frames (cams, C+G, 480, 640, 3), 30 Hz-index list, actions/state at those indices + the action one 5 Hz step
    before the first context frame (for the k-1 alignment)."""
    tp, ctx, fut = grid(int(row.t_close), C, G)
    idx = ctx + fut
    A, S = actions_30hz(row.set, int(row.episode_index))
    if idx[0] - STRIDE < 0 or idx[-1] >= len(A): return None
    fr = np.stack([np.stack([f for _, f in sorted(gv.frames(row.set, cam, int(row.episode_index), idx).items())]) for cam in FIXED_CAMS])
    return dict(frames=fr, idx=np.array(idx), actions=A[[idx[0] - STRIDE] + idx], state=S[idx], tp=tp, n_ctx=C)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ctx", type=int, default=4); ap.add_argument("--gen", type=int, default=10)
    a = ap.parse_args()
    idx = pd.read_csv(ROOT / "features_v2/index.csv")
    lab = pd.read_csv(ROOT / "annotations/labels_v2_auto.csv")[["attempt_id", "label"]]
    d = idx.merge(lab, on="attempt_id"); d = d[d.label.isin(["success", "fail"])]
    pick = pd.concat([g.sample(a.n // 2, random_state=a.seed) for _, g in d.groupby("label")])
    out = {}
    for k, r in enumerate(pick.itertuples()):
        e = extract(r, a.ctx, a.gen)
        if e is None: continue
        for key, v in e.items(): out[f"{k}/{key}"] = v
        out[f"{k}/attempt_id"] = np.array(r.attempt_id); out[f"{k}/label"] = np.array(r.label)
        print(r.attempt_id, r.label, e["frames"].shape, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, **out)
