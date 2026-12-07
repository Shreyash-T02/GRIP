"""Part B W5: fine-tuning data for the world model (splits/protocol_wm.json, world_model.fine_tuned_W5).

ONLY the external Alkatt sets: act100S + smolU = fine-tuning set, act19 = validation (checkpoint choice). No internal
Alkatt episode is read (asserted), and no label is read. Fixed cameras only (camera1 = top, camera2 = side).

Per episode and camera: all 30 Hz frames resized to 240x320 exactly like inference (worldmodel/data.py, cv2
INTER_LINEAR), split into the 6 phases of the 5 Hz stride (train: phases 0-5 as augmentation; validation: phase 0
only), tokenizer-encoded in 16-frame windows with overlap 8 (as Visionary encoded its training data,
scripts/robot/save_dynamics_dataset_from_shards.py), actions at the same 5 Hz frames converted to the model's joint
convention and q01/q99-normalised. Record format = Visionary's dynamics records: latents (T, N, D), actions (T, 6)
where actions[k] is the action AT frame k (the packer shifts: frame k is conditioned on actions[k-1]), prev_action 0.

  python w5_data.py --out ~/grip/datasets/wm_ft [--limit 2]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "pipeline"))
import data as D  # noqa: E402

SETS = {"act100S": ("act100S@c2482fc1", "train"), "smolU": ("smolU@178b7179", "train"), "act19": ("act19@abc2d80a", "val")}
INTERNAL = {"actS", "smolS", "actU", "act100U"}
CAMS = {"top": "camera1", "side": "camera2"}
WINDOW, OVERLAP = 16, 8


def chunk_starts(length, chunk_length=WINDOW, overlap=OVERLAP):       # = visionary.shards.chunk_starts
    if length <= chunk_length: return [0]
    stride = chunk_length - overlap
    starts = list(range(0, length - chunk_length + 1, stride))
    if starts[-1] != length - chunk_length: starts.append(length - chunk_length)
    return starts


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(Path.home() / "grip/datasets/wm_ft"))
    ap.add_argument("--limit", type=int, default=0, help="episodes per set (0 = all)")
    ap.add_argument("--sets", default="act100S,smolU,act19")
    a = ap.parse_args()
    import grip_video as gv
    import pandas as pd
    import jax, jax.numpy as jnp
    from w0_spike import HF, load, instantiate, Tokenizer, TokenizerPreprocessor

    tcfg, tvars = load(HF / "tokenizer"); tok = instantiate(tcfg)
    pre = TokenizerPreprocessor.from_config(json.loads((HF / "tokenizer/preprocessor_config.json").read_text()))
    enc = jax.jit(lambda v, p: tok.apply(v, {"video": p}, method=Tokenizer.encode))
    q01, q99 = D.action_stats()

    def encode(frames):                                   # (T, 240, 320, 3) uint8 -> (T, N, D) float16, windowed
        p = pre.preprocess_video(frames); T = len(p)
        out, prev_stop = None, 0
        for s in chunk_starts(T):
            e = min(s + WINDOW, T); ov = max(prev_stop - s, 0)
            w = np.zeros((1, WINDOW, *p.shape[1:]), p.dtype); w[0, : e - s] = p[s:e]
            lat = np.asarray(enc(tvars, jnp.asarray(w)))[0]
            if out is None: out = np.empty((T, *lat.shape[1:]), np.float16)
            out[s + ov: e] = lat[ov: e - s]; prev_stop = e
        return out

    out_root = Path(a.out); manifest = []
    for short in a.sets.split(","):
        assert short not in INTERNAL, "internal Alkatt sets are never used for fine-tuning"
        dirname, split = SETS[short]
        gv.DIRS[short] = dirname                          # register the pinned external dir with the Part A loader
        eps = gv.episodes(short).index.tolist()
        if a.limit: eps = eps[: a.limit]
        phases = range(6) if split == "train" else [0]
        for ep in eps:
            t0 = time.time()
            src = D.AlkattSource(short, ep); n = src.n_frames()
            A = src.actions(np.arange(n))
            act, clipped = D.normalise(D.to_wm_convention(A), q01, q99)
            for cam, camname in CAMS.items():
                got = gv.clip(short, camname, ep, 0, n - 1)
                fr = D.resize(np.stack([got[i] for i in range(n)]))
                for ph in phases:
                    lat = encode(fr[ph::6])
                    d = out_root / split / short; d.mkdir(parents=True, exist_ok=True)
                    f = d / f"{short}_e{ep:03d}_{cam}_p{ph}.npz"
                    np.savez(f, frames=lat, actions=act[ph::6][: len(lat)], prev_action=np.zeros(6, np.float32))
                    manifest.append(dict(file=str(f.relative_to(out_root)), set=short, split=split, episode=int(ep), cam=cam,
                                         phase=ph, frames=int(len(lat)), frac_clipped=round(clipped, 4)))
            print(json.dumps(dict(set=short, ep=int(ep), n30=n, sec=round(time.time() - t0, 1))), flush=True)
    json.dump(dict(sets={k: SETS[k] for k in a.sets.split(",")}, window=WINDOW, overlap=OVERLAP, records=manifest),
              open(out_root / "manifest.json", "w"), indent=1)
    print("W5_DATA_DONE records", len(manifest), "frames", sum(r["frames"] for r in manifest))


if __name__ == "__main__":
    main()
