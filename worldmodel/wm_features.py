"""Part B W3: evaluator features (splits/protocol_wm.json "features", "models").

DINOv2-B (facebook/dinov2-base, frozen, fp16 autocast) [CLS ; mean patch] = 1536-D, exactly the Part A recipe
(pad-to-square -> 224 bilinear antialias -> ImageNet mean/std), but computed on the 240x320 frames the world model
sees (protocol: same resolution for direct and imagined inputs).

  real   per close: DINOv2 of the top/side frame at t_p (M1 input), joint state at t_p, the 6 proposed actions
         (t_p ... t_close + 0.5 s, as the world model gets them), and, for evaluation only, DINOv2 of the 10 real
         future frames (C1 ceiling) + the real future frames themselves (cache/real_future/, video metrics).
  imag   per close and imagination run (cache/imag/<wm>_<cond>/): DINOv2 of every imagined frame, plus video
         metrics vs the real future: DINOv2 cosine distance and PSNR per future step (LPIPS: video_metrics.py).

No label is read. Internal closes need this script registered (worldmodel/guard.py).
  python wm_features.py real  [--closes CSV] [--limit N]
  python wm_features.py imag --run zs_real [--closes CSV]
"""
import argparse, glob, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "pipeline"))
import data as D  # noqa: E402
import guard  # noqa: E402
from imagine import load_closes, choose_ctx, G, CAMS  # noqa: E402

CACHE = HERE / "cache"; N_PROP = 6


class Dino:
    def __init__(self):
        import torch
        from transformers import AutoModel
        from features import pad_resize
        self.torch, self.pad = torch, pad_resize
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(self.dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, fr, bs=80):                    # (..., 240, 320, 3) uint8 -> (..., 1536) float16
        torch = self.torch; sh = fr.shape[:-3]; fr = fr.reshape(-1, *fr.shape[-3:]); out = []
        for b in range(0, len(fr), bs):
            x = np.stack([self.pad(f) for f in fr[b: b + bs]])
            t = torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
            t = (t - self.mean) / self.std
            with torch.no_grad(), torch.autocast(self.dev, dtype=torch.float16, enabled=self.dev == "cuda"):
                h = self.m(pixel_values=t).last_hidden_state
                out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
        return np.concatenate(out).astype(np.float16).reshape(*sh, -1)


def state_table(sets):
    import pandas as pd, grip_video as gv
    S = {}
    for s in sets:
        for f in sorted(glob.glob(str(ROOT / "datasets" / gv.DIRS[s] / "data/*/*.parquet"))):
            t = pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"])
            for e, g in t.groupby("episode_index"):
                g = g.sort_values("frame_index"); S[(s, int(e))] = np.stack(g["observation.state"].values).astype(np.float32)
    return S


def cmd_real(a, d):
    dino, stats = Dino(), D.action_stats(); S = state_table(sorted(d.set.unique()))
    fut_dir = CACHE / "real_future"; fut_dir.mkdir(parents=True, exist_ok=True)
    N = len(d); out = dict(attempt_id=d.attempt_id.values.astype(str), ctx=np.zeros(N, int), fut_ok=np.zeros(N, bool),
                           dino_tp=np.zeros((N, 2, 1536), np.float16), state_tp=np.zeros((N, 6), np.float32),
                           prop_actions=np.zeros((N, N_PROP, 6), np.float32), fut_dino=np.zeros((N, 2, G, 1536), np.float16))
    t0 = time.time()
    for i, r in enumerate(d.itertuples()):
        src = D.AlkattSource(r.set, int(r.episode_index)); C = choose_ctx(src, r.t_close)
        t = D.timing(r.t_close, C, G); fut_ok = t.fut_idx[-1] < src.n_frames()
        s = D.build(src, r.t_close, cams=CAMS, ctx=C, gen=G, stats=stats, eval_future=fut_ok)
        assert s["act_real"][C: C + N_PROP].all() and not s["act_real"][C + N_PROP:].any(), "proposed actions != the 6 real ones"
        out["ctx"][i], out["fut_ok"][i] = C, fut_ok
        out["dino_tp"][i] = dino(s["frames"][:, -1])
        out["state_tp"][i] = S[(r.set, int(r.episode_index))][t.t_p]
        out["prop_actions"][i] = s["actions"][C: C + N_PROP]
        if fut_ok:                                    # evaluation only (C1 ceiling, video metrics)
            out["fut_dino"][i] = dino(s["eval_future"])
            np.save(fut_dir / f"{r.attempt_id}.npy", s["eval_future"])
        if i % 50 == 0: print(json.dumps(dict(i=i, n=N, sec=round(time.time() - t0, 1))), flush=True)
    np.savez(CACHE / "feat" / f"real{a.tag}.npz", **out); print("REAL_DONE", N, "fut_ok", int(out["fut_ok"].sum()))


def cmd_imag(a, d):
    dino = Dino(); src_dir = CACHE / "imag" / a.run
    N = len(d); K = None; t0 = time.time()
    for i, r in enumerate(d.itertuples()):
        z = np.load(src_dir / f"{r.attempt_id}.npz"); fr = z["frames"]
        if K is None:
            K = fr.shape[0]; out = dict(attempt_id=d.attempt_id.values.astype(str), dino=np.zeros((N, K, 2, G, 1536), np.float16),
                                        cos=np.full((N, K, 2, G), np.nan, np.float32), psnr=np.full((N, K, 2, G), np.nan, np.float32))
        assert str(z["cond"]) == a.run.split("_")[1] and fr.shape[0] == K
        out["dino"][i] = dino(fr)
        rf = CACHE / "real_future" / f"{r.attempt_id}.npy"
        if rf.exists():                               # evaluation-only video metrics
            real = np.load(rf); rd = dino(real).astype(np.float32); im = out["dino"][i].astype(np.float32)
            out["cos"][i] = 1 - (im * rd[None]).sum(-1) / (np.linalg.norm(im, axis=-1) * np.linalg.norm(rd, axis=-1)[None])
            mse = ((fr.astype(np.float32) - real[None].astype(np.float32)) ** 2).mean((-3, -2, -1))
            out["psnr"][i] = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-6))
        if i % 50 == 0: print(json.dumps(dict(run=a.run, i=i, n=N, sec=round(time.time() - t0, 1))), flush=True)
    np.savez(CACHE / "feat" / f"imag_{a.run}{a.tag}.npz", **out); print("IMAG_DONE", a.run, N)


def main():
    global CACHE
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["real", "imag"]); ap.add_argument("--run", default=None)
    ap.add_argument("--closes", default=None); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for output files (tests)")
    ap.add_argument("--cache", default=str(CACHE), help="root with imag/, real_future/, feat/")
    a = ap.parse_args(); CACHE = Path(a.cache)
    d = load_closes(a.closes)
    if a.limit: d = d.head(a.limit)
    guard.require_registered(set(d.set), __file__, HERE / "data.py", HERE / "imagine.py")
    (CACHE / "feat").mkdir(parents=True, exist_ok=True)
    cmd_real(a, d) if a.cmd == "real" else cmd_imag(a, d)


if __name__ == "__main__":
    main()
