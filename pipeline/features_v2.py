"""Final-report features (round v2): multi-view, multi-frame, two encoders. Label-independent.

For every attempt in annotations/alkatt_attempts.csv and every camera (camera1 overhead, camera2 front, camera3 wrist),
frames at   f_m = t_close - round(m * 0.25 s * 30 fps),  m = 0..15   (0 to 3.75 s before the commanded close).
A model "at horizon h" uses only frames with m*0.25 >= h, so any (horizon, history) choice is a slice of these arrays
and no input is ever later than the prediction time. Frames before the episode start are masked (valid=False).

Per frame: pad-to-square (black, centred) -> 224x224 bilinear antialias (same as the midterm) ->
  * DINOv2 ViT-B/14 (HF facebook/dinov2-base, frozen, eval, fp32 weights / fp16 autocast): [CLS ; mean patch] = 1536-D
  * ResNet-18 IMAGENET1K_V1 (as midterm): 512-D           (for the encoder ablation)
Joint data at the same 16 times: observation.state (6) and commanded action (6).

Outputs ~/grip/features_v2/: index.csv, dino_b14.npy (N,3,16,1536) f16, resnet18.npy (N,3,16,512) f16,
  state.npy / action.npy (N,16,6) f32, valid.npy (N,16) bool, frame_idx.npy (N,16) int, check.png, manifest.json
Usage: CUDA_VISIBLE_DEVICES=0 nice -n 10 python -I pipeline/features_v2.py [--limit N] [--procs 8]
"""
import argparse, glob, hashlib, json, os, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import grip_video as gv
from features import pad_resize

ROOT = Path.home() / "grip"; OUT = ROOT / "features_v2"
CAMS = ["camera1", "camera2", "camera3"]; M = 16; STEP_S = 0.25; FPS = 30
DINO = "facebook/dinov2-base"


def frame_table(a):
    off = np.round(np.arange(M) * STEP_S * FPS).astype(int)
    fi = a.t_close.values[:, None] - off[None, :]
    return fi, fi >= 0


def decode_episode(job):
    """Worker: decode + pad/resize all needed frames of one episode for all 3 cameras -> {row: (3,M,224,224,3) uint8}."""
    set_, ep, rows, fis = job
    want = sorted({int(f) for fr in fis for f in fr if f >= 0})
    out = {r: np.zeros((len(CAMS), M, 224, 224, 3), np.uint8) for r in rows}
    for c, cam in enumerate(CAMS):
        fr = gv.frames(set_, cam, int(ep), want)
        cache = {f: pad_resize(fr[f]) for f in want}
        for r, fl in zip(rows, fis):
            for m, f in enumerate(fl):
                if f >= 0: out[r][c, m] = cache[int(f)]
    return out


def _init_worker():
    os.nice(5); os.environ["OMP_NUM_THREADS"] = "1"
    import torch; torch.set_num_threads(1)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--procs", type=int, default=8)
    x = ap.parse_args()
    import torch, torchvision
    from transformers import AutoModel
    t_start = time.time(); OUT.mkdir(exist_ok=True)
    a = pd.read_csv(ROOT / "annotations/alkatt_attempts.csv")
    if x.limit: a = a.head(x.limit)
    n = len(a); fi, valid = frame_table(a)
    assert (fi <= a.t_close.values[:, None]).all()

    # ---- joints at the same frames
    state = np.zeros((n, M, 6), np.float32); action = np.zeros((n, M, 6), np.float32)
    for set_ in a.set.unique():
        files = sorted(glob.glob(str(ROOT / "datasets" / gv.DIRS[set_] / "data/chunk-*/*.parquet")))
        d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "observation.state"]) for f in files])
        eps = {e: g.sort_values("frame_index") for e, g in d.groupby("episode_index")}
        for i in np.where(a.set.values == set_)[0]:
            g = eps[a.episode_index[i]]; S = np.stack(g["observation.state"].values); A = np.stack(g.action.values)
            f = np.clip(fi[i], 0, None); state[i] = S[f]; action[i] = A[f]
    state[~valid] = 0; action[~valid] = 0

    # ---- encoders
    dev = "cuda"; assert torch.cuda.is_available()
    dino = AutoModel.from_pretrained(DINO).eval().to(dev)
    rw = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    rn = torchvision.models.resnet18(weights=rw); rn.fc = torch.nn.Identity(); rn = rn.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    F_d = np.zeros((n, len(CAMS), M, 1536), np.float16); F_r = np.zeros((n, len(CAMS), M, 512), np.float16)

    jobs = []
    for (set_, ep), g in a.groupby(["set", "episode_index"], sort=False):
        idx = g.index.tolist(); jobs.append((set_, int(ep), idx, [fi[i] for i in idx]))
    sample_imgs = {}; pick = set(np.random.default_rng(467).choice(n, min(6, n), replace=False).tolist())
    done = 0
    # spawn (not fork): the parent already holds a CUDA context, and forked workers that use torch deadlock
    with mp.get_context("spawn").Pool(x.procs, initializer=_init_worker) as pool, torch.no_grad():
        for res in pool.imap_unordered(decode_episode, jobs):
            for r, im in res.items():
                t = torch.from_numpy(im.reshape(-1, 224, 224, 3)).to(dev).permute(0, 3, 1, 2).float() / 255
                t = (t - mean) / std
                with torch.autocast("cuda", dtype=torch.float16):
                    h = dino(pixel_values=t).last_hidden_state
                    fd = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
                    fr = rn(t)
                F_d[r] = fd.float().cpu().numpy().reshape(len(CAMS), M, -1)
                F_r[r] = fr.float().cpu().numpy().reshape(len(CAMS), M, -1)
                if r in pick: sample_imgs[r] = im[:, [0, 8, 15]]
                done += 1
            if done % 100 < len(res): print(f"{done}/{n} attempts  {time.time() - t_start:.0f}s", flush=True)

    vmask = np.broadcast_to(valid[:, None, :, None], F_d.shape[:3] + (1,))
    assert np.isfinite(F_d.astype(np.float32)).all() and np.isfinite(F_r.astype(np.float32)).all()
    assert (np.abs(F_d.astype(np.float32)).sum(-1)[valid[:, None, :].repeat(3, 1)] > 0).all(), "empty features on a valid frame"
    a[["attempt_id", "set", "episode_index", "t_close", "group"]].to_csv(OUT / "index.csv", index=False)
    arrays = dict(dino_b14=F_d, resnet18=F_r, state=state, action=action, valid=valid, frame_idx=fi)
    for k, v in arrays.items(): np.save(OUT / f"{k}.npy", v)

    from PIL import Image, ImageDraw          # check sheet: rows = attempts, cols = 3 cams x (m=0, 8, 15)
    keys = list(sample_imgs)[:6]; sheet = Image.new("RGB", (9 * 114, len(keys) * 130), (30, 30, 30)); dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(keys):
        dr.text((4, i * 130 + 2), f"{a.attempt_id[r]}  cams 1/2/3 at -0s, -2s, -3.75s", fill=(220, 220, 220))
        for c in range(3):
            for j in range(3): sheet.paste(Image.fromarray(sample_imgs[r][c, j]).resize((112, 112)), ((c * 3 + j) * 114, i * 130 + 16))
    sheet.save(OUT / "check.png")
    import transformers
    man = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), n_attempts=n, cams=CAMS, frames=f"t_close - round(m*{STEP_S}*{FPS}), m=0..{M - 1}",
               preprocessing="pad-to-square -> 224 bilinear antialias -> ImageNet mean/std", dino=f"{DINO} [CLS; mean patch] fp16 autocast",
               resnet="torchvision resnet18 IMAGENET1K_V1 fc=Identity", valid_frames=int(valid.sum()),
               versions=dict(torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__),
               attempts_csv_sha256=sha(ROOT / "annotations/alkatt_attempts.csv"),
               arrays_sha256={k: sha(OUT / f"{k}.npy") for k in arrays}, seconds=round(time.time() - t_start, 1))
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print("DONE", {k: list(v.shape) for k, v in arrays.items()}, f"{man['seconds']}s", flush=True)


if __name__ == "__main__": main()
