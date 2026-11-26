"""GRIP-FINAL-2 §4/§8 features for every Alkatt attempt (label-independent, so it can run before labeling).

Per attempt (row order = annotations/alkatt_attempts.csv):
  image      camera2 frame at t0 -> pad to square (black, centered) -> resize 224 (bilinear, antialias)   [change D-cam]
             -> ImageNet mean/std -> frozen torchvision ResNet-18 IMAGENET1K_V1 -> 512-D pooled features
  state      observation.state (6-D) at t0
  actions    commanded action (6-D) over [t0, t_close + 0.3 s] (= act_end), linearly resampled to 24 steps
Enforced: image/state frame index == t0 (never > t0); actions never beyond act_end; all features finite.

Outputs in ~/grip/features/:
  attempts_index.csv   attempt_id, set, episode_index, t0, t_close, act_end (row order of every array)
  resnet18_t0.npy      (N, 512) float32
  img224_t0.npy        (N, 224, 224, 3) uint8   (the exact transformed input, for checks / re-extraction)
  state_t0.npy         (N, 6) float32
  action_win24.npy     (N, 24, 6) float32
  crop_check.png       10 random transformed inputs (seed 467) for the owner's crop check (§8)
  manifest.json        versions, weights sha256, protocol sha256, array sha256s, timings
Usage: CUDA_VISIBLE_DEVICES=0 nice -n 10 python -I pipeline/features.py [--limit N]
"""
import argparse, glob, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import grip_video as gv

ROOT = Path.home() / "grip"; OUT = ROOT / "features"
SETDIR = {k: ROOT / "datasets" / v for k, v in gv.DIRS.items()}
CAM = "camera2"; NSTEP = 24


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_joint(set_):
    files = sorted(glob.glob(str(SETDIR[set_] / "data/chunk-*/*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "observation.state"]) for f in files])
    d = d.sort_values(["episode_index", "frame_index"])
    out = {}
    for e, g in d.groupby("episode_index"):
        assert (g.frame_index.values == np.arange(len(g))).all(), (set_, e)
        out[int(e)] = (np.stack(g.action.values).astype(np.float64), np.stack(g["observation.state"].values).astype(np.float64))
    return out


def pad_resize(img, size=224):
    import torch, torch.nn.functional as F
    h, w, _ = img.shape; s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8); y, x = (s - h) // 2, (s - w) // 2
    canvas[y:y + h, x:x + w] = img
    t = torch.from_numpy(canvas).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); x = ap.parse_args()
    import torch, torchvision
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    OUT.mkdir(exist_ok=True); t_start = time.time()
    proto = json.loads((ROOT / "splits/protocol.json").read_text())
    assert proto["status"].startswith("frozen"), "protocol must be frozen first"
    a = pd.read_csv(ROOT / "annotations/alkatt_attempts.csv")
    if x.limit: a = a.head(x.limit)
    n = len(a)
    ok = a.window_truncated | (a.act_end - a.t_close == round(0.3 * 30))   # truncated (auto-excluded) may end at ep end
    assert ok.all() and (a.act_end <= a.t_close + 9).all() and (a.t0 <= a.t_close).all()

    # ---- joint features
    state = np.zeros((n, 6), np.float32); acts = np.zeros((n, NSTEP, 6), np.float32)
    for set_, g in a.groupby("set"):
        J = load_joint(set_)
        for i, r in g.iterrows():
            A, S = J[int(r.episode_index)]
            t0, ae = int(r.t0), int(r.act_end)
            assert ae < len(A), (r.attempt_id, ae, len(A))
            state[i] = S[t0]                                   # state frame index == t0
            pos = np.linspace(t0, ae, NSTEP); fr = np.arange(t0, ae + 1)
            acts[i] = np.stack([np.interp(pos, fr, A[t0:ae + 1, j]) for j in range(6)], 1)
    print(f"joint features done {time.time() - t_start:.0f}s", flush=True)

    # ---- images at t0 (decode grouped per episode)
    img = np.zeros((n, 224, 224, 3), np.uint8); used_idx = np.full(n, -1)
    done = 0
    for (set_, ep), g in a.groupby(["set", "episode_index"], sort=False):
        fr = gv.frames(set_, CAM, int(ep), g.t0.astype(int).tolist())
        for i, r in g.iterrows():
            f = fr[int(r.t0)]; assert f.shape == (480, 640, 3), f.shape
            img[i] = pad_resize(f); used_idx[i] = int(r.t0)
        done += len(g)
        if done % 200 < len(g): print(f"decoded {done}/{n}  {time.time() - t_start:.0f}s", flush=True)
    assert (used_idx == a.t0.values).all(), "image frame index must equal t0"

    # ---- ResNet-18 features
    wts = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    m = torchvision.models.resnet18(weights=wts); m.fc = torch.nn.Identity(); m.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m.to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    feats = np.zeros((n, 512), np.float32)
    with torch.no_grad():
        for s in range(0, n, 128):
            t = torch.from_numpy(img[s:s + 128]).to(dev).permute(0, 3, 1, 2).float() / 255
            feats[s:s + 128] = m((t - mean) / std).float().cpu().numpy()
    print(f"resnet done on {dev} {time.time() - t_start:.0f}s", flush=True)

    for nm, arr in [("resnet18_t0", feats), ("state_t0", state), ("action_win24", acts)]:
        assert np.isfinite(arr).all(), nm
    assert feats.std(0).max() > 0, "degenerate features"

    # ---- save
    a[["attempt_id", "set", "episode_index", "t0", "t_close", "act_end"]].to_csv(OUT / "attempts_index.csv", index=False)
    arrays = dict(resnet18_t0=feats, img224_t0=img, state_t0=state, action_win24=acts)
    for k, v in arrays.items(): np.save(OUT / f"{k}.npy", v)

    # crop check sheet: 10 random transformed inputs, seed 467 (2 rows x 5)
    from PIL import Image, ImageDraw
    pick = np.random.default_rng(467).choice(n, min(10, n), replace=False)
    sheet = Image.new("RGB", (5 * 230, 2 * 250), (30, 30, 30)); dr = ImageDraw.Draw(sheet)
    for k, i in enumerate(pick):
        X, Y = (k % 5) * 230 + 3, (k // 5) * 250 + 3
        sheet.paste(Image.fromarray(img[i]), (X, Y + 20)); dr.text((X, Y + 4), a.attempt_id[i], fill=(220, 220, 220))
    sheet.save(OUT / "crop_check.png")

    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / Path(wts.url).name
    man = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), n_attempts=n, camera=CAM,
               preprocessing="pad-to-square (black, centered) -> resize 224 bilinear antialias -> ImageNet mean/std (D-cam)",
               model="torchvision resnet18 IMAGENET1K_V1, fc=Identity, eval, 512-D", device=dev,
               weights_file=str(ckpt), weights_sha256=sha(ckpt) if ckpt.exists() else None,
               action_window="[t0, t_close+0.3s] linear resample to 24 steps", state="observation.state at t0",
               versions=dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__, pandas=pd.__version__),
               protocol_sha256=(ROOT / "splits/protocol.sha256").read_text().split()[0],
               attempts_csv_sha256=sha(ROOT / "annotations/alkatt_attempts.csv"),
               arrays_sha256={k: sha(OUT / f"{k}.npy") for k in arrays}, seconds=round(time.time() - t_start, 1),
               checks=["image/state index == t0", "actions within [t0, act_end]", "all finite", "non-degenerate"])
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print("DONE", json.dumps({k: list(v.shape) for k, v in arrays.items()}), f"{man['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
