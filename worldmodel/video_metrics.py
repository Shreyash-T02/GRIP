"""Part B W3 secondary: LPIPS (AlexNet, inputs in [-1, 1]) of imagined vs real future frames, per future step.

Evaluation only: reads cache/imag/<run>/<id>.npz and cache/real_future/<id>.npy (written by wm_features.py real).
Closes whose episode ends before the last future frame have no real future and are skipped.
  python video_metrics.py --run zs_real [--closes CSV] [--cache DIR]
Output: <cache>/feat/lpips_<run>.npz  attempt_id (N,), lpips (N, K, 2, G) (NaN where no real future)
"""
import argparse, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "pipeline"))
import guard  # noqa: E402
from imagine import load_closes, G  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--closes", default=None)
    ap.add_argument("--cache", default=str(HERE / "cache")); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); cache = Path(a.cache)
    d = load_closes(a.closes)
    if a.limit: d = d.head(a.limit)
    guard.require_registered(set(d.set), __file__, HERE / "imagine.py")
    import jax, jax.numpy as jnp
    sys.path.insert(0, str(Path.home() / "ext/visionary"))
    from visionary.lpips import LPIPS
    lp = LPIPS("alexnet")
    f = jax.jit(lambda x, y: lp(x / 127.5 - 1, y / 127.5 - 1).reshape(-1))
    out = None
    for i, r in enumerate(d.itertuples()):
        im = np.load(cache / "imag" / a.run / f"{r.attempt_id}.npz")["frames"]          # (K, 2, G, H, W, 3)
        if out is None: out = np.full((len(d), *im.shape[:3]), np.nan, np.float32)
        rf = cache / "real_future" / f"{r.attempt_id}.npy"
        if not rf.exists(): continue
        real = np.broadcast_to(np.load(rf)[None], im.shape).reshape(-1, *im.shape[-3:])
        out[i] = np.asarray(f(jnp.asarray(real, jnp.float32), jnp.asarray(im.reshape(-1, *im.shape[-3:]), jnp.float32))).reshape(im.shape[:3])
    (cache / "feat").mkdir(parents=True, exist_ok=True)
    np.savez(cache / "feat" / f"lpips_{a.run}.npz", attempt_id=d.attempt_id.values.astype(str), lpips=out)
    print("LPIPS_DONE", a.run, "mean", np.nanmean(out).round(4), "per step", np.nanmean(out, (0, 1, 2)).round(3))


if __name__ == "__main__":
    main()
