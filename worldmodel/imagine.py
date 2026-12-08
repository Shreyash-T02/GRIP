"""Part B W3: imagine the future of each close with the world model (splits/protocol_wm.json).

Per close: worldmodel/data.py sample (top + side, ctx 16 frames ending at t_p, actions capped at t_close + 0.5 s
then held), tokenizer-encode the context, roll the dynamics model forward G = 10 frames (4 sampler steps,
context_tau 0.9, as W0), decode the imagined latents in 16-frame windows, save the imagined frames as uint8.
K samples per close (seeds 0..K-1; noise per sample/camera/close from fold_in, so reruns are identical).

Conditions (they change only the actions that condition the imagined frames, actions[ctx:]):
  real     the close's own actions (main)
  zero     zeros (C2)
  shuffle  actions[ctx:] of another close of the same fold (C2b; fixed derangement, seed 467)
Short-context closes (protocol: >= 4 frames) use the longest context available.

No label and no real future frame is read here. Internal closes need this script registered (worldmodel/guard.py).

  python imagine.py --wm zs --cond real [--closes CSV] [--shard 0/2] [--limit N]
  python imagine.py --wm ft --ckpt ~/ext/ckpt/w5/run1/best/dynamics --cond real
Output: cache/imag/<wm>_<cond>/<attempt_id>.npz  frames (K, 2, G, 240, 320, 3) uint8, ctx, actions, seeds, sec
"""
import argparse, json, sys, time, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import guard  # noqa: E402

G, CTX, MIN_CTX, CAMS = 10, 16, 4, ("top", "side")
SHUFFLE_SEED = 467
EXTERNAL_DIRS = {"act100S": "act100S@c2482fc1", "smolU": "smolU@178b7179", "act19": "act19@abc2d80a"}


class NoFrames:
    """Wraps a source so data.build computes only the actions (for shuffle donors)."""
    def __init__(self, src): self.src = src
    def n_frames(self): return self.src.n_frames()
    def actions(self, idx): return self.src.actions(idx)
    def frames(self, cam, idx): return np.zeros((len(idx), *D.SIZE, 3), np.uint8)


def choose_ctx(src, t_close):
    n = src.n_frames()
    for c in range(CTX, MIN_CTX - 1, -1):
        if D.timing(t_close, c, G).act_idx[0] >= 0: return c
    raise D.NotEnoughData(f"fewer than {MIN_CTX} context frames (n={n})")


def load_closes(path):
    import pandas as pd
    if path is None:
        d = D.alkatt_closes()
    else:
        d = pd.read_csv(path)
        if "fold" not in d: d["fold"] = 0
        import grip_video as gv
        gv.DIRS.update(EXTERNAL_DIRS)                 # pinned external sets (as worldmodel/w5_data.py)
    return d[["attempt_id", "set", "episode_index", "t_close", "fold"]].reset_index(drop=True)


def donors(d):
    """Fixed derangement within each fold: close i gets the future actions of close donor[i] != i."""
    rng = np.random.default_rng(SHUFFLE_SEED); out = np.arange(len(d))
    for f in sorted(d.fold.unique()):
        ix = np.where(d.fold.values == f)[0]
        if len(ix) < 2: continue
        p = rng.permutation(ix); out[p] = np.roll(p, 1)
        assert (out[ix] != ix).all()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", choices=["zs", "ft"], required=True); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cond", choices=["real", "zero", "shuffle"], required=True)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--closes", default=None)
    ap.add_argument("--out", default=str(HERE / "cache/imag")); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--rows", type=int, default=8, help="rollout batch rows")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "pipeline"))
    d = load_closes(a.closes)
    guard.require_registered(set(d.set), __file__, HERE / "data.py")
    import jax, jax.numpy as jnp
    from w0_spike import HF, load, instantiate, Tokenizer, TokenizerPreprocessor, DynamicsModel, normalize_latents, denormalize_latents

    ck = Path(a.ckpt).expanduser() if a.ckpt else HF / "dynamics"
    if a.wm == "ft": assert a.ckpt and ck != HF / "dynamics", "--wm ft needs the fine-tuned --ckpt"
    tcfg, tvars = load(HF / "tokenizer"); dcfg, dvars = load(ck)
    tok, dyn = instantiate(tcfg), instantiate(dcfg)
    pre = TokenizerPreprocessor.from_config(json.loads((HF / "tokenizer/preprocessor_config.json").read_text()))
    stats = D.action_stats()
    enc = jax.jit(lambda p: tok.apply(tvars, {"video": p}, method=Tokenizer.encode))
    dec = jax.jit(lambda z: pre.patches_to_images(tok.apply(tvars, z, method=Tokenizer.decode)).astype(jnp.float32))

    def roll(params, lat, acts, keys, C):
        video = normalize_latents(lat, dyn.latent_mean, dyn.latent_std)
        acts = jnp.pad(acts, ((0, 0), (0, 0), (0, dyn.max_action_dim - acts.shape[-1])))
        primed = jnp.zeros_like(video).at[:, :C].set(video[:, :C])
        k1 = jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, 1), video.shape[1:]))(keys)
        k2 = jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, 2), (video.shape[1] - C, *video.shape[2:])))(keys)
        gen, _ = dyn.apply(params, primed, acts, jnp.zeros(video.shape[:2], jnp.int32), k1, k2, C, context_tau=0.9,
                           sample_steps=4, method=DynamicsModel.generate_rollout)
        return denormalize_latents(gen, dyn.latent_mean, dyn.latent_std)
    roll = jax.jit(roll, static_argnums=(4,))

    def encode(fr):                                   # (C, 240, 320, 3) uint8, C <= 16 -> (C, N, Dl)
        p = pre.preprocess_video(fr); C = len(p)
        w = np.zeros((1, 16, *p.shape[1:]), p.dtype); w[0, :C] = p
        return np.asarray(enc(jnp.asarray(w)))[0, :C]

    def decode_future(z, C):                          # (B, C+G, N, Dl) -> (B, G, 240, 320, 3) uint8, 16-frame windows
        out = []
        for b in range(len(z)):
            x = jnp.concatenate([dec(z[b: b + 1, i: i + 16]) for i in range(0, z.shape[1], 16)], 1)[0, C:]
            out.append(np.clip(np.rint(np.asarray(x) * 255), 0, 255).astype(np.uint8))
        return np.stack(out)

    i_sh, n_sh = map(int, a.shard.split("/"))
    don = donors(d) if a.cond == "shuffle" else None
    rows = range(len(d)) if not a.limit else range(min(a.limit, len(d)))
    outdir = Path(a.out) / f"{a.wm}_{a.cond}"; outdir.mkdir(parents=True, exist_ok=True)
    log = open(outdir / f"log_shard{i_sh}.jsonl", "a")
    print(json.dumps(dict(event="setup", wm=a.wm, ckpt=str(ck), cond=a.cond, K=a.K, closes=len(d), shard=a.shard,
                          devices=[str(x) for x in jax.devices()])), flush=True)
    for i in rows:
        if i % n_sh != i_sh: continue
        r = d.iloc[i]; f = outdir / f"{r.attempt_id}.npz"
        if f.exists(): continue
        t0 = time.time()
        src = D.AlkattSource(r.set, int(r.episode_index)); C = choose_ctx(src, r.t_close)
        s = D.build(src, r.t_close, cams=CAMS, ctx=C, gen=G, stats=stats, meta=dict(attempt_id=r.attempt_id))
        acts = s["actions"].copy()
        if a.cond == "zero": acts[C:] = 0.0
        elif a.cond == "shuffle":
            q = d.iloc[don[i]]; qs = NoFrames(D.AlkattSource(q.set, int(q.episode_index)))
            qa = D.build(qs, q.t_close, cams=CAMS, ctx=choose_ctx(qs, q.t_close), gen=G, stats=stats)["actions"]
            acts[C:] = qa[-G:]
        lat = np.stack([encode(s["frames"][c]) for c in range(len(CAMS))])          # (2, C, N, Dl)
        full = np.zeros((len(CAMS), C + G, *lat.shape[2:]), np.float32); full[:, :C] = lat
        tag = zlib.crc32(r.attempt_id.encode())
        jobs = [(k, c) for k in range(a.K) for c in range(len(CAMS))]
        frames = np.zeros((a.K, len(CAMS), G, *D.SIZE, 3), np.uint8)
        t1 = time.time()
        for b in range(0, len(jobs), a.rows):
            jb = jobs[b: b + a.rows]
            keys = jnp.stack([jax.random.fold_in(jax.random.fold_in(jax.random.key(k), tag), c) for k, c in jb])
            z = roll(dvars, jnp.asarray(full[[c for _, c in jb]]), jnp.asarray(np.repeat(acts[None], len(jb), 0)), keys, C)
            for (k, c), fr in zip(jb, decode_future(z, C)): frames[k, c] = fr
        sec = time.time() - t1
        np.savez(f, frames=frames, ctx=C, actions=acts, act_real=s["act_real"], seeds=np.arange(a.K), cams=np.array(CAMS),
                 donor=(d.iloc[don[i]].attempt_id if don is not None else ""), wm=a.wm, ckpt=str(ck), cond=a.cond)
        rec = dict(attempt_id=r.attempt_id, ctx=C, sec_wm=round(sec, 2), sec_total=round(time.time() - t0, 2))
        log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
    print("IMAGINE_DONE", a.wm, a.cond, a.shard, flush=True)


if __name__ == "__main__":
    main()
