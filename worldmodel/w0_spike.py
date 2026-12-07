"""W0 feasibility spike for Part B (worldmodel/PLAN.md): Visionary on Alkatt closes. Runs in Visionary's own env.

  JAX_PLATFORMS=cpu nice ~/ext/visionary/.venv/bin/python -I worldmodel/w0_spike.py worldmodel/cache/w0_clips.npz \
      --out worldmodel/cache/w0            # CPU works (slow); on GPU drop JAX_PLATFORMS

Per clip and fixed camera: (1) tokenizer reconstruction of all 14 frames (PSNR vs the 240x320 resize);
(2) dynamics rollout of the 10 future frames from the 4 context frames under three action variants:
  real   = the recorded actions, normalised with the world model's q01/q99 stats (clipped to [-1, 1]);
  zero   = all-zero normalised actions (the 'does it use the actions' probe of Visionary's own eval script);
  convert = recorded actions converted to the world model's joint convention, then normalised. Its SO-101
           corpus (MolmoAct2) uses the pre-LeRobot-PR-#777 convention; Alkatt and our robot use LeRobot >= 0.5.
           Visionary docs/molmoact2_findings.md: new = old with lift -> -(lift - 90), elbow -> elbow - 90, so
           old lift = 90 - new lift, old elbow = new elbow + 90.
PSNR of each rollout vs the real future frames, and an image grid. No labels are used: this is a qualitative /
sanity spike, not an experiment (nothing here is pre-registered or reported as a result).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from flax.core import freeze
from flax.traverse_util import unflatten_dict
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.flax import load_file

sys.path.insert(0, str(Path.home() / "ext/visionary"))
from visionary.models.dreamer4.tokenizer_preprocessor import TokenizerPreprocessor  # noqa: E402
from visionary.models.dreamer4.tokenizer import Tokenizer  # noqa: E402
from visionary.models.dreamer4.dynamics import DynamicsModel, normalize_latents, denormalize_latents  # noqa: E402

HF = Path.home() / "ext/hf/so101-world-model-v1"


def to_wm_convention(a):
    """LeRobot >= 0.5 joint degrees -> the pre-PR-#777 convention of the world model's training corpus."""
    a = np.array(a, np.float32, copy=True); a[..., 1] = 90.0 - a[..., 1]; a[..., 2] = a[..., 2] + 90.0
    return a


def load(d):
    cfg = OmegaConf.create(json.loads((d / "config.json").read_text()))
    flat = load_file(str(d / "model.safetensors"))
    return cfg, freeze(unflatten_dict({tuple(k.split("/")): v for k, v in flat.items()}))


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2, axis=(-3, -2, -1))
    return 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-6))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clips"); ap.add_argument("--out", required=True)
    ap.add_argument("--sample_steps", type=int, default=4); ap.add_argument("--context_tau", type=float, default=0.9)
    ap.add_argument("--max_clips", type=int, default=99); ap.add_argument("--cams", default="0,1")
    ap.add_argument("--ctx", type=int, default=0, help="use only the last N context frames of each clip (0 = all)")
    ap.add_argument("--shift", type=int, default=0, help="action alignment: 0 = frame k gets action k-1 (Visionary), +1 = action k, -1 = action k-2")
    ap.add_argument("--variants", default="real,zero,convert")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("devices", jax.devices(), flush=True)

    tcfg, tvars = load(HF / "tokenizer"); dcfg, dvars = load(HF / "dynamics")
    tok, dyn = instantiate(tcfg), instantiate(dcfg)
    pre = TokenizerPreprocessor.from_config(json.loads((HF / "tokenizer/preprocessor_config.json").read_text()))
    st = json.loads((HF / "normalizers/so101_action_stats.json").read_text())
    q01, q99 = np.array(st["q01"], np.float32), np.array(st["q99"], np.float32)

    enc = jax.jit(lambda v, p: tok.apply(v, {"video": p}, method=Tokenizer.encode))
    dec = jax.jit(lambda v, z: pre.patches_to_images(tok.apply(v, z, method=Tokenizer.decode)).astype(jnp.float32))

    def roll(params, latents, actions, C, key):
        video = normalize_latents(latents, dyn.latent_mean, dyn.latent_std)
        acts = jnp.pad(jnp.asarray(actions, jnp.float32), ((0, 0), (0, 0), (0, dyn.max_action_dim - actions.shape[-1])))
        emb = jnp.zeros(video.shape[:2], jnp.int32)
        primed = jnp.zeros_like(video).at[:, :C].set(video[:, :C])
        k1, k2 = jax.random.split(key)
        G = video.shape[1] - C
        gen, _ = dyn.apply(params, primed, acts, emb, jax.random.normal(k1, video.shape), jax.random.normal(k2, (1, G, *video.shape[2:])),
                           C, context_tau=a.context_tau, sample_steps=a.sample_steps, method=DynamicsModel.generate_rollout)
        return denormalize_latents(gen, dyn.latent_mean, dyn.latent_std)
    roll = jax.jit(roll, static_argnums=(3,))

    z = np.load(a.clips); ks = sorted({k.split("/")[0] for k in z.files}, key=int)[: a.max_clips]
    rows, summary = [], []
    for k in ks:
        fr, C = z[f"{k}/frames"], int(z[f"{k}/n_ctx"]); acts = z[f"{k}/actions"]   # acts[0] = one step before frame 0
        if a.ctx and a.ctx < C:                                        # drop the oldest context frames
            d = C - a.ctx; fr, acts, C = fr[:, d:], acts[d:], a.ctx
        aligned = {0: acts[:-1], 1: acts[1:], -1: np.concatenate([acts[:1], acts[:-2]])}[a.shift]
        variants = {"real": np.clip(2 * (aligned - q01) / (q99 - q01) - 1, -1, 1),
                    "zero": np.zeros_like(aligned),
                    "convert": np.clip(2 * (to_wm_convention(aligned) - q01) / (q99 - q01) - 1, -1, 1)}
        variants = {n: variants[n] for n in a.variants.split(",")}
        clipped = float(np.mean(np.abs(2 * (aligned - q01) / (q99 - q01) - 1) > 1))
        clipped_conv = float(np.mean(np.abs(2 * (to_wm_convention(aligned) - q01) / (q99 - q01) - 1) > 1))
        for c in map(int, a.cams.split(",")):
            patches = pre.preprocess_video(fr[c])[None]                 # (1, T, P, D)
            gt = np.asarray(pre.patches_to_images(jnp.asarray(patches)))[0]       # 240x320 uint8 reference
            t0 = time.time(); lat = enc(tvars, jnp.asarray(patches)); rec = np.asarray(dec(tvars, lat))[0]
            rec8 = np.clip(np.rint(rec * 255), 0, 255).astype(np.uint8); t_tok = time.time() - t0
            res = dict(ctx=C, shift=a.shift, steps=a.sample_steps, attempt=str(z[f"{k}/attempt_id"]), label=str(z[f"{k}/label"]), cam=["top", "side"][c],
                       frac_clipped_raw=round(clipped, 3), frac_clipped_convert=round(clipped_conv, 3), psnr_recon=float(psnr(rec8, gt).mean()), sec_tok=round(t_tok, 1))
            gens = {}
            for name, v in variants.items():
                t0 = time.time(); g = roll(dvars, lat, v[None], C, jax.random.key(0))
                g8 = np.clip(np.rint(np.asarray(dec(tvars, g))[0] * 255), 0, 255).astype(np.uint8)
                gens[name] = g8; p = psnr(g8[C:], gt[C:])
                res[f"psnr_{name}"] = float(p.mean()); res[f"psnr_{name}_last"] = float(p[-1]); res[f"sec_{name}"] = round(time.time() - t0, 1)
            print(json.dumps(res), flush=True); summary.append(res)
            cols = [0, C - 1, C + 1, C + 4, C + 7, len(gt) - 1]           # last context, +0.4 s, +1.0 s, +1.6 s, +2.0 s
            grid = np.concatenate([np.concatenate([im[i] for i in cols], 1) for im in [gt, rec8, *gens.values()]], 0)
            rows.append((f"{k}_{c}", grid))
    from PIL import Image
    for name, g in rows: Image.fromarray(g).save(out / f"grid_{name}.jpg", quality=85)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
