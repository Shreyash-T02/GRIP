"""Part B W0 feasibility run (PLAN.md section 5) on GPU: Visionary zero-shot on Alkatt fixed-cam clips.

For each clip and fixed camera: tokenizer reconstruction, then imagined rollouts from C context frames with the
real (converted) actions and with zero actions, for several horizons G (frames at 5 Hz). Records PSNR per
future step, seconds per rollout (JIT compile measured separately), and peak GPU memory. Saves grids and
side-by-side videos (real | imagined with actions | imagined with zero actions).

Spike only: nothing here is pre-registered or reported. Labels are only used to pick a balanced set of clips.
Defaults come from the W0-lite sweep (STATUS.md): ctx 16, shift 0, 4 sampler steps.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import imageio.v2 as imageio
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))

from w0_spike import HF, load, psnr, to_wm_convention, instantiate, Tokenizer, TokenizerPreprocessor, \
    DynamicsModel, normalize_latents, denormalize_latents


def peak_mb():
    s = jax.devices()[0].memory_stats() or {}
    return round(s.get("peak_bytes_in_use", 0) / 2 ** 20)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clips"); ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=16); ap.add_argument("--gens", default="10,16,32")
    ap.add_argument("--sample_steps", type=int, default=4); ap.add_argument("--context_tau", type=float, default=0.9)
    ap.add_argument("--max_clips", type=int, default=20); ap.add_argument("--cams", default="0,1")
    ap.add_argument("--dec_window", type=int, default=16, help="decode latents in windows of N frames (0 = all at once)")
    ap.add_argument("--videos", type=int, default=20, help="write videos for the first N clips")
    a = ap.parse_args(); out = Path(a.out); (out / "videos").mkdir(parents=True, exist_ok=True)
    gens = sorted(map(int, a.gens.split(",")))
    print("devices", jax.devices(), flush=True)

    tcfg, tvars = load(HF / "tokenizer"); dcfg, dvars = load(HF / "dynamics")
    tok, dyn = instantiate(tcfg), instantiate(dcfg)
    pre = TokenizerPreprocessor.from_config(json.loads((HF / "tokenizer/preprocessor_config.json").read_text()))
    st = json.loads((HF / "normalizers/so101_action_stats.json").read_text())
    q01, q99 = np.array(st["q01"], np.float32), np.array(st["q99"], np.float32)
    assert a.ctx + gens[-1] <= dcfg.get("context_length", 48), "context + horizon exceeds the model context"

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
    def dec_w(v, z):                      # the decoder degrades past ~16 frames (W0 finding): decode in windows
        if a.dec_window <= 0: return dec(v, z)
        return jnp.concatenate([dec(v, z[:, i: i + a.dec_window]) for i in range(0, z.shape[1], a.dec_window)], 1)
    to8 = lambda x: np.clip(np.rint(np.asarray(x) * 255), 0, 255).astype(np.uint8)

    z = np.load(a.clips); ks = sorted({k.split("/")[0] for k in z.files}, key=int)
    by = {}
    for k in ks: by.setdefault(str(z[f"{k}/label"]), []).append(k)              # balanced: up to max_clips/2 per label
    ks = sorted(sum((v[: a.max_clips // 2] for v in by.values()), []), key=int)
    compile_s, rows = {}, []
    for n_clip, k in enumerate(ks):
        fr, C0 = z[f"{k}/frames"], int(z[f"{k}/n_ctx"]); acts = z[f"{k}/actions"]   # acts[0] = one step before frame 0
        d = C0 - a.ctx; fr, acts, C = fr[:, d:], acts[d:], a.ctx                    # keep the last ctx context frames
        aligned = acts[:-1]                                                          # shift 0: frame k gets action k-1
        act = {"convert": np.clip(2 * (to_wm_convention(aligned) - q01) / (q99 - q01) - 1, -1, 1), "zero": np.zeros_like(aligned)}
        aid, lab = str(z[f"{k}/attempt_id"]), str(z[f"{k}/label"])
        for c in map(int, a.cams.split(",")):
            cam = ["top", "side"][c]
            patches = pre.preprocess_video(fr[c])[None]
            gt = np.asarray(pre.patches_to_images(jnp.asarray(patches)))[0]
            t0 = time.time(); lat = enc(tvars, jnp.asarray(patches)); rec = to8(dec_w(tvars, lat)[0]); t_tok = time.time() - t0
            act_imgs = {}
            base = dict(attempt=aid, label=lab, cam=cam, ctx=C, steps=a.sample_steps, psnr_recon=round(float(psnr(rec, gt).mean()), 2))
            for G in gens:
                for name, v in act.items():
                    key = (G, name)
                    if key not in compile_s:                                            # first call per shape = compile
                        t0 = time.time(); roll(dvars, lat[:, : C + G], v[None, : C + G], C, jax.random.key(0)).block_until_ready()
                        compile_s[key] = round(time.time() - t0, 1)
                    t0 = time.time(); g = roll(dvars, lat[:, : C + G], v[None, : C + G], C, jax.random.key(0)).block_until_ready()
                    sec = time.time() - t0
                    g8 = to8(dec_w(tvars, g)[0]); p = psnr(g8[C:], gt[C: C + G])
                    rows.append(dict(base, G=G, variant=name, sec=round(sec, 2), psnr=round(float(p.mean()), 2),
                                     psnr_curve=[round(float(x), 2) for x in p]))
                    if G == gens[-1]: act_imgs[name] = g8
            print(json.dumps({kk: vv for kk, vv in rows[-1].items() if kk != "psnr_curve"}), "tok_s", round(t_tok, 1), "peak_MB", peak_mb(), flush=True)
            if n_clip < a.videos:                                                       # real | with actions | zero actions
                G = gens[-1]; T = C + G
                frames = [np.concatenate([gt[t], np.full((gt.shape[1], 4, 3), 255, np.uint8), act_imgs["convert"][t],
                                          np.full((gt.shape[1], 4, 3), 255, np.uint8), act_imgs["zero"][t]], 1) for t in range(T)]
                imageio.mimwrite(out / "videos" / f"{k:0>2}_{aid}_{cam}_{lab}.mp4", frames, fps=5, macro_block_size=1)
                cols = [C - 1, C + 2, C + 5, C + 10, C + 15, T - 1]                    # last context, +0.6, +1.2, +2.2, +3.2, +6.4 s
                grid = np.concatenate([np.concatenate([im[i] for i in cols], 1) for im in [gt, rec, act_imgs["convert"], act_imgs["zero"]]], 0)
                imageio.imwrite(out / f"grid_{k:0>2}_{cam}.jpg", grid, quality=85)
    json.dump(dict(rows=rows, compile_s={f"G{g}_{n}": s for (g, n), s in compile_s.items()}, peak_MB=peak_mb(),
                   device=str(jax.devices()[0]), ctx=a.ctx, dec_window=a.dec_window, gens=gens), open(out / "summary.json", "w"), indent=1)
    print("W0_DONE peak_MB", peak_mb(), flush=True)


if __name__ == "__main__":
    main()
