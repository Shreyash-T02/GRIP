"""Part B W5: fine-tune the Visionary SO-101 dynamics model on the external Alkatt video (splits/protocol_wm.json).

Data: worldmodel/w5_data.py records (act100S + smolU = train, act19 = validation). No internal episode, no label.
Objective/optimizer = the original training (DynamicsModel.loss shortcut forcing, 25 % EMA-bootstrap rows,
Muon + Adam with the warmup-stable-decay schedule of scripts/train_dynamics.py, EMA 0.999); episodes packed by
Visionary's own PackDynamicsEpisodes (frame k <- action k-1, segment ids at episode borders).

Validation on act19 only (checkpoint choice): EMA flow MSE on fixed packed batches, and the video metric of the
protocol: LPIPS (AlexNet) between imagined and real future frames for fixed clips (context 16, G 10, real actions,
decoder in 16-frame windows; "real" = tokenizer reconstruction of the real latents, so only dynamics error counts).
Step 0 = the zero-shot model (the gate baseline). Checkpoints = EMA weights in the HF layout (dynamics/config.json +
model.safetensors) so worldmodel/*.py load them like the original.

  python w5_finetune.py --out ~/ext/ckpt/w5/run1 [--smoke]
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIS = Path.home() / "ext/visionary"
sys.path[:0] = [str(HERE), str(VIS), str(VIS / "scripts")]


def load_records(root, split):
    m = json.load(open(Path(root) / "manifest.json"))
    recs = [r for r in m["records"] if r["split"] == split]
    out = []
    for r in recs:
        z = np.load(Path(root) / r["file"])
        out.append(dict(video=z["frames"], actions=z["actions"].astype(np.float32), prev_action=z["prev_action"].astype(np.float32),
                        embodiment_id=0, action_dim=6, meta=r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "grip/datasets/wm_ft")); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=48); ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--remat", default="nothing_saveable"); ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--val_clips", type=int, default=128); ap.add_argument("--val_batches", type=int, default=16)
    ap.add_argument("--boot_frac", type=float, default=0.25, help="fraction of rows with EMA-bootstrap targets (original: 0.25)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: a.steps, a.eval_every, a.val_clips, a.val_batches = 20, 10, 4, 2

    import jax, jax.numpy as jnp, optax
    from omegaconf import OmegaConf
    from flax.traverse_util import flatten_dict
    from safetensors.flax import save_file
    from w0_spike import HF, load, instantiate, Tokenizer, TokenizerPreprocessor
    from visionary.models.dreamer4.dynamics import DynamicsModel, normalize_latents, denormalize_latents
    from visionary.common.train_state import DynamicsTrainState
    from visionary.dataset import PackDynamicsEpisodes
    from visionary.lpips import LPIPS
    import train_dynamics as TD

    out = Path(a.out); (out / "dynamics").mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    def emit(**kw):
        kw["t"] = round(time.time() - T0, 1); print(json.dumps(kw), flush=True); log.write(json.dumps(kw) + "\n"); log.flush()
    T0 = time.time()

    tcfg, tvars = load(HF / "tokenizer"); dcfg, dvars = load(HF / "dynamics")
    dcfg_train = dcfg.copy(); dcfg_train.remat_policy = None if a.remat == "none" else a.remat
    tok, dyn, dyn_train = instantiate(tcfg), instantiate(dcfg), instantiate(dcfg_train)
    pre = TokenizerPreprocessor.from_config(json.loads((HF / "tokenizer/preprocessor_config.json").read_text()))
    mean, std = np.asarray(dcfg.latent_mean, np.float32), np.maximum(np.asarray(dcfg.latent_std, np.float32), 1e-8)
    json.dump(dict(vars(a), dynamics_config=OmegaConf.to_container(dcfg)), open(out / "args.json", "w"), indent=1)

    train, val = load_records(a.data, "train"), load_records(a.data, "val")
    assert train and val and all(r["meta"]["set"] in ("act100S", "smolU") for r in train) and all(r["meta"]["set"] == "act19" for r in val)
    emit(event="data", train_records=len(train), train_frames=int(sum(len(r["video"]) for r in train)),
         val_records=len(val), val_frames=int(sum(len(r["video"]) for r in val)))

    def stream(recs, rng, loop=True):
        while True:
            for i in rng.permutation(len(recs)) if loop else range(len(recs)):
                r = recs[i]; yield dict(r, video=r["video"].astype(np.float32))
            if not loop: return
    def norm(b): return dict(b, video=(np.asarray(b["video"], np.float32) - mean) / std)
    train_it = iter(PackDynamicsEpisodes(stream(train, np.random.default_rng(a.seed)), a.seq, a.batch, dyn.max_action_dim))
    val_batches = [norm(b) for _, b in zip(range(a.val_batches), PackDynamicsEpisodes(stream(val, None, loop=False), a.seq, a.batch, dyn.max_action_dim))]

    # fixed validation clips: deterministic windows of 26 frames from act19 records
    # act19 episodes split in two halves: "select" (checkpoint choice) and "gate" (the W5 gate test only)
    rng = np.random.default_rng(467); C, G = 16, 10
    eps = sorted({r["meta"]["episode"] for r in val}); half = {e: ("select" if i % 2 == 0 else "gate") for i, e in enumerate(eps)}
    long = [r for r in val if len(r["video"]) >= C + G]
    clips, seen = [], set()
    while len(clips) < a.val_clips:                       # several windows per record allowed, no duplicates
        j = int(rng.integers(len(long))); r = long[j]; s = int(rng.integers(0, len(r["video"]) - (C + G) + 1))
        if (j, s) in seen: continue
        seen.add((j, s))
        prev = np.concatenate([r["prev_action"][None], r["actions"][:-1]])          # frame k <- action k-1
        clips.append((r["video"][s: s + C + G].astype(np.float32), prev[s: s + C + G], r["meta"]["episode"], half[r["meta"]["episode"]]))
    emit(event="val_clips", n=len(clips), select=sum(c[3] == "select" for c in clips), gate=sum(c[3] == "gate" for c in clips))

    cfg = OmegaConf.load(VIS / "scripts/config/so101_dynamics.yaml")
    cfg.total_steps = a.steps; cfg.optimizer.peak_lr = a.lr
    state = DynamicsTrainState.create(apply_fn=dyn_train.apply, params=dvars, tx=TD.build_optimizer(cfg))
    state = state.replace(ema_params=jax.tree_util.tree_map(jnp.copy, state.ema_params))
    del dvars
    # data parallel over the visible GPUs (as scripts/train_dynamics.py): state replicated, batch split on axis 0
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    devs = jax.devices(); assert a.batch % len(devs) == 0, f"--batch {a.batch} not divisible by {len(devs)} GPUs"
    mesh = Mesh(np.array(devs), ("data",)); rep, bsh = NamedSharding(mesh, P()), NamedSharding(mesh, P("data"))
    state = jax.device_put(state, rep)
    val_batches = [jax.device_put(b, bsh) for b in val_batches]
    boot = int(round(a.boot_frac * a.batch))
    step_fn = jax.jit(lambda s, b, k, g: TD.train_step(s, b, k, g, boot, 0.999), donate_argnums=(0,),
                      in_shardings=(rep, bsh, rep, rep), out_shardings=(rep, rep))
    eval_fn = jax.jit(lambda s, b, k, i: TD.eval_step(s, b, k, i), in_shardings=(rep, bsh, rep, rep), out_shardings=rep)
    emit(event="setup", devices=[str(d) for d in devs], batch=a.batch, per_device=a.batch // len(devs), bootstrap_rows=boot,
         seq=a.seq, remat=a.remat, lr=a.lr, steps=a.steps)

    dec = jax.jit(lambda v, z: pre.patches_to_images(tok.apply(v, z, method=Tokenizer.decode)).astype(jnp.float32))
    def decw(z): return jnp.concatenate([dec(tvars, z[:, i: i + 16]) for i in range(0, z.shape[1], 16)], 1)
    def roll(params, lat, acts, key):
        video = normalize_latents(lat, dyn.latent_mean, dyn.latent_std)
        acts = jnp.pad(acts, ((0, 0), (0, 0), (0, dyn.max_action_dim - acts.shape[-1])))
        primed = jnp.zeros_like(video).at[:, :C].set(video[:, :C])
        k1, k2 = jax.random.split(key)
        gen, _ = dyn.apply(params, primed, acts, jnp.zeros(video.shape[:2], jnp.int32), jax.random.normal(k1, video.shape),
                           jax.random.normal(k2, (1, G, *video.shape[2:])), C, context_tau=0.9, sample_steps=4,
                           method=DynamicsModel.generate_rollout)
        return denormalize_latents(gen, dyn.latent_mean, dyn.latent_std)
    roll = jax.jit(roll)
    lp = LPIPS("alexnet")                     # AlexNet LPIPS takes images in [-1, 1]; the decoder gives [0, 1]
    lpips = jax.jit(lambda x, y: lp(2 * x - 1, 2 * y - 1).reshape(-1))     # (as Visionary scripts/train_tokenizer.py)

    def validate(step):
        key = jax.random.key(1234); mse = []
        for i, b in enumerate(val_batches):
            m = eval_fn(state, b, key, jnp.int32(i)); mse.append(float(m["ema_flow_mse"]))
        curves = []
        for j, (lat, act, _, _) in enumerate(clips):
            g = roll(state.ema_params, jnp.asarray(lat[None]), jnp.asarray(act[None]), jax.random.key(j))
            real, fake = decw(jnp.asarray(lat[None]))[0, C:], decw(g)[0, C:]
            curves.append(np.asarray(lpips(real, fake)))
        curves = np.array(curves); sel = np.array([c[3] == "select" for c in clips])
        per_clip[step] = curves.mean(1)
        return dict(event="val", step=step, ema_flow_mse=round(float(np.mean(mse)), 5), lpips=round(float(curves[sel].mean()), 4),
                    lpips_gate_half=round(float(curves[~sel].mean()), 4), lpips_curve=[round(float(x), 4) for x in curves[sel].mean(0)])

    def gate_test(step_best, n_boot=2000):
        """Paired cluster bootstrap over act19 'gate' episodes: mean LPIPS(fine-tuned best) - LPIPS(zero-shot)."""
        g = np.array([c[3] == "gate" for c in clips]); ep = np.array([c[2] for c in clips])[g]
        d = (per_clip[step_best] - per_clip[0])[g]; ue = np.unique(ep); r = np.random.default_rng(4672); bs = []
        for _ in range(n_boot):
            pick = r.choice(ue, len(ue)); bs.append(np.concatenate([d[ep == e] for e in pick]).mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(diff=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], n_clips=int(g.sum()), n_episodes=len(ue), passed=bool(hi < 0))
    per_clip = {}

    def save(tag):
        flat = {"/".join(k): np.asarray(v) for k, v in flatten_dict(jax.device_get(state.ema_params), sep=None).items()}
        d = out / tag / "dynamics"; d.mkdir(parents=True, exist_ok=True)
        save_file(flat, str(d / "model.safetensors")); shutil.copy(HF / "dynamics/config.json", d / "config.json")

    best = validate(0); emit(**best, note="zero-shot baseline")
    best_lp, best_step = None, None
    key = jax.random.key(a.seed); t_last = time.time()
    for step in range(1, a.steps + 1):
        b = jax.device_put(norm(next(train_it)), bsh)
        state, m = step_fn(state, b, key, jnp.int32(step))
        if step == 1 or step % 50 == 0 or step == a.steps:
            st = [d.memory_stats() or {} for d in devs]
            emit(event="train", step=step, peak_GB=[round(x.get("peak_bytes_in_use", 0) / 2 ** 30, 2) for x in st], loss=round(float(m.get("loss", np.nan)), 5) if "loss" in m else None,
                 flow_mse=round(float(m["flow_mse"]), 5), sec_per_step=round((time.time() - t_last) / (1 if step == 1 else 50), 3)); t_last = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            v = validate(step); emit(**v)
            save("latest")
            if best_lp is None or v["lpips"] < best_lp:
                best_lp, best_step = v["lpips"], step; save("best"); emit(event="best", step=step, lpips=v["lpips"])
    gate = gate_test(best_step)
    np.savez(out / "per_clip_lpips.npz", steps=np.array(sorted(per_clip)), lpips=np.array([per_clip[k] for k in sorted(per_clip)]),
             episode=np.array([c[2] for c in clips]), half=np.array([c[3] for c in clips]))
    emit(event="done", zero_shot_lpips_select=best["lpips"], best_step=best_step, best_lpips_select=best_lp, gate=gate)


if __name__ == "__main__":
    main()
