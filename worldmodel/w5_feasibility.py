"""Part B W5 feasibility: can the Visionary SO-101 dynamics model (312M) be fine-tuned on one 16 GB RTX 5080?

Runs real training steps of the original objective (DynamicsModel.loss, shortcut forcing with EMA bootstrap rows,
Muon + Adam as in scripts/train_dynamics.py, EMA update) from the pretrained weights, on latents of real clips
(W0 spike clips, tokenizer-encoded; no labels, no evaluator: a memory/speed benchmark only). One config per
process so peak memory is clean.

  python w5_feasibility.py --bench            # runs the grid, one subprocess per config
  python w5_feasibility.py --one B L REMAT    # a single config (used by --bench)
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIS = Path.home() / "ext/visionary"


def one(B, L, remat, train_subset):
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(VIS)); sys.path.insert(0, str(VIS / "scripts"))
    import numpy as np, jax, jax.numpy as jnp
    from omegaconf import OmegaConf
    from w0_spike import HF, load, instantiate, Tokenizer, TokenizerPreprocessor
    from visionary.models.dreamer4.dynamics import DynamicsModel, normalize_latents
    from visionary.common.train_state import DynamicsTrainState
    import optax
    import train_dynamics as TD

    tcfg, tvars = load(HF / "tokenizer"); dcfg, dvars = load(HF / "dynamics")
    if remat != "none": dcfg.remat_policy = remat
    tok, dyn = instantiate(tcfg), instantiate(dcfg)
    pre = TokenizerPreprocessor.from_config(json.loads((HF / "tokenizer/preprocessor_config.json").read_text()))

    # real latents: W0 clips (48 frames), both cams; repeat to fill the batch
    z = np.load(HERE / "cache/w0_clips_c16g32.npz")
    enc = jax.jit(lambda v, p: tok.apply(v, {"video": p}, method=Tokenizer.encode))
    lats = []
    for k in sorted({k.split("/")[0] for k in z.files}, key=int)[: max(1, (B + 1) // 2)]:
        for c in (0, 1):
            p = pre.preprocess_video(z[f"{k}/frames"][c][:L])[None]
            lats.append(np.asarray(enc(tvars, jnp.asarray(p)))[0])
    lat = np.stack(lats[:B]); del tvars
    video = normalize_latents(jnp.asarray(lat), dyn.latent_mean, dyn.latent_std)
    batch = dict(video=video, actions=jnp.zeros((B, L, dyn.max_action_dim), jnp.float32),
                 embodiment_ids=jnp.zeros((B, L), jnp.int32), segment_ids=jnp.zeros((B, L), jnp.int32))

    cfg = OmegaConf.load(VIS / "scripts/config/so101_dynamics.yaml")
    cfg.total_steps = 1000
    tx = TD.build_optimizer(cfg)
    if train_subset != "all":                       # partial fine-tune: only the last N transformer layers + heads
        n = int(train_subset)
        flat = jax.tree_util.tree_flatten_with_path(dvars)[0]
        def trainable(path):
            s = "/".join(str(getattr(p, "key", p)) for p in path)
            if "transformer" not in s: return True
            for i in range(dcfg.num_layers - n, dcfg.num_layers):
                if f"_{i}/" in s or s.endswith(f"_{i}"): return True
            return False
        labels = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(dvars), ["train" if trainable(p) else "freeze" for p, _ in flat])
        tx = optax.multi_transform({"train": tx, "freeze": optax.set_to_zero()}, labels)
    state = DynamicsTrainState.create(apply_fn=dyn.apply, params=dvars, tx=tx)
    state = state.replace(ema_params=jax.tree_util.tree_map(jnp.copy, state.ema_params))   # own buffers (donation)
    del dvars
    bootstrap_rows = int(round(0.25 * B))
    step = jax.jit(lambda s, b, k, g: TD.train_step(s, b, k, g, bootstrap_rows, 0.999), donate_argnums=(0,))

    key = jax.random.key(0)
    t0 = time.time(); state, m = step(state, batch, key, jnp.int32(0)); jax.block_until_ready(m); t_compile = time.time() - t0
    ts = []
    for i in range(1, 6):
        t0 = time.time(); state, m = step(state, batch, key, jnp.int32(i)); jax.block_until_ready(m); ts.append(time.time() - t0)
    st = jax.devices()[0].memory_stats() or {}
    out = dict(B=B, L=L, remat=remat, train=train_subset, bootstrap_rows=bootstrap_rows, ok=True,
               peak_GB=round(st.get("peak_bytes_in_use", 0) / 2 ** 30, 2), compile_s=round(t_compile, 1),
               step_s=round(float(np.median(ts)), 3), frames_per_s=round(B * L / float(np.median(ts)), 1),
               loss=float(m.get("loss", m.get("flow_mse", np.nan))) if isinstance(m, dict) else None)
    print("RESULT " + json.dumps(out), flush=True)


def bench(a):
    grid = [(1, 48, "none", "all"), (1, 48, "nothing_saveable", "all"), (2, 48, "nothing_saveable", "all"),
            (4, 48, "nothing_saveable", "all"), (8, 48, "nothing_saveable", "all"), (12, 48, "nothing_saveable", "all"),
            (4, 48, "dots_with_no_batch_dims_saveable", "all"), (8, 48, "dots_with_no_batch_dims_saveable", "all"),
            (4, 48, "none", "4"), (8, 48, "nothing_saveable", "4")]
    res = []
    for B, L, remat, tr in grid:
        p = subprocess.run([sys.executable, "-I", __file__, "--one", str(B), str(L), remat, tr], capture_output=True, text=True,
                           env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false"))
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        r = json.loads(line[0][7:]) if line else dict(B=B, L=L, remat=remat, train=tr, ok=False,
                                                      err=("OOM" if "RESOURCE_EXHAUSTED" in p.stderr or "out of memory" in p.stderr.lower() else p.stderr.strip().splitlines()[-1][:200]))
        print(json.dumps(r), flush=True); res.append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", action="store_true"); ap.add_argument("--one", nargs=4)
    ap.add_argument("--out", default=str(HERE.parent / "results/wm/w5/feasibility.json"))
    a = ap.parse_args()
    if a.one: one(int(a.one[0]), int(a.one[1]), a.one[2], a.one[3])
    else: bench(a)
