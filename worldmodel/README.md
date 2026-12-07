# Part B: world model (Visionary SO-101), W0 feasibility

Spike only: nothing here is pre-registered or reported. Plan: `PLAN.md`. Running status: `STATUS.md`.

## Setup (server)
- Model: `~/ext/hf/so101-world-model-v1` (tokenizer + dynamics, context length 48 latent frames, 5 Hz).
- Env: `~/ext/visionary/.venv` with `jax[cuda13]==0.11.0`. Run with
  `CUDA_VISIBLE_DEVICES=<free gpu> XLA_PYTHON_CLIENT_PREALLOCATE=false nice`.

## Reproduce W0 (2026-12-07)
```
hardware/.venv-lr/bin/python -I worldmodel/clips.py --n 40 --ctx 16 --gen 32 --seed 1 --out worldmodel/cache/w0_clips_c16g32.npz
cd worldmodel && ~/ext/visionary/.venv/bin/python -I w0.py cache/w0_clips_c16g32.npz --out cache/w0_gpu_dw16   # --dec_window 16 default
~/ext/visionary/.venv/bin/python -I w0_summary.py cache/w0_gpu_dw16/summary.json
```
20 Alkatt closes (10 held / 10 not, seed 1; labels only used to balance the pick), top + side camera, context 16
frames ending at t_p = t_close - 0.5 s, imagined 10 / 16 / 32 frames (2 / 3.2 / 6.4 s) with the real actions
(converted to the model's joint convention, shift 0) and with zero actions. Outputs (git-ignored):
`worldmodel/cache/w0_gpu_dw16/` (grids, `videos/*.mp4` = real | with actions | zero actions). Summaries copied
to `results/wm/w0/`.

## Findings
1. **Tokenizer decoder breaks past ~16 frames.** Decoding 48 latents at once: reconstruction 31.9 / 27.9 / 22.1 dB
   for frames 0-15 / 16-31 / 32-47 (top cam); decoding in 16-frame windows: ~31.5 dB throughout. Encoding all at
   once costs only 1-2 dB, and the context latents (first 16) are identical either way. => always decode in
   16-frame windows (`--dec_window 16`, default). Recon over 20 clips: 28.0 -> 30.4 dB.
2. **PSNR rewards blur.** With sharp (windowed) decoding the rollout PSNR goes *down* (G=32: 21.5 -> 20.7 dB)
   although the frames are visibly better: the blurred decode was scoring wrong predictions higher. PSNR is not
   a usable quality metric for W3/W5; use a perceptual / feature metric (LPIPS, DINOv2 feature distance) and,
   above all, the downstream question (does the imagined future carry the outcome?).
3. **Zero-shot quality (windowed decode).** Real actions vs zero actions: +0.3 to +0.5 dB for the first 3 s,
   ~0 after 4 s; convert > zero in only 21/40 clip-cams. Visually: with zero actions the arm stays put (good);
   with real actions the arm moves roughly in the commanded direction but is re-rendered as a light/white arm
   (the corpus arms' look) and smears; the cube is not kept. => the gate "arm follows the actions, cube stays a
   cube" is **not met** on Alkatt.
4. **Cost.** Peak GPU memory 3.4 GB (fits 16 GB easily; could batch). Seconds per rollout (after compile):
   G10 2.0 s, G16 3.8 s, G32 11.5 s (gate ~10 s: met up to 16 frames). Compile 2-21 s per shape, once.

## Gate verdict
Memory pass, speed pass for <= 16 imagined frames, quality **fail** zero-shot. Together with the W0-lite corpus
check (grasp + lift imagined on the model's own data), this points to fine-tuning (W5) on Alkatt-like and our own
data as the main path, and to a non-PSNR quality metric.

# W1: data adapter (`data.py`, 2026-12-07)
```
hardware/.venv-lr/bin/python -m unittest discover -s worldmodel/tests -p "test_*.py"   # 16 tests incl. real Alkatt checks
hardware/.venv-lr/bin/python -I worldmodel/data.py coverage --ctx 16 --gen 10           # how many closes are usable
hardware/.venv-lr/bin/python -I worldmodel/data.py export   --ctx 16 --gen 10           # -> datasets/wm_alkatt/*.npz (ignored)
```
- Sample = fixed-cam context (top, side) at 5 Hz ending exactly at t_p = t_close - 0.5 s, resized 240x320 like
  the tokenizer (cv2 INTER_LINEAR); C+G actions with the Visionary alignment (frame k <- action at idx[k]-6),
  converted to the model's joint convention and q01/q99-normalised.
- Leak guard: no action after `t_close + act_end` (hard cap +15 frames = +0.5 s, PLAN 3.3); later steps are
  filled (`hold` = repeat the last allowed action, or `zero`); `act_real` marks real steps. With the default
  cutoff and G = 10, future frames 1-6 get real actions and 7-10 the filled one.
- Real future frames only under `eval_future` (C1 ceiling / video metrics), never a model input.
  `assert_causal` runs on every sample; labels are never read by the adapter.
- Coverage (ctx 16, G 10): 1,400 closes with folds, 1,397 usable (3 lack 3.2 s of context; all 1,400 with ctx 4).
  Converted actions: 0.2 % of entries outside q01/q99 (shoulder_pan, elbow; 173 closes, slightly).
- Open for W2: rule for the 3 short-context closes, the fill policy, act_end, G.
