# Part B status (resumed 2026-12-07 on GPU)

## Done (CPU only, nothing pre-registered, nothing reported)
- W0-lite spike: `clips.py` (Alkatt closes -> 5 Hz fixed-cam clips), `w0_spike.py` (tokenizer recon + rollouts).
  Results: `worldmodel/cache/w0/` (4 Alkatt clips x top/side; real / zero / converted actions).
  - Recon 31-32 dB. Rollouts break up after ~1 s; the grasp/lift is not imagined.
  - Joint-convention conversion (`lift_old = 90 - lift`, `elbow_old = elbow + 90`) removes the clipping and helps
    the top view (23.3 vs 21.4 dB).
- Check 1, their own corpus (`corpus_clips.py`, 4 episodes of `jonhpark/so101_pick_place`, front cam, downloaded to
  `~/ext/hf/corpus_probe/`): results in `worldmodel/cache/w0s/corpus/`.
  - Recon 30 dB; real-action rollouts 24.1 dB vs zero 22.1 dB (+4.7 dB at +2 s).
  - The grasp and lift ARE imagined.
  - => the pipeline is right; Alkatt is out of distribution => fine-tuning (W5) is the main path.
- Checks 2-3 sweep (`w0_sweep.sh`): done for c4 with shift -1/0/+1 and for c8 (`worldmodel/cache/w0s/`).
  Interrupted: c16 (3/8 lines in `sweep_partial.log`) and c8 with 16 sampler steps.

## 2026-12-07: GPU back, sweep finished
- CUDA works after the reboot. `~/ext/visionary/.venv` had CPU-only jaxlib; added `jax[cuda13]==0.11.0` (uv).
  Run with `CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false`. ~2 s per rollout (CPU took minutes).
- Reran c16 (convert,zero) and c8 with 16 sampler steps (log `logs/wm/sweep_gpu.log`). Mean PSNR over 4 clips x 2 cams:

  | setting | convert | convert last | zero | top | side |
  |---|---|---|---|---|---|
  | c4 shift -1 | 21.19 | 18.46 | - | 22.41 | 19.97 |
  | c4 shift 0  | 21.61 | 18.36 | - | 23.28 | 19.93 |
  | c4 shift +1 | 20.90 | 18.05 | - | 22.57 | 19.23 |
  | c8          | 22.09 | 18.89 | 20.96 | 23.40 | 20.77 |
  | c8, 16 steps| 22.15 | 18.95 | - | 23.38 | 20.93 |
  | c16         | 22.60 | 20.11 | 21.05 | 23.60 | 21.60 |

- Takeaways: shift 0 (Visionary convention) is right; longer context helps (c16 best); 16 sampler steps add
  nothing over 4. Real actions beat zero by ~1.5 dB (~2 dB on the last frame). Qualitatively unchanged: on
  Alkatt the arm still dissolves after ~1 s (grid rows: real / recon / convert / zero). Only n=4 clips, spike only.
- Defaults for W0: ctx 16, shift 0, 4 steps.

## 2026-12-07: W0 done (see README.md)
- `w0.py` (+ `w0_summary.py`): 20 closes x 2 cams, ctx 16, G 10/16/32, convert vs zero; results/wm/w0/.
- Decoder breaks past 16 frames -> decode in 16-frame windows (default). PSNR rewards blur, so it is not usable
  as the quality metric. Zero-shot gate: memory 3.4 GB pass, 3.8 s (G16) / 11.5 s (G32) per rollout, quality FAIL
  (arm re-rendered light/white and smeared, cube lost; actions only +0.3-0.5 dB over zero for 3 s).

## 2026-12-07: W1 done (owner chose: W1 -> W2 prereg -> W5 fine-tune before zero-shot W3)
- `worldmodel/data.py` + `worldmodel/tests/test_data.py` (16 tests pass, incl. real Alkatt spot checks). See README W1.

## 2026-12-07: W2 registered (`splits/protocol_wm.json`)
Owner decisions: W5 fine-tune on external Alkatt video only (act100S + smolU, act19 = validation, no labels, no
Megamix); primary M3 vs M4 (AUROC, paired cluster bootstrap); K = 4; ctx 16, G 10, cutoff t_close + 0.5 s, hold.

## Resume here (W0, W1, W2 done)
Next: W5 feasibility (fine-tune memory/speed on 16 GB, full vs partial/LoRA) -> amendment with method + script
hashes -> fine-tune -> act19 LPIPS gate. Then the imagination + evaluator scripts (amendment with hashes) -> W3.
Previous notes:
Next: W2 pre-registration `splits/protocol_wm.json` (draft -> owner approves -> commit before any W3/W5 run).
Must fix: ctx (16), G (10), act_end (+15) + fill (hold), the 3 short-context closes, fine-tune data rule
(W5 trains only on each fold's training closes, never test), metrics (no PSNR as quality metric), K samples.
Old list:
1. After the reboot: `nvidia-smi`, then check JAX sees the GPU from `~/ext/visionary/.venv`.
2. Rerun the missing sweep settings: `--ctx 16 --variants convert,zero` and `--ctx 8 --sample_steps 16 --variants convert`
   (on GPU, drop `JAX_PLATFORMS=cpu`; pin `CUDA_VISIBLE_DEVICES`).
3. Summarize the sweep (best shift / context / steps), show the grids to the owner.
4. Next: owner decision on the W0 verdict (fine-tune W5 earlier? metric?), then the W1 adapter + tests, the W2 pre-registration
   (`splits/protocol_wm.json`). See PLAN.md section 5.

## 2026-12-07 evening: W5 + W3 interim (course report)
- W5 fine-tune (amend. 1, 2 = LPIPS [-1,1] fix, 5 = stopped at step 4850): act19 LPIPS best at step 500 (0.124 vs 0.125 zero-shot), worse at every later check (0.193 at 4500) -> gate declared FAILED; zero-shot WM used.
- W3 scripts registered (amend. 3; C3 dropped). Interim run (amend. 4, 6): zero-shot WM, K=1, real actions (+ zero-action control).
  Results (results/wm/w3/interim_k1.json): M1 0.788, M4 0.774, M2 0.779, M3 0.775, C1 0.986; M3-M4 +0.001 [-0.051, 0.058]; M2-M1 -0.009 [-0.051, 0.035]; C1-M1 +0.198 [0.131, 0.280].
  Imagined frames: DINOv2 dist to real future 0.28-0.34 vs copy-last-frame 0.02-0.21; LPIPS 0.13 -> 0.21; real scene change separates outcomes (AUROC 0.76), imagined change does not (0.40). 4.0 s per close (K=1, 2 cams).
- NEXT: full registered W3 (K=4, zs only since the gate failed; real/zero/shuffle; shuffled-label control): bash worldmodel/run_w3.sh "zs" (move cache/imag/zs_*_k1 aside first; they are already renamed).
