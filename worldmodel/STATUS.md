# Part B status (paused 2026-12-06, server reboot pending for CUDA)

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

## Resume here
1. After the reboot: `nvidia-smi`, then check JAX sees the GPU from `~/ext/visionary/.venv`.
2. Rerun the missing sweep settings: `--ctx 16 --variants convert,zero` and `--ctx 8 --sample_steps 16 --variants convert`
   (on GPU, drop `JAX_PLATFORMS=cpu`; pin `CUDA_VISIBLE_DEVICES`).
3. Summarize the sweep (best shift / context / steps), show the grids to the owner.
4. Then: full W0 on GPU (20 clips, timing, memory), the W1 adapter + tests, the W2 pre-registration
   (`splits/protocol_wm.json`). See PLAN.md section 5.
