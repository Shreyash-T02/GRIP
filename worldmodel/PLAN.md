# Part B: GRIP with imagined futures (the original proposal) — plan

Written 2026-12-06 on the server. Source: `Shreyash T_Project_Proposal .pdf` (the original CSCI-467 proposal).
Part B starts **after** the CSCI-467 report is submitted (2026-12-07). Nothing from Part B goes into that report.

## 1. The proposal in one paragraph

Predict, **before execution**, whether a proposed grasp-and-lift on the SO-101 will succeed. Inputs: a fixed
RGB camera frame, the joint state, and the **proposed** joint commands. A pretrained action-conditioned video
world model (Visionary) imagines the future for those commands; a small evaluator reads the imagined frames
and outputs p(success). Research question: **do imagined futures improve prediction over a direct model that
sees the same current observation, state and proposed actions?** Baselines: majority class; frozen image
features + state + actions → MLP. Method: + imagined-frame features (averaged) → MLP; refinement: a GRU over
the imagined feature sequence. Ablations: no imagined futures, no action conditioning. Metrics: balanced
accuracy, success-class F1, Brier, confusion matrix, group-resampled CIs, end-to-end latency. Primary test:
**new local recordings from our own robot** (public data may overlap world-model pretraining).

## 2. Facts about the world model (checked 2026-12-06)

`hyeonsjung/so101-world-model-v1`, code `james0248/visionary` at `64a2395c` (cloned to `~/ext/visionary`,
outside this repo). Apache-2.0.
- Dreamer-4-style: tokenizer (~137M) + latent dynamics (~312M). **JAX/Flax** (`jax>=0.10.2`), Hydra configs.
- Video **240×320 at 5 Hz**; dynamics context up to 48 frames; eval config: 4 context frames, horizon 32
  frames (6.4 s).
- SO-101 actions: **6-D absolute joint positions** (LeRobot convention, same as Alkatt and our robot),
  normalised with q01/q99 stats from `normalizers/so101_action_stats.json`.
- **Fixed cameras only**: `standardize_episodes.py` tags wrist/gripper views and the tokenizer is trained on
  fixed-camera video. The world model never sees a wrist view.
- Training data: public SO-100/101 LeRobot repos (MolmoAct2 list, 1,220 entries) + BridgeData V2 / SOAR.
  `alkatt`, `CubeToBowl`, `megamix` do **not** appear in the repo list or the camera metadata, so our Alkatt
  sets are probably not in pretraining. Still, the primary test stays on our own robot, as proposed.
- Not stated anywhere: GPU memory, speed, sampler steps. Measured in W0.
- **Joint convention (found 2026-12-06).** The world model's SO-101 corpus (MolmoAct2) uses LeRobot's
  pre-PR-#777 convention; Alkatt and our robot (LeRobot 0.6.1) use the new one. Raw Alkatt actions fall
  outside the model's q01–q99 for shoulder_lift / elbow (lift −101…53 vs 24…197) and get clipped. The exact
  conversion (Visionary `docs/molmoact2_findings.md` §1): `lift_old = 90 − lift`, `elbow_old = elbow + 90`;
  after it Alkatt's ranges fall inside the training ranges. Every adapter (Alkatt, own robot) must apply it.
- 5 Hz stream = 30 Hz stride 6; frame k is conditioned on the action of frame k−1. Eval defaults: 4 context
  frames, 4 sampler steps, context_tau 0.9.
- Runs on CPU (JAX 0.11, 48 cores): tokenizer 14 frames ≈ 3 s, a 10-frame (2 s) rollout ≈ 35 s.

## 3. How the work done so far maps onto the proposal

| Proposal item | Status | What we reuse |
|---|---|---|
| Problem: grasp success before the outcome | **Done in the discriminative form** (GRIP, report) | everything below |
| Data: Megamix + ~150 local attempts, manual labels | Changed: Megamix audit showed no failures → Alkatt policy-evaluation sets (1,400 closes), automatic labels validated vs humans (acc 0.983) | `annotations/`, frozen labels, folds |
| Success definition (clears table, held ≥ 1 s) | Done, same definition | label code, `splits/labels_v2_freeze.json` |
| Grouped train/dev/test, no overlap | Done: grouped 5-fold CV by cube position + untouched external set | `splits/folds_v2.csv`, bootstrap code `train_v2.boot` |
| Majority baseline | Done (`constant`) | `train_v2.py` |
| Direct baseline: frozen image features + state + actions → small model | Done and stronger than proposed (LogReg / temporal transformer on DINOv2) | `features_v2/`, `train_v2.py` |
| Frozen visual encoder, small regularised heads | Done (DINOv2-B frozen) | `features.py`, `features_live.Encoder` |
| Error analysis (missed contact, occlusion, camera mismatch) | Done (blind protocol) | protocol + sheets code |
| Local robot recordings | Pipeline done in sim (scripted grasps with logged plans, automatic labels, recorder); real arm at H3 | `hardware/`, `grip_live/` |
| Pre-registration, reproducibility, repo with commands | Done | `splits/`, `logs/RUN_COMMANDS.md` |
| World model inference + imagined-future evaluator + GRU | **Not started** | this plan |
| Brier, balanced accuracy, F1 | Partly (AUROC primary so far) | add to the eval code |
| Latency incl. world model | Not started (GRIP itself: ms) | |
| Grasp selection (optional extension) | Not started; sim twin makes it testable with ground truth | `hardware/sim/` |

Three findings from Part A change the design:
1. **The wrist camera carries almost all of GRIP's signal** (wrist only 0.928, without wrist 0.696). The
   world model sees only the fixed camera. So the fair test is *fixed-camera direct model* vs *fixed-camera
   + imagination*; full GRIP (with wrist) is reported as a reference, not as the baseline to beat. The
   interesting question becomes: **can imagination from the fixed view recover what the wrist view shows?**
2. **Most remaining errors are decided at contact.** In sim, 41 % of GRIP's false positives are not visible
   even in exact pre-close geometry. A world model can only help if it simulates contact plausibly; we test
   that directly (real-future ceiling, below).
3. **Future commanded actions can leak the outcome** in policy rollouts (a policy that missed re-opens or
   re-approaches). For Alkatt, the action window must end before the outcome can show in the actions
   (pre-registered; default: up to t_close + 0.5 s), and the direct baseline gets exactly the same actions.
   On our own robot the scripted plan is fixed before execution, so there the "proposed commands" are clean.

## 4. Experiments

Common to all: same folds (`folds_v2`), same labels, cluster bootstrap CIs, pre-registered before running.
Prediction time t_p = t_close − 0.5 s; context = fixed-camera frames up to t_p (5 Hz); proposed actions
t_p … t_p + H (H = 2.0 s = 10 frames, enough for close + lift start).

| Model | Inputs |
|---|---|
| M0 majority | — |
| M1 direct (proposal baseline) | DINOv2 of fixed-cam frame(s) at t_p + state + proposed actions → MLP |
| M2 WM-avg (proposal method) | M1 + mean DINOv2 of imagined frames → MLP |
| M3 WM-GRU (proposal refinement) | M1 + GRU over imagined DINOv2 sequence |
| M4 capacity-matched direct | M1 with M3's parameter count |
| C1 real-future ceiling | M3 with **real** future frames (evaluation only; a perfect world model) |
| C2 no action conditioning | M3 with imagination from zeroed / shuffled actions |
| C3 labeller on imagination | frozen automatic labeller applied to imagined frames, no training |
| R1, R2 references | GRIP tmv fixed-cam only; GRIP tmv all cameras |

Reading the results: M2/M3 > M1/M4 → imagination adds value (the research question). C1 − M3 = how much a
better world model could still give. C1 ≈ M1 → even perfect future fixed-cam video doesn't help (the outcome
is decided where the fixed camera can't see). C2 ≈ M3 → the model ignores the actions.

Metrics: proposal set (balanced accuracy at a dev-chosen threshold, success-class F1, Brier, confusion
matrix) + AUROC; paired differences with group-bootstrap CIs; latency per prediction (GPU-seconds) vs GRIP.

## 5. Phases and gates

| # | Phase | Machine | Output | Gate to continue |
|---|---|---|---|---|
| W0 | **Feasibility spike**: env (`uv sync`), JAX on RTX 5080, load checkpoint; tokenizer reconstruction of 20 Alkatt fixed-cam clips; imagined rollouts (4 context + real actions, 10–32 frames) for 20 closes; GPU memory, seconds per rollout | SERVER GPU1 (**needs CUDA back: admin reboot**) | `worldmodel/README.md`, side-by-side videos real vs imagined | arm follows the actions; cube stays a cube; ≤ ~10 s per rollout; fits 16 GB |
| W1 | Data adapter: closes → 5 Hz 240×320 fixed-cam context + 6-D actions, q01/q99 normalisation; for Alkatt now, own-robot trials later (same exporter) | SERVER CPU | `worldmodel/data.py` + tests (action ranges, frame timing, causality assert) | tests pass |
| W2 | Pre-register (`splits/protocol_wm.json`): camera, H, action window, models, metrics, controls, K samples | SERVER | committed protocol | committed before any W3 run |
| W3 | Imagine all 1,400 Alkatt closes (K = 1–4 samples), cache DINOv2 of imagined frames; train M0–M4, C1–C3 | SERVER GPU0/1 | `results/wm/` + metrics | — |
| W4 | Look at 30 imagined vs real clips (blind to label), error categories as in Part A | SERVER + YOU | sheets | — |
| W5 | Fine-tune (only if W3 shows the zero-shot model can't do contact): Megamix + own training sessions (+ sim), never test data | SERVER GPU0+1 | checkpoint, PSNR/LPIPS on held-out sessions | improves held-out video metrics |
| H3–H5 | Robot bring-up (calibration, localization, grasps) | LAPTOP + YOU | `hardware/runs/*` | gates in HANDOFF_WINDOWS.md |
| D1 | Own dataset: scripted grasps with logged plans, sessions of 50, ≥ 300 attempts (proposal: 150), D415 fixed + D435 wrist; 20 % of sessions held out | LAPTOP records → `sync_runs.py` → SERVER | `datasets/own/` | ~50 % held (perturbation tuning) |
| W6 | **Primary test** on held-out own sessions: frozen M1–M3 + references, once | SERVER | final numbers | — |
| W7 | Grasp selection: imagine K candidate offsets, pick best. Sim twin first (ground truth for every candidate), then offline on own data, then live between trials | SERVER (+ LAPTOP for live) | success rate with vs without | — |
| W8 | Write-up (workshop paper / LASER lab) | YOU + SERVER | | |

## 6. Server ↔ laptop split (unchanged rules: CLAUDE.md, hardware/WORKFLOW.md)

- **Server**: all world-model and ML work (W0–W7 compute), sim, pre-registrations, merges to `main`.
  Branches `wm/<topic>` for Part B code, merged into `main` by the server.
- **Laptop**: hardware only — H3–H5, then dataset sessions (D1). Pushes `laptop/<topic>` branches; trial data
  goes to the server with `hardware/sync_runs.py`. No training, no world model on the laptop (8 GB; JAX GPU
  is not supported on native Windows).
- **Live grasp selection (W7, last)**: laptop sends context frames + candidate plans to the server between
  trials, server answers with the chosen candidate; never inside the 30 Hz control loop.
- **You**: robot sessions, decisions on pre-registrations, looking at clips.

## 7. Risks

| Risk | Plan |
|---|---|
| Server CUDA down (driver update 2026-12-04, needs reboot) | ask the admin now; W1/W2 are CPU work meanwhile |
| JAX doesn't support the RTX 5080 (sm_120) in the pinned versions | try newest jax[cuda12]; fallback: CPU for W0 sanity only, or another lab GPU |
| Imagination ignores contact (blurry gripper/cube at 5 Hz) | C1/C2 controls measure it; W5 fine-tune; it is a valid negative result |
| Alkatt fixed views differ from pretraining views | W0 reconstruction quality tells us; own D415 view as the main test |
| Compute: 1,400 closes × K rollouts | W0 timing decides K; cache everything |
| Action leakage in policy rollouts | pre-registered action window + identical actions for M1 |
