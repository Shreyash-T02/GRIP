# GRIP: Predicting Whether a Robot Grasp Will Hold, Half a Second Before the Gripper Closes

GRIP predicts, 0.5 s before a learned policy closes the gripper of an SO-101 arm, whether the close will end with
the cube **held** for at least one second. Inputs are strictly causal: only frames, joint states and commanded
actions recorded up to the prediction time.

This repository contains all code, frozen splits, labels, pre-registered protocols, result files and the exact
commands behind every number in the CSCI 467 final report.

## Results at a glance

5-fold cross-validation grouped by cube position, 1,400 eligible closes from four public Alkatt SO-101
"cube to bowl" policy-evaluation datasets. 95% CIs from a cluster bootstrap over cube positions.

| Model | AUROC (all closes) | AUROC (144 human-labeled real attempts) | AUROC (606 external closes) |
|---|---|---|---|
| Constant (training prevalence) | 0.470 | 0.521 | 0.500 |
| Midterm recipe (side camera, ResNet-18, LogReg) | 0.706 [0.59, 0.80] | 0.613 | 0.574 |
| Multi-view LogReg (DINOv2) | 0.916 [0.88, 0.95] | 0.813 | 0.914 |
| **Temporal multi-view transformer (GRIP)** | **0.940 [0.91, 0.97]** | **0.845** | **0.909** |

World-model study (fixed cameras only): futures imagined by a pre-trained SO-101 world model do not improve
prediction over a capacity-matched direct model (AUROC +0.001 [-0.05, +0.06]), while real future frames would reach
0.986 (`results/wm/w3/interim_k1.json`).

## Repository layout

| Path | Contents |
|---|---|
| `pipeline/` | Offline study: data download and audit, segmentation of closes, automatic labeling functions and label model, DINOv2 / ResNet features, training and evaluation, analyses, figures |
| `worldmodel/` | World-model study: data adapter, fine-tuning, imagination, features, evaluators, tests |
| `hardware/` | GRIP-Live: scripted grasp pipeline for the SO-101 (calibration, localization, grasp executor, recorder, safety) and its MuJoCo digital twin (`hardware/sim/`) |
| `splits/` | Frozen folds, frozen label rules, and every pre-registration protocol and amendment (committed before the corresponding run) |
| `annotations/` | Segmented closes, automatic labels, human gold labels |
| `results/` | Out-of-fold predictions, metrics, paired tests (`results/v2/`), sim study, world-model study (`results/wm/`), report figures and tables (`results/figures/`) |
| `repro/` | One-command clean-clone reproduction of the offline study and the external test |
| `tests/` | Automated checks of the offline study |
| `logs/RUN_COMMANDS.md` | The exact command for every reported number, in run order |

## Setup

All scripts use `~/grip` as the repository root, so clone it there:

```bash
git clone https://github.com/Shreyash-T02/GRIP ~/grip && cd ~/grip
```

Tested on Ubuntu with an RTX 5080 (16 GB), CUDA 12.8. Three Python environments are used:

| Environment | Used for | Create with |
|---|---|---|
| `~/lerobot-env` (Python 3.12) | offline study (`pipeline/`) | `python3.12 -m venv ~/lerobot-env && ~/lerobot-env/bin/pip install -r logs/requirements-linux.txt` |
| `hardware/.venv-lr` (Python 3.12, LeRobot 0.6.1, MuJoCo 3.x) | digital twin, sim study, world-model evaluators | `python3.12 -m venv hardware/.venv-lr && hardware/.venv-lr/bin/pip install -r logs/requirements-linux.txt lerobot==0.6.1 mujoco` |
| `~/ext/visionary/.venv` (Python 3.13, JAX 0.11) | world model only | see [World-model study](#4-world-model-study) |

## 1. Data

The four development datasets are public Hugging Face datasets, downloaded at pinned revisions into
`datasets/<set>@<sha8>` (6.5 GB):

```bash
~/lerobot-env/bin/python pipeline/download_sources.py 1   # metadata, joint data, first video file
~/lerobot-env/bin/python pipeline/download_sources.py 2   # all videos
~/lerobot-env/bin/python pipeline/audit_sources.py        # checks revisions and file hashes
```

The three external test sets (ACT-100 seen, SmolVLA unseen, ACT-19) are pinned in
`splits/protocol_v2_external.json` and downloaded by the external-test script (Section 3).

## 2. Offline study (main results)

**Full reproduction from a clean clone** (about 1.5 h on one GPU). This re-runs segmentation, labeling,
features, all pre-registered models and figures, then compares everything with the committed results:

```bash
bash repro/reproduce.sh ~/grip_repro_home
~/lerobot-env/bin/python repro/compare.py ~/grip_repro_home/grip
~/lerobot-env/bin/python tests/run_tests.py --root ~/grip_repro_home/grip
```

**Step by step** (what `reproduce.sh` runs; details in `repro/README.md`):

| Step | Command (`~/lerobot-env/bin/python -I pipeline/...`) | Output |
|---|---|---|
| Segment every commanded close | `segment_alkatt.py` | `annotations/alkatt_attempts.csv` |
| Labeling functions | `gripper_rule.py`, `vision_detect.py` (+ `--pre`), `vision_rule.py`, `timing_rule.py` | per-rule votes |
| Label model (Dawid–Skene) | `label_model.py` | `annotations/labels_v2_auto.csv` |
| Label validation (one-shot holdout) | `label_audit.py` | agreement with human labels |
| Features (DINOv2, ResNet-18, joints) | `features_v2.py` | `features_v2/` |
| Folds, models, metrics | `train_v2.py folds`, `check`, `grid`, `metrics` | `results/v2/` |
| Analyses, error analysis, figures | `attempt_detector.py`, `extras_v2.py`, `error_analysis_v2.py`, `figures_v2.py` | `results/v2/`, `results/figures/` |

Hyperparameter search (nested dev-set grid, `splits/protocol_v2_addendum2.json`) and the manual error analysis
are listed with their commands in `logs/RUN_COMMANDS.md`.

**Checks:** `~/lerobot-env/bin/python tests/run_tests.py` verifies folds, causality of inputs, label freeze
hashes, leakage controls and that the headline numbers equal the result files.

## 3. External test

Frozen models, never-seen datasets, scored once (`splits/protocol_v2_external.json`):

```bash
bash repro/external.sh ~/grip_ext_home     # download, segment, label, featurize, predict, score
```

Results: `results/v2/external/metrics_external.csv`.

## 4. World-model study

Tests the proposal's idea: does an action-conditioned video world model's imagined future improve outcome
prediction over a direct model with the same inputs? Protocol and amendments: `splits/protocol_wm*.json`.

**Setup** (Visionary SO-101 world model, JAX):

```bash
git clone https://github.com/james0248/visionary ~/ext/visionary && cd ~/ext/visionary && git checkout 64a2395
uv venv --python 3.13 && uv sync && uv pip install "jax[cuda13]==0.11.0" pandas pyarrow
huggingface-cli download hyeonsjung/so101-world-model-v1 --local-dir ~/ext/hf/so101-world-model-v1
cd ~/grip
```

**Run** (two GPUs; `JPY=~/ext/visionary/.venv/bin/python`, `TPY=hardware/.venv-lr/bin/python`):

```bash
$TPY -I worldmodel/wm_features.py real                                   # DINOv2 at t_p, state, proposed actions
for c in real zero; do                                                   # imagine 2 s per close (zero-shot)
  for g in 0 1; do CUDA_VISIBLE_DEVICES=$g $JPY -I worldmodel/imagine.py --wm zs --cond $c --K 1 --shard $g/2 & done; wait
  mv worldmodel/cache/imag/zs_$c worldmodel/cache/imag/zs_${c}_k1
  $TPY -I worldmodel/wm_features.py imag --run zs_${c}_k1                # DINOv2 of imagined frames
  $JPY -I worldmodel/video_metrics.py --run zs_${c}_k1                   # LPIPS vs real future
done
for m in M0 M1 M4 C1; do $TPY -I worldmodel/evaluate.py run --model $m; done
$TPY -I worldmodel/evaluate.py run --model M3 --imag zs_real_k1
$TPY -I worldmodel/evaluate.py run --model M2 --imag zs_real_k1
$TPY -I worldmodel/evaluate.py run --model M3 --imag zs_zero_k1
$TPY -I worldmodel/interim_report.py --wms zs                          # -> results/wm/w3/interim_k1.json
```

The full registered run (4 samples per close, all controls) is `bash worldmodel/run_w3.sh zs`. The fine-tuning
experiment (external sets only) is `worldmodel/w5_data.py` then `worldmodel/w5_finetune.py`. Scripts that touch
development closes refuse to run unless their hash is registered in a committed protocol amendment
(`worldmodel/guard.py`). Tests: `$TPY -m unittest discover -s worldmodel/tests -p "test_*.py"`.

## 5. Simulation

`hardware/sim/twin.py` builds a MuJoCo twin of the cell from the official SO-101 model.

```bash
export MUJOCO_GL=egl
hardware/.venv-lr/bin/python -I hardware/grasp_executor.py --sim --n 10 --sim-wrist   # full GRIP-Live pipeline in sim
hardware/.venv-lr/bin/python -I hardware/sim/fig_twin.py                              # twin figure
```

The pre-registered learned-policy sim study (ACT policy trained and rolled out in the twin, physics-truth labels;
`splits/protocol_v2_addendum3*.json`) is listed step by step in `logs/RUN_COMMANDS.md`; results are in
`results/v2/sim_policy/`.

## 6. GRIP-Live on a real SO-101

Hardware: SO-101 follower, RealSense D415 (scene, RGB-D), optional D435 on the wrist, 30 mm cube. On the robot
computer, install into a LeRobot 0.6.1 environment: `pip install -r hardware/requirements-laptop.txt`, and set the
serial port and camera serials in `hardware/config/cell.json`.

Every step is a gate for the next one; run each new motion in `--sim` first and the first real run slowly.

```bash
python hardware/joint_check.py                      # joint directions and limits
python hardware/calibrate.py plan|collect|solve|verify|apply   # hand-eye calibration of the D415
python hardware/localize.py --watch                 # cube localization; check with a ruler (<= 5 mm)
python hardware/grasp_executor.py --n 5 --no-pert --speed 15   # first nominal grasps, slow
python hardware/grasp_executor.py --n 50            # session with logged perturbations and automatic labels
```

Each session writes `hardware/runs/grasp_<time>/` (trial records, synchronized camera streams, labels).

## Research protocol

- Every model run on new data was pre-registered by committing its protocol in `splits/` first; later changes are
  committed amendments with the reason.
- Inputs are strictly causal (asserted in code): nothing after the prediction time is used.
- Folds are grouped by cube position; hyperparameters are chosen on development splits inside training folds only.
- The automatic labels were frozen (`splits/labels_v2_freeze.json`) before any model was trained.

## Data and credits

Robot data: the public Alkatt SO-101 CubeToBowl evaluation datasets on Hugging Face (pinned revisions in
`pipeline/download_sources.py` and `splits/protocol_v2_external.json`). World model: Visionary
(github.com/james0248/visionary, weights hyeonsjung/so101-world-model-v1). Features: DINOv2 (facebook/dinov2-base),
OWLv2 for one labeling function. Robot model: the official SO-101 MJCF.
