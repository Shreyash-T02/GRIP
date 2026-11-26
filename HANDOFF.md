# GRIP — Handoff (state as of 2026-11-26)

GRIP = **G**rasp **R**esult **I**nference before **P**ickup. It predicts, *before* an SO-101 arm closes its
gripper, whether the grasp will hold the cube. It started as the CSCI-467 project (midterm 30/30); the final is
due 2026-12-07. It is now being extended to a live system on our own robot (**GRIP-Live**).

This file is the single source of truth for "where are we, why, and what's next". Keep it updated.

---

## 0. TL;DR

| Part | Status |
|---|---|
| v2 offline study: automatic labels, new model, analyses, figures | **Done** (sections 2–4) |
| Final report text | **Not started** (rubric still needed) |
| GRIP-Live: sim twin, IK, scripted grasp, safety layer | **Done, tested in sim** |
| GRIP-Live: joint check (`hardware/joint_check.py`) | **Done, tested in sim; next: run on the real arm** |
| GRIP-Live: kinematic + D415 calibration (`grip_live/calib.py`) | **Solver done and tested in sim**; the `calibrate.py` command-line wrapper is the next piece of code |
| Cube localization, recorder, auto-label, live monitor, closed-loop experiment | Planned (section 6) |

---

## 1. Repository map

```
pipeline/            offline study code (Linux server, ~/lerobot-env)
  download_sources.py, audit_sources.py, segment_alkatt.py   data download + attempt segmentation
  gripper_rule.py, vision_detect.py, vision_rule.py, timing_rule.py, label_model.py, label_audit.py   automatic labels
  features_v2.py     DINOv2-B / ResNet18 features, 3 cameras x 16 frames, strictly causal
  train_v2.py        models + CV + metrics (folds | run | grid | metrics | check)
  error_analysis_v2.py, extras_v2.py (addendum A1-A7), attempt_detector.py, figures_v2.py
  label_v2.py, offline_kit.py, label_tool.py   human-labeling tools from the midterm (retired)
annotations/         labels (small CSV/parquet); video clips NOT in git
splits/              frozen folds, protocol_v2.json (pre-registration), protocol_v2_addendum1.json, labels_v2_freeze.json
results/             all metrics/predictions (v2/, label_audit/)
report/              midterm LaTeX + figures; figs_v2/ = final figures
logs/RUN_COMMANDS.md every command that produced a result, in order
hardware/            GRIP-Live (robot)
  PLAN.md            hardware plan (short)
  grip_live/         package shared by sim and real robot
    kin.py           SO-101 kinematics (MuJoCo model): FK, position-priority IK, grasp geometry constants
    core.py          config, real<->sim joint mapping, Safety, streaming Controller
    io_sim.py        MuJoCo "robot" + cameras (same interface as real), ArUco plate on the gripper
    io_real.py       LeRobot SO101Follower (with safe torque-enable) + RealSense via pyrealsense2
    calib.py         pose planning, collection, 15-parameter calibration solver, table-plane fit
  joint_check.py     step 1 on hardware (signs, gripper direction)
  sim_harness.py     sim stand-ins so hardware scripts run with --sim
  sim/twin.py        MuJoCo twin of the cell (table, cube, D415, D435), scripted grasp trial
  sim/*.py           tests: test_grasp, sweep, batch, offset_search, test_marker, test_calib
  config/cell.json   ALL hardware settings (ports, camera serials, joint map, safety limits, marker)
  config/aruco_marker_print.pdf   print at 100 %
  setup_assets.py    fetches the SO-101 model (TheRobotStudio/SO-ARM100, pinned commit)
  requirements-laptop.txt
  runs/              outputs from the laptop (commit them so they can be reviewed on the server)
```

Not in git (too big / re-creatable): `datasets/` (6.5 GB, `pipeline/download_sources.py`), `features*/`
(`pipeline/features_v2.py`), `annotations/clips/`, `exports/`, `backups/`, the venvs.

---

## 2. The offline study (v2): what was done and why

**Data.** Public LeRobot eval recordings of SO-101 "cube to bowl" (Hugging Face `Alkatt/eval_*`):
ACT and SmolVLA policies, seen and unseen cube positions; 3 cameras (camera1 top, camera2 side, camera3
wrist). 1,830 gripper closes in total, 1,412 eligible, in 26 cube-position groups.

**Target.** "Held vs not": does the close end with the cube held for at least 1 s within 4 s? Predicted at
t_close − h, using only frames before the prediction time (causal).

**Labels, fully automatic (no humans).** Decided by the user: no human labeling and no second annotator.
- Three automatic labellers:
  - gripper-stall rule;
  - OWLv2 zero-shot "cube in hand" rule on the wrist camera;
  - episode-timing rule.
- Combined with Dawid–Skene EM (output `annotations/labels_v2_auto.csv`).
- Validated against 353 earlier human decisions, split by group into dev and holdout. Rules were designed on
  dev, frozen with hashes (`splits/labels_v2_freeze.json`), then the holdout was scored once:
  - all eligible closes: accuracy 0.983, κ 0.934, 0 false "held";
  - real attempts only: accuracy 0.966.

**Model.** `tmv`: a small temporal multi-view transformer (d=128, 2 layers) over frozen DINOv2-B features
from 3 cameras × 16 frames, plus joint state and actions. Baselines:
- constant;
- midterm recipe (side-camera ResNet + LogReg/MLP);
- multi-view LogReg.

Evaluation:
- grouped 5-fold CV;
- AUROC as the main metric;
- cluster bootstrap CIs;
- pre-registered in `splits/protocol_v2.json`.

**Headline results (h = 0.5 s).**

| Model | AUROC, all closes | AUROC, human real attempts (n = 144) |
|---|---|---|
| tmv | 0.940 [0.913, 0.965] | 0.845 |
| multi-view LogReg | 0.916 | 0.813 |
| midterm recipe | 0.706 | 0.61 |
| constant | 0.47 | — |

- Paired difference, tmv − midterm: +0.234 [0.137, 0.352].
- Ablations:

  | Variant | AUROC |
  |---|---|
  | wrist camera only | 0.928 |
  | no wrist camera | 0.696 |
  | ResNet instead of DINOv2 | 0.910 |
  | images only (no joints/actions) | 0.936 |
  | joints/actions only | 0.564 |
  | shuffled labels | 0.497 |

- Horizon: 0.953 at h = 0.25 s, falling to 0.834 at h = 2 s.

**Addendum A1–A7** (`splits/protocol_v2_addendum1.json`, results in `results/v2/addendum/`):
- **A1:** the honest number is about 0.82–0.85 on real attempts; easy negatives (closes far from the cube)
  inflate 0.94.
- **A2:** Platt calibration: ECE 0.138 → 0.039.
- **A3:** 5 distinct fold assignments: tmv 0.936 ± 0.006, and the gap to the midterm recipe stays significant
  every time. Deviation: fold seeds 3 and 4 gave identical splits, so they were replaced by a fixed rule.
- **A4:** generalization is mixed:

  | Split | tmv AUROC |
  |---|---|
  | ACT → SmolVLA | 0.86 |
  | SmolVLA → ACT | 0.90 |
  | seen → unseen positions | 0.94 |
  | unseen → seen positions | 0.84 |

  Neither DINOv2 model wins every split.
- **A5:**
  - automatic labels are as good as human labels at equal size;
  - more automatic labels did not help on real attempts;
  - the transformer is much more robust to label noise (20 % flips: 0.83 vs 0.76).
- **A6:** occlusion saliency focuses on the cube between the fingertips.
- **A7:** as an abort-and-retry monitor at τ = 0.05 it catches 45 % of failed real attempts with 6.5 % false
  aborts.

**Main story:**
- Reliable automatic labels, the wrist camera and a strong frozen encoder take a chance-level predictor to
  ≈ 0.85 on real attempts.
- The transformer's main benefit is robustness to label noise.
- What remains hard is slips at the moment of closing.

Figures: `report/figs_v2/` (11 figures).

---

## 3. How to reproduce the offline study (server)

```bash
source ~/lerobot-env/bin/activate; cd ~/grip
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
nice -n 10 python pipeline/download_sources.py 1 && nice -n 10 python pipeline/download_sources.py 2
# then follow logs/RUN_COMMANDS.md top to bottom (every result has its exact command there)
```
Shared server rules:
- check `nvidia-smi` first;
- pin `CUDA_VISIBLE_DEVICES`;
- use `nice`;
- no sudo;
- clean up tmux sessions and processes afterwards.

---

## 4. Final report (CSCI-467)

- Not written yet. **Needed: the final-report rubric.** If there is none, follow the midterm structure
  (`report/grip_midterm_draft.tex`).
- Planned sections:
  - automatic labeling and its validation;
  - model;
  - main results;
  - ablations;
  - addendum A1–A7;
  - error analysis;
  - (optional) GRIP-Live preliminary results.
- Also planned: a reproducibility README (one command per result) and final polish.

---

## 5. GRIP-Live: hardware

**Goal:** run GRIP live on our own SO-101 and show, in a pre-registered on/off experiment, that aborting
predicted failures *before* the close and retrying raises task success.

**Hardware.**
- **Arm:** SO-101 follower only. There is no leader arm, so no teleoperation, so a **scripted grasp
  controller** does the grasping.
- **D415:** fixed scene camera, RGB + depth.
- **D435:** wrist camera on the printed mount (RGB; its depth is useless closer than ~0.2 m).
- **Laptop:** Windows, RTX 4060 8 GB. It runs the robot, the cameras and live inference.
- **Server:** training.

**Why a scripted controller with perturbations?**
- Every grasp gets a small, logged offset (shift, rotation, height). That gives a controlled mix of
  successes and failures, and we know the cause of each.
- t_close is known exactly, so no segmentation is needed.

**Why no simulation for training?** The model relies on wrist-camera pixels of the cube between the fingers.
- Sim images don't look like real ones.
- Sim contact physics handles slips poorly.

The MuJoCo twin is used only as a **test bench and safety dry-run**.

### 5.1 Conventions (important)
- **Joint vector:** everywhere above the I/O layer it is **sim radians**, 6 values: `shoulder_pan,
  shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`.
- **Real ↔ sim mapping** (`config/cell.json → jointmap`):
  - `q_sim = sign * radians(lerobot_deg) + radians(offset_deg)`;
  - gripper: LeRobot 0..100 maps linearly onto sim −0.1745..1.7453 rad, with `gripper_closed` and
    `gripper_open` saying which end is which.
- **Base frame:** x forward, y left, z up; origin at the robot base on the table.
- **Grasp point:** the model's `gripperframe` site is on the **fixed jaw tip**.
  - The centre between the jaws is 2.5 cm behind it along the closing axis and 0.5 cm above it
    (`GRASP_OFF`, `GRASP_DZ` in `kin.py`; found with `sim/offset_search.py`).
- **Heights:** approach height and lift are both 5 cm (`PRE_H`, `LIFT_H`). The wrist_flex joint hits its +95°
  limit for a vertical gripper above ~8 cm.
- **LeRobot "degrees":** 0 = middle of the range swept during `lerobot-calibrate`, NOT the pose held during
  calibration.

### 5.2 What exists and how it was tested (all in sim)
- **IK:** position-priority null-space solver. 200 random grasps; maximum position error 2 mm.
- **Scripted grasp:**
  - unperturbed: 91 % held;
  - with random perturbations: 59 % held (balanced on purpose).
  - Perturbation sweep, grasp holds for: −20..+10 mm along the closing axis, ±5 mm across it, up to +5 mm
    high, ±35° yaw.
- **Safety** (`core.Safety`, checked on every streamed waypoint and on the whole path before moving):
  - joint limits minus 3°;
  - fingertip z ≥ 6 mm;
  - wrist z ≥ 4 cm;
  - fingertip radius 0.10–0.34 m;
  - tracking error > 20° → hold;
  - max speed 30°/s;
  - LeRobot `max_relative_target` 8°.
- **Safe torque enable** (`io_real._safe_configure`): sets Goal_Position = Present_Position before torque
  turns on. Stock LeRobot would jump back to a stale goal if the arm was moved by hand while unpowered.
- **Joint check** (`joint_check.py --sim --sim-flip 1,3`): correctly finds injected sign flips.
  - Each joint's expected motion is described in terms that don't depend on the other joints ("elbow
    FOLDS", "upper arm tilts to the FRONT"), so a wrong sign on one joint can't mislead the check of another.
- **Calibration** (`sim/test_calib.py`): estimates 15 parameters together:
  - D415 pose (6);
  - marker pose on the gripper (6);
  - zero offsets of shoulder_lift, elbow_flex and wrist_flex (3).

  Pan and roll offsets cannot be observed this way (they are absorbed by the camera and marker poses); the
  roll zero gets checked later from grasp yaw.

  Sim result, with injected offsets of +3, −2.5 and +4°:
  - recovered offsets 2.95 / −2.49 / 3.95°;
  - camera error at the workspace 0.5 mm;
  - camera rotation error 0.04°;
  - reprojection error on held-out poses 0.18 px;
  - fitted table plane 0.4 mm from truth.

  This is noise-free sim; expect a few mm on real hardware.

### 5.3 Laptop setup (Windows), once
1. LeRobot env as in the earlier notes:
   ```
   conda create -y -n lerobot python=3.12 && conda activate lerobot
   conda install -y ffmpeg -c conda-forge
   pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install "lerobot[core-scripts,feetech,intelrealsense]==0.6.1"
   ```
2. Clone this repo and add the extras:
   ```
   git clone git@github.com:Shreyash-T02/GRIP.git && cd GRIP
   pip install -r hardware/requirements-laptop.txt
   python hardware/setup_assets.py
   python hardware/joint_check.py --sim        # should run and print RESULT signs: all 1
   ```
   (On Windows the MuJoCo renderer needs no MUJOCO_GL setting.)
3. Arm:
   - `lerobot-find-port` → put the port (e.g. COM5) in `hardware/config/cell.json → robot.port`;
   - `lerobot-calibrate --robot.type=so101_follower --robot.port=COM5 --robot.id=follower1`
     (sweep EVERY joint through its full range; `robot.id` must match cell.json).
4. Cameras: plug both into USB 3 ports, run `lerobot-find-cameras realsense`, and put the serials into
   `cameras.d415.serial` / `cameras.d435.serial`. Close the RealSense Viewer before running scripts.

### 5.4 Physical setup
- **D415:** about **42 cm to the robot's RIGHT, 32 cm up, 30 cm forward of the base**, looking at the area
  ~18 cm in front of the base. That matches the sim twin (`twin.build(scene_cam_pos=(0.30,-0.42,0.32))`).
  It must not move after calibration (clamp it).
- **D435** on the printed wrist mount.
- **Marker:** print `hardware/config/aruco_marker_print.pdf` at **100 %**, check the 100 mm scale line, cut
  one marker (40 mm black square, white border) and glue it **flat** on the **right-hand side face of the
  gripper housing** (the side facing the D415 when the gripper points down). Measure the black square;
  if it isn't 40.0 mm, put the real size in `marker.size_m`.
- **Workspace:** clear the table within 40 cm of the base. Robot base on the table surface.
- **Cube:** measure its edge length (default in code: 30 mm; update `CUBE` in `sim/twin.py` and in the
  config once known).

### 5.5 Running order on hardware (each step must pass before the next)
1. `python hardware/joint_check.py`
   - Before running: torque off, place the arm **by hand** in a raised pose (gripper ≥ 10 cm above the
     table), hand on the power switch.
   - Each joint moves 8° and back at 8°/s; you confirm the direction.
   - Writes signs and gripper direction to cell.json.
   - **Commit and push `hardware/runs/joint_check_*`.**
2. Calibration (`calibrate.py`, being written next):
   - plan ~30 poses in sim;
   - visit them (marker detections + joint readings);
   - solve;
   - write `config/calib_d415.json` + refined joint offsets;
   - verify: overlay the model on the live D415 image, plus a table-plane check (should be ~0 mm, normal
     ~ +z);
   - check: if the reprojection error is large, a sign is wrong, so go back to step 1.
3. Touch test: the fingertip goes to 5 points 2 cm above marked table spots; measure the error with a ruler
   (target < 5 mm).
4. Cube localization (D415 depth: table-plane removal plus a colour mask, giving cube x, y, yaw), verified
   against the touch test.
5. First grasps at 50 % speed without perturbations, then tune the perturbation ranges so ~50 % hold
   (session 0, pre-registered rule).

### 5.6 Still to build (in this order)
1. `hardware/calibrate.py`: command-line wrapper (plan / collect / solve / verify / apply) around
   `grip_live/calib.py`, with `--sim` mode.
2. `cube_localize.py`: D415 depth plane fit + colour mask, giving cube pose in the base frame; tested in sim
   with the rendered depth.
3. `grasp_executor.py`: real version of `twin.grasp_trial`.
   - Each trial: localize, perturb, approach, close, lift, hold, label (D415 depth: cube top above the table
     after the lift), release, reset.
4. Recorder: per trial, store both RGB streams, D415 depth, joints, commands, phase timestamps,
   perturbation and auto-label. Use a LeRobot-style folder with parquet + mp4.
5. Data collection: ~1,000+ trials over several sessions with varying lighting and cube positions.
6. Models:
   - zero-shot transfer of the Alkatt-trained tmv (wrist view only);
   - fine-tuning;
   - training from scratch;
   - adding depth tokens;
   - same baselines and protocol as v2 (pre-register first).
7. Live monitor on the laptop:
   - DINOv2-B features per new frame into a 16-frame ring buffer;
   - tmv at t_close − h;
   - Platt calibration;
   - if p(held) < τ, don't close: re-localize and retry (max 3 tries).
   - Measure latency (target: well under 1/30 s per frame on the RTX 4060).
8. Closed-loop experiment (pre-registered; arm order randomized and blocked):

   | Arm | Abort/retry rule |
   |---|---|
   | A | no monitor |
   | B | retry after a failed lift |
   | C | GRIP pre-close abort |
   | D | C + B |

   - Metrics: success within 3 tries, time to success, false aborts.
   - Cluster bootstrap over sessions.

### 5.7 Safety rules (hardware)
- Every new motion type runs in the twin first (`--sim`).
- First real runs: slow speed, low `max_relative_target`, a hand near the power switch, nobody's hands in
  the workspace.
- Never raise the safety limits in cell.json without re-running the sim tests.
- On any exception the controller holds position; LeRobot disables torque on disconnect, so the arm will
  sag. Support it before stopping a script.

---

## 6. Working agreement (server ↔ laptop)
- Code is written and tested on the server and pushed to GitHub; the laptop `git pull`s.
- The laptop runs hardware scripts and **commits their small outputs** (`hardware/runs/...`, config changes)
  and pushes; the server pulls and reviews.
- Large data (recorded trials) is copied with `scp`/rsync to the server, not committed.
- Shared server: be gentle (nice, one GPU, clean up). Never touch teammates' branches in other repos.

## 7. Open decisions / needed from the user
- **Course rubric** for the final report.
- **Cube size** and bowl description.
- **Camera serials, COM port**, and whether the D435 is mounted.
- Whether GRIP-Live results go into the course report (as a preliminary section) or are a separate follow-up.
