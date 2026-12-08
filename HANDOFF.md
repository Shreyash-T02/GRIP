# GRIP — Handoff (state as of 2026-11-26)

GRIP = **G**rasp **R**esult **I**nference before **P**ickup. It predicts, *before* an SO-101 arm closes its
gripper, whether the grasp will hold the cube. It started as the CSCI-467 project (midterm 30/30); the final is
due 2026-12-07. It is now being extended to a live system on our own robot (**GRIP-Live**).

This file is the single source of truth for "where are we, why, and what's next". Keep it updated.
The ordered plan for both machines (v2 finish + testing, new dataset, hardware, world model) is `ROADMAP.md`.

---

## 0. TL;DR

| Part | Status |
|---|---|
| v2 offline study: automatic labels, new model, analyses, figures | **Done** (sections 2–4) |
| Final report text | **Not started** (rubric still needed) |
| v2 verification: clean-clone reproduction + test suite | **Done 2026-11-27**: every number reproduces bit-exactly from raw video (`repro/`), tests 36/36 (`tests/run_tests.py`); found and fixed a crash in `train_v2 --frac` (no reported number affected) |
| Own-robot trials -> v2 feature format (`pipeline/features_live.py`) | **Done, tested on sim trials** (encoder identical to features_v2) |
| GRIP-Live: sim twin, IK, scripted grasp, safety layer | **Done, tested in sim** |
| GRIP-Live: joint check (`hardware/joint_check.py`) | **Done on the real arm 2026-11-29 (H2): all signs +1, gripper 0 = closed; see ROADMAP laptop status** |
| GRIP-Live: kinematic + D415 calibration (`hardware/calibrate.py`) | **Done, tested in sim** (incl. noise, wrong sign, wrong marker size, off-nominal camera). Real arm (H3, 2026-12-01): camera placed, runs blocked by a weak elbow servo (old arm was built from leader-kit 1/191 / 1/147 servos). New all-1/345 follower arm built and calibrated 2026-12-06 (`config/calibration/newarm_20261206`); H2 done; H3 calibration PASS and applied (collect 5, ~0.75 mm), confirmed by collects 6/7 (corrections ~0); hover heights within 2 mm; touch test by pen marks limited by marking (~2.5 mm rms after a fitted marking offset); H3 ACCEPTED 2026-12-08 by the user; H4 PASSED 2026-12-08 (colour top-square fit, ruler steps confirmed by the user); H5 next; see ROADMAP laptop status |
| GRIP-Live: cube localization (`hardware/localize.py`, `grip_live/cube.py`) | **Done, tested in sim** (median 2 mm / 0.4° with D415-like noise and calibration error); next: run on the real arm |
| GRIP-Live: grasp executor + automatic label + automatic reset (`hardware/grasp_executor.py`, `grip_live/grasp.py`) | **Done, tested in sim** (100-trial unattended session: 67 % held; vision label = sim truth 100/100 after threshold tuning, 50/50 on a fresh seed); next: run on the real arm |
| GRIP-Live: recorder (`grip_live/record.py`, built into `grasp_executor.py`) | **Done, tested in sim**; records the D415 now, the D435 as soon as its serial is in cell.json |
| Training on own data, live monitor, closed-loop experiment, world-model comparison | Planned (section 5.6) |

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
    calib.py         pose planning, collection, 15(+1)-parameter calibration solver, table-plane fit
    record.py        per-trial camera recording at the control rate (non-blocking LeRobot read_latest)
    grasp.py         grasp planning (4 yaw choices, jaw-side check, hover), trial state machine, label, reset
    cube.py          cube pose from D415 depth (table RANSAC, arm masking, top-face blob, robust square fit)
  joint_check.py     step 1 on hardware (signs, gripper direction)
  calibrate.py       step 2 on hardware: plan | collect | solve | verify | apply (all accept --sim)
  localize.py        step 3 on hardware: cube x, y, z, yaw in the base frame (--sim, --watch, --no-arm)
  grasp_executor.py  step 5 on hardware: grasp trials with perturbations, auto label, auto reset (--sim, --no-pert)
  sim_harness.py     sim stand-ins so hardware scripts run with --sim
  WORKFLOW.md        which machine does what (laptop = robot + live inference, server = everything else), sync, demo
  sync_runs.py       laptop -> server: copies each finished trial over scp while the robot keeps working
  watch_runs.py      server: checks trials as they arrive (labels, recordings, timing); --follow
  sim/twin.py        MuJoCo twin of the cell (table, cube, D415, D435), scripted grasp trial
  sim/*.py           tests: test_grasp, sweep, batch, offset_search, test_marker, test_calib, test_calib_robust,
                     test_cam_placement, test_depth_align, test_urdf_fk, test_cube
  config/cell.json   ALL hardware settings (ports, camera serials, joint map, safety limits, marker)
  config/aruco_marker_print.pdf   print at 100 %
  setup_assets.py    fetches the SO-101 model (TheRobotStudio/SO-ARM100, pinned commit)
  requirements-laptop.txt
  runs/              outputs from the laptop (commit them so they can be reviewed on the server); runs/sim/ = sim runs, git-ignored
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
- **Start and end at rest (2026-12-06):** `calibrate.py collect`, `localize.py` and `grasp_executor.py`
  refuse to start unless the arm is folded in `poses.rest_down` (recorded with
  `tools/laptop_diag/record_rest.py`). They unfold slowly to the park pose `poses.rest` (10 deg/s,
  `robot.rest_speed_deg_s`) and park back at the end. The folded rest is outside the normal safety envelope,
  so the rest <-> park step uses a narrow check (`rest.corridor_check`). Sim test: `hardware/tests_rest_sim.py`.
  `joint_check.py` is the exception: it verifies the joint signs before any absolute move.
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
  - **self-collision** (MuJoCo collision check of the robot model at every checked pose; added after the
    executor sim found a joint-space path where the wrist-camera mount hits the shoulder);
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
- **Cube localization** (`grip_live/cube.py`, `sim/test_cube.py`, `localize.py --sim`).
  - Method (geometry only; colour is an optional extra gate, `--color h_lo h_hi`):
    1. median of 5 depth frames, 5x5 median filter, back-project into the base frame with `T_cam_base`;
    2. live RANSAC table plane (absorbs a slightly tilted table or base spacer);
    3. robot removed by distance to its FK link polyline;
    4. "top face" = height within ±6 mm of the cube edge **and** surface normal vertical (drops side faces,
       flying pixels and the edges of other objects);
    5. blob whose two fitted sides both match the cube edge; robust oriented-square fit gives centre and yaw
       (mod 90°, in [−45°, 45°)); size and height checks set `ok`. Grasp code must refuse a detection that is
       not `ok`.
    6. (2026-12-08, real D415) `refine_rgb`: the colour image is warped onto the top-face plane (height from
       depth) and the exact 30 mm square is fitted to the edges there (centre +-2 cm, yaw mod 90). Replaces the
       depth blob's x, y, yaw, which were 9-14 mm off toward the far side and 20-40 deg noisy on the real camera.
       The depth values stay in `det.depth_xyyaw`. Off for the lift check (`refine=False`).
  - **Arm pose while localizing: `poses.observe`** (= ready panned 90° to the robot's LEFT, away from the
    D415). In `ready`/`rest` the arm hides 27–35 % of the workspace from the camera; in `observe`, 0 %.
  - Test (100 random cubes, distractor box on the table, D415-like depth noise + 2 % dropout + flying
    pixels, `T_cam_base` deliberately off by 0.3° / 1.5 mm): found 100/100, all `ok`; xy error median
    2.0 mm, p95 4.1, max 5.1 mm; yaw error median 0.4°, max 2.7°. Grasping from the estimate: 39/40 held.
    Noise-free: 1.0 mm / 0.1°.
- **Grasp executor** (`grip_live/grasp.py`, `grasp_executor.py --sim`). One trial:
  observe (localize) → choose grasp → hover (4 cm above the pregrasp, jaws closed) → pregrasp → open →
  descend → **close** (`t_close`) → lift 5 cm → hold 1.5 s → label → reset.
  - **Grasp choice:** the cube is square, so all four yaws yaw + k·90° are tried with *signed* IK (the jaws
    are not symmetric: the site is on the fixed jaw). An FK check that the jaw centre lands on the target
    rejects solutions with the fixed jaw on the wrong side; this bug was found and fixed here. The best safe,
    collision-free plan wins.
  - **Perturbation** is applied in the chosen grasp frame (dx along the closing axis, dy across it, dz up,
    dyaw). If the perturbed grasp is unreachable, a new one is drawn; `n_redraw` is logged.
  - **Label (vision, in place):** at the end of the hold, with the arm still up, the D415 counts pixels
    8–45 mm above the table within 12 cm of the cube's original spot. The robot base (r < 9 cm) and a 3 cm
    band around the lifted arm are excluded. ≥ 150 px → not held; < 45 px → held; in between → unsure.
    - This catches a cube left flat, pushed aside or tipped onto an edge. An earlier "flat cube top" rule
      missed a tipped cube.
    - Carrying the cube to the observe pose before labelling was tried and dropped: the twin's fingertip
      grasps lose the cube when the arm swings, and the label should mean "lifted and held".
  - **Label (stall):** gripper position at the end of the hold vs `grasp.grip_empty_max`. Meaningless in sim
    (the twin's jaws close fully even when holding), so it must be tuned on hardware.
  - **Reset:** a held cube is put down at a random spot (r 16–24 cm, ±30°, random yaw); a dropped cube stays
    where it fell. Either way the next trial re-localizes, so sessions run unattended. A cube that is out of
    reach or not seen → the script asks you to move it.
  - **Sim sessions** (twin perturbations, unattended; ~28 s of robot time per trial, so expect ~2 trials/min
    on hardware):
    - Tuning run, 100 trials (seed 7): 67 held. The vision label matched the sim ground truth (cube > 2 cm up
      at the end of the hold) once the thresholds were set from this run. Pixel counts: held ≤ 191 px, not
      held ≥ 418 px → `table_px_min` 300, `held_px_max` 250.
    - Fresh run, 50 trials (seed 11), thresholds fixed: **50/50 correct**, 0 unsure. Held ≤ 236 px, not held
      ≥ 1,135 px. The margin on the held side is thin, so **re-tune both thresholds in session 0 on
      hardware** (real depth noise differs).
    - Human resets (cube out of reach): 3 per 100 trials in sim.
    - Hold rate 58–67 % with the twin ranges; on hardware, tune the ranges for ~50 %.
  - Found and fixed on the way:
    - the sim controller advanced only ~2 ms of physics per 33 ms waypoint;
    - a jaw-side flip in yaw choice;
    - a **self-collision** path (wrist-camera mount into the shoulder), now checked in `Safety` for every move.
- **Recorder** (`grip_live/record.py`; on by default in `grasp_executor.py`, `--no-record` to skip).
  - On every 30 Hz control tick it grabs the newest frame of every configured camera without blocking: LeRobot's
    RealSenseCamera reads in its own thread and `read_latest` peeks. So recording cannot slow the arm (sim: 7 ms
    per tick including rendering).
  - Recorded from the hover move until the label, i.e. approach → descend → close → lift → hold. The place
    motion is not recorded.
  - Per trial, `runs/grasp_*/trials/NNNN/`:
    - `<cam>.mp4`: RGB at 30 fps;
    - `<cam>_depth.npz`: raw uint16 mm depth, unaligned (depth-sensor frame), 2× downsampled, every 3rd tick.
      Align offline with the camera info in `session.json`;
    - `frames.json`: per tick time, phase, measured and commanded joints, per-camera status.
  - Size: ~6 MB per trial with the D415 only, ~9 MB with the D435 too, so 1,000 trials ≈ 6–9 GB.
    `trials/` is git-ignored; copy it to the server with `scp -r` or `rsync`. `trials.jsonl` and
    `session.json` are committed.
  - **Cameras:** whatever has a serial in cell.json. Today only the D415 (scene RGB + depth). When the D435 is
    mounted, put its serial in `cameras.d435.serial` and it is recorded too. It is not used for
    localization or labels, so no other change is needed.

### 5.2b Alignment with official LeRobot / SO-101 resources (checked 2026-11-26)
- **Robot model:** MJCF and URDF from TheRobotStudio/SO-ARM100, pinned commit (`setup_assets.py`).
  - `sim/test_urdf_fk.py` shows our MuJoCo kinematics match the official `so101_new_calib.urdf` (the file LeRobot's
    `RobotKinematics` uses, with target frame `gripper_frame_link`): position within 0.004 mm over 200 random
    poses, identical joint limits.
  - Orientation differs only by a fixed axis relabelling: our approach axis is URDF +z, our closing axis is URDF −x.
- **Zero convention:** SO-ARM100 README: "new calibration: each joint's virtual zero is set to the middle of its
  joint range". That is what LeRobot's `use_degrees=True` gives after `lerobot-calibrate`: (min + max) / 2 of the
  swept range.
- **Gripper:** SO-ARM100 README: LeRobot gripper 0 = fully closed, 100 = fully open (our default; joint_check
  still verifies it).
- **Arm I/O:** official `SO101Follower` / `SO101FollowerConfig` (use_degrees, max_relative_target,
  disable_torque_on_disconnect).
  - The only change is `_safe_configure`: identical to LeRobot 0.6.1's `configure()` plus a goal-position sync.
    It refuses to run with any other LeRobot version.
- **Cameras:** official `lerobot.cameras.realsense.RealSenseCamera` / `RealSenseCameraConfig`, the same class
  `lerobot-record` uses.
  - LeRobot does **not** align depth to colour (its depth is raw uint16 mm in the depth sensor's frame), so we read
    the factory intrinsics, depth→colour extrinsics and depth scale from its `rs_profile` (Intel pyrealsense2)
    and reproject.
  - Test (`sim/test_depth_align.py`): 0.4 mm median error, against about 20 mm if LeRobot depth is used as-is.
- **Official docs used:** huggingface.co/docs/lerobot/so101 (calibration: start with all joints mid-range, then
  sweep each joint through its full range), /cameras (RealSense config, `lerobot-find-cameras realsense`),
  /phone_teleop (URDF + `gripper_frame_link`).

### 5.2c Calibration robustness (sim, `sim/test_calib_robust.py`, `sim/test_cam_placement.py`)
- With 0.5 px corner noise, 0.15° encoder noise and 1-tick quantisation, the **end-to-end fingertip error** (cube
  seen by the camera, then calibrated IK, then the real joints) is **1.0 mm mean, 2.3 mm worst** over 27 grasp
  poses × 10 runs. The grasp tolerates about ±5 mm.
  - The camera pose and the joint offsets are individually less certain (~2 mm, ~0.5°), but their errors cancel
    in the workspace.
- The quality gates catch:
  - a wrong joint sign (rms 48 px → FAIL);
  - a wrong `marker.size_m` (fitted size 39.8 vs configured 42 → FAIL).
- The planned poses still see the marker in 53–60 of 60 poses with the D415 up to 10 cm off the planned spot.
- Default: 60 poses at ≤ 20°/s, about 8 minutes.

**Test environment on the server:** `hardware/.venv-lr`, a venv layered on `~/lerobot-env` (via a .pth file),
plus mujoco 4.0.1 and the pyrealsense2 version LeRobot pins. It mirrors the laptop env;
`hardware/.venv` is the plain sim venv.
```bash
cd ~/grip/hardware; export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
.venv-lr/bin/python calibrate.py plan --sim && .venv-lr/bin/python calibrate.py collect --sim && .venv-lr/bin/python calibrate.py solve --sim
```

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
- **Cube:** measure its edge length (default in code: 30 mm) and put it in `cube.edge_m` in
  `config/cell.json` (also `CUBE` in `sim/twin.py`). A matte, non-black cube is best for D415 depth;
  very shiny or black surfaces give holes.

### 5.5 Running order on hardware (each step must pass before the next)
1. `python hardware/joint_check.py`
   - Before running: torque off, place the arm **by hand** in a raised pose (gripper ≥ 10 cm above the
     table), hand on the power switch.
   - Each joint moves 8° and back at 8°/s; you confirm the direction.
   - Writes signs and gripper direction to cell.json.
   - **Commit and push `hardware/runs/joint_check_*`.**
2. Calibration:
   ```
   python hardware/calibrate.py plan       # (already done; re-run only if marker/camera spot changes; uses cameras.d415.nominal_pos)
   python hardware/calibrate.py collect    # arm visits 60 poses, ~8 min; type 'go'
   python hardware/calibrate.py solve      # must print PASS for all gates
   python hardware/calibrate.py verify     # overlay + table plane; look at runs/calib_*/verify_overlay.jpg
   python hardware/calibrate.py apply      # writes config/calib_d415.json + joint offsets into cell.json
   python hardware/calibrate.py collect && python hardware/calibrate.py solve   # 2nd round: corrections ~0
   ```
   - Then commit and push `hardware/runs/calib_*` and `hardware/config/`.
   - A FAIL with huge residuals means a sign is wrong (back to step 1). A size FAIL means: measure the printed
     marker.
3. Touch test: the fingertip goes to 5 points 2 cm above marked table spots; measure the error with a ruler
   (target < 5 mm).
4. Cube localization:
   ```
   python hardware/localize.py --watch     # arm pans to 'observe'; live overlay; move the cube around, q quits
   ```
   - Green square on the cube = `ok`. Check: put the cube on 3–4 ruler-measured spots and compare x, y
     (target < 5 mm), rotate it and compare yaw. `table` should read within a few mm of 0.
   - Commit and push `hardware/runs/cube_*`.
5. Grasp trials:
   ```
   python hardware/grasp_executor.py --n 5 --no-pert --speed 15    # first: nominal grasps, slow; watch each one
   python hardware/grasp_executor.py --n 30                         # then with perturbations
   ```
   - Check in `runs/grasp_*/trials.jsonl` that `vision_held` matches what you saw, and look at `grip_hold`
     for held vs empty closes; set `grasp.grip_empty_max` in cell.json between the two (the stall label).
   - Then tune the perturbation ranges so ~50 % hold
   (session 0, pre-registered rule).

### 5.6 Still to build (in this order)
1. ~~Cube localization~~ **done** (`localize.py`, see 5.2).
2. ~~`grasp_executor.py`~~ **done** (see 5.2). Original plan: real version of `twin.grasp_trial`.
   - Each trial: localize, perturb, approach, close, lift, hold, label (D415 depth: cube top above the table
     after the lift), release, reset.
3. Recorder: per trial, store both RGB streams, D415 depth, joints, commands, phase timestamps,
   perturbation and auto-label. Use a LeRobot-style folder with parquet + mp4.
4. Data collection: ~1,000+ trials over several sessions with varying lighting and cube positions.
5. Models:
   - zero-shot transfer of the Alkatt-trained tmv (wrist view only);
   - fine-tuning;
   - training from scratch;
   - adding depth tokens;
   - same baselines and protocol as v2 (pre-register first).
6. Live monitor on the laptop:
   - DINOv2-B features per new frame into a 16-frame ring buffer;
   - tmv at t_close − h;
   - Platt calibration;
   - if p(held) < τ, don't close: re-localize and retry (max 3 tries).
   - Measure latency (target: well under 1/30 s per frame on the RTX 4060).
7. Closed-loop experiment (pre-registered; arm order randomized and blocked):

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
- The self-collision check uses the MuJoCo model of the arm + wrist-camera mount. If the real D435 mount
  sticks out further than the model's, keep the first runs slow and watch the wrist near the shoulder.
- On any exception the controller holds position; LeRobot disables torque on disconnect, so the arm will
  sag. Support it before stopping a script.

---

## 6. Working agreement (server ↔ laptop)
Full version, with commands and the demo plan: `hardware/WORKFLOW.md`.
- Code is written and tested on the server and pushed to GitHub; the laptop `git pull`s.
- The laptop runs hardware scripts and **commits their small outputs** (`hardware/runs/...`, config changes)
  and pushes; the server pulls and reviews.
- Large data (recorded trials) is copied to the server by `hardware/sync_runs.py` (scp), not committed.
- Shared server: be gentle (nice, one GPU, clean up). Never touch teammates' branches in other repos.

## 7. Open decisions / needed from the user
- **Course rubric** for the final report.
- **Cube size** and bowl description.
- **Camera serials, COM port**, and whether the D435 is mounted.
- Whether GRIP-Live results go into the course report (as a preliminary section) or are a separate follow-up.
