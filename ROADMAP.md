# GRIP roadmap: finish v2 (DINOv2), test it properly, then the world-model proposal

Written 2026-11-27. The course final is due **2026-12-07** (10 days).

- This file is the order of work for both machines.
- `HANDOFF.md` = what exists and why.
- `hardware/WORKFLOW.md` = how the laptop and the server split the work.

Machines:
- **LAPTOP** = Windows, RTX 4060 8 GB. It has the robot, the D415, and later the D435.
- **SERVER** = lab server, 2× RTX 5080 16 GB, 48 cores. On the server:
  - **GPU0** = long v2 / DINOv2 jobs.
  - **GPU1** = hardware-data jobs and, later, the world model.
  - Always use `nice` and pin `CUDA_VISIBLE_DEVICES`.
- **YOU** = work only a person can do: at the robot, writing, decisions.

---

## 0. The order and why

1. **Part A (v2 / DINOv2)**
   1. Finish the offline study: write it up, test it properly, reproduce it.
   2. Test the model on **new data** recorded on our own SO-101. This is the real test of whether it works
      outside the Alkatt lab.
   3. Run it live (GRIP-Live).
2. **Part B (the original world-model proposal)** reuses everything from Part A:
   - the same robot and the same recorded trials;
   - the same automatic labels and the same folds and metrics.

   So the comparison "world model vs. GRIP" is fair and costs no new infrastructure.

**What goes in the Dec 7 report:** Part A offline (complete) + hardware data and transfer results as far as
they get. The closed-loop experiment and Part B come after Dec 7, unless the rubric needs them earlier.

---

## 1. Part A: how much of the DINOv2 work is left

### 1.1 Done

| Component | Where | Result |
|---|---|---|
| Data: 4 Alkatt eval sets, 1,830 closes, 1,412 eligible, 26 position groups | `pipeline/download_sources.py`, `segment_alkatt.py` | done |
| Automatic labels: gripper stall, OWLv2 wrist "cube in hand", timing, Dawid–Skene | `pipeline/*_rule.py`, `label_model.py` | holdout acc 0.983, κ 0.934; real attempts 0.966 |
| Label freeze + human-label validation (353 decisions, dev/holdout) | `splits/labels_v2_freeze.json`, `label_audit.py` | done, hashes frozen |
| Features: DINOv2-B and ResNet18, 3 cameras × 16 frames, causal | `pipeline/features_v2.py` | done |
| Models: tmv transformer, multi-view LogReg, midterm recipe, constant | `pipeline/train_v2.py` | tmv AUROC 0.940 (all), 0.845 (real attempts) |
| Pre-registration, grouped 5-fold CV, cluster bootstrap | `splits/protocol_v2.json` | done |
| Ablations (cameras, encoder, inputs, shuffled labels), horizon sweep | `results/v2/` | done |
| Addendum A1–A7: honest subset, calibration, fold seeds, cross-policy/position, label noise, saliency, abort monitor | `results/v2/addendum/` | done |
| Error analysis, 11 figures | `error_analysis_v2.py`, `report/figs_v2/` | done |

### 1.2 Still to do

| # | Item | Needed for | Effort | Who / where |
|---|---|---|---|---|
| A1 | ✅ **done 2026-11-27**, bit-exact (`repro/repro_report_2026-11-27.md`). **Reproduce from a clean clone:** re-run `logs/RUN_COMMANDS.md`; the headline numbers must match | report (credibility) | 0.5 day GPU, unattended | SERVER GPU0 |
| A2 | ✅ **done 2026-11-27**, 36/36 (`tests/run_tests.py`). **Automated tests:** a `tests/` folder (see 2.1) with fold leakage, causality, label-freeze hashes and metric code | report + safety for later changes | 0.5 day | SERVER (CPU) |
| A3 | ✅ **E1 done 2026-11-27** (`results/v2/external/REPORT.md`): frozen tmv AUROC **0.909 [0.82, 0.97]** on 606 untouched Alkatt attempts (internal 0.940); vs midterm recipe +0.335. E2/E3 (new cubes / other labs) not yet. **External public test set:** look for one more public SO-101 eval dataset with real failures (Megamix has none). If one exists, run the frozen labels and the frozen tmv on it zero-shot | report (generalization) | 0.5–1 day | SERVER GPU0 |
| A4 | **Report text** + tables from `results/v2`, reproducibility README | **report: the main deliverable** | 3–4 days | YOU write, SERVER drafts tables/figures |
| A5 | ✅ **done 2026-11-27**, sim-tested (`pipeline/features_live.py`, `tests/test_features_live.py`). **Own-robot data** (GRIP-Live sessions) → exporter into the v2 feature format | test on new data | 1 day code | SERVER |
| A6 | **Transfer evaluation on own data:** zero-shot, fine-tune, from scratch, + depth tokens | the real test | 1–2 days | SERVER GPU1 |
| A7 | **Live monitor** (DINOv2 ring buffer + tmv + Platt, abort/retry) | demo | 2 days code + laptop check | SERVER writes, LAPTOP runs |
| A8 | **Closed-loop experiment** A/B/C/D (pre-registered) | demo + strongest claim | 2–3 robot days | LAPTOP + YOU, SERVER analyses |

- **Must finish for Dec 7:** A1, A2, A4, plus whatever of A5–A6 the data allows.
- **Nice to have for Dec 7:** A3.
- **After Dec 7:** A7, A8. They need the D435 and a trained own-data model.

**The main risk for transfer:** v2 showed the wrist camera carries most of the signal (no wrist: 0.696).
- Until the D435 arrives, own-data models use the D415 view (+ depth).
- Expect a weaker scene-only number. Report it honestly as the "no wrist camera" setting.
- When the D435 arrives, compare wrist vs scene on the same sessions.

---

## 2. Testing: what "tested properly" means

### 2.1 Offline (server, automatic)

| Test | What it checks | Pass |
|---|---|---|
| T1 Reproduction | headline AUROCs re-computed from cached features and from raw video | within ±0.005 of the reported values |
| T2 Fold leakage | no episode / position group in two folds; both classes in every fold | assert |
| T3 Causality | every feature frame timestamp < t_close − h | assert on all attempts |
| T4 Label freeze | the label CSV and rule files match the hashes in `labels_v2_freeze.json` | assert |
| T5 Metrics | AUROC / bootstrap / ECE code against `sklearn` on synthetic data | assert |
| T6 Negative controls | shuffled labels ≈ 0.5; constant model ≈ 0.5 | in range |
| T7 Stability | 5 fold assignments (A3 of the addendum) | already done: 0.936 ± 0.006 |

### 2.2 New data (own SO-101)

| Test | What it checks |
|---|---|
| T8 Label validity | vision label vs gripper-stall label vs **your eye**. Check 50 trials by hand from the recorded video: agreement, plus each disagreement explained. This is the only human check, on our own new data |
| T9 Recording integrity | `watch_runs.py`: no dropped frames, all phases present, tick timing |
| T10 Zero-shot transfer | frozen Alkatt tmv → own trials, by session, with bootstrap CIs |
| T11 Own-data models | grouped CV by **session** (not by trial), pre-registered in `splits/protocol_live.json` *before* the models are run |
| T12 Perturbation sanity | P(held) falls with offset size; the model's p(held) should follow it |
| T13 Replay test of the live monitor | feed recorded trials through the live code: it must give the same p(held) as the offline code (max abs diff < 1e-3) |
| T14 Latency | live monitor per frame on the RTX 4060: p99 < 33 ms |

### 2.3 Hardware (each step before the next; HANDOFF 5.5 / 5.7)

All of these run in `--sim` on the server first, then on the laptop slowly: joint check → calibration
verify → localization against a ruler → nominal grasps → perturbed grasps → speed ramp.

---

## 3. The new dataset (own SO-101)

| Item | Plan |
|---|---|
| Size | ≥ 1,000 trials in sessions of 50 (≈ 20 sessions). The original proposal had 150 local attempts; this is about 7× that |
| Mix | target held ≈ 50–65 % via the perturbation ranges (sim gives 58–67 %) |
| Variety between sessions | lighting (lamp on/off, time of day), cube start area, background clutter, later 2–3 cube colours |
| Cameras | phase 1: D415 only (RGB + depth). Phase 2: D415 + D435 wrist; record ≥ 400 trials there |
| Per trial | scene mp4, depth npz, (wrist mp4), 30 Hz joints + commands, phase times, perturbation, vision + stall labels |
| Split | by session; 20 % of sessions held out completely and touched once at the end |
| Format | own folders (now) + an exporter to LeRobot dataset format (needed for Part B and for sharing) |
| Storage | ~6 MB/trial (D415) → ~10 GB total; server disk has 1.4 TB |

---

## 4. Sequence: who does what, and what runs at the same time

Each row is one block. Rows in the same block run **in parallel**. Dates are targets.

### Block 1: Nov 27–29 (bring-up + v2 verification)

| LAPTOP + YOU | SERVER GPU0 | SERVER GPU1 / CPU | YOU (desk) |
|---|---|---|---|
| H0 `git pull`, env (HANDOFF 5.3), SSH key + `GRIP_SERVER` (WORKFLOW) | A1 clean-clone reproduction (unattended) | A2 tests T2–T6 | send the **report rubric** |
| H1 `lerobot-calibrate`, COM port + D415 serial into cell.json | | A5 exporter: trials → v2 feature format (tested on sim sessions) | report outline |
| H2 `joint_check.py` (real) | | | ✅ cube edge 30 mm (set 2026-11-27) |
| H3 marker on the gripper, D415 clamped, `calibrate.py` collect/solve/verify/apply | | | |
| H4 `localize.py --watch` against a ruler (target ≤ 5 mm): ✅ 2026-12-08 run 4 (colour top-square fit), user confirmed the ruler steps | | | |

*Gate:* calibration verify and the ruler check pass. Without them, no grasps.

*Laptop status 2026-11-28* (Codex handoff merged; details in `hardware/HANDOFF_LAPTOP.md`):
- H0 **done 2026-11-29**: key login to `pillar-of-autumn` (`GRIP_SERVER` set), `sync_runs.py --selftest`
  PASS (round trip median 5.1 ms / p95 6.5 ms, 9.9 MB/s).
- H1 done: motor calibration matches the verified file.
- H2 **done 2026-11-29**: `joint_check.py` run twice (`runs/joint_check_20261129_193757`, `_194432`); all five
  signs +1, gripper 0 = closed / 100 = open (run 1 answer; run 2's gripper prompt got an empty answer and was
  corrected by hand in cell.json). Run 1: elbow folded 10.4 deg and did not return (stuck ~8 deg off its goal
  for the rest of the run, elbow 35 C, no servo fault; registers in `elbow_registers_after.json`). Run 2 in a
  different pose, hands off: elbow folded 10.0 deg and came back. Elbow overshoots ~2 deg under load; watch it
  in H3. A second camera is now connected (serial not in cell.json yet).
- H3 **in progress; was blocked on the elbow servo (2026-12-01), new arm built 2026-12-06 (below)**. Branch `laptop/h3-calibration`.
  - D415 placed and clamped (front-right, 42 cm above the table, tilted down 42 deg; marker 35 px at 54 cm,
    seen 100 %). `cameras.d415.nominal_pos` = [0.29, -0.43, 0.42], estimated from one marker view (FK + ArUco
    PnP + depth table plane), not the tape (tape put the camera ~8 cm too far). The D435 needs USB 3 cables
    (both cameras on USB 2.1 drop the D415 to ~1 fps); serial 927522073127, left out of cell.json for now.
  - Four real `calibrate.py collect --speed 10` runs, none completed (no calib data saved: collect only writes
    `calib_data.npz` at the end). Causes, in order: start pose violated joint limits (folded rest); tip
    sagged under the 8 cm floor so every later path was "unsafe"; elbow could not lift; elbow sagged 19 deg
    at pose 10 and the next lift tripped the 20 deg tracking abort. Each abort disconnects -> torque off ->
    the arm drops (no damage so far).
  - **Root cause: elbow_flex cannot lift the forearm.** Elbow-only test (`hardware/tools/laptop_diag/
    elbow_test.py`, log `runs/elbow_test_20261201/log.json`): asked to straighten 10 deg it moved 1 deg; load
    rose linearly to 37 % / 0.53 A at 8 deg error, no status flags, voltage fine. LeRobot's 8 deg
    max_relative_target clamp x P=16 caps the elbow at ~37 % effort; the model says the forearm needs
    0.4-0.5 N m in every camera-visible calibration pose (none below 0.30 N m exists). Other joints are fine.
    **Confirmed (2026-12-01): the elbow was a 1/191 leader-kit servo.** Register profile of the old arm:
    every joint except shoulder_lift had Phase 76 / Max_Volt 12.0 (leader kit = 1/191 / 1/147 everywhere
    except a 1/345 shoulder_lift), i.e. the old arm was built from the leader kit.
  - Workarounds tried (all in `hardware/tools/laptop_diag/`): poses ordered so the elbow only folds
    (`reorder_poses.py`), planned 3 cm above the tip floor (`plan_margin.py`), start pose checked read-only and
    the pose list trimmed to the held elbow angle (`check_start.py --trim`). The sim dry run passes all gates.
  - **TEMPORARY safety values in cell.json for H3 only, restore after calibration:** `tip_z_min` 0.03 (normal
    0.006; set at the user's request, poses are planned at >= 11 cm) and `r_max` 0.29 (normal 0.34).
  - Voltage: wrist_roll 6.4 V single outliers only (known glitch). An earlier run (2026-11-29) also showed
    gripper 5.5 V / wrist_flex 6.3 V single samples under load.
- **New follower arm (2026-12-06).** Loose servos bench-tested first (`laptop_diag/bench_motor.py`,
  `bench_sweep.py`): six pass as 1/345 (free speed 86-95 deg/s at 30 % torque, Phase 12 / Max_Volt 8.0).
  Two "defective" replacement elbow servos (only drove upward) passed after a power cycle: **after any ID or
  calibration write, power-cycle the servos before motion.** New arm: all six servos 1/345 (model 777), IDs
  1-6 set one at a time (`laptop_diag/set_joint_id.py`), power-cycled, full `lerobot-calibrate` into
  `config/calibration/newarm_20261206` (spans within 5 % of the old arm); `cell.json` points there.
  Bus at 7.2-7.4 V idle (first gripper read 6.9 V).
  - H2 on the new arm **done 2026-12-06** (`runs/joint_check_20261206_155216`): all five signs +1, gripper
    0 = closed. Measured for +8 deg: roll 6.9, wrist_flex 7.9, elbow 9.3, lift 10.5, pan 7.7. Run in a reaching
    pose (tip ~33 cm forward, 16 cm up): after its test shoulder_lift stayed ~10 deg forward of its goal
    (LeRobot clamped the return to 8 deg per step), i.e. gravity load at near-full reach. Watch lift tracking
    in H3. Still to do: shoulder_pan `offset_deg` (-23.2) is the old arm's value and calibrate.py does not
    solve it; re-measure with the arm pointing straight forward. The D415 view changed; re-check its pose.
  - 2026-12-06 H3 on the new arm: pan offset 18.6 (pointing forward), D415 re-placed (viewer all green) and
    re-estimated; every real run now starts folded in `poses.rest_down` and parks back (grip_live/rest.py).
    Collect 1: all poses refused (elbow sags 5.4 deg at park -> model tip 2.3 cm < 3 cm floor); floor 1.5 cm at
    the user's request, park handles the sag (rest_test OK). Collect 2 (`runs/calib_20261206_163245`, partial):
    shoulder_lift sagged 7-17 deg at low far-out poses (tip 4-6 cm up, reach 27-29 cm, gravity load 0.5-0.6 N m;
    LeRobot's 8 deg clamp x P=16 caps the effort) until the gripper reached the table at pose 7; and the marker
    was detected in 1/8 poses (paper curled, white border missing on two sides, servo cable over a corner).
    Fixes: `calibrate.py plan` limits (tip >= 8 cm, reach <= 25 cm, gravity load lift <= 0.40 / elbow <= 0.46
    N m) -> 30 poses; marker to be re-stuck flat with a full white border, cable routed away.
    Then: marker re-stuck (viewer all green, 37 px at 52 cm), D415 moved and re-estimated (0.378, -0.365, 44 cm up,
    tilt 52 deg), new rest_down recorded; plan re-run -> 60 poses from 145 candidates (margin 50 px), NN-ordered.
    Sim collect 60/60 + solve all PASS. Next: real collect 3 at 10 deg/s.
    Collect 3 (`runs/calib_20261206_170447`): 47/60 detected, solve rms 1.51 px (FAIL by 0.01). Cause: the
    single-view camera estimate was ~10 cm off, so the marker sat on the top image edge; the 3 worst poses (4 px)
    had corners 4-5 px from the edge. Fix: `solve` drops detections < 10 px from the edge (`--edge-min`) ->
    39 poses, rms 1.03 px, held-out 0.92 px (~0.7 mm), all PASS; offsets lift 3.1 / elbow -7.3 / wrist 1.1 deg.
    The sim look-at camera disagrees with the real view by 50-70 px (real camera rolled ~10 deg + joint
    corrections), so `plan --cam-model RUN` now predicts visibility with the solved real model
    (`calib.RealModel`, matches detections to ~1 px). With the camera where it is, only ~17 poses have tip >= 8 cm
    and a 35 px margin; tip >= 6 cm gives 60. Voltage: isolated gripper dips to 5.8 V during collect 3 (median 7.1 V).
    Instead the D415 was re-aimed with `tools/laptop_diag/tilt_viewer.py` (live camera pose from the marker at rest;
    agrees with the collect-3 solve to ~1.5 cm): ALL OK, 246 calib poses visible (was 11), roll +2.3 deg (was -8.7),
    grasp area in view. Collect 4 planned with `plan --cam-model runs/calib_20261206_170447 --cam-pose tilt_cam.json`:
    60 poses from 205 candidates (tip >= 8 cm, 50 px margin); sim path check 60/60, parks OK.
    Collect 4 (`runs/calib_20261206_182406`): 60/60 detected, solve rms 1.95 px FAIL (held-out 1.43 px, ~1.25 mm).
    Poses 0-27 fit to ~0.5 px (first 30 alone: held-out 0.60 px); from pose 28 on errors jump to 2-7 px, marker
    ~3-4 px lower than predicted. The camera did not move (static background shifts < 1 px over the run), and no single
    step (base / marker / joint zero) explains the late poses -> something on the arm side loosened or crept during the
    run (base clamp, wrist/gripper screws, marker). More gripper voltage dips (down to 5.7 V, floor 5.5 V).
    Collect 5 (`runs/calib_20261206_185002`, same plan, after the user checked the arm): 60/60, rms 1.24 px,
    held-out 0.88 px (~0.75 mm), all PASS; offsets lift 5.5 / elbow -7.5 / wrist 1.0 deg (collect 4: 7.9 / -9.1 / 1.3).
    The worst poses are mostly the same pose indices as in collect 4 (pose-dependent, repeatable; not a time drift).
    APPLIED: jointmap offset_deg -> [18.6, 4.76, -6.64, 0.74, 5.71], config/calib_d415.json written; rest_down
    re-recorded under the new offsets. Collect 6 planned with `--cam-model` collect 5 (corrections not re-added):
    60 poses from 239; sim paths OK. Gripper voltage dipped to 5.6 V (floor 5.5 V).
    Collect 6 (`runs/calib_20261206_190805`, after apply): 60/60, rms 1.21 px, held-out 0.96 px (~0.83 mm), all
    PASS; corrections lift -0.39 / elbow +0.10 / wrist -0.18 deg (+/- 0.4-0.5) -> ~0: calibration confirmed.
    Camera (0.275, -0.473, 0.403) vs collect 5 (0.290, -0.464, 0.404). NOT applied (nothing to correct).
    Collect 7 (`runs/calib_20261206_192655`, user-run repeat): 60/60, rms 1.22 px, corrections -0.38 / -0.04 / -0.11,
    camera within 2 mm of collect 6 -> repeatable. Verify (collect 6): skeleton overlay sits on the arm; table plane
    offset -2.9 mm (OK, < 4) but tilt 3.1 deg vs the base frame (CHECK, > 1): normal (0.032, -0.043, 0.999), i.e. the
    table drops ~8 mm per 25 cm along +x and rises ~11 mm per 25 cm toward -y relative to the robot's base plane.
    Base not flat on the table (clamp / cable under it), or a depth-plane bias; to resolve before the touch test.
    2026-12-07: user re-seated the base; re-verify (collect 7 pose) unchanged: tilt 3.16 deg, offset -1.9 mm, overlay
    still on the arm (base did not shift measurably). Next: hover test (fingertip 3 cm above the table at 3 spots,
    gap measured by ruler) to tell real tilt from depth bias.
    Hover run 1 (2026-12-07): stopped at FRONT by a ruler-input parse error ("4cm"), fault path held + parked OK;
    FRONT model height 37.2 mm from measured joints (commanded 40), ruler ~40 mm. Input fixed (accepts mm or cm).
    Hover run 2 (2026-12-07, runs/hover_20261207_175338.json): ruler FRONT 40 / LEFT 38 / RIGHT 40 mm (commanded 40).
    Ruler minus FRONT: LEFT -2.0, RIGHT 0.0; level-table prediction -5.3 / -1.9, depth-tilt-real prediction -10.5 /
    +0.8 -> the table is level vs the base (RSS 14.5 vs 73 mm^2); the 3.1 deg verify tilt is a D415 depth-plane bias.
    No shim. Real tip landed within 2 mm of the commanded 40 mm at all 3 spots; the measured-joint model reads 2-6 mm
    low (37.8 / 32.4 / 35.9), worst at LEFT. Ruler resolution ~1 mm. Gripper dipped to 5.8 V once (known).
    Touch test tool `hardware/touch_test.py` (built + sim-tested 2026-12-07): gripper 2 cm above 5 points L (14, +10),
    FL (19, +6), C (17, 0), FR (19, -6), R (14, -10) cm; user pen-marks the table under the gripper point, then
    measures 6 dot-to-dot distances (C-L, C-R, C-FL, C-FR, L-R, FL-FR); pass = every |ruler - model| <= 5 mm.
    Distances because the base origin is not on the table (the pan offset is absorbed by T_cam_base). Keep the tape:
    the dots are base-frame spots for H4. Reach note: top-down at 7 cm stays under the 0.40 N m lift limit only to
    r ~0.20 m (x 0.22 already 0.45-0.46), so H4/H5 cube spots must sit within ~20 cm of the base.
    Touch run 1 (touch_20261207 first run): ruler entries mistyped (L-R > C-L + C-R, impossible), discarded; the
    tool now saves points first, lets you re-measure a pair, flags inconsistent triangles, has --measure.
    Touch run 2 (runs/touch_20261207_210724.json): FAIL. ruler - model (mm): C-L -3.8, C-R +8.3, C-FL -1.4,
    C-FR +2.0, L-R +2.5, FL-FR +3.1 (a 106 mm C-R entry was not a real reading; 110 is). Marking was by eye
    ("lowest gripper point"), but the model point is the FIXED-jaw tip at ~18 mm: parallax + which point = several
    mm. Redo with a toothpick pointer taped to the fixed jaw, ending ~5 mm above the paper, steel ruler, each
    distance read twice.
    Pan probe (runs/panprobe_20261207_212541.json): at the 7 cm poses pan reaches L/C/R within 0.3 deg, load ~20 raw.
    Touch run 3 attempt 1: at FL (2 cm) ALL 6 servos stopped answering ("no status packet"); afterwards goal ==
    present on every servo (= servo reboot) -> a servo power dip / connector, not USB. The fault message said
    "HOLDING" but the servos were limp (fix the message). Gripper dipped to 5.8 V just before. Arm re-folded.
    Touch run 3 (runs/touch_20261207_224012.json): FAIL by the raw 5 mm gate: ruler - model C-L +8.2, C-R +3.8,
    C-FL +5.1, C-FR +1.0, L-R +10.0, FL-FR +8.2. Pan at L within 0.3 deg this time (the 4.9 deg miss is
    intermittent). The right points use the gripper flipped 180 deg (other yaw representative), so a marked point
    that is not the model site moves differently left vs right. Fitting one gripper-fixed marking offset (2 params)
    leaves rms 2.6 mm / max 4.4 (run 3: 11 mm along the jaw width, 4 mm along the closing axis; run 2: 1 / 2 mm,
    rms 2.5): runs 2 and 3 marked different points. Conclusion: pen-marking under a jaw 18 mm up limits this test
    to ~5-10 mm; the arm geometry itself is consistent with the model to ~2.5 mm rms.
    OPEN (matters for H5): command vs achieved, from the measured joints, is NOT within 5 mm. At L (pan +35.5 deg)
    the pan stops ~4.3 deg short: y -12.5 mm (run 1 -12.6, hover LEFT -15), repeatable; other points x -2.5..-5.7
    mm (sag), y within 3 mm. `move_to` settles 1.5 s to 2.5 deg and then continues without an error. Next: find why
    the pan undershoots at +y (read-only: pan servo P gain / deadband / torque limit / cable drag) before H5.
    Next session plan (est. ~3-3.5 h, +30 min if the base must be re-levelled):
      1. hover_test.py re-run, 3 ruler readings (10 min) -> level: depth bias, go on / tilt: shim base, collect +
         solve + apply + verify (30 min)
      2. touch test < 5 mm: tool to build + sim (30 min), run (10 min)
      3. restore tip_z_min 0.006 / r_max 0.34 + sim regression (10 min)
      4. re-measure the wrist_roll offset (still 5.7, old arm) (20 min)
      5. reseat/swap the gripper cable (dips to 5.6 V) before H5 (10 min)
      6. H4 localize --watch < 5 mm (30-45 min)
      7. H5 grasp_executor --n 5 --no-pert --speed 15 + sync_runs (30-45 min)
      8. commit run npz/json (no images), docs, cleanup commands (15 min)
    Next: `calibrate.py verify` (torque on, no motion: table plane + overlay), then the touch test (< 5 mm), then
    restore tip_z_min 0.006 / r_max 0.34, re-measure the wrist_roll offset (still 5.7, old arm), H4 localize --watch.
- H3 ACCEPTED 2026-12-08 (user): evidence = calib held-out 0.88 px (~0.75 mm), collects 6/7 corrections ~0,
  hover within 2 mm, touch geometry ~2.5 mm rms with a fitted marking offset. Still open before H5: servo power
  reset (supply/connectors), intermittent pan undershoot at +y, restore tip_z_min 0.006 / r_max 0.34 (user's call),
  wrist_roll offset re-measure. rest.finish now says LIMP (not HOLDING) when the bus is lost and does not park.
- H4: localize.py got --speed (default 10 deg/s; observe path from park sim-checked).
  H4 runs 2026-12-08: (1) observe pan -90 was past the new arm's pan limit -> -78; (2) cv2.imshow missing -> Tk;
  (3) real top-face blob 19-23 mm (D415 smears the near edge at ~0.6 m) -> size gate >= half an edge (centre stable
  within 1.5 mm; static cube repeatability ~0.5 mm, yaw noisy ~8 deg std); (4) BLOCKER: the D415 has MOVED since
  collect 7 (2026-12-06): the current view differs completely from the calibration images (table corner / bed),
  projected touch dots land ~120 px off the pen dots, the rest-pose gripper ~150 px off. calib_d415.json no longer
  matches -> every H4 position so far is invalid. Next: re-aim (tilt_viewer, roll <= 3 deg, grasp area covered),
  re-plan calib poses for the new view, collect + solve + apply, verify, then H4 again.
  Redo 2026-12-07 evening: tilt_viewer fixed (it fitted the bed side as the table; tilt/roll now from the table
  plane, heading/position from the marker), camera re-aimed (roll 0.7 deg) and locked; plan 60 from 322 (needs
  --n-cand 40000). Collect 8 (calib_20261207_183116): 60/60, joints-free solve rms 0.74 px but shoulder_lift
  -4.16 deg (collects 6/7: -0.4). Hover 3 with the old offsets: ruler FRONT 40 / LEFT 35 / RIGHT 40 mm (a real
  4 deg would read ~31 or ~49) -> artefact. Applied the camera-only solve (new --fix-joints): rms 1.14 px,
  held-out 0.95 px (~0.84 mm), camera at (0.35, -0.47, 0.41) m; joint offsets unchanged. Verify: skeleton on the
  arm, table offset -3.7 mm, tilt 2.78 deg (the known depth bias). H4 run 3 (cube_20261207_191134, --save-frames):
  repeatability ~1.5 mm, +50 mm x step read +54.8; yaw from depth jumped 20-40 deg on a still cube. Offline on
  the saved frames: the depth blob centre is 9-14 mm too far from the camera (smeared camera-facing edge); a colour
  fit of the top square (image warped onto the top-face plane, cube.refine_rgb) and an independent silhouette fit
  agree within ~1-2 mm; yaw per frame within ~1 deg. Now used by localize_multi (lift check keeps depth only).
  Sim 5 seeds: <= 0.5 mm, <= 1.4 deg. Next: H4 rerun with ruler steps in x and y + a rotation.
  H4 run 4 (cube_20261207_195234, colour fit live): 10/10 OK; same-spot repeatability <= 1.2 mm / 0.5 deg; steps
  read +72.0 x (y -2.2) and +78.9 y (x -10.5); rotation read 43.5 deg for ~45. The user checked these against the
  ruler and confirmed them. The colour fit moved every reading 11-17 mm toward the camera vs the depth blob.
  H4 PASSED. Note: spots at x 330-340 mm are past top-down reach (~20 cm); H5 cubes go closer.
  Before H5: servo supply/connectors, pan undershoot at +y, tip_z_min/r_max restore (user's call), wrist_roll offset.
  Pre-H5 checks 2026-12-08: (a) read-only register dump (runs/regs_20261207_195718.json): all 6 answer, 7.2-7.3 V
  idle, 30-35 C, status 0; every servo P 16 / I 0 / D 32 (no integral). (b) Pan undershoot: move_to accepted any
  error < 2.5 deg after 1.5 s and went on silently; with P-only a stall short of the goal is expected. New
  core._trim: pan only, re-command goal = target + accumulated error (cap 5 deg, inside the servo range), until
  < 0.5 deg; residual in ctrl.last_trim and trial rec["trim_grasp"]. tests_trim_sim.py (fake stalling servo
  0/1/4.3/7 deg -> 0/0/0/2 deg). Not yet run on the real arm. (c) roll_check.py: open jaws around the cube, you
  square the cube to the pads, D415 re-reads its yaw -> wrist_roll offset correction (sim: injected +4/0/-6 ->
  +4.0/0.0/-5.7). Not yet run on the real arm. (d) Sim grasp regression: 0/8 held with the TEMPORARY tip_z_min
  0.015 / r_max 0.29 (jaws close 16 mm up the 30 mm cube and slip), 3/3 with 0.006 / 0.34 -> H5 needs them
  restored (user's call). Sim stall label read False on held cubes (grip -0.17): H6 tunes grip_empty_max.
  RESTORED 2026-12-08 at the user's go: tip_z_min 0.006, r_max 0.34. Sim regression: rest tests all PASS (incl.
  sagged park pose), 8 perturbed sim grasps held 6 (fails: dx -20 / dyaw +42, and dx -3 dy -3 dz +3), vision
  label = truth 7/8; roll_check sim +3 -> +2.7; trim test OK. Next: gripper cable reseat (you), roll_check.py on the
  real arm (first real run of the pan trim), then H5.
  roll_check real 2026-12-08: tries 1-2 cube out of reach (r 33 / 31 cm; now waits at observe). Try 3 at the C mark:
  pan trim worked (pan error 0.0 at the cube; lift/elbow/wrist/roll 0.3/0.8/1.1/1.7 deg), jaw yaw -16.3 vs planned
  -18.0. Then STOPPED: planned tip 7 mm (tip_z_min + 1), the arm sagged to 5 mm (3 mm after the hold), so the lift
  and the park were refused (path start below tip_z_min); torque off with the user holding the arm. No roll value.
  Fix (user chose option 2, safety check unchanged): grasp.tip_margin_m 0.003 -> grasp/place tip >= 9 mm;
  roll_check straddles at 15 mm. Sim: 8 grasps held 6 (same as before), roll_check +3 -> +3.0, rest tests PASS.
  roll_check real run (runs/roll_20261207_233051.json): 2 rounds, corrections +1.39 / +1.21 deg -> wrist_roll
  offset 5.71 -> 7.0 suggested; NOT applied (user: not now). Pan trim at the cube: residual 0.01 / 0.32 deg.
  Exported a planning package for the Ubuntu RRT* work (URDF + meshes, motor calibration, cell.json, planner joint
  bounds = URDF limits within the servo ranges minus 3 deg) to Downloads/so101_grip_rrt_20261208.zip (not in git).
- The laptop now uses Claude Code (rules in `CLAUDE.md`).

### Block 2: Nov 30 – Dec 2 (first grasps, label tuning, first sessions)

| LAPTOP + YOU | SERVER GPU0 | SERVER GPU1 / CPU | YOU (desk) |
|---|---|---|---|
| H5 `grasp_executor --n 5 --no-pert --speed 15` | A3 external public dataset (search + zero-shot) | `watch_runs --follow` during every session | write methods + labels sections |
| H6 label-tuning session: 20 perturbed trials; you note held/not held → set `grip_empty_max` | A4 tables/figures for the report | T8 label check from the video, after H6 | |
| H7 collection sessions S1–S4 (D415, 50 each, speed ramp 15 → 30) with `sync_runs.py` running | | DINOv2 features of new trials (nightly) | |

*Gate:* labels agree with you on ≥ 95 % of the T8 trials. If not, fix the thresholds and re-label from the
recordings. The recordings keep everything needed.

### Block 3: Dec 3–5 (results on new data + report draft)

| LAPTOP + YOU | SERVER GPU0 | SERVER GPU1 / CPU | YOU (desk) |
|---|---|---|---|
| H7 sessions S5–S10 (vary the lighting / area) | A6 write + freeze `protocol_live.json` **before** running models | A6 zero-shot (T10), scene-only from scratch, + depth tokens (T11, T12) | write results + addendum |
| | report figures for the hardware section | | |

### Block 4: Dec 6–7 (freeze + submit)

- SERVER: final numbers, figure check, reproducibility README.
- YOU: polish and submit.
- LAPTOP: keep collecting if time allows. It does not affect the report.

### Block 5: after Dec 7 (wrist camera, live, closed loop)

| LAPTOP + YOU | SERVER |
|---|---|
| H8 D435 on the mount; serial into cell.json; slow first runs watching the wrist near the shoulder (collision model margin) | update the twin's mount if needed; sim collision re-test |
| H9 sessions with both cameras (≥ 400 trials) | wrist vs scene, transfer of the Alkatt wrist model (T10 again) |
| H10 copy the model; run the live monitor in **dry mode** (predicts, never aborts) for 2 sessions | A7 live monitor code; T13 replay test; Platt on own data; pick τ |
| H11 T14 latency on the laptop | |
| H12 closed-loop A/B/C/D, randomized blocks (2–3 robot days) | pre-register `protocol_closed_loop.json`; analysis + bootstrap |
| H13 demo rehearsal + backup video | backup video with the offline p(held) curves |

---

## 5. Part B: the world-model proposal (starts after Part A's own-data results)

Original proposal: a video world model (Visionary) that "imagines" the grasp before it happens.
- Training data: Megamix + ~150 local attempts.
- Input: a fixed RealSense RGB view.

What changed since: we have ~7× more local attempts, automatic labels, the same view (D415) and a strong
discriminative baseline (GRIP tmv) on exactly the same trials.

### 5.1 Done for Part B already (from Part A)

- the fixed scene-camera stream (D415) at 30 Hz, synced with commanded actions → the action-conditioned input
  a world model needs;
- exact t_close, perturbation and outcome label for every trial → a clean target;
- grouped folds, metrics, bootstrap code, and the GRIP baseline numbers to compare against;
- the Megamix audit (no failures, so it is only useful as dynamics / pretraining data).

### 5.2 Steps

| # | Step | Output | Where |
|---|---|---|---|
| B0 | **Pin down the model:** the exact Visionary paper, code, checkpoint, license; its input (resolution, context frames, action format); GPU memory and speed. Fallback if not runnable: an open action-conditioned video model of similar size | `worldmodel/README.md` with the decision | SERVER GPU1 (can start in Block 3 as a 1-day spike; it de-risks Part B) |
| B1 | Data adapter: Alkatt + own trials (+ Megamix) → the model's format (via the LeRobot exporter) | `worldmodel/data.py` + format test | SERVER CPU |
| B2 | **Zero-shot imagination:** frames up to t_close − h + the planned actions → generated future frames → outcome read by the *same* automatic labeller as for real frames → p(held) | AUROC on the same folds as tmv | SERVER GPU1 |
| B3 | **Fine-tune** on Megamix + Alkatt + own training sessions (LoRA / partial if it doesn't fit 16 GB; both GPUs if needed) | fine-tuned checkpoint; video metrics on held-out sessions (PSNR / LPIPS / FVD) | SERVER GPU0+1 |
| B4 | **Head-to-head:** world model vs GRIP tmv vs hybrid (world-model rollout features into tmv) | paired AUROC differences with CIs, calibration | SERVER |
| B5 | **Counterfactual grasp choice, offline:** for real trials, imagine K candidate offsets and check whether the predicted-best one matches the real outcomes (we know them for the executed offsets) | "would it have picked a holding grasp?" rate | SERVER |
| B6 | Optional, on hardware: before each grasp the server imagines K candidates and the laptop executes the best one; compare with random offsets. **Between trials only** (latency), never inside the 30 Hz loop | success rate with vs without | LAPTOP + SERVER |
| B7 | Write-up: pre-registered protocol, results, cost (GPU-seconds per prediction vs ms for tmv) | report section / paper | YOU + SERVER |

Testing for Part B, with the same rules as Part A:
- pre-register before running;
- fold by session;
- held-out sessions touched once;
- shuffled-label control;
- read the generated-outcome labels with the frozen labeller;
- check by eye 30 generated clips against the real ones.

---

## 6. Open items needed from YOU

1. **The final-report rubric** (it decides how much hardware goes into the Dec 7 report).
2. ~~The cube edge length.~~ Done: 30 mm.
3. The Visionary reference you meant in the proposal (paper or link), for B0.
4. When the D435 arrives, its serial and a photo of the mount (to check the collision model).
5. Whether to keep the AI-use disclosure in the midterm `.tex` (recommended: keep).
