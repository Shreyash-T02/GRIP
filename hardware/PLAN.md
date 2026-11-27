# GRIP-Live: pre-close grasp-outcome prediction on a real SO-101

Goal: run the GRIP predictor live on our own SO-101 and show it **raises task success** by aborting
grasps that are about to fail and retrying, measured in a pre-registered on/off experiment.

## Hardware
- SO-101 follower only (no leader, so no teleop). Grasps come from a **scripted controller**.
- **Scene camera:** D415 on a fixed mount, RGB + depth, 640x480 @ 30 fps. Used for cube
  localization, the automatic outcome label (did the cube leave the table?) and as a model input.
- **Wrist camera:** D435 on the printed mount, RGB at 640x480 @ 30 fps. This view replaces Alkatt
  camera3, the view that matters most to the model. Wrist depth is unusable below ~0.2 m.
- **Laptop:** RTX 4060 8 GB, Windows, LeRobot 0.6.1. It runs robot I/O and live inference.
  The server (pillar-of-autumn) does training.

## Pipeline
1. **Calibration.**
   - Joint-zero check: LeRobot degrees vs. the MuJoCo `new_calib` model.
   - D415 to robot-base extrinsics from an ArUco board, plus a touch-point check (tool tip on 5 known points).
   - Table plane fit in depth.
2. **Cube localization.** Fit the table plane in depth and segment the cube by color, giving the cube
   centroid and yaw in the base frame.
3. **Scripted grasp with controlled perturbation.**
   - Sequence: pre-grasp 8 cm above, descend, close, lift 6 cm, hold 1.5 s, check, place/release.
   - Perturbation drawn per trial (logged): dx, dy in [-25, 25] mm, dyaw in [-35, 35] deg, dz in [-5, 15] mm.
   - These offsets give a natural mix of held / slipped / missed grasps, and their **causes are known**.
4. **Recording.** LeRobot-style episodes: both RGB streams, D415 depth, joint state, commands,
   perturbation and controller phase timestamps (t_close is known exactly; no segmentation needed).
5. **Automatic labels (no humans).**
   - **Primary:** D415 depth shows the cube's top above the table by more than its lift threshold
     while the gripper is up.
   - **Secondary:** gripper stall (the v2 gripper rule).
   - Agreement between the two is reported; disagreements are excluded.
6. **Models.** Built from the existing train_v2 code:
   - zero-shot transfer of the Alkatt-trained model (wrist view);
   - fine-tuning on own data;
   - training from scratch;
   - adding depth tokens;
   - baselines from the v2 report (midterm recipe, multi-view logreg, constant).
7. **Live monitor.**
   - Inputs: DINOv2-B features for each new frame from both cameras, cached in a 16-frame ring buffer;
     the transformer runs at t_close - h.
   - If the calibrated p(held) < tau: do not close, re-localize the cube and retry (max 3 tries).
8. **Closed-loop experiment (pre-registered; arm order randomized and blocked).**
   - Arms:
     - A: no monitor;
     - B: retry after a failed lift (post-hoc, free baseline);
     - C: GRIP pre-close abort;
     - D: C + B.
   - Metrics: success within 3 tries, time to success, false aborts.
   - Cluster bootstrap over sessions.

## Safety
Every new motion runs in the MuJoCo twin first. On hardware:
- First runs: low max_relative_target, slow speed, hand on the power switch.
- A workspace box check before every command.
- Torque off on any exception.

## Status
- [x] SO-101 MJCF/URDF (TheRobotStudio SO-ARM100), sim venv `hardware/.venv` (MuJoCo 4.0.1)
- [x] sim twin: scene + cameras + IK + scripted grasp + auto-label, run in sim
- [ ] laptop: calibrate follower, D415 + D435 streaming test
- [x] joint check + calibration tools (sim-tested; aligned with official LeRobot/SO-101 resources) -> run on hardware
- [x] cube localization from D415 depth (sim-tested: 2 mm / 0.4 deg median with noise) -> run on hardware
- [x] grasp executor + in-place vision label + automatic reset + self-collision check (sim: label 50/50 on fresh seed) -> run on hardware
- [x] recorder (D415 now, D435 when its serial is set; sim-tested)
- [ ] data collection
- [ ] training / transfer
- [ ] live monitor + closed-loop experiment
