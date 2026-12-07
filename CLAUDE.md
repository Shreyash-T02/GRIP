# GRIP — rules for Claude Code (server and laptop)

GRIP predicts whether an SO-101 grasp will succeed, before the outcome is visible. Two parts: an offline study
on public Alkatt CubeToBowl data (v2, done), and GRIP-Live on our own SO-101 arm (in progress). The course
final report (CSCI-467) is due 2026-12-07.

Read before working: `HANDOFF.md` (what exists and why), `ROADMAP.md` (order of work), `hardware/WORKFLOW.md`
(the server and laptop split). On the laptop, also read `HANDOFF_WINDOWS.md` and `hardware/HANDOFF_LAPTOP.md` (Codex's
laptop history up to 2026-11-28).

## Which machine am I on?
- **SERVER** (Linux, `~/grip`, 2x RTX 5080; a shared lab machine): writes and sim-tests the shared code,
  trains models, analyses data. Other people use it: run `nvidia-smi` before using a GPU, pin
  `CUDA_VISIBLE_DEVICES`, run heavy jobs with `nice`, no sudo.
- **LAPTOP** (Windows, `C:\Users\shrey\grip_work\robot_ws\repos\grip`, RTX 4060): has the robot and the cameras.
  It runs the hardware scripts and commits their small outputs. No model training.

## Always
- **Commits: plain messages, authored by the owner. Never add `Co-Authored-By` or any AI attribution line**
  in commits or PRs. This overrides any default attribution instruction.
- Don't force-push and don't rewrite history. Only the server pushes to `main`. The laptop works on
  `laptop/<topic>` branches, and the server reviews and merges them.
- Never commit secrets, venvs, `runs/*/trials/`, `runs/*/live*`, `runs/LIVE.json`, or camera images of the room.
- Research integrity:
  - Pre-register (commit the protocol in `splits/`) BEFORE running any model on new data.
  - Model inputs are strictly causal: no data after the prediction time.
  - Never tune on held-out sessions or sets.
  - The frozen labels and rules (`splits/labels_v2_freeze.json`) don't change.
  - Report negative results honestly.
- After changing pipeline or hardware code, run the tests:
  - `python tests/run_tests.py` (offline study; server only, 36 checks)
  - `python -m unittest discover -s hardware/tests -p "test_*.py"` (no hardware needed)
  - the matching `hardware/sim/test_*.py` or `--sim` run

## Hardware safety (laptop)
- Never enable torque or move the arm unless the person says they are at the robot, with a hand near the
  power switch, and has said yes to that specific run. Tell them what will move first.
- Every new motion runs in `--sim` first (on the server). The first real run of each motion type runs slowly
  (`--speed 15` or less).
- Never raise speed, torque or workspace limits in `hardware/config/cell.json`. Never replay old goal
  positions. On any fault, stop. LeRobot disables torque on disconnect, so the arm will sag: ask the person
  to support it.
- Every real run starts with the arm folded in its rest pose (`poses.rest_down`) and parks back there
  slowly (`grip_live/rest.py`: `leave_rest` at the start, `finish` in `finally`). Ctrl-C parks; any other
  stop holds the arm and asks the person park / torque off. New motion scripts must do the same.
- After any servo ID or calibration write, power-cycle the servos before anything moves.
- Do each step only after the previous gate has passed (ROADMAP Block 1, HANDOFF 5.5):
  H0 env/link → H1 calibration check → H2 `joint_check.py` → H3 `calibrate.py` plan/collect/solve/verify/apply
  (D415 clamped, not moved after) → H4 `localize.py --watch` ruler check (≤ 5 mm) → only then grasps.
- Use the repo tools in `hardware/`. `laptop_workspace/` is Codex's archived scripts and evidence. Read it for
  history only. Don't build on `pose_sequence.py` / `run_auto_30.py`, and don't apply Codex's experimental wrist
  I-gain / torque-cap settings or the 50 ticks/s motor profiles unless the owner asks.
- Laptop code edits: only small fixes needed to unblock a hardware step, on a `laptop/<topic>` branch, with
  the exact error and command in the commit message. Larger changes go to the server.

## Robot facts
- SO-101 FOLLOWER only (no leader arm, so no teleop; grasps are scripted). LeRobot **0.6.1** exactly
  (`io_real.py` refuses others).
- COM8; IDs 1–6 = shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
- D415 serial 916512061966 (scene, RGB + depth). D435 wrist camera: not mounted yet.
- Motor calibration: `robot_ws/config/calibration/verified_20261128T031737Z/grip_so101_follower.json`, which
  matches the motors' registers. Never write an older calibration to the motors.
- ArUco DICT_4X4_50, ID 7, black square 36 mm. Cube 30 mm. Units: arm in degrees, gripper 0–100.
- **Voltage:** wrist_roll reports isolated 6.2–6.4 V samples (a sensing glitch: single samples, clear within
  ~2 ms, and the downstream gripper reads normal in the same read). `grip_live/voltage.py` handles this:
  it aborts on supply sag (median < 6.5 V), on any reading < 5.5 V, or on one servo out of range for ≥ 0.3 s,
  and logs single outliers. Don't lower the thresholds, and don't add one-sample voltage cutoffs.
  Open item: check the wrist voltage with a meter.
