# Laptop diagnostics (H3 bring-up, 2026-12-01)

Windows-laptop helpers written during H3. Paths are hard-coded for the laptop
(`C:\Users\shrey\grip_work\robot_ws\...`, COM8, D415 916512061966). Outputs (jpg/json) land next to the script and are
git-ignored here (they can contain room images).

| script | moves the arm? | what |
|---|---|---|
| `read_regs.py [out.json]` | no | dump servo registers (torque, status, position, load, voltage, limits, PID) |
| `cam_check.py OUT [d415,d435]` | no | list RealSense devices, fps, depth validity, one frame each, ArUco ID 7 size |
| `viewer.py` | no | live D415 placement viewer (tkinter; opencv here is headless): marker seen %, size, distance, camera height + tilt from a depth plane fit; green when in range |
| `cam_from_marker.py` | no | D415 pose in the base frame from ONE marker view: arm FK + ArUco PnP (both IPPE solutions, picks the one matching FK) + depth table plane |
| `check_start.py [--trim]` | no | is the hand-placed pose a valid `calibrate.py collect` start (safety + path to pose 0 + elbow must not lift)? `--trim` drops leading poses the elbow would have to lift to |
| `plan_margin.py MARGIN NCAND [GMAX]` | no | `calibrate.py plan` with candidates MARGIN above the tip floor (and optional max elbow gravity torque) |
| `reorder_poses.py` | no | reorder `config/calib_poses.json` so elbow_flex never decreases (elbow only folds) |
| `elbow_test.py` | **yes** (elbow 10 deg) | holds all joints, ramps the elbow 10 deg and back, logs load/current/status, aborts on lag/fault/voltage; waits for Enter before torque off |
| `gripper_test.py` | **yes** (gripper only) | gripper-only open/close with voltage abort |

Motion scripts: only after the person at the arm says "go" (CLAUDE.md).
