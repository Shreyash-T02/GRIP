# Positioning script and chat-operated capture

For automatic capture and advancement without chat requests or Enter presses,
see [automatic-calibration.md](automatic-calibration.md). Manual mode remains
available; automatic mode uses the same motion and capture checks.

This replaces the manual-only guided capture workflow. Startup now uses the recorded folded rest pose and a checked lift to the 30-pose calibration sequence. The lift is implemented and offline-tested; its first physical commissioning run is still pending. The full sequence remains locked pending real-workspace review.

## First lift from rest

Leave the arm in its recorded low folded rest position. Close Viewer and other robot programs. From `C:\Users\shrey\grip_work\robot_ws`, run:

```powershell
.\.venv-lr061\Scripts\python.exe scripts\calibration\pose_sequence.py --commission-rest
```

Support the weight while allowing motion, clear the entire sweep, and keep the power switch reachable. Type `READY` only when ready. This explicit commissioning mode executes only the rest lift, attempts a marker capture at the raised starting pose, then releases torque. It never starts the 30-pose loop or persists approval flags. Keep supporting the arm at completion. Q is handled during calibration holds, not during motion; use the power switch for an immediate stop during the lift.

The route has 56 short single-joint steps, normally at most 4 degrees each. A bounded inward elbow correction (less than 1.2 degrees) and a 4-degree wrist adjustment precede unfolding. The model's rest pose contains nominal geometry intersections and puts the tip 9 mm below its nominal table: these are provisional model coordinates, not measured clearance. The escape rejects new or worsening model contact and downward tip motion below the clearance height. This is not a physical collision guarantee. The existing elbow maximum is preserved; only the measured initial overshoot of up to 12 encoder ticks is admitted, and its first goal is inside the original range. Gripper torque, motor calibration, gains and torque limits are unchanged.

The controller verifies that actual rest is within 1 degree of the saved reference before enabling torque. If it is outside that bound, refresh the read-only rest reference and rebuild the route; do not force the arm into the raised pose. Runtime checks can reject a path that passes ideal-model tests if measured drift or contact geometry differs.

## Files

- `scripts/calibration/pose_sequence.py`: offline planner and single hardware owner.
- `scripts/calibration/pose_sequence_request.py`: chat sends a capture request to that running owner; this client never opens COM8 or the camera.
- `config/calibration/pose_sequence_30.json`: 30 candidate poses around the raised reference. `reviewed` is false until real-workspace review.
- `config/calibration/recovered_mapping_review.json`: calibration/mapping fingerprints and direction evidence. Incomplete entries block execution before any device access.

## Intended workflow after verification

1. Fix the camera, robot base and marker. Close Viewer, teleoperation and other serial/camera applications.
2. With torque off, leave the arm in the recorded folded rest pose and support its weight. The gripper jaws stay unpowered and must remain still.
3. In PowerShell, from `C:\Users\shrey\grip_work\robot_ws`, run:

   `.\.venv-lr061\Scripts\python.exe scripts\calibration\pose_sequence.py --execute`

4. Read the support instruction and type `READY`. The controller checks current settings and rest proximity, enables the five arm motors, and follows the rest lift automatically. Goals seed from current raw positions except for the explicitly bounded elbow recovery above. It uses acceleration 1 and speed 50 ticks/s, retaining existing gains and torque limits. No manual raised starting pose is required.
5. At `POSE N HOLDING`, tell this chat the pose is ready and give the printed session folder once. Keep support ready: a fault or timeout releases motor torque.
6. This chat runs `pose_sequence_request.py --session <folder>`. The owner captures camera images and joint readings while holding, and checks stability and marker corners. Another process never opens the serial port.
7. After `CAPTURE ACCEPTED`, the operator presses Enter in the positioning terminal to advance. Enter before acceptance does nothing. Failed captures stay at the same pose for review. There is no chat command that advances the robot.
8. Q exits and releases torque; support the arm before pressing Q. Faults and a three-minute hold timeout also release torque. Temporary speed/acceleration values are restored and checked on exit when communication works. A power or USB failure still requires hands-on support.
9. Successful observations are exported as provisional `calib_data.npz`. Calibration is not solved or applied automatically.

## Scope and limits

Candidate poses are local exploration, not proven optimal calibration poses. Each pose and the exact one-joint-at-a-time path is checked against recorded limits, model joint margins, fingertip/wrist height and reach. Transitions are bounded to 8 degrees per joint; motion tracking, temperature, voltage and status are monitored. The model checks do not represent the tray, cube, cables, people, camera mount or every possible self-collision. Clear the sweep before review. Camera visibility must be checked on actual captures; no extrinsic camera transform is available yet.

The old five-pose session was marked invalid for combined calibration because the camera moved. The recovered encoder calibration remains separate; the original active file and motor registers were not rewritten. Do not set the review flags merely to get past a blocked start.

## Offline verification

Run `.\.venv-lr061\Scripts\python.exe scripts\calibration\test_pose_sequence.py`.
Ten tests cover incomplete review rejection, stale calibration, checked candidate paths and oversized transitions, pose-bound capture requests, cleanup after partial torque-enable failure, rest recovery bounds, downward escape rejection, invalid startup writes, and an ideal simulated run through the entire rest lift. These are software tests, not a physical commissioning test.
