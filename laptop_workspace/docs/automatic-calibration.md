# Automatic 30-pose collection

Run from PowerShell in `C:\Users\shrey\grip_work\robot_ws`:

```powershell
.\.venv-lr061\Scripts\python.exe scripts\calibration\run_auto_30.py --ready --wrist-integral --wrist-roll-integral
```

This command starts the supported candidate with no terminal prompts. `--ready`
confirms the arm is in its saved rest pose, its sweep is clear, its weight is
supported as needed, the camera/marker/base are fixed, and the power switch is
reachable. Close other robot scripts and RealSense Viewer first. Do not leave
the arm unattended: it is still a supervised experimental sequence, and faults
or completion release torque. No automatic return-to-rest path is implemented.

`--wrist-integral` explicitly opts into temporary I=1, integral limit=32 and a
20% wrist torque cap. This passed one supported 4-degree isolated test; smoothness
and performance over all poses remain unverified. Original tuning and profile
settings are restored on exit with final torque-off verification. Omit this
option to retain original wrist tuning, which previously undershot.

`--wrist-roll-integral` separately opts into rotation I=1, integral limit=16,
and a 10% rotation torque cap. Both wrist settings restore independently on
completion or fault, followed by final torque-off verification. The rotation
isolated test reached its encoder target smoothly, but an intermittent low
voltage reading remains unresolved. Voltage stop limits have not been relaxed;
both health reads and recorded motion-sample voltage enforce 6.5–7.8 V.

Workflow:

1. Validate the plan, exact calibration and current rest pose; require fresh RGB
   and ID 7 before enabling motors.
2. Follow the checked rest-entry path one joint at a time.
3. At each of 30 poses, move, wait one second with health checks, then collect
   eight synchronized observation samples and test marker visibility, corner
   jitter and joint stability.
4. Advance automatically only when the capture is accepted. A rejected capture
   is retried at the same held pose up to three attempts total. Motion failures
   and marker loss are not retried or skipped.
5. Save accepted observations and export `calib_data.npz`; release torque and
   restore settings. Collection does not solve or apply camera calibration.

No chat capture request or Enter key is needed. Ctrl+C stops the program and
runs cleanup; keep the physical power switch reachable for an immediate stop.
Q is a manual-hold command, not an automatic-mode emergency stop.

Each run prints its folder under `data/calibration/positioned_*`. It contains
the session configuration, status, per-capture reports/images/depth, motion
diagnostics and marker-visibility log. Successful completion is represented by
`completed: true`, `accepted_pose_count: 30` and verified `torque_off: true` in
`status.json`. A failure leaves the reason and partial accepted observations.

The launcher explicitly uses the verified calibration dated 20261128T031737Z
and its supported-trial plan. It does not discover or apply a newer calibration,
rewrite review flags, replan from an arbitrary pose, or bypass startup checks.
After another calibration or a changed rest position, rebuild/review the plan
before using it. Earlier camera sessions must not be mixed after camera movement.

Offline verification: `test_automatic_sequence.py` has six tests covering all
30 move/capture pairs without prompts, capture rejection, tracking faults,
bounded same-pose capture retries, restoration after partial tuning failure,
and restoration of both wrists if the second wrist setup fails.
The ten existing `test_pose_sequence.py` checks also pass. No powered 30-pose
completion has yet been demonstrated.
