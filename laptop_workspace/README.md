# SO-101 laptop workspace

Everything for this laptop setup lives in `C:\Users\shrey\grip_work\robot_ws`.
Open `robot_ws.code-workspace` in VS Code, or open PowerShell here and run:

```powershell
. ./Start-Robot.ps1
```

The launcher prepares this shell; it does not connect to or move the arm.

## Current status â€” November 26, 2026

- Active environment: `.venv-lr061`, Python 3.12.16, LeRobot 0.6.1, CUDA PyTorch 2.11.0+cu126, TorchCodec 0.11.1 CPU, MuJoCo 4.0.1. GPU compute and real video decoding passed.
- SO-101 follower on COM8; all six motors responded.
- Joint calibration saved and checked against all six motors.
- D415 serial 916512061966: live color/depth capture verified through GRIP with 0.6.1. A second camera has not been detected.
- Initial streamed-step base and shoulder tests shook. Both passed small 3 degree out-and-back retests using built-in servo profiles; the user confirmed smooth motion. Other joints and full GRIP sequences remain untested.
- All motors were verified off at the end of the last tests. No motion was performed during folder organization.
- Working profile: Acceleration=1, Goal_Velocity=50 ticks/s for base and shoulder. Supply reported 7.4 V / up to 10 A; actual CC indication/current-limit setting was not separately confirmed. Shoulder telemetry stayed at 7.3 V with status 0.
- GRIP repository cloned to `repos/grip` from https://github.com/Shreyash-T02/GRIP (main, initial clone 5363fa2). Laptop configuration is connected to COM8, the saved calibration, and D415. Camera extrinsic calibration and real joint-direction verification remain pending. Repository changes are local and have not been committed or pushed.

## Folder guide

| Folder/file | Contents |
| --- | --- |
| `repos/grip/` | GRIP source repository; begin with its HANDOFF.md |
| `config/hardware.json` | Arm port, camera serials, marker specification, calibration status |
| `config/calibration/` | Verified joint calibration; keep these files |
| `scripts/diagnostics/` | Software, connection, and motor-settings checks |
| `scripts/calibration/` | Read-back verification of saved joint calibration |
| `scripts/motion/` | Physical motion tests; currently paused |
| `scripts/markers/` | Printable ArUco marker generator |
| `data/markers/` | Printable 40 mm marker HTML and SVG |
| `data/captures/` | Camera images |
| `data/recordings/` | Future robot recordings |
| `logs/diagnostics/` | Setup results and motor-settings snapshots |
| `logs/motion/` | Motion-test results and observations |
| `docs/` | Setup notes and troubleshooting status |
| `.venv-lr061/` | Active LeRobot 0.6.1 environment |
| `.venv/` | Preserved old LeRobot 0.7.0 environment; fallback only |
| `tools/` | Local Python distribution, uv, and package cache |
| `requirements-lock.txt` | Installed package versions |

The environment and tools remain at their original paths so installed launchers continue working.

## Checks and markers

After starting the workspace shell:

```powershell
python scripts/diagnostics/check_setup.py
python scripts/diagnostics/check_arm.py
python scripts/calibration/verify_calibration.py
python scripts/diagnostics/diagnose_shaking.py
```

These scripts do not command motion. The arm checks open the COM port; close other software using it first. Calibration verification also updates the inventory after a successful match. Camera access may need Windows permission.

To generate the marker:

```powershell
python scripts/markers/make_marker.py
```

Open `data/markers/print_marker.html`, print at 100% actual size, and measure the black square: it must be 40 mm. The marker is DICT_4X4_50, ID 7.

For camera discovery/capture:

```powershell
lerobot-find-cameras realsense --output-dir data/captures
```

## Motion test status

The original `scripts/motion/test_joint_motion.py` is retired and will not command motion. Its previous source is preserved in `docs/archive/`.

The replacement `scripts/motion/test_shoulder_profile.py` defaults to a description only. `--joint shoulder_lift` (default) or `--joint shoulder_pan` selects the joint; `--execute` commands a physical 3 degree movement and return. Support the arm and confirm clearance before each use. It temporarily sets speed/acceleration limits, monitors voltage and motor status, turns torque off, and restores those settings afterward. PID tuning and calibration are not changed by this test. GRIP applies these verified profile settings on startup for the two tested motors; its complete streamed trajectories have not yet been validated on the real arm.

See `docs/shaking-investigation.md` for the current evidence.

## Calibration

The calibration file is `config/calibration/grip_so101_follower.json`. Future LeRobot arm commands must use the same robot ID and calibration directory:

```text
--robot.type=so101_follower --robot.port=COM8 --robot.id=grip_so101_follower --robot.calibration_dir=./config/calibration
```

Do not recalibrate merely to address shaking; the recorded ranges passed read-back checks.

## Environment setup and verification

Run `. ./Start-Robot.ps1` in a new PowerShell window. The launcher selects LeRobot 0.6.1 and adds shared FFmpeg libraries for video support. VS Code's workspace interpreter also selects `.venv-lr061`.

See `docs/lerobot-061-setup.md` for exact package sources and validation results. `requirements-lock.txt` now records the active environment; the old lock is preserved under `docs/archive/`.

## References

- https://huggingface.co/docs/lerobot/installation
- https://huggingface.co/docs/lerobot/so101
- https://huggingface.co/docs/lerobot/cameras
- https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
