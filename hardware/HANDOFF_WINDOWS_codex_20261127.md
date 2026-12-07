# [ARCHIVED 2026-12-06: superseded by ../HANDOFF_WINDOWS.md] Windows SO-101 handoff (Codex) — 2026-11-27

## Read this first

The automatic 30-pose collector is implemented and passes offline tests, but
**no complete powered 30-pose run or camera-extrinsic calibration has succeeded**.
The current blocker is intermittent wrist-rotation voltage telemetry at 6.2–6.4 V.
Do not treat saved `reviewed` flags as approval for a different workspace or pose.
No voltage cutoff was lowered: the motion guard remains 6.5–7.8 V.

This branch preserves the laptop work, including experimental diagnostics and
historical configurations. It is not a production-ready release. The previous
[HANDOFF.md](HANDOFF.md) remains available for server/training context; this file
is the current laptop-specific handoff.

## Layout and restoration

Original working directory: `C:\Users\shrey\grip_work\robot_ws`.
Repository: `robot_ws/repos/grip`. The original laptop scripts live outside Git.
Their snapshot is now under [laptop_workspace](laptop_workspace), preserving
`scripts`, `config`, `docs`, selected JSON diagnostics and calibration-run reports.
`snapshot_manifest.json` records original SHA-256 hashes and archive paths.
Packet logs are gzip compressed without loss. Camera images/depth arrays, Python
environments, downloaded executables, caches and third-party models are omitted.
Historical capture JSON is evidence, not a complete reusable observation dataset.

On the existing laptop, continue using the original workspace; do not copy the
snapshot over it. For a fresh workstation:

1. Clone this branch into `<workspace>/repos/grip`.
2. Run `python repos/grip/laptop_workspace/restore_snapshot.py --destination <workspace>`.
   It verifies hashes and refuses conflicting existing files; it does not install
   software or contact hardware. Do not execute scripts directly inside the snapshot:
   their relative paths expect the original workspace layout.
3. Follow `docs/lerobot-061-setup.md`, the requirements files and the repository's
   asset setup instructions. The snapshot excludes `.venv-lr061`, FFmpeg binaries,
   RealSense Viewer and downloaded MuJoCo robot assets.
4. Review COM port, camera serial, absolute Windows paths and robot-specific
   calibration before device access. These files are specific to this physical arm.

## Environment and calibration identity

- LeRobot 0.6.1; Python environment `.venv-lr061`; Windows PowerShell.
- SO-101 follower COM8; IDs 1–6: shoulder_pan, shoulder_lift, elbow_flex,
  wrist_flex, wrist_roll, gripper. Reported model 777, firmware 3.10 on all six.
- D415 serial 916512061966; ArUco DICT_4X4_50, ID 7, **36 mm black square**.
  User reports marker flat and firmly mounted. Camera moved during earlier work;
  observations collected before a move cannot be combined with the current setup.
- Latest calibration matched to motor readback:
  `config/calibration/verified_20261128T031737Z/grip_so101_follower.json`.
  Canonical JSON fingerprint: `8ef595ee8858bf56c05b9c66995051a13e7665dd36360878d2c23e2f06572fbc`.
  File-byte hashes are separately recorded in the snapshot manifest.
- `manual_20261127_185742` was overwritten by recalibration; the verified dated
  copy preserves the matched result. Older default/root calibration files are
  historical and must not be written back to the motors.
- Current launcher explicitly selects `verified_20261128T031737Z/rebuilt/`:
  `cell.json`, `supported_trial_plan.json`, `supported_trial_evidence.json`.
  Latest planning baseline: `rest_refresh_both_wrists.json`. Physical movement
  since that snapshot means the actual start must be rechecked before reuse.
- Joint-map rebasing preserves the previous mapping algebraically; absolute
  geometry and final camera extrinsics remain provisional. No final solve/apply.

## Implemented behavior

`scripts/calibration/run_auto_30.py` selects the explicit calibration and plan.
`pose_sequence.py` owns the arm and camera, follows a checked rest-entry route,
moves to 30 candidates, settles, captures eight observations, and advances only
after marker/joint stability acceptance. Capture retries are bounded to three
at the same pose. Tracking, voltage and marker-loss faults stop the run.
There is no powered automatic return to rest. Completion and faults release torque.
Automatic interaction does not mean unattended operation.

Smooth motion uses servo profiles (acceleration 1, speed 50 ticks/s), seeded
current-position goals, bounded steps and position/health monitoring. Base,
shoulder, elbow, wrist rotation and gripper had user-reported smooth isolated
motion. Wrist undershoot motivated temporary integral trials:

| Joint | Temporary I | Integral limit | Temporary torque cap | Restore baseline |
|---|---:|---:|---:|---|
| Wrist bend | 1 | 32 | 200 / 20% | I=0, limit=0, cap=500 |
| Wrist rotation | 1 | 16 | 100 / 10% | I=0, limit=0, cap=1000 |

P=16 and D=32 are retained. These are isolated experimental results, not verified
settings across all 30 poses. Settings are saved/restored independently. Cleanup
verifies torque off **after** all restoration writes. Do not replay stale goals.
The installed control table's address-24 width issue is handled per bus instance:
minimum starting force is one byte; integral limit is separate at address 25.

Repository changes in `hardware/grip_live/io_real.py` add explicit calibration
directory support, calibration validation, raw goal seeding and conservative
profile validation; configuration failures disable torque. The generic RealIO
configuration path is distinct from the temporary tuning in the pose collector.

## Voltage investigation — unresolved, not a diagnosed bad servo

User reports bench supply approximately 7.4 V, CV, up to 10 A. This has not been
independently measured at the wrist. Brief lows also occur with every motor off,
so motion load/integral tuning alone cannot explain them. Valid packets from
sync reads, direct SDK reads, and 15-byte feedback-block reads contain the lows.
This rules out simple LeRobot voltage-conversion mistakes, but does not establish
whether the actual local rail falls or the servo's internal sensing/reporting errs.

| Packet audit (UTC filename) | User intervention | Samples | Result |
|---|---|---:|---|
| 20261128T073450Z | Before reseating | 5,034 | 6.2 V reproduced |
| 20261128T073758Z | Plugs reseated, power off | 5,046 | 6.3 V reproduced |
| 20261128T074028Z | Cable replaced, power off | 5,049 | 6.2 V reproduced |

During low group reads, IDs 1–4 reported 7.3 V and ID 6 reported 7.2 V.
Low feedback blocks reported zero current, load and status. Torque remained off.
All servos' configured low-voltage thresholds are 4.0 V, explaining why these
reports need not set a voltage fault; that is not proof the dips are harmless or
a statement of the correct operating-voltage rating. Wrist maximum is 12.0 V;
shoulder-lift maximum is 8.0 V. No voltage configuration was changed.

Latest automatic attempt: `data/calibration/positioned_20261128T072945919963Z`.
It stopped during initial torque-enabled holding, before entry moves, on wrist
6.2 V. `cleanup_verified.json` records all torque off and both tuning baselines
restored. Later packet tests were read-only. Last hardware check: all torque off.

User requested lowering only the wrist cutoff to 6.0 V and continuing; this was
**not implemented**. User has no meter locally and plans to access one in LA.
Next discriminating check: with power off and supported arm, identify the wiring
and isolate the wrist on a known-good direct controller connection; then adapt a
read-only audit to the reduced bus (the current full-arm Hardware.connect expects
all six IDs). Do not run the full-arm monitor against a disconnected chain.
Independent transient-capable measurement at the servo is needed to distinguish
real local dips from sensing faults. A steady supply display cannot do that.

## Validation and next work

Fresh offline verification at handoff: **20 tests passed**, no device access:

```powershell
.\.venv-lr061\Scripts\python.exe -m unittest discover -s scripts/calibration -p test_automatic_sequence.py
.\.venv-lr061\Scripts\python.exe -m unittest discover -s scripts/calibration -p test_pose_sequence.py
.\.venv-lr061\Scripts\python.exe -m unittest discover -s repos/grip/hardware/tests -p test_safe_configure.py
```

Counts: 6 automatic-flow tests, 10 planning/coordination tests, 4 startup tests.
Do not broadly run every `test_*.py`: some files are physical diagnostics,
and `test_rebuilt_plan.py` refers to an older calibration bundle.

1. Resolve/isolate the voltage anomaly; preserve original evidence and guard.
2. Verify current calibration matches motor registers without overwriting them.
3. Read current rest, replan/review if changed, verify ID 7 with the fixed camera.
4. Revalidate both temporary wrist profiles and cleanup before a supervised run.
5. Complete all 30 accepted captures, assess pose diversity and fit quality,
   solve/verify camera and marker transforms, then apply only a validated result.

See `docs/automatic-calibration.md`, `docs/voltage-dip-investigation.md`, both
wrist-undershoot documents and `docs/perception-setup.md` after restoration.
Historical documents/startup banners may predate the current status; this handoff
takes precedence for what has and has not been physically demonstrated.
