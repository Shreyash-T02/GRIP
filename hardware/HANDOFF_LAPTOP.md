# Laptop handoff — laptop/codex-handoff

Prepared 2026-11-27, America/Los_Angeles. No hardware was moved while preparing
this branch. This is an evidence-preserving handoff for server-side review.

## Branch provenance

Created from the current laptop state (including commits 595d46d and a39ea0b),
not by merging newer server work. Original base: 5363fa2. Fetched `origin/main`
at 7007e1d during preparation. Newer main changes have not been integrated or
tested here; branch comparison must use the merge base (`origin/main...HEAD`)
to identify laptop additions. Differences in a two-tip comparison include server
files absent from this old checkout, not intentional laptop deletions.

The newer `origin/main:hardware/WORKFLOW.md` assigns code development to the
server. This branch preserves the explicitly requested existing laptop work for
review; it does not claim that those experimental changes have been server-tested.

## H0–H4: actual hardware progress

Labels follow `origin/main:ROADMAP.md` at 7007e1d.

| Step | Status | Real hardware executed? | Result / missing gate |
|---|---|---|---|
| H0: pull, environment, SSH and GRIP_SERVER | Partial | Environment/GPU/camera checks yes | LeRobot 0.6.1 environment verified. New main fetched, not merged. SSH link/GRIP_SERVER setup and end-to-end server sync not verified. |
| H1: LeRobot calibration, COM port, D415 serial | Completed for recorded calibration | Yes | All six motor calibration registers matched the dated verified copy; COM8 and D415 serial configured. This is joint-range calibration, not camera-extrinsic accuracy. Recheck after any recalibration. |
| H2: canonical real joint_check.py | Incomplete | Custom passive direction and isolated powered tests yes; canonical full real run not evidenced | Smoothness reported for individual joints; wrist undershoot prompted temporary tuning. No complete canonical joint-check result; jointmap.verified remains false. |
| H3: marker, fixed D415, collect/solve/verify/apply | Partial, blocked | ID 7 detection and partial/manual capture attempts yes | Marker black square measured 36 mm. Camera moved repeatedly, invalidating older shared-extrinsic observations. No completed 30-pose dataset; no accepted solve/verify/apply or real calibration error metric. |
| H4: localize.py --watch against ruler, <=5 mm | Not passed | Custom camera-only cube detection yes; canonical ruler check no | One positive/empty scene pair; about 30 mm height estimate, partial depth caveats. No robot-frame position accuracy, ruler error or touch-test measurement. |

Historical simulation metrics (not physical accuracy): FK agreement ~0.004 mm,
simulated depth-alignment median ~0.40 mm. Real calibration reprojection/position
error: **not available**. Real ruler error: **not measured**. No grasp gate passed.

## Full paths and untracked local dependencies

The repository is `C:\Users\shrey\grip_work\robot_ws\repos\grip`.
Files below exist outside that Git root. Text/config/report snapshots are tracked
under `laptop_workspace` where listed in its manifest; original working copies
are not themselves tracked. The manifest enumerates their relative paths exactly.

| Purpose | Full laptop path / value | In this branch? |
|---|---|---|
| Repository cell config | `C:\Users\shrey\grip_work\robot_ws\repos\grip\hardware\config\cell.json` | Yes; historical/default mapping, not the explicit latest launcher config |
| Current launcher config | `C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z\rebuilt\cell.json` | Snapshot |
| LeRobot calibration directory | `C:\Users\shrey\grip_work\robot_ws\config\calibration` | JSON snapshot; do not use historical root calibration by default |
| Manual recalibration directory | `C:\Users\shrey\grip_work\robot_ws\config\calibration\manual_20261127_185742` | JSON/Markdown snapshot |
| Verified motor calibration | `C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z\grip_so101_follower.json` | Snapshot |
| Calibration outputs | `C:\Users\shrey\grip_work\robot_ws\data\calibration` | JSON reports only; images/depth/NPZ omitted |
| Camera captures | `C:\Users\shrey\grip_work\robot_ws\data\captures` | Omitted; includes private room imagery and depth |
| Motion logs | `C:\Users\shrey\grip_work\robot_ws\logs\motion` | Small JSON snapshots |
| Voltage logs | `C:\Users\shrey\grip_work\robot_ws\logs\diagnostics` | JSON snapshots; three packet logs losslessly gzip compressed |
| Active environment | `C:\Users\shrey\grip_work\robot_ws\.venv-lr061` | Omitted |
| Old fallback environment | `C:\Users\shrey\grip_work\robot_ws\.venv` | Omitted |
| Environment startup | `C:\Users\shrey\grip_work\robot_ws\Start-Robot.ps1` | Snapshot |
| uv | `C:\Users\shrey\grip_work\robot_ws\tools\uv\uv.exe` | Omitted |
| FFmpeg + DLL setup | `C:\Users\shrey\grip_work\robot_ws\tools\ffmpeg8`; `.venv-lr061\Lib\site-packages\grip_ffmpeg.pth` and `_grip_ffmpeg.py` under the workspace | Omitted; see environment notes |
| RealSense Viewer | `C:\Users\shrey\grip_work\robot_ws\tools\realsense-2.59.2` | Omitted |
| Motor port / D415 serial | `COM8` / `916512061966` | Configured; second camera not detected |

No default Hugging Face calibration-cache folder was found by the checked path;
the explicit workspace calibration directories above are the relevant locations.
Do not assume a calibration stored elsewhere matches the motors.

## Commands and provenance

Run workspace commands from `C:\Users\shrey\grip_work\robot_ws` after restoration.
There is no complete retained terminal transcript of the original installation;
the exact original installation invocation cannot honestly be reconstructed.
The following is a **replacement-environment recipe**, based on installed versions
and documented sources, not a claim these exact lines were used originally:

```powershell
.\tools\uv\uv.exe venv .venv-lr061 --python 3.12
.\tools\uv\uv.exe pip install --python .venv-lr061\Scripts\python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
.\tools\uv\uv.exe pip install --python .venv-lr061\Scripts\python.exe -r requirements-laptop.txt
. .\Start-Robot.ps1
```

Also restore FFmpeg DLL registration and fetch the pinned robot assets as described
in `laptop_workspace/docs/lerobot-061-setup.md`; the commands above alone do not
recreate those omitted binary dependencies. Requirements and installed-version
lock are included. Do not substitute cu128 or the older LeRobot 0.7 environment.

Exact commands run during the voltage investigation and handoff:

```powershell
.\.venv-lr061\Scripts\python.exe scripts/diagnostics/check_voltage_packets.py
.\.venv-lr061\Scripts\python.exe -m unittest discover -s scripts/calibration -p test_automatic_sequence.py
.\.venv-lr061\Scripts\python.exe -m unittest discover -s scripts/calibration -p test_pose_sequence.py
.\.venv-lr061\Scripts\python.exe -m unittest discover -s repos/grip/hardware/tests -p test_safe_configure.py
.\.venv-lr061\Scripts\python.exe repos/grip/laptop_workspace/restore_snapshot.py --destination C:/Users/shrey/grip_work/robot_ws
```

The packet command was run before reseating, after reseating, and after cable
replacement; output paths and results are below. The restore check verified the
existing files and did not overwrite them. Voltage-configuration comparison was
an inline read-only Python call to Hardware.connect, then bus.read for Model_Number,
Firmware_Major_Version, Firmware_Minor_Version, Min_Voltage_Limit,
Max_Voltage_Limit, Present_Voltage, Status and Torque_Enable for each motor;
finally bus.disconnect(disable_torque=False). Output is the tracked
`logs/diagnostics/voltage_configuration_comparison.json` snapshot.

Recorded earlier run/check commands (do not execute motion merely to reproduce this handoff):

```powershell
.\.venv-lr061\Scripts\python.exe scripts/diagnostics/monitor_idle_voltage.py
.\.venv-lr061\Scripts\python.exe scripts/diagnostics/check_d415_depth.py
.\.venv-lr061\Scripts\python.exe scripts/diagnostics/detect_cube.py data/captures/d415_20261128T002629Z
.\.venv-lr061\Scripts\python.exe scripts/calibration/rebuild_after_calibration.py --calibration config/calibration/verified_20261128T031737Z/grip_so101_follower.json --snapshot config/calibration/verified_20261128T031737Z/rest_refresh_both_wrists.json
.\.venv-lr061\Scripts\python.exe -u scripts/calibration/run_auto_30.py --ready --wrist-integral --wrist-roll-integral
```

The last command is the **blocked experimental motion command**, not a next-step
instruction. Earlier terminal attempts also used `pose_sequence.py --execute` and
`pose_sequence.py --commission-rest`; these are historical and may select old defaults.
Canonical H2 real `joint_check.py`, H3 successful solve/verify/apply and H4 ruler
commands were not demonstrated; no successful invocation is claimed for them.
User performed LeRobot recalibration interactively. A retained exact command line
for the final recalibration is unavailable; use the verified output identity,
not an invented command history.

## Current cutoff implementation

In `laptop_workspace/scripts/calibration/pose_sequence.py`, Hardware.health checks
raw Present_Voltage for each arm motor against inclusive `65 <= value <= 78`
(0.1 V units). Hardware.move separately checks every recorded moving-joint voltage
against the same bounds. A single out-of-range sample raises and exits to cleanup;
there is no averaging, low-sample suppression, motor-specific 6.0 V exception or
automatic motion retry. The gripper remains unpowered in this collector.
Read-only packet diagnostics use `<65` to select low evidence; they never enable
torque. No control threshold was changed in response to the voltage dips.

## Detailed continuation notes

The following preserved operational handoff describes calibration identity,
temporary wrist tuning, results, evidence locations, unfinished work and next steps.

# Windows SO-101 handoff — 2026-11-27 (America/Los_Angeles)

## Read this first

The automatic 30-pose collector is implemented and passes offline tests, but
**no complete powered 30-pose run or camera-extrinsic calibration has succeeded**.
The current blocker is intermittent wrist-rotation voltage telemetry at 6.2–6.4 V.
Do not treat saved `reviewed` flags as approval for a different workspace or pose.
No voltage cutoff was lowered: the motion guard remains 6.5–7.8 V.

This branch preserves the laptop work, including experimental diagnostics and
historical configurations. It is not a production-ready release. The previous
[HANDOFF.md](../HANDOFF.md) remains available for server/training context; this file
is the current laptop-specific handoff.

## Layout and restoration

Original working directory: `C:\Users\shrey\grip_work\robot_ws`.
Repository: `robot_ws/repos/grip`. The original laptop scripts live outside Git.
Their snapshot is now under [laptop_workspace](../laptop_workspace), preserving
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


## Complete laptop file inventory and reasons

Compared with the merge base of fetched origin/main (7007e1d). Every added or modified laptop file is listed below; server-only changes are not classified as laptop deletions.

| File | Why preserved or changed |
|---|---|
| .gitattributes | Preserve exact snapshot bytes across platform checkouts. |
| HANDOFF_WINDOWS.md | Provide operational continuation and unresolved-issue context. |
| hardware/HANDOFF_LAPTOP.md | Provide requested H0-H4 status, paths, command provenance and complete inventory. |
| hardware/config/cell.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| hardware/grip_live/io_real.py | Validate calibration, seed raw goals, configure profiles and disable torque on startup failure. |
| hardware/tests/test_safe_configure.py | Test startup ordering and failure shutdown without hardware. |
| laptop_workspace/README.md | Preserve workspace launch, setup or dependency-version information. |
| laptop_workspace/Start-Robot.ps1 | Preserve workspace launch, setup or dependency-version information. |
| laptop_workspace/config/calibration/grip_so101_follower.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/grip_so101_motor_readback_20261128T004622Z.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/grip_so101_follower.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/README.md | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/cell.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/mapping_review.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/planning_seed.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/pose_sequence_30.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/prelift_readback.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/rebase_evidence.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/manual_20261127_185742/rebuilt/rest_pose.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/pose_sequence_30.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/recovered_mapping_review.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/current_rest.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/grip_so101_follower.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/cell.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/planning_seed.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/pose_sequence_30.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/rebase_evidence.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/rest_pose.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/supported_trial_evidence.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rebuilt/supported_trial_plan.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rest_refresh_20261128T0323.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rest_refresh_20261128T0345.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rest_refresh_20261128T0425.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/rest_refresh_both_wrists.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/calibration/verified_20261128T031737Z/snapshot.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/hardware.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/poses/rest_folded.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/poses/rest_folded_20261128T021237Z.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/poses/rest_folded_20261128T032453Z.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/config/poses/rest_folded_before_20261128T032453Z.json | Preserve robot-specific calibration, mapping, settings or planning provenance; historical files are not automatically active. |
| laptop_workspace/data/calibration/elbow_drive_20261128T025101844279Z/result.json | Preserve this run's result evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/elbow_drive_20261128T025143786848Z/result.json | Preserve this run's result evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/first_transition_20261128T022103Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/first_transition_20261128T022103Z/transition_result.json | Preserve this run's transition result evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_20261127/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T004728125143Z.json | Preserve this run's pose 20261128T004728125143Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T004854229319Z.json | Preserve this run's pose 20261128T004854229319Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T004959472022Z.json | Preserve this run's pose 20261128T004959472022Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005059863648Z.json | Preserve this run's pose 20261128T005059863648Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005119388400Z.json | Preserve this run's pose 20261128T005119388400Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005225546665Z.json | Preserve this run's pose 20261128T005225546665Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005323423549Z.json | Preserve this run's pose 20261128T005323423549Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005419883659Z.json | Preserve this run's pose 20261128T005419883659Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005511235871Z.json | Preserve this run's pose 20261128T005511235871Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/pose_20261128T005632073774Z.json | Preserve this run's pose 20261128T005632073774Z evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/manual_d415_36mm_recovered_20261127/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T023421712054Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T023425157341Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T023700130972Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T023700130972Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T024355872374Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T024355872374Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T024724394297Z/motion_diagnostics.json | Preserve this run's motion diagnostics evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T024724394297Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T024724394297Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T031241041173Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T031241041173Z/motion_diagnostics.json | Preserve this run's motion diagnostics evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T031241041173Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T031241041173Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032022980780Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032022980780Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032326700599Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032326700599Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032326700599Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032609917326Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032609917326Z/motion_diagnostics.json | Preserve this run's motion diagnostics evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032609917326Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T032609917326Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T034524841775Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T034524841775Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T034524841775Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T035130576355Z/cleanup_verified.json | Preserve this run's cleanup verified evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T035130576355Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T035130576355Z/motion_diagnostics.json | Preserve this run's motion diagnostics evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T035130576355Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T035130576355Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042531108041Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042531108041Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042531108041Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042642952235Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042642952235Z/motion_diagnostics.json | Preserve this run's motion diagnostics evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042642952235Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T042642952235Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T072945919963Z/cleanup_verified.json | Preserve this run's cleanup verified evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T072945919963Z/marker_visibility.json | Preserve this run's marker visibility evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T072945919963Z/session.json | Preserve this run's session evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/positioned_20261128T072945919963Z/status.json | Preserve this run's status evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/wrist_integral_20261128T032834878030Z/result.json | Preserve this run's result evidence/configuration for outcome and cleanup review. |
| laptop_workspace/data/calibration/wrist_roll_integral_20261128T035647678435Z/result.json | Preserve this run's result evidence/configuration for outcome and cleanup review. |
| laptop_workspace/docs/archive/README-before-organization.md | Preserve README before organization notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/archive/calibration-before-lr061.json | Preserve calibration before lr061 notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/archive/requirements-lerobot-070.txt | Preserve requirements lerobot 070 notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/archive/test_joint_motion_streamed.py.txt | Preserve test joint motion streamed.py notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/automatic-calibration.md | Preserve automatic calibration notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/elbow-rest-diagnosis.md | Preserve elbow rest diagnosis notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/joint-test-status.md | Preserve joint test status notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/lerobot-061-setup.md | Preserve lerobot 061 setup notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/perception-setup.md | Preserve perception setup notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/positioned-calibration.md | Preserve positioned calibration notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/shaking-investigation.md | Preserve shaking investigation notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/voltage-dip-investigation.md | Preserve voltage dip investigation notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/wrist-rotation-undershoot.md | Preserve wrist rotation undershoot notes and history; current handoff supersedes stale status. |
| laptop_workspace/docs/wrist-undershoot.md | Preserve wrist undershoot notes and history; current handoff supersedes stale status. |
| laptop_workspace/logs/diagnostics/calibration_file_search.json | Preserve calibration file search measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/calibration_mismatch_20261127.json | Preserve calibration mismatch 20261127 measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/current_encoder_pose.json | Preserve current encoder pose measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/elbow_isolated_folding_direction.json | Preserve elbow isolated folding direction measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/elbow_no_motion.json | Preserve elbow no motion measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/elbow_passive_direction.json | Preserve elbow passive direction measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/elbow_straightening_direction.json | Preserve elbow straightening direction measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/encoder_stability.json | Preserve encoder stability measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/home_voltage_recheck.json | Preserve home voltage recheck measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/idle_voltage_20261128T040318Z.json | Preserve idle voltage 20261128T040318Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/idle_voltage_20261128T042325Z.json | Preserve idle voltage 20261128T042325Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/latest_calibration_20261128T031737Z.json | Preserve latest calibration 20261128T031737Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/lr061_environment_check.json | Preserve lr061 environment check measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/motor_settings_before_shake_fix.json | Preserve motor settings before shake fix measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/motor_settings_latest.json | Preserve motor settings latest measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/new_calibration_20261128T030133Z.json | Preserve new calibration 20261128T030133Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/pre_gripper_voltage.json | Preserve pre gripper voltage measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T013931Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T014045Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T014430Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T015821Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T015958Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T020119Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T020226Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T021012Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T021548Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T021548Z/start_review.json | Preserve start review measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T021635Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T021734Z/plan_review.json | Preserve plan review measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T021734Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_mapping_20261128T022423Z/report.json | Preserve report measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/recovered_wrist_uncurl.json | Preserve recovered wrist uncurl measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/rest_servo_20261128T024553Z.json | Preserve rest servo 20261128T024553Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/rest_servo_20261128T024847Z.json | Preserve rest servo 20261128T024847Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/rest_servo_20261128T025211Z.json | Preserve rest servo 20261128T025211Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/setup_check.json | Preserve setup check measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/setup_summary.json | Preserve setup summary measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/shoulder_direction_after.json | Preserve shoulder direction after measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/shoulder_direction_before.json | Preserve shoulder direction before measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/shoulder_direction_retry.json | Preserve shoulder direction retry measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/shoulder_manual_identification_20261127T035145Z.json | Preserve shoulder manual identification 20261127T035145Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/voltage_configuration_comparison.json | Preserve voltage configuration comparison measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/voltage_packets_20261128T073450Z.json.gz | Preserve voltage packets 20261128T073450Z.json measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/voltage_packets_20261128T073758Z.json.gz | Preserve voltage packets 20261128T073758Z.json measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/voltage_packets_20261128T074028Z.json.gz | Preserve voltage packets 20261128T074028Z.json measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/wrist_bend_45_precheck.json | Preserve wrist bend 45 precheck measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/wrist_mapping_after.json | Preserve wrist mapping after measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/wrist_mapping_before.json | Preserve wrist mapping before measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/wrist_recalibrated_before.json | Preserve wrist recalibrated before measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/wrist_roll_before_integral.json | Preserve wrist roll before integral measurement evidence, including failed attempts. |
| laptop_workspace/logs/diagnostics/wrist_undershoot_settings.json | Preserve wrist undershoot settings measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/base_profile_test.json | Preserve base profile test measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/elbow_flex_20261127T024057156813Z.json | Preserve elbow flex 20261127T024057156813Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/elbow_flex_failed_near_limit.json | Preserve elbow flex failed near limit measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/elbow_flex_profile_test.json | Preserve elbow flex profile test measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/elbow_flex_profile_test_before_startup_trial.json | Preserve elbow flex profile test before startup trial measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/elbow_flex_startup_trial_first.json | Preserve elbow flex startup trial first measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/gripper_20261127T015019944275Z.json | Preserve gripper 20261127T015019944275Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/gripper_profile_test.json | Preserve gripper profile test measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/motion_test_shoulder_lift.json | Preserve motion test shoulder lift measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/motion_test_shoulder_pan.json | Preserve motion test shoulder pan measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/motion_test_shoulder_pan_first_attempt.json | Preserve motion test shoulder pan first attempt measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/shoulder_lift_20261127T035224417156Z.json | Preserve shoulder lift 20261127T035224417156Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/shoulder_lift_20261127T035424473627Z.json | Preserve shoulder lift 20261127T035424473627Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/shoulder_profile_test.json | Preserve shoulder profile test measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_20261127T013707198257Z.json | Preserve wrist flex 20261127T013707198257Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_20261127T013909480862Z.json | Preserve wrist flex 20261127T013909480862Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_20261127T013939978765Z.json | Preserve wrist flex 20261127T013939978765Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_20261127T023614303814Z.json | Preserve wrist flex 20261127T023614303814Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_20261127T023701592502Z.json | Preserve wrist flex 20261127T023701592502Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_midrange_before_startup_trial.json | Preserve wrist flex midrange before startup trial measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_near_limit_attempt.json | Preserve wrist flex near limit attempt measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_flex_profile_test.json | Preserve wrist flex profile test measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_roll_20261127T014915420664Z.json | Preserve wrist roll 20261127T014915420664Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_roll_20261127T023120851045Z.json | Preserve wrist roll 20261127T023120851045Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_roll_20261127T023320389441Z.json | Preserve wrist roll 20261127T023320389441Z measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_roll_before_direction_check.json | Preserve wrist roll before direction check measurement evidence, including failed attempts. |
| laptop_workspace/logs/motion/wrist_roll_profile_test.json | Preserve wrist roll profile test measurement evidence, including failed attempts. |
| laptop_workspace/requirements-laptop.txt | Preserve workspace launch, setup or dependency-version information. |
| laptop_workspace/requirements-lock.txt | Preserve workspace launch, setup or dependency-version information. |
| laptop_workspace/restore_snapshot.py | Restore hash-verified files without overwriting conflicts or touching hardware. |
| laptop_workspace/robot_ws.code-workspace | Preserve workspace launch, setup or dependency-version information. |
| laptop_workspace/scripts/calibration/capture_manual_pose.py | Preserve capture manual pose implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/check_recovered_mapping.py | Preserve check recovered mapping implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/check_rest_servo.py | Preserve check rest servo implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/guided_calibration.py | Preserve guided calibration implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/pose_sequence.py | Preserve pose sequence implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/pose_sequence_request.py | Preserve pose sequence request implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/rebuild_after_calibration.py | Preserve rebuild after calibration implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/rest_transition.py | Preserve rest transition implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/run_auto_30.py | Preserve run auto 30 implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_automatic_sequence.py | Preserve test automatic sequence implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_elbow_rest_drive.py | Preserve test elbow rest drive implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_first_transition.py | Preserve test first transition implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_pose_sequence.py | Preserve test pose sequence implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_rebuilt_plan.py | Preserve test rebuilt plan implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_wrist_integral.py | Preserve test wrist integral implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/test_wrist_roll_integral.py | Preserve test wrist roll integral implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/calibration/verify_calibration.py | Preserve verify calibration implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/check_arm.py | Preserve check arm implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/check_d415_depth.py | Preserve check d415 depth implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/check_repo_camera.py | Preserve check repo camera implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/check_setup.py | Preserve check setup implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/check_voltage_packets.py | Preserve check voltage packets implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/detect_cube.py | Preserve detect cube implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/diagnose_shaking.py | Preserve diagnose shaking implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/monitor_idle_voltage.py | Preserve monitor idle voltage implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/diagnostics/render_current_pose.py | Preserve render current pose implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/markers/make_marker.py | Preserve make marker implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/motion/test_joint_motion.py | Preserve test joint motion implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/scripts/motion/test_shoulder_profile.py | Preserve test shoulder profile implementation/diagnostic for review; physical diagnostics are not blanket test-suite entries. |
| laptop_workspace/snapshot_manifest.json | Map each snapshot file to original path, byte hash and compression. |
