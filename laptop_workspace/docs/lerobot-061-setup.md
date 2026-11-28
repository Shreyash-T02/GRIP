# GRIP laptop setup — LeRobot 0.6.1

Active interpreter: `.venv-lr061/Scripts/python.exe`. Old `.venv` remains untouched as a fallback. Start a fresh PowerShell with `. ./Start-Robot.ps1`.

## Installed

- Python 3.12.16
- LeRobot 0.6.1 with core-scripts, feetech, intelrealsense extras
- PyTorch 2.11.0+cu126 / torchvision 0.26.0+cu126 from the official cu126 index
- TorchCodec 0.11.1 CPU from PyPI
- Shared FFmpeg 8.1 build under tools/ffmpeg8, registered via the active environment's grip_ffmpeg.pth / _grip_ffmpeg.py
- MuJoCo 4.0.1, scipy, pillow per hardware/requirements-laptop.txt
- SO-ARM100 assets pinned at 141aea7bcac2744d92998e30268c413202a56f96

The cu126 TorchCodec wheels required by LeRobot 0.6.1 were unavailable for Windows. CPU video decoding with CUDA tensor computation was installed and tested instead. No NVIDIA driver update was needed.

## Package installation order for a replacement environment

Use the workspace's uv tool with UV_CACHE_DIR pointing to tools/cache. Install torch==2.11.0 and torchvision==0.26.0 from https://download.pytorch.org/whl/cu126 first. Then install requirements-laptop.txt from PyPI. Do not use --torch-backend cu126 for the whole LeRobot install, because that also selects incompatible Windows TorchCodec wheels. Keep the shared FFmpeg bin directory registered using os.add_dll_directory before importing TorchCodec. The active environment has this registration in grip_ffmpeg.pth.

FFmpeg source distribution link: https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-shared-8.1.zip (downloaded 2026-11-26). The download is retained under tools/ffmpeg8.zip.

## Repository changes

- hardware/config/cell.json uses COM8, grip_so101_follower, the existing calibration directory, and D415 serial 916512061966.
- The D435 serial remains blank; it has not been detected.
- RealIO accepts a calibration directory relative to hardware and checks it exists.
- Startup validates motor calibration before configuration; seeds raw measured positions as goals before enabling torque; configuration/connection failures disable torque and close the bus.
- Base and shoulder profiles use acceleration 1 / speed 50 ticks/s. Controller max_speed_deg_s is conservatively 4.0. Other joints keep their existing settings pending testing.
- No repository commits or pushes were made.

## Verification

- Package dependency check passed.
- CUDA computation passed on RTX 4060 with existing driver 566.14.
- Generated MP4 decoded through TorchCodec; frame shape verified.
- GRIP joint_check.py --sim: signs all +1; does not change real jointmap verification.
- test_urdf_fk.py: position agreement within 0.004 mm; orientation fixed axis relabelling as documented by GRIP.
- test_depth_align.py: median 0.40 mm simulated alignment error.
- Four startup safety tests passed (ordering, missing calibration, configuration failure, goal-seeding failure).
- Calibration read-back passed with 0.6.1; calibration file hash unchanged.
- Supported 3 degree shoulder and base profile tests passed encoder checks and user-observed smoothness. Torque was verified off afterward.

These small tests do not validate all joints or full GRIP real-arm trajectories. Camera extrinsic calibration and real joint direction checks remain required.

- Live D415 verified through GRIP: color 640x480, aligned depth 640x480, 233032 nonzero depth pixels. Frame saved under data/captures/d415_lr061_check.jpg. Windows device-access permission was required.
