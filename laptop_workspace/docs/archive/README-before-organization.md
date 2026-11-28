# SO-101 laptop workspace

Open robot_ws.code-workspace in VS Code, or open PowerShell here and run:

```powershell
. ./Start-Robot.ps1
python scripts/check_setup.py
lerobot-find-cameras realsense
```

The local Python environment is .venv. The launcher keeps Hugging Face data inside data/huggingface for that shell. Diagnostics write logs/setup_check.json. hardware.json is a setup inventory, not a LeRobot or simulation calibration file.

## Physical setup still needed

- Connect the SO-101 follower USB controller and both RealSense cameras.
- Identify the follower COM port using the diagnostic; do not assume a port number.
- Confirm the arm is assembled, motor IDs configured, securely mounted, and ready for calibration.
- With the arm ready, run the following interactively, replacing COM_NUMBER with its actual port:

```powershell
lerobot-calibrate --robot.type=so101_follower --robot.port=COM_NUMBER --robot.id=grip_so101_follower
```

Calibration interacts with the real hardware and requires following the prompts at the arm. It has not been run automatically.

## Reference setup from the screenshot

- D415: roughly 40 cm to the side and 30 cm above the workspace, angled down. Final extrinsics must be measured/calibrated.
- Generate marker: python scripts/make_marker.py
- Open data/print_marker.html and print at actual size. Verify the black square is 40 mm, then mount it flat on the gripper side face.
- Record camera roles/serials, cube dimensions, and bowl description in config/hardware.json.
- Supply the main project repository before integrating its kinematics, cell.json, joint checks, and camera calibration code. Those files are not present here.

## Sources

- https://huggingface.co/docs/lerobot/installation
- https://huggingface.co/docs/lerobot/so101
- https://huggingface.co/docs/lerobot/cameras
- https://pytorch.org/get-started/previous-versions/

## Verified on this laptop (2026-11-26)

- Python 3.12.16; LeRobot 0.7.0; PyTorch 2.14.1 with CUDA 12.6.
- RTX 4060 Laptop GPU (8 GB), NVIDIA driver 566.14: CUDA computation passed.
- Package compatibility check passed; TorchCodec imported successfully.
- LeRobot calibration and camera command help loaded successfully.
- RealSense enumeration and serial-port enumeration returned no devices.
- ArUco DICT_4X4_50 ID 7 was generated and recognized successfully.
- No arm motion or calibration performed; main project integration pending repository link.

Installed versions are recorded in requirements-lock.txt. To reinstall into an already-created virtual environment:

```powershell
$env:UV_CACHE_DIR = "$PWD/tools/cache"
./tools/uv/uv.exe pip install --python .venv/Scripts/python.exe --torch-backend cu126 -r requirements-lock.txt
```
