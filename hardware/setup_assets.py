"""Fetch the third-party SO-101 robot model (TheRobotStudio/SO-ARM100, Apache-2.0) at the pinned commit.
Run once after cloning, on the server and on the laptop:   python hardware/setup_assets.py"""
import subprocess, sys
from pathlib import Path

URL = "https://github.com/TheRobotStudio/SO-ARM100.git"
COMMIT = "141aea7bcac2744d92998e30268c413202a56f96"
dst = Path(__file__).resolve().parent / "assets" / "so_arm100"
if not dst.exists():
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--filter=blob:none", URL, str(dst)])
subprocess.check_call(["git", "-C", str(dst), "checkout", "-q", COMMIT])
xml = dst / "Simulation" / "SO101" / "so101_new_calib_camera.xml"
print("OK" if xml.exists() else "MISSING", xml); sys.exit(0 if xml.exists() else 1)
