"""Check software, GPU and connected devices without commanding the arm."""
import importlib.metadata as metadata
import json
import platform
from pathlib import Path

report = {"python": platform.python_version(), "packages": {}}
for name in ["lerobot", "torch", "torchvision", "pyrealsense2", "opencv-python-headless", "rustypot", "feetech-servo-sdk"]:
    try:
        report["packages"][name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        pass
try:
    import torch
    report["cuda_available"] = torch.cuda.is_available()
    report["torch_cuda"] = torch.version.cuda
    if report["cuda_available"]:
        report["gpu"] = torch.cuda.get_device_name(0)
        x = torch.arange(16, device="cuda", dtype=torch.float32)
        report["gpu_compute_ok"] = (x * x).sum().item() == 1240
except Exception as error:
    report["gpu_error"] = str(error)
try:
    import cv2
    report["aruco_available"] = hasattr(cv2, "aruco")
except Exception as error:
    report["opencv_error"] = str(error)
try:
    import pyrealsense2 as rs
    report["realsense_devices"] = [
        {"name": d.get_info(rs.camera_info.name), "serial": d.get_info(rs.camera_info.serial_number)}
        for d in rs.context().query_devices()
    ]
except Exception as error:
    report["realsense_error"] = str(error)
try:
    from serial.tools import list_ports
    report["serial_ports"] = [{"port": p.device, "description": p.description} for p in list_ports.comports()]
except Exception as error:
    report["serial_error"] = str(error)
destination = Path(__file__).resolve().parents[2] / "logs" / "diagnostics" / "setup_check.json"
destination.parent.mkdir(exist_ok=True)
destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))

