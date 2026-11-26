"""How far can the real D415 be from the planned spot before the planned poses stop seeing the marker?"""
import sys, json, io, contextlib
from pathlib import Path
HW = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HW))
import numpy as np
from grip_live.core import load_cfg, Controller
from grip_live import calib
from sim_harness import make_sim_raw_io

cfg = load_cfg(); poses = np.array(json.load(open(HW / "config/calib_poses.json"))["poses_sim_rad"])
det = calib.detector(cfg["marker"]); nom_p, nom_t = np.array([0.30, -0.42, 0.32]), np.array([0.18, 0.0, 0.06])
for name, dp, dt in [("nominal", 0, 0), ("+5cm right", [0, -0.05, 0], 0), ("+5cm forward", [0.05, 0, 0], 0),
                     ("-5cm back", [-0.05, 0, 0], 0), ("+6cm higher", [0, 0, 0.06], 0), ("aim 5cm off", 0, [0.05, -0.03, 0]),
                     ("10cm closer", [-0.03, 0.09, -0.03], 0)]:
    io_, cam = make_sim_raw_io(cfg, scene_cam_pos=tuple(nom_p + dp), scene_cam_target=tuple(nom_t + dt))
    ctrl = Controller(io_, cfg); n = 0
    for q in poses:
        io_.set_q(q); n += calib.detect(det, cam.read()[0], cfg["marker"]["id"]) is not None
    print(f"{name:14s} marker seen in {n}/{len(poses)} planned poses")
