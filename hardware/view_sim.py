"""Look at the sim twin yourself: where the ArUco marker sits, where the D415 is, and what it sees.

  python view_sim.py                # opens the MuJoCo viewer, stepping through the 60 calibration poses
  python view_sim.py --pose 12      # start at pose 12
  python view_sim.py --play         # start in auto-play

One window (MuJoCo viewer):
  * 3D scene: left-drag orbit, right-drag pan, scroll zoom. The D415 is drawn as a small camera frame.
  * bottom-left inset: the simulated D415 image; a detected marker gets a green outline.
  * top-left text: pose number and whether the marker is seen.
Keys:  Right / Left  next / previous pose     Up  auto-play on/off     Down  open/close gripper
       Home  'observe' pose (arm out of the camera view)                 close the window to quit
(Letter keys are the viewer's own visual toggles, so this script only uses arrow keys and Home.)
Purely kinematic (poses are set directly), so nothing here talks to the robot.
Needs: pip install -r requirements-laptop.txt and, once, python setup_assets.py.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import cv2
import mujoco, mujoco.viewer

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW))
from grip_live.core import load_cfg  # noqa: E402
from grip_live.io_sim import build_with_marker, SimIO, SimCamera  # noqa: E402
from grip_live import calib  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pose", type=int, default=1, help="first pose, 1..60")
ap.add_argument("--play", action="store_true"); ap.add_argument("--every", type=float, default=1.5, help="auto-play seconds per pose")
A = ap.parse_args()

cfg = load_cfg()
P = json.loads((HW / "config" / "calib_poses.json").read_text())
poses = np.array(P["poses_sim_rad"]); N = len(poses)
m, d = build_with_marker(cfg, scene_cam_pos=P["nominal_cam_pos"], scene_cam_target=P["nominal_cam_target"])
io, cam, det = SimIO(m, d), SimCamera(m, d, "d415"), calib.detector(cfg["marker"])
OBSERVE = np.array(cfg["poses"]["observe"])
S = dict(i=(A.pose - 1) % N, auto=A.play, grip=None, dirty=True)     # i = -1 means the observe pose
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_HOME = 262, 263, 264, 265, 268   # GLFW key codes


def on_key(k):
    if k == KEY_RIGHT: S["i"] = (max(S["i"], -1) + 1) % N
    elif k == KEY_LEFT: S["i"] = (max(S["i"], 0) - 1) % N
    elif k == KEY_HOME: S["i"] = -1
    elif k == KEY_UP: S["auto"] = not S["auto"]
    elif k == KEY_DOWN: S["grip"] = True if S["grip"] is None else not S["grip"]
    else: return
    S["dirty"] = True


W, H = 400, 300                                                   # inset size [px]
with mujoco.viewer.launch_passive(m, d, key_callback=on_key, show_left_ui=False, show_right_ui=False) as v:
    with v.lock():
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = 1
        v.cam.lookat[:] = [0.2, -0.1, 0.15]; v.cam.distance = 0.9; v.cam.azimuth = 135; v.cam.elevation = -25
    last = time.time()
    while v.is_running():
        if S["auto"] and time.time() - last > A.every: S["i"] = (S["i"] + 1) % N; S["dirty"] = True
        if S["dirty"]:
            last, S["dirty"] = time.time(), False
            q = (poses[S["i"]] if S["i"] >= 0 else OBSERVE).copy()
            if S["grip"] is not None: q[5] = 1.2 if S["grip"] else -0.1
            with v.lock():
                io.set_q(q); rgb, _ = cam.read()
            c = calib.detect(det, rgb, cfg["marker"]["id"]); im = rgb.copy()
            if c is not None: cv2.polylines(im, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
            cv2.putText(im, "D415 view", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            name = "observe pose" if S["i"] < 0 else f"calibration pose {S['i'] + 1}/{N}"
            v.set_images((mujoco.MjrRect(0, 0, W, H), cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)))
            v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"{name}\nmarker\ngripper\nauto-play",
                          f"\n{'SEEN' if c is not None else 'not seen'}\n{'as planned' if S['grip'] is None else ('open' if S['grip'] else 'closed')}"
                          f"\n{'on' if S['auto'] else 'off'}"),
                         (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "Right/Left\nUp\nDown\nHome", "pose\nauto-play\ngripper\nobserve pose")])
        v.sync()
        time.sleep(0.03)
