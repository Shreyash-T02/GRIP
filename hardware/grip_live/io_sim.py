"""Sim I/O with the same interface as io_real: the MuJoCo twin as the "robot" and its cameras.

SimIO can inject joint-zero errors (`true_offset`, rad): the encoders report q_true - true_offset,
exactly the situation calibration has to recover.
"""
import sys
from pathlib import Path
import numpy as np
import mujoco
import cv2

HW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW / "sim"))
import twin  # noqa: E402

from .kin import ARM  # noqa: E402

MARKER_PNG = HW / "sim" / "assets"


def marker_png(dict_name, mid, px=400, border_frac=0.25):
    """ArUco marker image with a white quiet zone; returns (path, black-square fraction of the plate)."""
    MARKER_PNG.mkdir(parents=True, exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    inner = int(px / (1 + 2 * border_frac)); im = cv2.aruco.generateImageMarker(d, mid, inner)
    b = (px - inner) // 2; im = cv2.copyMakeBorder(im, b, px - inner - b, b, px - inner - b, cv2.BORDER_CONSTANT, value=255)
    p = MARKER_PNG / f"aruco_{dict_name}_{mid}.png"; cv2.imwrite(str(p), cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    return p, inner / px


def build_with_marker(cfg, **kw):
    """Twin + ArUco plate on the -y side face of the gripper (wrist-roll) housing."""
    mk = cfg["marker"]; png, frac = marker_png(mk["dict"], mk["id"])
    plate = mk["size_m"] / frac                       # plate edge so that the black square = size_m
    orig = twin.build

    def patched_spec_hook(s):
        s.add_texture(name="aruco", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png))
        s.add_material(name="aruco", textures=["", "aruco"], texuniform=False, texrepeat=[1, 1])
        g = s.body("gripper")
        # plate normal = gripper -y; texture mapped on the plate's local XY face (z = normal)
        g.add_geom(name="aruco_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[plate / 2, plate / 2, 0.001],
                   pos=[0.0, -0.0295, -0.05], xyaxes=[0, 0, -1, 1, 0, 0], material="aruco",
                   contype=0, conaffinity=0, group=1)
    return orig(spec_hook=patched_spec_hook, **kw)


class SimIO:
    simulated = True

    def __init__(self, m, d, fps=30, true_offset=None, grip_noise=0.0):
        self.m, self.d, self.fps = m, d, fps
        self.qadr = [m.jnt_qposadr[m.joint(n).id] for n in ARM + ["gripper"]]
        self.act = [m.actuator(n).id for n in ARM + ["gripper"]]
        self.off = np.zeros(6) if true_offset is None else np.r_[true_offset, 0.0][:6]
        self.sub = int(round(1 / (fps * m.opt.timestep)))

    def set_q(self, q6):
        """Teleport (sim only), in reported (encoder) coordinates."""
        self.d.qpos[self.qadr] = np.asarray(q6) + self.off; self.d.ctrl[self.act] = self.d.qpos[self.qadr]
        mujoco.mj_forward(self.m, self.d)

    def read(self):
        return self.d.qpos[self.qadr].copy() - self.off

    def write(self, q6):
        self.d.ctrl[self.act] = np.asarray(q6) + self.off

    def sleep(self, dt):
        for _ in range(max(1, int(round(dt / self.m.opt.timestep)))): mujoco.mj_step(self.m, self.d)

    def close(self):
        pass


class SimCamera:
    """RGB + depth [m] from a named MuJoCo camera, OpenCV intrinsics."""

    def __init__(self, m, d, name, width=640, height=480):
        self.m, self.d, self.name, self.w, self.h = m, d, name, width, height
        self.r = mujoco.Renderer(m, height, width); self.rd = mujoco.Renderer(m, height, width); self.rd.enable_depth_rendering()
        f = 0.5 * height / np.tan(np.radians(m.cam_fovy[m.camera(name).id]) / 2)
        self.K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]]); self.dist = np.zeros(5)

    def read(self):
        self.r.update_scene(self.d, camera=self.name); self.rd.update_scene(self.d, camera=self.name)
        return self.r.render().copy(), self.rd.render().copy()

    def peek(self):
        """Recording interface (as RSCamera.peek): rgb + depth as uint16 mm (already in the colour frame here)."""
        rgb, z = self.read(); return rgb, np.round(np.where(z < 5, z, 0) * 1000).astype(np.uint16)

    def info(self):
        return dict(name=self.name, K=self.K.tolist(), dist=self.dist.tolist(), depth_scale=0.001, sim=True,
                    note="sim depth is rendered in the colour frame (no alignment needed)")

    def true_T_cam_base(self):
        """Ground truth OpenCV-camera <- world transform (4x4), for tests."""
        mujoco.mj_forward(self.m, self.d); c = self.m.camera(self.name).id
        Rw = self.d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1]); p = self.d.cam_xpos[c]
        T = np.eye(4); T[:3, :3] = Rw.T; T[:3, 3] = -Rw.T @ p; return T

    def close(self):
        self.r.close(); self.rd.close()
