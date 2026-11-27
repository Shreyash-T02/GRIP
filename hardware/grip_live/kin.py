"""Shared SO-101 kinematics (MuJoCo model, no physics needed): FK, position-priority IK, grasp geometry.
Used by both the sim twin and the real robot. Joint vector convention everywhere: SIM radians, order
ARM + gripper (6 values). The real arm is mapped to this convention by grip_live.jointmap."""
from pathlib import Path
import numpy as np
import mujoco

HW = Path(__file__).resolve().parents[1]
MJCF = HW / "assets/so_arm100/Simulation/SO101/so101_new_calib_camera.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM + ["gripper"]


def load_model():
    m = mujoco.MjModel.from_xml_path(str(MJCF)); return m, mujoco.MjData(m)


class Arm:
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.jid = [m.joint(n).id for n in ARM]; self.qadr = [m.jnt_qposadr[j] for j in self.jid]
        self.dadr = [m.jnt_dofadr[j] for j in self.jid]
        self.site = m.site("gripperframe").id
        self.act = {m.actuator(i).name: i for i in range(m.nu)}
        self.lo = m.jnt_range[self.jid, 0]; self.hi = m.jnt_range[self.jid, 1]

    def ik(self, pos, yaw, q0=None, iters=400, w_ori=0.3, signed=False):
        """Top-down grasp IK: gripperframe at `pos` (hard), approach axis (site x) -> -z and closing axis
        (site z) -> (cos yaw, sin yaw, 0) (soft). Position-priority damped least squares: the orientation
        step is projected into the null space of the position Jacobian, so on this 5-DOF arm the gripper
        tilts slightly instead of missing the target. Several seeds; best kept.
        Returns (q[5], position error [m], approach-axis tilt [rad])."""
        m = self.m; d = mujoco.MjData(m); d.qpos[:] = self.d.qpos
        ax_t = np.array([0, 0, -1.0]); cl_t = np.array([np.cos(yaw), np.sin(yaw), 0])
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); best = None
        pan = np.arctan2(pos[1], pos[0])
        seeds = [q0] if q0 is not None else []
        seeds += [np.array([pan, 0.0, 0.5, 1.0, 0.0]), np.array([pan, 0.5, -0.3, 1.3, 0.0]), np.array([pan, -0.5, 1.2, 0.8, 0.0])]
        if signed:      # wrist-roll seeds spread over its range so the requested closing direction can be reached
            seeds += [np.array([pan, 0.0, 0.5, 1.0, r]) for r in (-2.5, -1.2, 1.2, 2.5)]
        for q_init in seeds:
            d.qpos[self.qadr] = q_init
            for _ in range(iters):
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                R = d.site_xmat[self.site].reshape(3, 3); ax, cl = R[:, 0], R[:, 2]
                sgn = 1.0 if (signed or cl @ cl_t >= 0) else -1.0   # sign-free unless signed=True (jaws not symmetric)
                ep = pos - d.site_xpos[self.site]
                eo = np.r_[np.cross(ax, ax_t), 0.5 * sgn * np.cross(cl, cl_t)]
                mujoco.mj_jacSite(m, d, jp, jr, self.site)
                Jp = jp[:, self.dadr]; Jo = np.r_[jr[:, self.dadr], 0.5 * jr[:, self.dadr]]
                Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + 1e-6 * np.eye(3))
                dq_p = Jp_pinv @ ep
                N = np.eye(5) - Jp_pinv @ Jp
                JoN = Jo @ N
                dq_o = N @ (JoN.T @ np.linalg.solve(JoN @ JoN.T + 1e-3 * np.eye(6), eo - Jo @ dq_p))
                d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + 0.5 * (dq_p + w_ori * dq_o / 0.3), self.lo, self.hi)
            mujoco.mj_kinematics(m, d)
            R = d.site_xmat[self.site].reshape(3, 3)
            pe = float(np.linalg.norm(pos - d.site_xpos[self.site])); tilt = float(np.arccos(np.clip(R[:, 0] @ ax_t, -1, 1)))
            score = pe + 0.01 * tilt
            if best is None or score < best[3]: best = (d.qpos[self.qadr].copy(), pe, tilt, score)
            if pe < 1e-3 and tilt < np.radians(5): break
        return best[0], best[1], best[2]

    def set_ctrl(self, q_arm, grip):
        for n, v in zip(ARM, q_arm): self.d.ctrl[self.act[n]] = v
        self.d.ctrl[self.act["gripper"]] = grip


    def fk(self, q5, body=None):
        """World pose of the gripperframe site (or a body) for arm joints q5 [rad] -> (pos[3], R[3x3])."""
        d = mujoco.MjData(self.m); d.qpos[:] = self.d.qpos; d.qpos[self.qadr] = q5; mujoco.mj_kinematics(self.m, d)
        if body is None: return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()
        b = self.m.body(body).id; return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()

    def in_limits(self, q5, margin=np.radians(3)):
        return bool(np.all(q5 >= self.lo + margin) and np.all(q5 <= self.hi - margin))


def min_jerk(q0, q1, n):
    s = np.linspace(0, 1, n); s = 10 * s**3 - 15 * s**4 + 6 * s**5
    return q0[None] + (q1 - q0)[None] * s[:, None]


GRIP_OPEN, GRIP_CLOSED = 1.2, -0.17    # sim gripper joint [rad]; verified by render (see test)
# gripperframe sits on the FIXED jaw tip; the centre between the jaws is GRASP_OFF behind it along the
# closing axis (site z = (cos yaw, sin yaw, 0)) and GRASP_DZ above it. Found by offset_search.py.
GRASP_OFF, GRASP_DZ = 0.025, 0.005
PRE_H, LIFT_H = 0.05, 0.05   # wrist_flex hits its +95 deg limit for a vertical gripper at ~8 cm


def site_target(center, yaw):
    c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return center - GRASP_OFF * c - np.array([0, 0, GRASP_DZ])
