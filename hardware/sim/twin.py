"""MuJoCo twin of the GRIP-Live cell: SO-101 + table + cube + D415 scene camera + D435 wrist camera.

Used to dry-run the scripted grasp controller (IK, perturbations, phase timing, automatic label)
before anything moves on hardware. Not a source of training data (see PLAN.md: the sim->real visual
gap and contact physics make sim images a poor proxy).
"""
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grip_live.kin import HW, MJCF, ARM, Arm, min_jerk, site_target, GRIP_OPEN, GRIP_CLOSED, GRASP_OFF, GRASP_DZ, PRE_H, LIFT_H  # noqa: E402,F401

CUBE = 0.03          # cube edge [m]; set to the real cube
FOVY = 42.0          # D415 / D435 colour vertical FOV [deg]
CONTACT_SOLREF, CONTACT_SOLIMP = [0.004, 1.0], [0.95, 0.99, 0.001, 0.5, 2.0]   # stiff cube contacts (timeconst = 2 x timestep)


def build(cube_xy=(0.22, 0.0), scene_cam_pos=(0.30, -0.42, 0.32), scene_cam_target=(0.18, 0.0, 0.06), spec_hook=None,
          finger_boxes=True):
    s = mujoco.MjSpec.from_file(str(MJCF))
    s.option.timestep = 0.002
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; s.option.impratio = 10
    w = s.worldbody
    w.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_light(pos=[0.6, -0.6, 1.0], dir=[-0.5, 0.5, -0.7], diffuse=[0.4, 0.4, 0.4])
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.55, 0.5, 0.45, 1])
    cube = w.add_body(name="cube", pos=[cube_xy[0], cube_xy[1], CUBE / 2])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE / 2] * 3, rgba=[0.95, 0.95, 0.95, 1],
                  mass=0.02, friction=[1.0, 0.02, 0.001], condim=4, solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)
    # scene camera (D415), looking at the workspace
    p, t = np.array(scene_cam_pos), np.array(scene_cam_target)
    fwd = (t - p) / np.linalg.norm(t - p); right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    w.add_camera(name="d415", pos=p.tolist(), xyaxes=np.r_[right, up].tolist(), fovy=FOVY)
    # wrist camera (D435) on the mount body: looks along the body's +z, 2 cm out of the housing mesh
    # (camfix*.py). The real D435 pose on the printed mount is measured during calibration.
    s.body("wrist_camera").add_camera(name="d435", pos=[0, 0, 0.02], xyaxes=[-1, 0, 0, 0, 1, 0], fovy=FOVY)
    for g in s.geoms:      # grippy jaws
        if g.name != "table" and g.name != "cube_geom":
            g.friction = [1.2, 0.02, 0.001]; g.condim = 4
    if finger_boxes: _finger_boxes(s)
    if spec_hook is not None: spec_hook(s)
    m = s.compile()
    return m, mujoco.MjData(m)


SLICED = {"gripper": "wrist_roll_follower_so101_v1", "moving_jaw_so101_v1": "moving_jaw_so101_v1"}


def _finger_boxes(s, n=14):
    """MuJoCo collides a mesh through its convex hull. The hulls of the fixed-jaw part (gripper body) and of the moving
    jaw are solid wedges that fill the gap between the fingers, so a cube could never sit between the jaws (jaws sank
    15-22 mm into the cube; found 2026-12-03). Replace those two collision meshes by n boxes each: the mesh is cut into
    n slices along its long (PCA) axis and each slice gets the tight box in the mesh's PCA frame."""
    m0 = s.compile()
    for body, mesh in SLICED.items():
        mid = m0.mesh(mesh).id
        gs = [g for g in range(m0.ngeom) if m0.geom_dataid[g] == mid and m0.geom_contype[g] and m0.body(m0.geom_bodyid[g]).name == body]
        assert len(gs) == 1, (body, gs); g = gs[0]
        v = m0.mesh_vert[m0.mesh_vertadr[mid]:m0.mesh_vertadr[mid] + m0.mesh_vertnum[mid]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m0.geom_quat[g]); v = v @ R.reshape(3, 3).T + m0.geom_pos[g]   # body frame
        mu = v.mean(0); _, _, Vt = np.linalg.svd(v - mu, full_matrices=False); P = Vt.T
        if np.linalg.det(P) < 0: P[:, 2] *= -1
        u = (v - mu) @ P; edges = np.linspace(u[:, 0].min(), u[:, 0].max(), n + 1)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, P.flatten())
        b = s.body(body)
        for k in range(n):
            sl = u[(u[:, 0] >= edges[k]) & (u[:, 0] <= edges[k + 1])]
            if len(sl) < 4: continue
            lo, hi = np.r_[edges[k], sl[:, 1:].min(0)], np.r_[edges[k + 1], sl[:, 1:].max(0)]
            b.add_geom(name=f"{body}_box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=((hi - lo) / 2).tolist(),
                       pos=(mu + P @ ((hi + lo) / 2)).tolist(), quat=q.tolist(), contype=1, conaffinity=1, group=3,
                       friction=[1.2, 0.02, 0.001], condim=4, mass=0, rgba=[1, 0.3, 0.3, 0.5],
                       solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)
    for gs in s.geoms:
        if gs.type == mujoco.mjtGeom.mjGEOM_MESH and gs.meshname in SLICED.values() and gs.parent.name in SLICED and gs.contype:
            gs.contype = 0; gs.conaffinity = 0


def grasp_trial(m, d, cube_xy, cube_yaw, pert, fps=30, render=None, seed=0):
    """Scripted top-down grasp with perturbation pert = dict(dx, dy, dz, dyaw) [m, rad].
    Phases: home -> pregrasp (PRE_H above) -> descend -> close -> lift LIFT_H -> hold 1.5 s.
    Returns log dict (per-frame joint state / commands / phase, t_close frame) and the automatic label
    (cube bottom > 2 cm above the table at the end of the hold)."""
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    cq = m.jnt_qposadr[m.joint("cube_free").id]
    d.qpos[cq:cq + 3] = [cube_xy[0], cube_xy[1], CUBE / 2]
    d.qpos[cq + 3:cq + 7] = [np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
    arm = Arm(m, d); mujoco.mj_forward(m, d)
    yaw = cube_yaw + pert["dyaw"]
    tgt = site_target(np.array([cube_xy[0] + pert["dx"], cube_xy[1] + pert["dy"], CUBE / 2 + pert["dz"]]), yaw)
    q_grasp, e2, _ = arm.ik(tgt, yaw)
    q_pre, e1, _ = arm.ik(tgt + [0, 0, PRE_H], yaw, q0=q_grasp)
    q_lift, e3, _ = arm.ik(tgt + [0, 0, LIFT_H], yaw, q0=q_grasp)
    q_home = np.zeros(5); q_home[1], q_home[2], q_home[3] = -1.2, 1.2, 0.6
    d.qpos[arm.qadr] = q_home
    plan = [("home", [q_home] * int(0.3 * fps), GRIP_OPEN),
            ("pregrasp", min_jerk(q_home, q_pre, int(1.5 * fps)), GRIP_OPEN),
            ("descend", min_jerk(q_pre, q_grasp, int(1.0 * fps)), GRIP_OPEN),
            ("close", [q_grasp] * int(0.8 * fps), GRIP_CLOSED),
            ("lift", min_jerk(q_grasp, q_lift, int(1.0 * fps)), GRIP_CLOSED),
            ("hold", [q_lift] * int(1.5 * fps), GRIP_CLOSED)]
    sub = int(round(1 / (fps * m.opt.timestep)))
    log = dict(q=[], cmd=[], phase=[], cube_z=[], frames={}); t_close = None
    for name, traj, g in plan:
        for qc in traj:
            if name == "close" and t_close is None: t_close = len(log["q"])
            arm.set_ctrl(qc, g)
            for _ in range(sub): mujoco.mj_step(m, d)
            log["q"].append(np.r_[d.qpos[arm.qadr], d.qpos[m.jnt_qposadr[m.joint("gripper").id]]])
            log["cmd"].append(np.r_[qc, g]); log["phase"].append(name); log["cube_z"].append(d.qpos[cq + 2])
            if render is not None:
                for cam in render.cams: log["frames"].setdefault(cam, []).append(render(cam))
    held = bool(log["cube_z"][-1] - CUBE / 2 > 0.02)
    return dict(log=log, t_close=t_close, held=held, ik_err=max(e1, e2, e3), pert=pert)


class Renderer:
    def __init__(self, m, d, w=320, h=240, cams=("d415", "d435")):
        self.r = mujoco.Renderer(m, h, w); self.d = d; self.cams = cams

    def __call__(self, cam):
        self.r.update_scene(self.d, camera=cam); return self.r.render()


def sample_pert(rng):
    """Per-trial grasp perturbation (logged). ~25% nominal (small noise), else 1-2 perturbed dims.
    Ranges set from sweep.py so roughly half the grasps fail; re-tuned on hardware in session 0."""
    p = dict(dx=rng.normal(0, 0.002), dy=rng.normal(0, 0.002), dz=rng.normal(0, 0.002), dyaw=rng.normal(0, np.radians(3)))
    if rng.random() > 0.25:
        for k in rng.choice(["dx", "dy", "dz", "dyaw"], size=rng.integers(1, 3), replace=False):
            p[k] = {"dx": rng.uniform(-0.03, 0.02), "dy": rng.uniform(-0.012, 0.012),
                    "dz": rng.uniform(-0.005, 0.012), "dyaw": np.radians(rng.uniform(-50, 50))}[k]
    return {k: float(v) for k, v in p.items()}


def sample_cube(rng):
    r, th = rng.uniform(0.16, 0.27), rng.uniform(-0.6, 0.6)
    return (r * np.cos(th), r * np.sin(th)), float(rng.uniform(-np.pi / 4, np.pi / 4))
