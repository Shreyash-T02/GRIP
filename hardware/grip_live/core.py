"""Config, real<->sim joint mapping, safety checks and the streaming motion controller.

Everything above the I/O layer works in SIM radians (6 values: 5 arm joints + gripper), so the same
controller code drives the MuJoCo twin (io_sim.SimIO) and the real SO-101 (io_real.RealIO).
"""
import json, time
from pathlib import Path
import numpy as np

from .kin import Arm, load_model, ARM, min_jerk

HW = Path(__file__).resolve().parents[1]
CFG = HW / "config" / "cell.json"
from .jointmap import JointMap, G_LO, G_HI   # noqa: F401  (MuJoCo-free; also used by the server pipeline)


def load_cfg(path=CFG):
    return json.loads(Path(path).read_text())


def save_cfg(cfg, path=CFG):
    Path(path).write_text(json.dumps(cfg, indent=2) + "\n")


class SafetyError(RuntimeError):
    pass


class Safety:
    def __init__(self, sc, arm: Arm):
        self.s, self.arm = sc, arm
        self.wrist = arm.m.body("wrist").id
        import mujoco
        self._mj = mujoco; self._d = mujoco.MjData(arm.m)
        self._gq = arm.m.jnt_qposadr[arm.m.joint("gripper").id]
        jaw = {arm.m.body("gripper").id, arm.m.body("moving_jaw_so101_v1").id}
        self._ignore = lambda b1, b2: {b1, b2} <= jaw                    # jaws touching each other is normal

    def collisions(self, q6):
        """Self-collision pairs (body names) of the robot model at q6 (MuJoCo collision detection; parent/child
        pairs are excluded by MuJoCo, the two jaws by us)."""
        m, d = self.arm.m, self._d
        d.qpos[self.arm.qadr] = q6[:5]
        if len(q6) > 5: d.qpos[self._gq] = q6[5]
        self._mj.mj_kinematics(m, d); self._mj.mj_collision(m, d)
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -self.s.get("collision_pen_m", 0.001): continue      # touching within 1 mm is fine
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if not self._ignore(b1, b2): out.append((m.body(b1).name, m.body(b2).name))
        return out

    def check(self, q6):
        """Raise SafetyError if the commanded pose is outside joint limits or the workspace."""
        q5 = np.asarray(q6[:5])
        if not self.arm.in_limits(q5, np.radians(self.s["joint_margin_deg"])):
            raise SafetyError(f"joint limit: {np.degrees(q5).round(1)}")
        tip, _ = self.arm.fk(q5); wr, _ = self.arm.fk(q5, body="wrist")
        r = float(np.hypot(tip[0], tip[1]))
        if tip[2] < self.s["tip_z_min"]: raise SafetyError(f"tip too low z={tip[2]:.3f}")
        if wr[2] < self.s["wrist_z_min"]: raise SafetyError(f"wrist too low z={wr[2]:.3f}")
        if not (self.s["r_min"] <= r <= self.s["r_max"]): raise SafetyError(f"tip radius {r:.3f} outside workspace")
        if self.s.get("self_collision", True):
            col = self.collisions(np.asarray(q6))
            if col: raise SafetyError(f"self-collision {col[0][0]}|{col[0][1]}")
        return tip


class Controller:
    """Streams min-jerk joint trajectories at `fps`, checking every waypoint; holds on any error."""

    def __init__(self, io, cfg, check_safety=True):
        self.io, self.cfg = io, cfg
        m, d = load_model(); self.arm = Arm(m, d)
        self.safety = Safety(cfg["safety"], self.arm); self.check_safety = check_safety
        self.fps = cfg["robot"]["fps"]; self.vmax = np.radians(cfg["robot"]["max_speed_deg_s"])

    def q(self):
        return self.io.read()

    def hold(self):
        try: self.io.write(self.io.read())
        except Exception: pass

    def path_ok(self, q6, q0=None):
        """True if the straight joint-space path from the current (or given) pose to q6 passes the safety check."""
        return self.path_why(q6, q0) is None

    def path_why(self, q6, q0=None):
        """None if the straight path from the current (or given) pose to q6 is safe, else the reason (str)."""
        q0 = self.io.read() if q0 is None else np.asarray(q0)
        path = min_jerk(q0, np.asarray(q6, float), 40)
        rw = getattr(self.io, "range_why", None)
        for k, w in enumerate(path):
            try: self.safety.check(w)
            except SafetyError as e:
                return f"{'START pose' if k == 0 else f'waypoint {k}/40'}: {e}"
        if rw is not None and rw(path[-1]): return f"end pose: {rw(path[-1])}"
        return None

    def move_to(self, q6, duration=None, settle_tol=np.radians(2.5), settle_s=1.5, log=None):
        q0 = self.io.read(); q6 = np.asarray(q6, float)
        need = np.max(np.abs(q6[:5] - q0[:5])) / self.vmax          # time at max speed
        T = max(duration or 0.0, 1.875 * need, 0.3)                   # min-jerk peak speed = 1.875 * mean
        n = max(2, int(round(T * self.fps)))
        traj = min_jerk(q0, q6, n)
        if self.check_safety:
            for w in traj[:: max(1, n // 20)].tolist() + [q6]: self.safety.check(w)   # whole path first
            rw = getattr(self.io, "range_why", None)
            if rw is not None and rw(q6): raise SafetyError(rw(q6))                  # servo limits (real arm)
        trk = np.radians(self.cfg["safety"]["max_track_err_deg"])
        try:
            for w in traj:
                t0 = time.perf_counter()
                self.io.write(w); qm = self.io.read()
                if log is not None: log.append((time.time(), qm, w))
                if np.max(np.abs(qm[:5] - w[:5])) > trk:
                    raise SafetyError(f"tracking error {np.degrees(np.abs(qm[:5] - w[:5])).round(1)} deg")
                # real: keep the 1/fps period in wall time; sim: always advance sim time by exactly 1/fps
                self.io.sleep(1 / self.fps if getattr(self.io, "simulated", False) else max(0.0, 1 / self.fps - (time.perf_counter() - t0)))
            for _ in range(int(settle_s * self.fps)):                  # settle (io.sleep steps the sim)
                qm = self.io.read()
                if np.max(np.abs(qm[:5] - q6[:5])) < settle_tol: break
                self.io.write(q6); self.io.sleep(1 / self.fps)
            self._trim(q6, log)
        except BaseException:
            self.hold(); raise
        return self.io.read()

    def _trim(self, q6, log=None):
        """Software integral for the trim joints (default: pan only). The servos run P-only (P 16, I 0), so friction /
        cable drag can stall a joint short of its goal: real pan stopped ~4.3 deg short at +y (touch runs 2026-12-07,
        12 mm at the L point) and the settle loop above accepted it. Re-command goal = target + accumulated error,
        capped at +-trim_max_deg (5) and inside the servo range, until within trim_tol_deg. Gravity-loaded joints are left
        alone (their load limits). Residual -> self.last_trim (the caller decides; grasp logs it)."""
        r = self.cfg["robot"]; idx = list(r.get("trim_joints", [0]))
        tol, cap = np.radians(r.get("trim_tol_deg", 0.5)), np.radians(r.get("trim_max_deg", 5.0))
        n_it, wait = int(r.get("trim_iters", 6)), float(r.get("trim_wait_s", 0.3))
        off = np.zeros(len(q6)); self.last_trim = dict(err_deg=0.0, off_deg=0.0, iters=0)
        if not idx: return
        rw = getattr(self.io, "range_why", None)
        for it in range(n_it + 1):
            qm = self.io.read(); err = q6[idx] - qm[idx]
            self.last_trim = dict(err_deg=float(np.degrees(np.max(np.abs(err)))), off_deg=float(np.degrees(np.max(np.abs(off)))), iters=it)
            if np.max(np.abs(err)) < tol or it == n_it: return
            new = off.copy(); new[idx] = np.clip(off[idx] + err, -cap, cap)
            if np.allclose(new, off): return                              # at the cap: nothing more to give
            g = q6.copy(); g += new
            if self.check_safety:
                self.safety.check(g)
                if rw is not None and rw(g): return                          # never past the servo's range
            off = new; self.io.write(g)
            if log is not None: log.append((time.time(), qm, g))
            for _ in range(max(1, int(wait * self.fps))): self.io.sleep(1 / self.fps)
