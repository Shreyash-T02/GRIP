"""Scripted grasp trials on the real SO-101 or the twin (same code): localize -> perturb -> approach -> close ->
lift -> hold -> label -> place the cube at a new random spot (automatic reset) -> next trial.

Phases (logged with timestamps; t_close is the start of 'close'):
  observe -> pregrasp (PRE_H above) -> descend -> close -> lift (LIFT_H) -> hold -> label -> place/release

Automatic label, two independent signals (agreement reported, disagreements excluded downstream):
  vision : at the end of the hold, arm still up, the D415 counts pixels 8 mm..edge above the table (outside 1.2 edge of the jaws) within
           label_radius_m (12 cm) of the cube's original spot: a cube left behind, flat or tipped onto an edge
           (no arm masking needed: nothing of the lifted arm is that low). >= table_px_min (300) pixels -> not held;
           <= held_px_max (250) -> held; in between -> unsure (None). Sim: held <= 191 px, not held >= 418 px. No carrying: the twin's fingertip grasps drop the
           cube when the arm swings, and the label should mean "lifted and held", as in the proposal.
  stall  : gripper position at the end of the hold. Closing on nothing goes to ~GRIP_CLOSED; closing on the cube
           stalls it near the cube width. Threshold in cfg grasp.grip_empty_max (sim radians; re-tune in session 0).
"""
import time
import numpy as np

from .kin import site_target, GRIP_OPEN, GRIP_CLOSED, PRE_H, LIFT_H, GRASP_OFF, GRASP_DZ
from .core import SafetyError
from . import cube as cubemod
from .record import TickLog


HOVER_DH = 0.04      # wrist roll / big joint changes happen this much above the pregrasp, away from the cube


class PlanError(RuntimeError):
    pass


def jaw_center(arm, q5):
    """Point midway between the jaws (FK): the site sits on the fixed-jaw tip, the centre is GRASP_OFF along +site z
    (the closing axis; checked against held twin grasps) and GRASP_DZ up. The IK treats the closing axis as sign-free, so this is what
    tells a correct grasp from one with the fixed jaw on the wrong side."""
    p, R = arm.fk(q5); return p + GRASP_OFF * R[:, 2] + np.array([0, 0, GRASP_DZ])


def hover_pose(arm, q_pre, tgt, dh=None):
    """q_pre raised by `dh` with the wrist (flex + roll) unchanged: only pan/shoulder/elbow are solved, so the final
    descent hover -> pregrasp is a short, nearly vertical move and the roll happens high above the cube."""
    import mujoco
    dh = HOVER_DH if dh is None else dh
    goal = arm.fk(q_pre)[0] + [0, 0, dh]; q = np.array(q_pre, float)
    m = arm.m; d = mujoco.MjData(m); jp = np.zeros((3, m.nv)); idx = [0, 1, 2]
    for _ in range(200):
        d.qpos[arm.qadr] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e = goal - d.site_xpos[arm.site]
        if np.linalg.norm(e) < 5e-4: break
        mujoco.mj_jacSite(m, d, jp, None, arm.site); J = jp[:, [arm.dadr[i] for i in idx]]
        q[idx] = np.clip(q[idx] + 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), e), arm.lo[idx], arm.hi[idx])
    return q if np.linalg.norm(goal - arm.fk(q)[0]) < 3e-3 else None


def grasp_tip_min(cfg):
    """Lowest planned fixed-jaw tip height for grasp / place = safety.tip_z_min + grasp.tip_margin_m (3 mm). Real arm
    2026-12-08 (roll_check): planned at tip_z_min + 1 mm = 7 mm, the arm sagged ~2 mm to 5 mm, and from there every
    move (lift, park) was refused by the tip_z_min check on the path start; torque had to go off by hand. 3 mm keeps
    a ~2 mm sag above the limit."""
    return cfg["safety"]["tip_z_min"] + float(cfg.get("grasp", {}).get("tip_margin_m", 0.003))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def plan_grasp(ctrl, center, yaw0, q_from, tip_z_min, ks=range(4), max_ik_err=0.003, max_tilt=np.radians(20)):
    """IK for pregrasp / grasp / lift at a (perturbed) cube centre. The cube is square and the jaws are not
    symmetric (the fixed jaw carries the site), so all four yaw representatives yaw0 + k*90 deg are tried; the
    one with the smallest IK error / tilt whose whole path is safe wins. Returns a dict or raises PlanError."""
    arm = ctrl.arm; best = None; why = []
    for k in ks:
        yaw = wrap(yaw0 + k * np.pi / 2)
        tgt = site_target(np.asarray(center, float), yaw)
        if tgt[2] < tip_z_min: tgt = tgt.copy(); tgt[2] = tip_z_min
        qg, eg, tg = arm.ik(tgt, yaw, signed=True)
        qp, ep, tp = arm.ik(tgt + [0, 0, PRE_H], yaw, q0=qg, signed=True)
        ql, el, tl = arm.ik(tgt + [0, 0, LIFT_H], yaw, q0=qg, signed=True)
        qh = hover_pose(arm, qp, tgt)
        err, tilt = max(eg, ep, el), max(tg, tp, tl)
        cerr = float(np.linalg.norm(jaw_center(arm, qg) - (tgt + GRASP_OFF * np.array([np.cos(yaw), np.sin(yaw), 0]) + [0, 0, GRASP_DZ])))
        if cerr > 0.004: why.append(f"yaw {np.degrees(yaw):+.0f}: jaws flipped ({cerr * 1000:.0f} mm)"); continue
        if err > max_ik_err or tilt > max_tilt: why.append(f"yaw {np.degrees(yaw):+.0f}: ik {err * 1000:.1f} mm / {np.degrees(tilt):.0f} deg"); continue
        if qh is None: why.append(f"yaw {np.degrees(yaw):+.0f}: no hover pose"); continue
        Q = [np.r_[qp, GRIP_OPEN], np.r_[qg, GRIP_OPEN], np.r_[ql, GRIP_CLOSED]]
        q_hover = np.r_[qh, GRIP_CLOSED]         # travel with the jaws closed (smaller swept volume)
        try:
            for q in Q: ctrl.safety.check(q)
        except SafetyError as e:
            why.append(f"yaw {np.degrees(yaw):+.0f}: {e}"); continue
        if not (ctrl.path_ok(q_hover, q_from) and ctrl.path_ok(Q[0], q_hover) and ctrl.path_ok(Q[1], Q[0]) and ctrl.path_ok(Q[2], Q[1])):
            why.append(f"yaw {np.degrees(yaw):+.0f}: path"); continue
        score = err + 0.01 * tilt
        if best is None or score < best["score"]:
            best = dict(yaw=float(yaw), target=tgt.tolist(), q_hover=q_hover, q_pre=Q[0], q_grasp=Q[1], q_lift=Q[2], ik_err=float(err),
                        tilt=float(tilt), score=float(score))
    if best is None: raise PlanError("; ".join(why))
    return best


class Trials:
    """One session of grasp trials. io/ctrl/cam are the real or sim objects; T = T_cam_base."""

    DUR = dict(descend=1.0, close=0.8, lift=1.0, hold=1.5)

    def __init__(self, io, ctrl, cam, T, cfg, rng, sample_pert, sample_place, edge=0.03, frames=5, on_phase=None,
                 recorder=None, rec_dir=None):
        self.io, self.ctrl, self.cam, self.T, self.cfg, self.rng = io, ctrl, cam, np.asarray(T), cfg, rng
        self.sample_pert, self.sample_place, self.edge, self.frames = sample_pert, sample_place, edge, frames
        self.g = cfg.get("grasp", {}); self.on_phase = on_phase
        self.q_obs = np.array(cfg["poses"]["observe"]); self.q_ready = np.array(cfg["poses"]["ready"])
        self.det = None; self.recorder, self.rec_dir = recorder, rec_dir; self._phase = "observe"

    # ----------------------------------------------------------------------------------------------- helpers
    def goto(self, q, log, phase, duration=None):
        if not self.ctrl.path_ok(q): self.ctrl.move_to(np.r_[self.q_ready[:5], self.io.read()[5]], log=log)
        self.ctrl.move_to(q, duration=duration, log=log)

    def localize(self):
        frames = []
        for _ in range(self.frames):
            frames.append(self.cam.read())
            if not getattr(self.io, "simulated", False): time.sleep(0.04)
        q5 = self.io.read()[:5]
        det = cubemod.localize_multi(frames, self.cam.K, self.T, edge=self.edge, arm=self.ctrl.arm, q5=q5)
        return det, frames[-1][0]

    def phase(self, rec, name):
        self._phase = name
        rec["phases"].append((name, time.time(), len(rec["log"])))
        if self.on_phase is not None: self.on_phase(name, rec)

    # ----------------------------------------------------------------------------------------------- trial
    def run(self, idx, pert=None):
        """One trial. Returns the record (dict). Raises PlanError / SafetyError (caller decides) and
        NeedReset when the cube is gone or not reliably seen."""
        rec = dict(idx=idx, t0=time.time(), phases=[], log=TickLog(None, lambda: self._phase), status="ok")
        self.phase(rec, "observe")
        if not np.allclose(self.io.read()[:5], self.q_obs[:5], atol=np.radians(3)): self.goto(self.q_obs, rec["log"], "observe")
        if self.det is None: self.det, _ = self.localize()
        det = self.det
        if det is None or not det.ok: raise NeedReset(f"cube not found / not ok: {None if det is None else det.why}")
        rec["det"] = det.as_dict()
        zmin = grasp_tip_min(self.cfg)
        # 1) nominal grasp picks which of the four cube-yaw representatives to use; 2) the perturbation is applied in
        # THAT grasp frame: dx along the closing axis (towards the fixed jaw = +), dy across it, dz up, dyaw about z.
        # If the perturbed grasp is not reachable/safe, a new perturbation is drawn (logged as n_redraw).
        p0 = plan_grasp(self.ctrl, np.array([det.x, det.y, det.z]), det.yaw, self.io.read(), zmin)
        for n_redraw in range(10):
            pp = dict(self.sample_pert(self.rng)) if pert is None else dict(pert)
            yaw = p0["yaw"] + pp["dyaw"]; c, s = np.cos(p0["yaw"]), np.sin(p0["yaw"])
            center = np.array([det.x + c * pp["dx"] - s * pp["dy"], det.y + s * pp["dx"] + c * pp["dy"], det.z + pp["dz"]])
            try:
                p = plan_grasp(self.ctrl, center, yaw, self.io.read(), zmin, ks=[0]); break
            except PlanError:
                if pert is not None: raise
        else:
            raise PlanError("no reachable perturbation in 10 draws")
        rec["pert"] = pp; rec["n_redraw"] = n_redraw; rec["yaw_nominal"] = p0["yaw"]
        rec["plan"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        if self.recorder is not None:               # record from the approach until the cube is back on the table
            self.recorder.start(self.rec_dir / f"{idx:04d}"); rec["log"].rec = self.recorder
        self.phase(rec, "hover"); self.goto(p["q_hover"], rec["log"], "hover")
        self.phase(rec, "pregrasp"); self.ctrl.move_to(np.r_[p["q_pre"][:5], GRIP_CLOSED], duration=0.8, log=rec["log"])
        self.ctrl.move_to(p["q_pre"], duration=0.5, log=rec["log"])          # open the jaws above the cube
        self.phase(rec, "descend"); self.ctrl.move_to(p["q_grasp"], duration=self.DUR["descend"], log=rec["log"])
        rec["trim_grasp"] = dict(getattr(self.ctrl, "last_trim", {}))     # pan residual at the grasp pose (core._trim)
        self.phase(rec, "close"); rec["t_close"] = time.time()
        self.ctrl.move_to(np.r_[p["q_grasp"][:5], GRIP_CLOSED], duration=self.DUR["close"], log=rec["log"])
        self.phase(rec, "lift"); self.ctrl.move_to(p["q_lift"], duration=self.DUR["lift"], log=rec["log"])
        self.phase(rec, "hold"); t = time.time()
        self.ctrl.move_to(p["q_lift"], duration=self.DUR["hold"], settle_s=0, log=rec["log"])
        g_hold = float(self.io.read()[5])
        # ---- label, in place (arm still up): cube left at its spot? cube between the jaws?
        self.phase(rec, "label")
        frames = []
        for _ in range(self.frames):
            frames.append(self.cam.read())
            if not getattr(self.io, "simulated", False): time.sleep(0.04)
        q_now = self.io.read()
        # With the arm lifted (jaw tips >= ~5 cm up) no part of the robot is at cube-top height, so no arm masking:
        # any cube-top surface left on the table (whole, or partly hidden under the gripper) means NOT held.
        dbg = {}
        det2 = cubemod.localize_multi(frames, self.cam.K, self.T, edge=self.edge, debug=dbg, refine=False)
        n_top = int(dbg["top"].sum()) if "top" in dbg else 0
        n_obj = cubemod.object_pixels(frames, self.cam.K, self.T, (det.x, det.y), self.edge,
                                      radius=float(self.g.get("label_radius_m", 0.12)),
                                      arm=self.ctrl.arm, q5=q_now[:5], hand=jaw_center(self.ctrl.arm, q_now[:5]))
        thr_t = int(self.g.get("table_px_min", 300)); thr_h = int(self.g.get("held_px_max", 250))
        lc = dict(n_top=n_top, n_obj=n_obj, det_after=det2.as_dict() if det2 is not None else None)
        on_table = n_obj >= thr_t
        stall_thr = float(self.g.get("grip_empty_max", 0.05))
        lab = dict(lc, vision_held=None if thr_h < n_obj < thr_t else not on_table,
                   stall_held=bool(g_hold > stall_thr), grip_hold=g_hold, stall_thr=stall_thr, thr_table=thr_t, thr_held=thr_h)
        lab["agree"] = lab["vision_held"] is not None and lab["vision_held"] == lab["stall_held"]
        lab["held"] = lab["vision_held"]
        rec["label"] = lab
        if self.on_phase is not None: self.on_phase("labelled", rec)
        # ---- reset: a held cube is put down at a new random spot (automatic reset); otherwise just open and go back.
        # Either way the cube is localized again at the start of the next trial.
        if self.recorder is not None and self.recorder.active: rec["recording"] = self.recorder.stop()   # place not needed
        self.phase(rec, "place")
        if lab["vision_held"] is not False:
            self.place(rec)          # (also when unsure: placing an empty gripper is harmless)
        else:
            self.ctrl.move_to(np.r_[q_now[:5], GRIP_OPEN], duration=0.6, log=rec["log"])
            self.goto(np.r_[self.q_obs[:5], GRIP_OPEN], rec["log"], "observe")
        self.det = None
        self.phase(rec, "end"); rec["t1"] = time.time()
        if self.recorder is not None and self.recorder.active: rec["recording"] = self.recorder.stop()
        return rec

    def place(self, rec):
        for _ in range(20):
            (x, y), yaw = self.sample_place(self.rng)
            try:
                p = plan_grasp(self.ctrl, np.array([x, y, self.edge / 2 + 0.003]), yaw, self.io.read(),
                               grasp_tip_min(self.cfg))
                break
            except PlanError:
                continue
        else:
            raise PlanError("no reachable place spot")
        q_pre = np.r_[p["q_pre"][:5], GRIP_CLOSED]; q_dn = np.r_[p["q_grasp"][:5], GRIP_CLOSED]
        self.goto(np.r_[p["q_hover"][:5], GRIP_CLOSED], rec["log"], "place")
        self.ctrl.move_to(q_pre, duration=0.8, log=rec["log"])
        self.ctrl.move_to(q_dn, duration=1.0, log=rec["log"])
        self.ctrl.move_to(np.r_[p["q_grasp"][:5], GRIP_OPEN], duration=0.6, log=rec["log"])
        self.ctrl.move_to(np.r_[p["q_pre"][:5], GRIP_OPEN], duration=0.8, log=rec["log"])
        self.goto(np.r_[self.q_obs[:5], GRIP_OPEN], rec["log"], "observe")
        rec["placed_at"] = dict(x=float(x), y=float(y), yaw=float(yaw))


class NeedReset(RuntimeError):
    pass
