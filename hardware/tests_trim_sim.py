"""Pan trim (core.Controller._trim) against a fake servo that stalls short of its goal like the real P-only pan
(4.3 deg at +y, 2026-12-07). No hardware. python tests_trim_sim.py"""
import sys, numpy as np
sys.path.insert(0, "."); from grip_live.core import Controller, load_cfg

class StallIO:
    """Arm joints follow the goal exactly, except pan, which stops `stall` short in the direction it last moved
    (friction that the P term cannot beat)."""
    simulated = True
    def __init__(self, q0, stall_deg):
        self.q = np.array(q0, float); self.goal = self.q.copy(); self.stall = np.radians(stall_deg)
    def read(self): return self.q.copy()
    def write(self, g):
        g = np.asarray(g, float); d = g[0] - self.q[0]; self.goal = g.copy(); q = g.copy()
        if abs(d) > self.stall: q[0] = g[0] - np.sign(d) * self.stall
        else: q[0] = self.q[0]                                         # inside the deadband: does not move
        self.q = q
    def sleep(self, s): pass

cfg = load_cfg(); cfg["robot"]["max_speed_deg_s"] = 15.0; cfg["safety"]["max_track_err_deg"] = 30.0
q0 = np.array(cfg["poses"]["observe"], float); q1 = q0.copy(); q1[0] += np.radians(30)
bad = 0
for stall in (0.0, 1.0, 4.3, 7.0):
    io = StallIO(q0, stall); c = Controller(io, cfg)
    q = c.move_to(q1); e = np.degrees(abs(q[0] - q1[0])); t = c.last_trim
    want = 0.5 if stall <= 5.0 else stall - 5.0 + 0.01
    ok = e <= want + 1e-6; bad += not ok
    print(f"stall {stall:.1f} deg -> pan error {e:.2f} deg (trim offset {t['off_deg']:.2f}, iters {t['iters']})  {'OK' if ok else 'FAIL'}")
    io = StallIO(q0, stall); c = Controller(io, cfg); cfg["robot"]["trim_joints"] = []
    q = c.move_to(q1); print(f"    without trim: {np.degrees(abs(q[0] - q1[0])):.2f} deg"); cfg["robot"].pop("trim_joints")
sys.exit(1 if bad else 0)
