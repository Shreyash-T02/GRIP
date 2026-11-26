"""Sim stand-ins for the hardware scripts (--sim): a raw LeRobot-unit arm on the MuJoCo twin with injectable
sign flips / zero errors, and the twin's D415 camera. Lets joint_check.py and calibrate.py run end to end here."""
import sys
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW))
from grip_live.core import JointMap, G_LO, G_HI  # noqa: E402
from grip_live.io_sim import build_with_marker, SimIO, SimCamera  # noqa: E402


class SimRawIO(SimIO):
    """SimIO that also speaks raw LeRobot units through a TRUE mapping (which the config may get wrong)."""

    def __init__(self, m, d, cfg, flip=(), true_offset_deg=(0, 0, 0, 0, 0), grip_inverted=False):
        super().__init__(m, d)
        self.cfg_jm = JointMap(cfg["jointmap"])
        tj = dict(cfg["jointmap"]); s = np.array(tj["sign"], float)
        for j in flip: s[j] = -s[j]
        tj["sign"] = s.tolist(); tj["offset_deg"] = (np.array(tj["offset_deg"]) + np.array(true_offset_deg)).tolist()
        if grip_inverted: tj["gripper_closed"], tj["gripper_open"] = tj["gripper_open"], tj["gripper_closed"]
        self.true_jm = JointMap(tj); self._flip = set(flip); self._ginv = grip_inverted

    def read_raw(self):
        q = super().read(); deg, g = self.true_jm.to_real(q); return deg, g

    def write_raw(self, deg5, grip):
        super().write(self.true_jm.to_sim(deg5, grip))

    def read(self):                       # what the controller believes (config mapping)
        deg, g = self.read_raw(); return self.cfg_jm.to_sim(deg, g)

    def write(self, q6):
        deg, g = self.cfg_jm.to_real(q6); self.write_raw(deg, g)

    def true_sign(self, j):
        return -1 if j in self._flip else 1

    def true_grip_opens_with_increase(self):
        return not self._ginv


def make_sim_raw_io(cfg, flip=(), true_offset_deg=(0, 0, 0, 0, 0), grip_inverted=False, start=None, **build_kw):
    m, d = build_with_marker(cfg, **build_kw)
    io = SimRawIO(m, d, cfg, flip, true_offset_deg, grip_inverted)
    q0 = np.array(start if start is not None else cfg["poses"]["ready"], float)
    io.set_q(q0)          # PHYSICAL pose (the user places the arm by hand); readings follow the TRUE map
    return io, SimCamera(m, d, "d415")
