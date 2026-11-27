"""LeRobot so101_follower units <-> sim radians. No MuJoCo import, so the server pipeline
(pipeline/features_live.py, ~/lerobot-env) can use it too."""
import numpy as np

G_LO, G_HI = -0.17453, 1.74533          # sim gripper joint range [rad]


class JointMap:
    """LeRobot so101_follower (use_degrees=True: arm in degrees, gripper 0..100) <-> sim radians."""

    def __init__(self, jm):
        self.sign = np.array(jm["sign"], float); self.off = np.radians(np.array(jm["offset_deg"], float))
        self.gc, self.go = float(jm["gripper_closed"]), float(jm["gripper_open"])

    def to_sim(self, deg5, grip):
        q = self.sign * np.radians(np.asarray(deg5, float)) + self.off
        g = G_LO + (grip - self.gc) / (self.go - self.gc) * (G_HI - G_LO)
        return np.r_[q, g]

    def to_real(self, q6):
        deg = np.degrees((np.asarray(q6[:5], float) - self.off) * self.sign)
        grip = self.gc + (q6[5] - G_LO) / (G_HI - G_LO) * (self.go - self.gc)
        return deg, float(np.clip(grip, min(self.gc, self.go), max(self.gc, self.go)))
