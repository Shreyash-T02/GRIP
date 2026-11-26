"""Cross-check: our MuJoCo FK (MJCF) == FK of the OFFICIAL URDF used by LeRobot's RobotKinematics
(so101_new_calib.urdf, target frame gripper_frame_link). Pure-numpy URDF FK, no placo needed."""
import sys, xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation as R
from grip_live.kin import load_model, Arm, ARM, HW

U = HW / "assets/so_arm100/Simulation/SO101/so101_new_calib.urdf"
root = ET.parse(U).getroot()
J = {j.get("name"): j for j in root.findall("joint")}
child_of = {j.find("child").get("link"): j for j in root.findall("joint")}


def T_origin(j):
    o = j.find("origin"); xyz = np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()])
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
    T = np.eye(4); T[:3, :3] = R.from_euler("xyz", rpy).as_matrix(); T[:3, 3] = xyz; return T


def fk(link, q):
    chain = []; l = link
    while l in child_of: j = child_of[l]; chain.append(j); l = j.find("parent").get("link")
    T = np.eye(4)
    for j in reversed(chain):
        T = T @ T_origin(j)
        if j.get("type") == "revolute":
            ax = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            Tj = np.eye(4); Tj[:3, :3] = R.from_rotvec(ax * q.get(j.get("name"), 0.0)).as_matrix(); T = T @ Tj
    return T


m, d = load_model(); arm = Arm(m, d); rng = np.random.default_rng(0); errs = []; rerr = []
for _ in range(200):
    q5 = rng.uniform(arm.lo * 0.9, arm.hi * 0.9)
    T = fk("gripper_frame_link", dict(zip(ARM, q5)))
    p, Rm = arm.fk(q5)
    errs.append(np.linalg.norm(T[:3, 3] - p)); rerr.append(np.degrees(np.linalg.norm(R.from_matrix(T[:3, :3].T @ Rm).as_rotvec())))
print(f"URDF gripper_frame_link vs MJCF gripperframe over 200 random poses: pos err max {max(errs)*1000:.3f} mm, rot err max {max(rerr):.3f} deg")
print("URDF limits (deg):", {n: [round(np.degrees(float(J[n].find('limit').get(k))), 1) for k in ('lower', 'upper')] for n in ARM})
print("MJCF limits (deg):", dict(zip(ARM, np.degrees(np.c_[arm.lo, arm.hi]).round(1).tolist())))
# Orientation: constant 90 deg relabelling. Our site axes in the URDF gripper_frame_link frame:
#   site x (approach) = URDF +z, site y = URDF +y, site z (closing axis) = URDF -x.
EXPECTED = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)
q5 = np.zeros(5); T = fk("gripper_frame_link", dict(zip(ARM, q5))); _, Rm = arm.fk(q5)
assert max(errs) < 1e-4 and np.allclose(T[:3, :3].T @ Rm, EXPECTED, atol=1e-3), "MJCF/URDF mismatch"
print("OK: MJCF kinematics == official URDF (position exact, orientation = fixed relabelling)")
