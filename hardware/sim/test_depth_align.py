"""RSCamera.align(): depth from a separate sensor (15 mm baseline, different FOV) reprojected into the colour image
must match the colour camera's own depth. Uses the real RSCamera code path with a sim-made factory calibration."""
import sys
from pathlib import Path
HW = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HW)); sys.path.insert(0, str(HW / "sim"))
import numpy as np, mujoco
import twin
from grip_live.io_real import RSCamera
from grip_live.io_sim import SimCamera


P0, T0 = np.array([0.30, -0.42, 0.32]), np.array([0.18, 0.0, 0.06])      # twin.build defaults


def hook(s):
    f = (T0 - P0) / np.linalg.norm(T0 - P0); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); up = np.cross(r, f)
    s.worldbody.add_camera(name="d415_depth", pos=list(P0 + 0.015 * r), xyaxes=list(np.r_[r, up]), fovy=48.0)


m, d = twin.build(spec_hook=hook); mujoco.mj_forward(m, d)
col = SimCamera(m, d, "d415"); dep = SimCamera(m, d, "d415_depth")
rgb, z_col = col.read(); _, z_dep = dep.read()
Tc, Td = col.true_T_cam_base(), dep.true_T_cam_base()         # cam <- world
T_dc = Tc @ np.linalg.inv(Td)                                  # colour <- depth
cam = object.__new__(RSCamera)
cam.K, cam.dist, cam.w, cam.h, cam.scale = col.K, np.zeros(5), col.w, col.h, 0.001
cam.R_dc, cam.t_dc = T_dc[:3, :3], T_dc[:3, 3]
v, u = np.mgrid[0:dep.h, 0:dep.w]
cam._rays = np.stack([(u - dep.K[0, 2]) / dep.K[0, 0], (v - dep.K[1, 2]) / dep.K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
raw = np.round(np.where(z_dep < 5, z_dep, 0) * 1000).astype(np.uint16)[..., None]   # LeRobot: (H,W,1) uint16 mm
al = cam.align(raw)
ok = (al > 0) & (z_col < 5)
err = np.abs(al[ok] - z_col[ok]) * 1000
print(f"aligned pixels {ok.mean():.1%}; |aligned - true colour depth|: median {np.median(err):.2f} mm, p95 {np.percentile(err, 95):.2f} mm")
naive = np.abs(z_dep[ok] - z_col[ok]) * 1000
print(f"without alignment (using LeRobot depth as-is): median {np.median(naive):.1f} mm, p95 {np.percentile(naive, 95):.1f} mm")
