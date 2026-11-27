"""cube.localize() on the twin's D415 (640x480 depth) with realistic corruption:
  - D415-like depth noise (sigma ~ 0.08% * z^2/0.5 + 0.5 mm), 2% dropout, flying pixels at depth edges;
  - calibration error: T_cam_base perturbed by 0.3 deg / 1.5 mm (worse than the sim calibration achieves);
  - arm in the 'ready' pose (partly in view) and a distractor box (bowl stand-in) on the table.
Reports xy / yaw errors over random cube poses (sample_cube) and checks the cube is grasped from the estimate.

  python sim/test_cube.py [--n 60] [--grasp 20] [--no-noise]
"""
import argparse, sys, json
from pathlib import Path
HW = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HW)); sys.path.insert(0, str(HW / "sim"))
import numpy as np, mujoco, cv2
from scipy.spatial.transform import Rotation as Rot
import twin
from grip_live.kin import Arm
from grip_live.io_sim import SimCamera
from grip_live.core import load_cfg
from grip_live import cube

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); ap.add_argument("--grasp", type=int, default=20)
ap.add_argument("--no-noise", action="store_true"); ap.add_argument("--pose", default="observe", choices=["observe", "rest", "ready"]); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); rng = np.random.default_rng(a.seed); cfg = load_cfg()
OUT = HW / "runs" / "sim" / "cube_test"; OUT.mkdir(parents=True, exist_ok=True)


def hook(s):        # distractor: a 9 cm x 9 cm x 4 cm box (bowl stand-in) that moves per trial via mocap
    b = s.worldbody.add_body(name="distractor", mocap=True, pos=[0.0, 0.25, 0.02])
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.045, 0.02], rgba=[0.2, 0.3, 0.8, 1], contype=0, conaffinity=0)


m, d = twin.build(spec_hook=hook); arm = Arm(m, d); cam = SimCamera(m, d, "d415")
cq = m.jnt_qposadr[m.joint("cube_free").id]; q_ready = np.array(cfg["poses"][a.pose][:5])
T_true = cam.true_T_cam_base()


def corrupt(z):
    z = z.copy(); z[z > 3] = 0
    if a.no_noise: return z
    z = z + rng.normal(0, 1, z.shape) * (0.0005 + 0.0008 * z**2 / 0.5) * (z > 0)
    z[rng.random(z.shape) < 0.02] = 0
    e = cv2.Canny((z * 1000).astype(np.uint16).clip(0, 65535).astype(np.uint8), 20, 60) > 0     # flying pixels
    fly = e & (rng.random(z.shape) < 0.5); z[fly] += rng.uniform(-0.03, 0.03, fly.sum())
    return z


def T_err(T, deg, mm):
    dT = np.eye(4); dT[:3, :3] = Rot.from_rotvec(rng.normal(size=3) / np.sqrt(3) * np.radians(deg)).as_matrix()
    dT[:3, 3] = rng.normal(size=3) / np.sqrt(3) * mm / 1000; return dT @ T


rows = []
for i in range(a.n):
    (cx, cy), cyaw = twin.sample_cube(rng)
    while True:      # distractor somewhere else on the table, not touching the cube
        dxy = np.array([rng.uniform(0.08, 0.30), rng.uniform(-0.25, 0.25)])
        if np.linalg.norm(dxy - [cx, cy]) > 0.10: break
    mujoco.mj_resetData(m, d)
    d.qpos[cq:cq + 3] = [cx, cy, twin.CUBE / 2]; d.qpos[cq + 3:cq + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
    d.qpos[arm.qadr] = q_ready; d.mocap_pos[0] = [dxy[0], dxy[1], 0.02]; mujoco.mj_forward(m, d)
    T_used = T_true if a.no_noise else T_err(T_true, 0.3, 1.5)
    frames = [(lambda f: (f[0], corrupt(f[1])))(cam.read()) for _ in range(5)]
    det = cube.localize_multi(frames, cam.K, T_used, edge=twin.CUBE, arm=arm, q5=q_ready)
    if det is None: rows.append(dict(i=i, found=False)); continue
    dyaw = (det.yaw - cyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    rows.append(dict(i=i, found=True, ok=det.ok, cube=[cx, cy, cyaw], est=[det.x, det.y, det.yaw],
                     exy_mm=1000 * float(np.hypot(det.x - cx, det.y - cy)), eyaw_deg=float(np.degrees(abs(dyaw))),
                     ez_mm=1000 * (det.z - twin.CUBE / 2), edge_mm=[1000 * e for e in det.edge_xy]))
    if i < 4: cv2.imwrite(str(OUT / f"det_{i}.jpg"), cube.draw(frames[-1][0], det, cam.K, T_true, twin.CUBE))

f = [r for r in rows if r["found"]]
exy = np.array([r["exy_mm"] for r in f]); eyw = np.array([r["eyaw_deg"] for r in f]); ez = np.array([r["ez_mm"] for r in f])
print(f"found {len(f)}/{len(rows)}, size check ok {sum(r['ok'] for r in f)}/{len(f)}")
print(f"xy error mm: median {np.median(exy):.1f}  p95 {np.percentile(exy, 95):.1f}  max {exy.max():.1f}")
print(f"yaw error deg: median {np.median(eyw):.1f}  p95 {np.percentile(eyw, 95):.1f}  max {eyw.max():.1f}")
print(f"z error mm: median {np.median(ez):+.1f}")

# closed loop: grasp from the ESTIMATE (no perturbation) and check it holds
held = []
for r in f[:a.grasp]:
    cx, cy, cyaw = r["cube"]; ex, ey, eyaw = r["est"]
    # executor would choose yaw mod 90 closest to the IK-friendly 0; here est yaw is already in [-45, 45)
    pert = dict(dx=ex - cx, dy=ey - cy, dz=0.0, dyaw=float((eyaw - cyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4))
    m2, d2 = twin.build(cube_xy=(cx, cy))
    res = twin.grasp_trial(m2, d2, (cx, cy), cyaw, pert); held.append(res["held"])
if held: print(f"grasp from estimate: held {sum(held)}/{len(held)}")
json.dump(dict(rows=rows, held=held), open(OUT / "summary.json", "w"), indent=1)
print("wrote", OUT)
