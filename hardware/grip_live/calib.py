"""Joint kinematic + D415 extrinsic calibration from an ArUco marker on the gripper.

Unknowns (15, +1 optional marker scale): T_cam_base (6), T_gripper_marker (6), zero offsets of shoulder_lift, elbow_flex, wrist_flex (3).
  shoulder_pan's offset is absorbed by T_cam_base (rotation about base z) and wrist_roll's by T_gripper_marker
  (rotation about the roll axis), so both are unobservable here and fixed to 0; the roll zero is checked later
  from the wrist camera / grasp yaw.
Observations: 4 sub-pixel marker corners per pose. Residual: reprojection error [px] with a soft-L1 loss.
Init: per-pose PnP marker positions vs FK gripper positions -> Kabsch, then T_gripper_marker by averaging.
Validation: 5-fold cross-validation over poses (fit on 4/5, reprojection error on the held-out 1/5).
"""
import json, time
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .kin import Arm
from .core import SafetyError

EST_J = [1, 2, 3]          # indices of joints whose zero offsets are estimated


def detector(mk):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mk["dict"]))
    p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


def marker_obj(size):
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)   # OpenCV ArUco corner order


def detect(det, rgb, mid):
    c, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None: return None
    hit = [i for i, k in enumerate(ids.ravel()) if k == mid]
    return None if len(hit) != 1 else c[hit[0]].reshape(4, 2).astype(float)


def T_from(rv, t):
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec(rv).as_matrix(); T[:3, 3] = t; return T


def to_rv_t(T):
    return Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy()


class RealModel:
    """Predicts the marker corners in the REAL camera image for a commanded pose, from a solved real run
    (calib_result.json + calib_data.npz). Used to plan poses that are visible to the real D415: the sim twin's
    look-at camera has no roll and the twin's arm lacks the solved joint corrections (2026-12-06: 50-70 px off)."""

    def __init__(self, arm: Arm, run_dir, T_cam_base=None, applied=False):
        """T_cam_base overrides the run's camera (e.g. after the camera moved: tilt_viewer.py's live estimate);
        marker placement on the gripper and joint corrections still come from the run. applied=True: the run's joint
        corrections are already in config jointmap (calibrate.py apply), so they are not added again."""
        run = Path(run_dir); R = json.loads((run / "calib_result.json").read_text()); data = np.load(run / "calib_data.npz")
        self.arm, self.run = arm, run.name
        self.K, self.dist = data["K"], data["dist"]; self.obj = marker_obj(R["marker_size_fit_m"])
        self.Tcb, self.Tgm = np.array(R["T_cam_base"] if T_cam_base is None else T_cam_base), np.array(R["T_gripper_marker"])
        self.dq = np.zeros(5)
        if not applied: self.dq[EST_J] = np.radians([R["joint_offset_deg"][k] for k in ("shoulder_lift", "elbow_flex", "wrist_flex")])
        self.w, self.h = 640, 480

    def T_cam_marker(self, q):
        p, Rm = self.arm.fk(np.asarray(q[:5]) + self.dq, body="gripper"); T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = p
        return self.Tcb @ T @ self.Tgm

    def predict(self, q):
        """-> (corners 4x2 or None, side px, margin px from the image edge, view angle deg: 0 = marker faces the camera)."""
        Tcm = self.T_cam_marker(q); t = Tcm[:3, 3]
        if t[2] <= 0.05: return None, 0.0, -999.0, 180.0
        ang = float(np.degrees(np.arccos(np.clip(-Tcm[:3, 2] @ t / np.linalg.norm(t), -1, 1))))
        uv, _ = cv2.projectPoints(self.obj, cv2.Rodrigues(Tcm[:3, :3])[0], t, self.K, self.dist); c = uv.reshape(4, 2)
        side = float(np.linalg.norm(c[0] - c[1]))
        m = float(min(c[:, 0].min(), c[:, 1].min(), self.w - c[:, 0].max(), self.h - c[:, 1].max()))
        return c, side, m, ang


# ----------------------------------------------------------------------------------- pose generation
def plan_poses(arm: Arm, safety, visible_fn, n=30, n_cand=1500, seed=0):
    """Random arm configurations that are safe (with 3 cm extra table clearance) and in which visible_fn(q6)
    says the marker is seen well; then farthest-point selection in joint space and a nearest-neighbour tour."""
    rng = np.random.default_rng(seed)
    lo = np.array([-0.55, -0.7, -0.9, -0.4, -0.7]); hi = np.array([0.55, 0.6, 1.3, 1.5, 0.7])
    cand = []
    for _ in range(n_cand):
        q = np.r_[rng.uniform(lo, hi), 0.6]
        try:
            tip = safety.check(q)
        except Exception:
            continue
        if tip[2] < 0.04: continue
        if visible_fn(q): cand.append(q)
    cand = np.array(cand)
    if len(cand) < n: raise RuntimeError(f"only {len(cand)} usable poses")
    sel = [int(np.argmin(np.abs(cand[:, :5]).sum(1)))]
    dmin = np.linalg.norm(cand[:, :5] - cand[sel[0], :5], axis=1)
    while len(sel) < n:
        k = int(np.argmax(dmin)); sel.append(k); dmin = np.minimum(dmin, np.linalg.norm(cand[:, :5] - cand[k, :5], axis=1))
    P = cand[sel]; order = [0]; left = set(range(1, n))
    while left:
        k = min(left, key=lambda j: np.abs(P[j, :5] - P[order[-1], :5]).max()); order.append(k); left.remove(k)
    return P[order], len(cand)


# ----------------------------------------------------------------------------------- collection
def collect(ctrl, cam, det, mk, poses, out_dir, n_frames=3, settle=0.6, verbose=True, hub=None):
    """Visit each pose, record measured joints (mean of reads) and median corners over n_frames.
    hub: detour pose when the straight path to a pose is unsafe (default: pose 0).
    If the run stops early, the poses done so far are saved to calib_data_partial.npz."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Q, C, ok = [], [], []
    hub = poses[0] if hub is None else np.r_[np.asarray(hub, float)[:5], poses[0][5:]]
    try:
        _visit(ctrl, cam, det, mk, poses, out_dir, n_frames, settle, verbose, hub, Q, C, ok)
    except BaseException:
        if Q:
            np.savez(out_dir / "calib_data_partial.npz", q=np.array(Q), corners=np.array(C), ok=np.array(ok),
                     K=cam.K, dist=cam.dist, size=mk["size_m"])
            print(f"stopped after {len(Q)} poses; saved them to calib_data_partial.npz", flush=True)
        raise
    data = dict(q=np.array(Q), corners=np.array(C), ok=np.array(ok), K=cam.K, dist=cam.dist, size=mk["size_m"])
    np.savez(out_dir / "calib_data.npz", **data)
    return data


def _visit(ctrl, cam, det, mk, poses, out_dir, n_frames, settle, verbose, hub, Q, C, ok):
    for i, q in enumerate(poses):
        if not ctrl.path_ok(q):
            if not (ctrl.path_ok(hub) and ctrl.path_ok(q, q0=hub)):
                why = ctrl.path_why(q) or ctrl.path_why(hub) or ctrl.path_why(q, q0=hub)
                print(f"pose {i:2d}: no safe path, skipped ({why})"); Q.append(q); C.append(np.full((4, 2), np.nan)); ok.append(False)
                if why and why.startswith("START"):
                    raise SafetyError(f"the arm's current pose is unsafe ({why}); measured "
                                      f"{np.degrees(ctrl.q()).round(1).tolist()} deg")
                continue
            ctrl.move_to(hub)
        ctrl.move_to(q); ctrl.io.sleep(settle)
        qs, cs = [], []
        for _ in range(n_frames):
            rgb, _ = cam.read(); c = detect(det, rgb, mk["id"]); qs.append(ctrl.q())
            if c is not None: cs.append(c)
            ctrl.io.sleep(1 / 30)
        good = len(cs) >= max(1, n_frames - 1)
        Q.append(np.mean(qs, 0)); C.append(np.median(cs, 0) if good else np.full((4, 2), np.nan)); ok.append(good)
        cv2.imwrite(str(out_dir / f"pose_{i:02d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if verbose: print(f"pose {i:2d}/{len(poses)}  marker {'ok ' if good else 'MISSING'}", flush=True)


# ----------------------------------------------------------------------------------- solver
class Problem:
    def __init__(self, arm: Arm, data, fit_size=False, fix_joints=False):
        k = data["ok"]; self.arm = arm; self.fit_size = fit_size; self.fix_joints = fix_joints
        self.q = data["q"][k]; self.uv = data["corners"][k]; self.K = data["K"]; self.dist = data["dist"]
        self.obj = marker_obj(float(data["size"])); self.n = len(self.q)

    def T_base_grip(self, q5):
        p, R = self.arm.fk(q5, body="gripper"); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T

    def unpack(self, x):
        dq = np.zeros(5); dq[EST_J] = x[12:15]
        return T_from(x[0:3], x[3:6]), T_from(x[6:9], x[9:12]), dq

    def scale(self, x):
        return x[15] if self.fit_size else 1.0

    def project(self, x, idx):
        Tcb, Tgm, dq = self.unpack(x); out = []; obj = self.obj * self.scale(x)
        for i in idx:
            Tcm = Tcb @ self.T_base_grip(self.q[i, :5] + dq) @ Tgm
            uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(Tcm[:3, :3])[0], Tcm[:3, 3], self.K, self.dist)
            out.append(uv.reshape(4, 2))
        return np.array(out)

    def resid(self, x, idx):
        return (self.project(x, idx) - self.uv[idx]).ravel()

    def init(self, idx):
        Pc, Pb, Tcm_list = [], [], []
        for i in idx:
            ok, rv, t = cv2.solvePnP(self.obj, self.uv[i], self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            Tcm_list.append(T_from(rv.ravel(), t.ravel())); Pc.append(t.ravel()); Pb.append(self.T_base_grip(self.q[i, :5])[:3, 3])
        Pc, Pb = np.array(Pc), np.array(Pb)
        mc, mb = Pc.mean(0), Pb.mean(0); H = (Pb - mb).T @ (Pc - mc); U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
        Tcb = np.eye(4); Tcb[:3, :3] = R; Tcb[:3, 3] = mc - R @ mb
        Tgms = [np.linalg.inv(self.T_base_grip(self.q[i, :5])) @ np.linalg.inv(Tcb) @ Tcm for i, Tcm in zip(idx, Tcm_list)]
        Rm = Rot.from_matrix(np.array([T[:3, :3] for T in Tgms])).mean().as_rotvec(); tm = np.mean([T[:3, 3] for T in Tgms], 0)
        rc, tc = to_rv_t(Tcb)
        return np.r_[rc, tc, Rm, tm, np.zeros(3)] if not self.fit_size else np.r_[rc, tc, Rm, tm, np.zeros(3), 1.0]

    def fit(self, idx=None):
        idx = np.arange(self.n) if idx is None else np.asarray(idx)
        x0 = self.init(idx)
        if self.fix_joints:   # camera + marker only; joint zeros stay as configured (x[12:15] = 0)
            keep = np.r_[0:12, 15:len(x0)]
            full = lambda z: np.r_[z[:12], 0.0, 0.0, 0.0, z[12:]]
            r = least_squares(lambda z: self.resid(full(z), idx), x0[keep], loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=400)
            J = np.zeros((r.jac.shape[0], len(x0))); J[:, keep] = r.jac; r.jac = J; r.x = full(r.x)
            return r
        r = least_squares(self.resid, x0, args=(idx,), loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=400)
        return r


def solve(arm, data, folds=5, seed=0, fit_size=False, fix_joints=False):
    """fit_size=True also estimates the printed marker's true size (a check on the configured size_m).
    fix_joints=True: solve camera + marker only, joint zero corrections stay 0 (2026-12-07: collect 8 asked for
    shoulder_lift -4.16 deg that a ruler hover test refuted; the joint zeros were already verified)."""
    pr = Problem(arm, data, fit_size, fix_joints)
    r = pr.fit(); x = r.x
    res = pr.resid(x, np.arange(pr.n)).reshape(pr.n, 4, 2)
    per_pose = np.sqrt((res ** 2).sum(-1).mean(-1))
    J = r.jac; dof = max(1, r.fun.size - x.size); s2 = (r.fun ** 2).sum() / dof
    try:
        if fix_joints:
            keep = np.r_[0:12, 15:x.size]; sd = np.zeros(x.size)
            sd[keep] = np.sqrt(np.diag(np.linalg.inv(J[:, keep].T @ J[:, keep]) * s2))
        else:
            cov = np.linalg.inv(J.T @ J) * s2; sd = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sd = np.full(x.size, np.nan)
    rng = np.random.default_rng(seed); perm = rng.permutation(pr.n); cv = []
    for f in range(folds):
        te = perm[f::folds]; tr = np.setdiff1d(perm, te)
        xf = pr.fit(tr).x; e = pr.resid(xf, te).reshape(len(te), 4, 2); cv.extend(np.sqrt((e ** 2).sum(-1)).ravel())
    Tcb, Tgm, dq = pr.unpack(x)
    # metric-space equivalent of the CV pixel error at the mean working depth
    depth = float(np.mean([np.linalg.norm((Tcb @ pr.T_base_grip(q[:5] + dq))[:3, 3]) for q in pr.q]))
    f = float(pr.K[0, 0])
    out = dict(n_poses=int(pr.n), n_missing=int((~data["ok"]).sum()), rms_px=float(np.sqrt(np.mean(res ** 2) * 2)),
               max_pose_px=float(per_pose.max()), cv_median_px=float(np.median(cv)), cv_p95_px=float(np.percentile(cv, 95)),
               cv_median_mm=float(np.median(cv) * depth / f * 1000), mean_depth_m=depth,
               joint_offset_deg={n: float(np.degrees(dq[j])) for j, n in zip(EST_J, ["shoulder_lift", "elbow_flex", "wrist_flex"])},
               joint_offset_sd_deg=[float(np.degrees(s)) for s in sd[12:15]],
               cam_pos_sd_mm=[float(s * 1000) for s in sd[3:6]],
               marker_size_fit_m=float(data["size"]) * float(pr.scale(x)),
               T_cam_base=Tcb.tolist(), T_gripper_marker=Tgm.tolist(),
               cam_pos_in_base=(-Tcb[:3, :3].T @ Tcb[:3, 3]).tolist(),
               fix_joints=bool(fix_joints), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    return out, per_pose


def table_plane(depth, K, T_cam_base, roi=None, z_band=0.03):
    """Fit the table plane in base coordinates from a D415 depth image (RANSAC on points with |z_base| < z_band).
    Returns (normal, offset) with n.x = offset; for a correct calibration n ~ (0,0,1) and offset ~ 0."""
    h, w = depth.shape; v, u = np.mgrid[0:h:4, 0:w:4]; z = depth[::4, ::4]
    m = (z > 0.1) & (z < 2.0)
    if roi is not None: m &= roi[::4, ::4]
    x = (u[m] - K[0, 2]) * z[m] / K[0, 0]; y = (v[m] - K[1, 2]) * z[m] / K[1, 1]
    Pc = np.c_[x, y, z[m]]; Tbc = np.linalg.inv(np.asarray(T_cam_base)); Pb = Pc @ Tbc[:3, :3].T + Tbc[:3, 3]
    Pb = Pb[np.abs(Pb[:, 2]) < z_band]
    rng = np.random.default_rng(0); best = (0, None)
    for _ in range(300):
        s = Pb[rng.choice(len(Pb), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9: continue
        n /= np.linalg.norm(n); n *= np.sign(n[2]); o = n @ s[0]; inl = np.abs(Pb @ n - o) < 0.003
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    P = Pb[best[1]]; c = P.mean(0); n = np.linalg.svd(P - c)[2][-1]; n *= np.sign(n[2])
    return n, float(n @ c), int(best[0])
