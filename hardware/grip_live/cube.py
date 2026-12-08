"""Cube localization from the calibrated D415: depth (aligned to colour) -> cube centre (x, y, z) and yaw in the
robot base frame. Geometry first, colour optional:

  1. back-project every valid depth pixel into the base frame with T_cam_base (from calibrate.py apply);
  2. height above the table plane (fitted live by RANSAC, so a slightly tilted table / base spacer is absorbed);
  3. drop the robot: points within `arm_clear` of the arm's link segments (FK of the current joint state);
  4. "top face" pixels = height within +-tol of the cube edge, inside the workspace annulus; optional colour mask;
  5. largest connected blob in the image whose metric area matches a cube face; minAreaRect of its base-frame
     xy -> centre and yaw (mod 90 deg, wrapped to [-45, 45)); edge-length check -> confidence.

A cube is square, so yaw is only defined mod 90 deg; the grasp executor picks the representative that is best
for IK. Returns None if nothing cube-like is found (the caller must not grasp)."""
from dataclasses import dataclass, asdict
import numpy as np
import cv2


@dataclass
class CubeDet:
    x: float; y: float; z: float          # centre of the cube [m, base frame] (z = table + edge/2)
    yaw: float                            # [rad], in [-pi/4, pi/4)
    edge_xy: tuple                        # fitted side lengths of the top face [m]
    height: float                         # median top-face height above the table [m]
    n_px: int                             # top-face pixels used
    table_offset: float                   # table plane height at the cube [m] (≈0 for a good calibration)
    ok: bool                              # passes the size checks
    why: str = ""
    depth_xyyaw: tuple = None             # depth-blob (x, y, yaw) before the colour refinement
    rgb_score: float = None               # colour square fit: mean edge gradient on its sides

    def as_dict(self):
        d = asdict(self); d["yaw_deg"] = float(np.degrees(self.yaw)); return d


def backproject(depth, K, T_cam_base, step=1):
    """aligned depth [m] (H,W) -> (points in base frame (H',W',3), valid mask (H',W')), OpenCV pinhole (no distortion:
    the D415 colour stream reports ~zero distortion; points are only used at ~mm accuracy)."""
    z = depth[::step, ::step].astype(np.float64); h, w = z.shape
    v, u = np.mgrid[0:h, 0:w] * step
    ok = (z > 0.1) & (z < 2.0) & np.isfinite(z)
    Pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    Tbc = np.linalg.inv(np.asarray(T_cam_base, float))
    return Pc @ Tbc[:3, :3].T + Tbc[:3, 3], ok


def fit_table(P, ok, z_band=0.012, iters=200, tol=0.003, seed=0):
    """RANSAC plane through points near z=0 (base frame) -> (n, o) with n.p = o, n_z > 0."""
    Q = P[ok]; Q = Q[np.abs(Q[:, 2]) < z_band]
    if len(Q) > 20000: Q = Q[np.random.default_rng(seed).choice(len(Q), 20000, replace=False)]
    if len(Q) < 100: return np.array([0, 0, 1.0]), 0.0
    rng = np.random.default_rng(seed); best = (0, None)
    for _ in range(iters):
        s = Q[rng.choice(len(Q), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn; n *= np.sign(n[2]) or 1
        if n[2] < 0.97: continue                       # the table is within ~14 deg of the calibrated z
        inl = np.abs(Q @ n - n @ s[0]) < tol
        if inl.sum() > best[0]: best = (int(inl.sum()), inl)
    if best[1] is None: return np.array([0, 0, 1.0]), 0.0
    R = Q[best[1]]; c = R.mean(0); n = np.linalg.svd(R - c)[2][-1]; n *= np.sign(n[2])
    return n, float(n @ c)


def arm_segments(arm, q5, bodies=("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")):
    """Polyline of link origins (base -> jaw) plus the fixed-jaw tip, for masking the robot out of the depth."""
    pts = [np.zeros(3)]
    for b in bodies:
        try: pts.append(arm.fk(q5, body=b)[0])
        except KeyError: pass
    pts.append(arm.fk(q5)[0]); return np.array(pts)


def near_polyline(P, pts, r):
    """bool mask: points within r of any segment of the polyline."""
    m = np.zeros(P.shape[:-1], bool)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a; L = ab @ ab
        t = np.clip(((P - a) @ ab) / L, 0, 1) if L > 1e-12 else np.zeros(P.shape[:-1])
        m |= np.linalg.norm(P - a - t[..., None] * ab, axis=-1) < r
    return m


def up_normal(P, ok, k=2):
    """z component of the unit surface normal from image-space neighbours (k px apart); 0 where undefined."""
    du = np.zeros_like(P); dv = np.zeros_like(P)
    du[:, k:-k] = P[:, 2 * k:] - P[:, :-2 * k]; dv[k:-k] = P[2 * k:] - P[:-2 * k]
    nrm = np.cross(du, dv); L = np.linalg.norm(nrm, axis=-1)
    v = np.zeros(ok.shape); g = L > 1e-12; v[g] = np.abs(nrm[g, 2]) / L[g]
    okk = ok.copy()
    for sh in [(0, k), (0, -k), (k, 0), (-k, 0)]: okk &= np.roll(ok, sh, (0, 1))
    return np.where(okk, v, 0.0)


def square_fit(xy):
    """Robust oriented square: yaw from minAreaRect, then centre/extent from 3..97th percentiles in that frame."""
    (_, _), (_, _), ang = cv2.minAreaRect(xy.astype(np.float32))
    yaw = (np.radians(ang) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    c, s = np.cos(yaw), np.sin(yaw); uv = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(uv, 3, 0), np.percentile(uv, 97, 0); mid = (lo + hi) / 2
    n = len(xy); grow = 1 + 1.5 / max(np.sqrt(n), 1)          # percentile trimming shrinks the extent slightly
    ctr = np.array([[c, -s], [s, c]]) @ mid
    return ctr, (hi - lo) * grow, yaw


def localize(rgb, depth, K, T_cam_base, edge=0.03, arm=None, q5=None, arm_clear=0.045, r_range=(0.10, 0.36),
             tol=0.006, min_up=0.9, color_mask=None, size_tol=0.25, debug=None):
    """-> CubeDet or None. depth must be aligned to rgb (RSCamera.read / SimCamera.read). color_mask: optional
    HxW bool (e.g. hsv_mask(rgb, ...)) ANDed with the geometric top-face mask."""
    depth = cv2.medianBlur(np.ascontiguousarray(depth, np.float32), 5)      # speckle / flying-pixel removal
    P, ok = backproject(depth, K, T_cam_base)
    n, o = fit_table(P, ok)
    hgt = P @ n - o
    r = np.hypot(P[..., 0], P[..., 1])
    top = ok & (np.abs(hgt - edge) < tol) & (r > r_range[0]) & (r < r_range[1]) & (P[..., 0] > 0.0)
    top &= up_normal(P, ok) > min_up                       # horizontal surfaces only (drops side faces, edges)
    if arm is not None and q5 is not None: top &= ~near_polyline(P, arm_segments(arm, np.asarray(q5)), arm_clear)
    if color_mask is not None: top &= color_mask
    top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(top, connectivity=8)
    if debug is not None: debug.update(top=top, height=hgt, table=(n, o))
    best = None
    for i in range(1, nlab):
        if stats[i, cv2.CC_STAT_AREA] < 30: continue
        sel = lab == i; xy = P[sel][:, :2]
        (cx, cy), (w, h), yaw = square_fit(xy)
        px = float(np.median(depth[sel])) / K[0, 0]                  # pixel footprint [m] at the blob
        w, h = w + 2 * 2.5 * px, h + 2 * 2.5 * px                     # normal (k=2) + median filter erode ~2.5 px/side
        err = max(abs(w - edge), abs(h - edge)) / edge     # both sides must match (rejects strips)
        if best is None or err < best[0]: best = (err, sel, (cx, cy), (w, h), yaw)
    if best is None: return None
    err, sel, (cx, cy), (w, h), yaw = best
    hz = float(np.median(hgt[sel]))
    # Size gate, real D415 at ~0.6 m (2026-12-08): the top face's camera-facing edge is smeared in depth (heights fall
    # 30 -> 24 mm) and the flat-normal test drops it, so the flat blob is only ~19-23 mm a side. Its CENTRE is stable
    # (within 1.5 mm whether those pixels are kept or not), so accept a blob of >= half an edge per side and no larger
    # than (1 + size_tol) edges; height and both-sides checks still reject strips, hands and other objects.
    good = (min(w, h) > 0.5 * edge) and (max(w, h) < (1 + size_tol) * edge) and abs(hz - edge) < 0.5 * tol + 0.004
    why = "" if good else f"top face {w * 1000:.0f}x{h * 1000:.0f} mm at {hz * 1000:.0f} mm (expected {edge * 1000:.0f})"
    zc = o + (hz - edge / 2)                               # table offset + half edge (nz ~ 1)
    return CubeDet(float(cx), float(cy), float(zc), float(yaw), (float(w), float(h)), hz, int(sel.sum()), o, bool(good), why)


def top_view(rgb, K, T_cam_base, cx, cy, h, half=0.06, res=0.0005):
    """Metric top-down view of the plane z = h around (cx, cy): grey image G[j, i] at (cx - half + i*res, cy - half + j*res)."""
    T = np.asarray(T_cam_base, float); R, t = T[:3, :3], T[:3, 3]; n = int(round(2 * half / res))
    A = np.array([[res, 0, cx - half], [0, res, cy - half], [0, 0, 1.0]])
    H = K @ np.c_[R[:, 0], R[:, 1], R[:, 2] * h + t] @ A
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.GaussianBlur(cv2.warpPerspective(g, H, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), (0, 0), 1.0)


def refine_rgb(rgb, K, T_cam_base, det, edge=0.03, search=0.02, half=0.06, res=0.0005):
    """Fit the cube's top square in the colour image -> (x, y, yaw, score, at_edge).

    Real D415 at ~0.6 m (2026-12-08, runs/cube_20261207_191134): the depth top-face blob centre sits 9-14 mm too far
    from the camera (its camera-facing edge is smeared away) and its yaw jumps 20-40 deg on a still cube. The colour
    image is sharp and is the frame the calibration was solved in, so: warp it onto the top-face plane (height from
    depth), where the top face is an exact edge x edge square, and search centre (+-search) and yaw (mod 90) for the
    square whose four sides lie on the strongest edges (mean |gradient . side normal|). Side faces project outside
    the square on the camera side, so they do not pull the fit. Coarse 2 deg / 1.5 mm, then 0.5 deg / 0.25 mm."""
    from scipy.ndimage import map_coordinates
    h = det.z + edge / 2
    G = top_view(rgb, K, T_cam_base, det.x, det.y, h, half, res)
    gx = cv2.Sobel(G, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(G, cv2.CV_32F, 0, 1, ksize=3)
    e = edge / 2 / res; k = np.linspace(-0.85 * e, 0.85 * e, 40); c0 = half / res

    def score(cx, cy, yaws):
        best = (-1.0, 0.0, 0.0, 0.0)
        for yd in yaws:
            a = np.radians(yd); u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]])
            sc = 0.0
            for nrm, tan in ((u, v), (-u, v), (v, u), (-v, u)):
                X = cx[:, None] + nrm[0] * e + tan[0] * k; Y = cy[:, None] + nrm[1] * e + tan[1] * k
                sc = sc + np.abs(map_coordinates(gx, [Y, X], order=1) * nrm[0] + map_coordinates(gy, [Y, X], order=1) * nrm[1]).mean(1)
            m = int(np.argmax(sc))
            if sc[m] > best[0]: best = (float(sc[m]), cx[m], cy[m], yd)
        return best

    r = np.arange(-search / res, search / res + 1e-9, 3.0); X, Y = np.meshgrid(r + c0, r + c0)
    sc, bx, by, yd = score(X.ravel(), Y.ravel(), np.arange(0, 90, 2.0))
    r = np.arange(-3.0, 3.0 + 1e-9, 0.5); X, Y = np.meshgrid(r + bx, r + by)
    sc, bx, by, yd = score(X.ravel(), Y.ravel(), yd + np.arange(-2, 2.01, 0.5))
    at_edge = max(abs(bx - c0), abs(by - c0)) > search / res - 1.5
    yaw = (np.radians(yd) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return det.x - half + bx * res, det.y - half + by * res, float(yaw), sc, bool(at_edge)


def localize_multi(frames, K, T_cam_base, refine=True, **kw):
    """Median depth over several frames (D415 noise / holes), last rgb. frames: list of (rgb, depth).
    refine: replace the depth blob's x, y, yaw with the colour top-square fit (refine_rgb); the depth values are kept
    in det.depth_xyyaw. Turn off where the cube may be under the gripper (the lift check)."""
    D = np.stack([f[1] for f in frames]).astype(np.float32); D[D <= 0] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); dm = np.nanmedian(D, 0)
    det = localize(frames[-1][0], np.nan_to_num(dm, nan=0.0), K, T_cam_base, **kw)
    if det is None or not refine: return det
    edge = kw.get("edge", 0.03)
    x, y, yaw, sc, at_edge = refine_rgb(frames[-1][0], K, T_cam_base, det, edge)
    det.depth_xyyaw = (det.x, det.y, det.yaw); det.rgb_score = sc
    if at_edge:                                             # no square near the depth blob: keep depth, flag it
        det.ok = False; det.why = (det.why + "; " if det.why else "") + "colour square fit hit its search limit"
        return det
    det.x, det.y, det.yaw = float(x), float(y), float(yaw)
    return det


def hsv_mask(rgb, h_range, s_min=80, v_min=60):
    """Colour gate for a coloured cube (OpenCV hue 0..180; red wraps: pass h_range=(170, 10))."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = h_range; hm = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
    return hm & (s >= s_min) & (v >= v_min)


def draw(rgb, det, K, T_cam_base, edge=0.03):
    """Overlay of the detected cube's top square and axes on the colour image (for checking by eye)."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    if det is None:
        cv2.putText(img, "no cube", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2); return img
    c, s = np.cos(det.yaw), np.sin(det.yaw); a = edge / 2
    top = det.z + edge / 2
    sq = np.array([[det.x + c * u - s * v, det.y + s * u + c * v, top] for u, v in [(-a, -a), (a, -a), (a, a), (-a, a)]])
    T = np.asarray(T_cam_base, float)
    def proj(X):
        Pc = X @ T[:3, :3].T + T[:3, 3]; return (Pc[:, :2] / Pc[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    col = (0, 200, 0) if det.ok else (0, 165, 255)
    cv2.polylines(img, [proj(sq).reshape(-1, 1, 2)], True, col, 2)
    ctr = np.array([[det.x, det.y, top], [det.x + 0.03 * c, det.y + 0.03 * s, top]]); p = proj(ctr)
    cv2.arrowedLine(img, tuple(p[0]), tuple(p[1]), (255, 0, 0), 2)
    cv2.putText(img, f"x {det.x * 1000:.0f} y {det.y * 1000:.0f} mm  yaw {np.degrees(det.yaw):+.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    if det.why: cv2.putText(img, det.why, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return img


def lift_check(frames, K, T_cam_base, edge, spot, hand, axis_yaw, tol=0.006):
    """In-place outcome check at the end of the hold (arm still up, no carrying):
      n_table: pixels of a cube-top surface still at the ORIGINAL spot (x, y, yaw); a cube left behind shows its
               top face there (the lifted cube shadows the table ~7-11 cm further from the D415, not at the spot);
      n_hand : pixels inside the cube volume between the jaws (centre `hand`, closing axis `axis_yaw`). The box is
               narrowed along the closing axis (0.35*edge) so the jaws themselves are outside it; with no cube the
               jaws close onto the fixed jaw ~25 mm away and the box is empty.
    No arm masking here (the arm is what we look past)."""
    D = np.stack([f[1] for f in frames]).astype(np.float32); D[D <= 0] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); dm = np.nan_to_num(np.nanmedian(D, 0), nan=0.0)
    dm = cv2.medianBlur(np.ascontiguousarray(dm, np.float32), 5)
    P, ok = backproject(dm, K, T_cam_base); P = P[ok]
    n, o = fit_table(*backproject(dm, K, T_cam_base))
    h = P @ n - o
    x, y, yaw = spot; c, s = np.cos(yaw), np.sin(yaw)
    u = (P[:, 0] - x) * c + (P[:, 1] - y) * s; v = -(P[:, 0] - x) * s + (P[:, 1] - y) * c
    n_table = int(np.sum((np.abs(u) < edge / 2 - 0.003) & (np.abs(v) < edge / 2 - 0.003) & (np.abs(h - edge) < tol)))
    hx, hy, hz = hand; c, s = np.cos(axis_yaw), np.sin(axis_yaw)
    u = (P[:, 0] - hx) * c + (P[:, 1] - hy) * s; v = -(P[:, 0] - hx) * s + (P[:, 1] - hy) * c
    n_hand = int(np.sum((np.abs(u) < 0.35 * edge) & (np.abs(v) < edge / 2 + 0.003) & (np.abs(P[:, 2] - hz) < edge / 2 + 0.002)))
    return dict(n_table=n_table, n_hand=n_hand)


def object_pixels(frames, K, T_cam_base, spot_xy, edge, radius=0.12, h_lo=0.008, arm=None, q5=None, arm_clear=0.03,
                  r_min=0.09, hand=None):
    """Pixels of anything 8 mm .. edge above the table within `radius` of spot_xy (median depth over the
    frames, live table plane). Used for the grasp label with the arm lifted out of that height band."""
    D = np.stack([f[1] for f in frames]).astype(np.float32); D[D <= 0] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); dm = np.nan_to_num(np.nanmedian(D, 0), nan=0.0)
    dm = cv2.medianBlur(np.ascontiguousarray(dm, np.float32), 5)
    P, ok = backproject(dm, K, T_cam_base); n, o = fit_table(P, ok); h = P @ n - o
    m = ok & (h > h_lo) & (h < edge) & (np.hypot(P[..., 0] - spot_xy[0], P[..., 1] - spot_xy[1]) < radius)
    m &= np.hypot(P[..., 0], P[..., 1]) > r_min                              # robot base / shoulder
    if arm is not None: m &= ~near_polyline(P, arm_segments(arm, np.asarray(q5)), arm_clear)
    if hand is not None: m &= np.linalg.norm(P - np.asarray(hand), axis=-1) > 1.2 * edge   # a held (maybe sagging) cube
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return int(m.sum())
