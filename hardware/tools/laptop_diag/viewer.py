"""D415 placement viewer. Camera only, no robot.
Shows live checks with targets (green = OK):
  marker seen %   (ArUco ID 7, last 30 frames)    target >= 90 %
  marker size px                                   target >= 35 px
  marker distance (depth at marker)                target 45-70 cm
  camera height above table (plane fit on depth)   target 35-60 cm
  camera tilt down (vs table)                      target 30-55 deg
Also prints one status line per second and saves viewer_last.jpg every 2 s (for Claude to check).
Close the window to quit.  Optional arg --test N: run N frames headless and exit."""
import sys, time
from pathlib import Path
import numpy as np, cv2, pyrealsense2 as rs

HERE = Path(__file__).parent
TEST = int(sys.argv[sys.argv.index("--test") + 1]) if "--test" in sys.argv else 0

def start_pipe():
    """(Re)start the D415; retries until it is plugged in (prints once per try)."""
    while True:
        try:
            p = rs.pipeline(); c = rs.config(); c.enable_device("916512061966")
            c.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            c.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            return p, p.start(c)
        except RuntimeError as e:
            print(f"D415 not available ({e}); check its USB cable, retrying in 2 s", flush=True); time.sleep(2)


p, prof = start_pipe()
scale = prof.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
rng = np.random.default_rng(0)
vv, uu = np.mgrid[0:480:8, 0:640:8]


def table_plane(depth_m):
    """RANSAC planes on the depth cloud; return (height_m, tilt_deg) of the best 'floor-like' plane (normal ~ camera -y)."""
    z = depth_m[vv, uu]; m = (z > 0.15) & (z < 2.0)
    if m.sum() < 300: return None
    P = np.stack([(uu[m] - cx) * z[m] / fx, (vv[m] - cy) * z[m] / fy, z[m]], 1)
    best = (0, None)
    for _ in range(150):
        a, b, d = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, d - a); nn = np.linalg.norm(n)
        if nn < 1e-6: continue
        n /= nn
        if n[1] > 0: n = -n                       # make normal point "up" (camera -y)
        if -n[1] < 0.35: continue                 # not floor/table-like (e.g. the wall)
        inl = np.abs((P - a) @ n) < 0.01
        if inl.sum() > best[0]: best = (inl.sum(), (n, a))
    if best[1] is None or best[0] < 150: return None
    n, a = best[1]
    h = abs(a @ n)                                # camera origin to plane distance
    tilt = np.degrees(np.arcsin(min(1.0, abs(n[2]))))
    return h, tilt, best[0] / len(P)


def col(ok, warn=False): return (0, 200, 0) if ok else ((0, 200, 255) if warn else (0, 0, 255))


hits, plane, t_print, t_save, k = [], None, 0, 0, 0
root = None
if not TEST:
    import tkinter as tk
    root = tk.Tk(); root.title("D415 placement viewer (close window to quit)"); lab = tk.Label(root); lab.pack()
    alive = [True]; root.protocol("WM_DELETE_WINDOW", lambda: alive.__setitem__(0, False))
try:
    while (TEST and k < TEST) or (not TEST and alive[0]):
        try:
            fs = align.process(p.wait_for_frames(5000)); k += 1
        except RuntimeError as e:                                  # USB bumped: reconnect instead of crashing
            print(f"D415 disconnected ({e}); reconnecting...", flush=True)
            try: p.stop()
            except Exception: pass
            p, prof = start_pipe(); hits = []; continue
        img = np.asanyarray(fs.get_color_frame().get_data()).copy()
        dep = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        mk = None
        if ids is not None and 7 in ids.ravel():
            cc = corners[list(ids.ravel()).index(7)][0]
            side = np.mean([np.linalg.norm(cc[i] - cc[(i + 1) % 4]) for i in range(4)])
            ctr = cc.mean(0).astype(int); patch = dep[max(0, ctr[1] - 4):ctr[1] + 5, max(0, ctr[0] - 4):ctr[0] + 5]
            pz = patch[patch > 0]; mk = (cc, side, float(np.median(pz)) if pz.size else None)
        hits = (hits + [mk is not None])[-30:]
        if k % 10 == 1: plane = table_plane(dep) or plane

        disp = cv2.resize(img, (960, 720))
        # rule-of-thirds guides: robot should sit left third, a hand of wall above it
        for x in (320, 640): cv2.line(disp, (x, 0), (x, 720), (200, 200, 200), 1)
        for y in (240, 480): cv2.line(disp, (0, y), (960, y), (200, 200, 200), 1)
        if mk:
            cv2.polylines(disp, [(mk[0] * 1.5).astype(int)], True, (0, 255, 0), 3)
        rate = 100 * sum(hits) / len(hits)
        side = mk[1] if mk else None; dist = mk[2] if mk else None
        lines = [
            (f"marker seen {rate:.0f}%  (>=90)", col(rate >= 90, rate >= 60)),
            (f"marker size {side:.0f} px  (>=35)" if side else "marker size --", col(bool(side) and side >= 35, bool(side) and side >= 28)),
            (f"marker dist {100 * dist:.0f} cm  (45-70)" if dist else "marker dist --", col(bool(dist) and 0.45 <= dist <= 0.70, bool(dist))),
            (f"cam height {100 * plane[0]:.0f} cm  (35-60)" if plane else "cam height -- (table not found)",
             col(bool(plane) and 0.35 <= plane[0] <= 0.60, bool(plane))),
            (f"cam tilt down {plane[1]:.0f} deg  (30-55)" if plane else "cam tilt --",
             col(bool(plane) and 30 <= plane[1] <= 55, bool(plane))),
        ]
        cv2.rectangle(disp, (0, 0), (430, 30 + 34 * len(lines)), (0, 0, 0), -1)
        for i, (s, cl) in enumerate(lines):
            cv2.putText(disp, s, (10, 32 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, cl, 2)
        allok = all(cl == (0, 200, 0) for _, cl in lines)
        frame_col = (0, 200, 0) if allok else (0, 0, 255)
        cv2.rectangle(disp, (0, 0), (959, 719), frame_col, 18)                  # whole-window status frame
        banner = "ALL OK" if allok else f"NOT YET ({sum(cl == (0, 200, 0) for _, cl in lines)}/{len(lines)} green)"
        (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
        cv2.rectangle(disp, (950 - tw - 30, 20), (940, 40 + th + 20), frame_col, -1)
        cv2.putText(disp, banner, (950 - tw - 15, 40 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
        cv2.putText(disp, "also check: whole robot in view, table in front of it" if allok else "adjust until all green",
                    (24, 695), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col(allok, True), 2)

        now = time.time()
        if now - t_print > 1:
            t_print = now; print(" | ".join(s for s, _ in lines), "| ALL OK" if allok else "", flush=True)
        if now - t_save > 2:
            t_save = now; cv2.imwrite(str(HERE / "viewer_last.jpg"), img)
        if root:
            ph = tk.PhotoImage(data=cv2.imencode(".ppm", disp)[1].tobytes()); lab.configure(image=ph); lab.image = ph
            root.update()
finally:
    try: p.stop()
    except Exception: pass
    if root:
        try: root.destroy()
        except Exception: pass
