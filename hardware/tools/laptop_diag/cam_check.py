"""Read-only camera check: list devices, stream each for a few seconds, save one frame per camera to scratchpad,
detect ArUco ID 7 in the D415 frame. No robot access."""
import time, sys
import numpy as np, cv2, pyrealsense2 as rs

OUT = sys.argv[1]
devs = {d.get_info(rs.camera_info.serial_number): (d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.usb_type_descriptor))
        for d in rs.context().query_devices()}
for s, (n, u) in devs.items(): print(n, s, "USB", u)
ps = {}
try:
    for name, serial, depth in [("d415", "916512061966", True), ("d435", "927522073127", False)]:
        if serial not in devs: print(name, "NOT CONNECTED"); continue
        if len(sys.argv) > 2 and name not in sys.argv[2].split(","): continue
        p = rs.pipeline(); c = rs.config(); c.enable_device(serial)
        c.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        if depth: c.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        p.start(c); ps[name] = p
    time.sleep(2)
    n = {k: 0 for k in ps}; last = {}
    t0 = time.time()
    while time.time() - t0 < 6:
        for k, p in ps.items():
            fs = p.poll_for_frames()
            if fs and fs.get_color_frame():
                n[k] += 1; last[k] = (np.asanyarray(fs.get_color_frame().get_data()).copy(),
                                      np.asanyarray(fs.get_depth_frame().get_data()).copy() if fs.get_depth_frame() else None)
        time.sleep(0.002)
    for k in ps: print(k, "fps %.1f" % (n[k] / 6))
    for k, (img, dep) in last.items():
        cv2.imwrite(f"{OUT}/{k}.jpg", img)
        if dep is not None:
            v = dep[dep > 0]; print(k, "depth valid %.0f%%, median %.0f mm" % (100 * v.size / dep.size, np.median(v) if v.size else 0))
    if "d415" in last:
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(last["d415"][0], cv2.COLOR_BGR2GRAY))
        print("d415 aruco ids:", None if ids is None else ids.ravel().tolist(),
              "" if ids is None else "side px: " + ", ".join("%.0f" % np.linalg.norm(c[0][0] - c[0][1]) for c in corners))
finally:
    for p in ps.values():
        try: p.stop()
        except Exception: pass
