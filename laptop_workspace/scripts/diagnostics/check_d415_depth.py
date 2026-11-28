"""Capture camera-only RGB and aligned depth; never connects to the robot."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'repos/grip/hardware'))
from grip_live.io_real import RSCamera

out = root / 'data/captures' / ('d415_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir(parents=True, exist_ok=True)
cam = RSCamera('916512061966', depth=True)
try:
    frames = []
    for _ in range(10):
        rgb, depth = cam.read()
        frames.append(depth)
    cv2.imwrite(str(out / 'color.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(out / 'depth_m.npy', depth)
    valid = np.isfinite(depth) & (depth > 0)
    # Fixed display scale: near 0.2 m (blue) to far 1.5 m (yellow); black is missing.
    normalized = np.uint8(np.clip((depth - .2) / 1.3, 0, 1) * 255)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)
    colored[~valid] = 0
    cv2.imwrite(str(out / 'depth_view.png'), colored)
    report = {'camera': cam.info(), 'depth_display_m': [.2, 1.5],
              'valid_percent': round(float(valid.mean()*100), 1),
              'depth_percentiles_m': np.percentile(depth[valid], [5,50,95]).round(3).tolist() if valid.any() else [],
              'frames': len(frames), 'regions': {}}
    for name, ys, xs in [('center', slice(120,360), slice(160,480)),
                         ('bottom_half', slice(240,480), slice(0,640))]:
        d = depth[ys,xs]; ok = d > 0
        report['regions'][name] = {'valid_percent': round(float(ok.mean()*100),1),
            'median_depth_m': round(float(np.median(d[ok])),3) if ok.any() else None}
    (out/'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'output':str(out), **report}, indent=2))
finally:
    cam.close()
