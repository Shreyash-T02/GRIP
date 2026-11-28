from pathlib import Path
import cv2
out = Path(__file__).resolve().parents[2] / 'data' / 'markers'
out.mkdir(exist_ok=True)
marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 6)
rects = ''.join(f'<rect x="{x}" y="{y}" width="1" height="1"/>' for y in range(6) for x in range(6) if marker[y,x] == 0)
svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="40mm" height="40mm" viewBox="0 0 6 6" shape-rendering="crispEdges"><rect width="6" height="6" fill="white"/>{rects}</svg>'
(out / 'aruco_7_40mm.svg').write_text(svg, encoding='utf-8')
html = f'''<!doctype html>
<html><head><meta charset="utf-8"><title>SO-101 markers - two copies</title>
<style>
@page {{size:A4; margin:20mm}}
body {{font-family:Arial,sans-serif;margin:0;color:#000;background:#fff;font-size:11pt}}
h1 {{font-size:20pt}}
.copies {{display:flex;gap:20mm;margin-top:12mm;break-inside:avoid}}
.copy {{width:50mm}}
.cut {{width:50mm;height:50mm;box-sizing:content-box;outline:0.2mm dashed #777;display:flex;align-items:center;justify-content:center;background:white}}
svg {{display:block;width:40mm;height:40mm;flex:none}}
.label {{font-size:10pt;margin-top:4mm;text-align:center}}
.ruler {{width:50mm;border-bottom:0.25mm solid black;margin-top:12mm}}
</style></head><body>
<h1>SO-101 calibration markers</h1>
<p>DICT_4X4_50 / ID 7 / two identical copies</p>
<p><strong>Print at 100% / Actual size.</strong> Disable Fit to page and browser headers/footers.</p>
<p>Each black square must measure <strong>40 × 40 mm</strong>.</p>
<div class="copies">
<div class="copy"><div class="cut">{svg}</div><p class="label">Marker 1</p></div>
<div class="copy"><div class="cut">{svg}</div><p class="label">Marker 2 — spare</p></div>
</div>
<p>Cut along the dashed lines. Each cutout is 50 × 50 mm,<br>leaving a 5 mm white margin around the black square.</p>
<div class="ruler"></div><p>The line above must measure 50 mm.</p>
<p>Mount one marker flat on the gripper housing. Keep the spare outside the camera view.</p>
</body></html>'''
(out / 'print_marker.html').write_text(html, encoding='utf-8')
# Verify the generated marker can be recognized, including its white margin.
import numpy as np
large = cv2.resize(marker, (600,600), interpolation=cv2.INTER_NEAREST)
canvas = np.pad(large, 100, constant_values=255)
_, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)).detectMarkers(canvas)
assert ids is not None and ids.flatten().tolist() == [7], ids
print('Created and verified ID 7 marker: data/markers/print_marker.html')
