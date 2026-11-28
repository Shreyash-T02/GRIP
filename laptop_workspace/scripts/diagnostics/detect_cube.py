"""Camera-only tabletop block detector. Outputs camera coordinates, never robot commands."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def detect(folder):
    depth = np.load(folder / 'depth_m.npy')
    rgb = cv2.imread(str(folder / 'color.jpg'))
    K = np.array(json.loads((folder / 'report.json').read_text())['camera']['K'])
    height, width = depth.shape
    v, u = np.indices(depth.shape)
    rays = np.stack(((u-K[0,2])/K[0,0], (v-K[1,2])/K[1,1], np.ones_like(depth)), -1)
    points = rays * depth[..., None]
    valid = np.isfinite(depth) & (depth > .15) & (depth < 1.5)
    # Initial table workspace for the current fixed camera. Excludes arm and tray.
    workspace = (u > width*.28) & (u < width*.98) & (v > height*.69) & (v < height*.98)
    cloud = points[workspace & valid][::3]
    if len(cloud) < 500:
        raise ValueError('Too little table depth in the configured workspace')
    rng = np.random.default_rng(7)
    best = np.zeros(len(cloud), dtype=bool)
    for _ in range(400):
        a,b,c = cloud[rng.choice(len(cloud),3,replace=False)]
        normal = np.cross(b-a,c-a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        inliers = np.abs((cloud-a)@normal) < .003
        if inliers.sum() > best.sum():
            best = inliers
    if best.mean() < .65:
        raise ValueError('No dominant tabletop plane; check framing')
    table = cloud[best]
    center = table.mean(0)
    _,_,vt = np.linalg.svd(table-center, full_matrices=False)
    normal = vt[-1]
    offset = -normal@center
    if offset < 0:
        normal,offset = -normal,-offset
    heights = points@normal + offset
    ex = np.cross(normal,[0,0,1]); ex /= np.linalg.norm(ex)
    ey = np.cross(normal,ex)
    foreground = workspace & valid & (heights > .008) & (heights < .075)
    mask = cv2.morphologyEx(foreground.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label in range(1,count):
        x,y,w,h,area = stats[label]
        if area < 80:
            continue
        selected = (labels == label) & foreground
        cloud = points[selected]
        if len(cloud) < 60:
            continue
        top_height = float(np.percentile(heights[selected],90))
        top = cloud[(cloud@normal+offset) > top_height-.004]
        if len(top) < 30:
            continue
        xy = np.column_stack((top@ex,top@ey)).astype('float32')
        rect = cv2.minAreaRect(xy)
        dimensions = sorted(float(x) for x in rect[1])
        if not (.006 < dimensions[0] < .05 and .015 < dimensions[1] < .06 and .015 < top_height < .055):
            continue
        top_center = ex*rect[0][0] + ey*rect[0][1] + normal*(top_height-offset)
        foot_center = top_center - normal*top_height
        candidate = dict(bbox_px=[int(x),int(y),int(w),int(h)],
            top_center_camera_m=top_center.round(4).tolist(),
            tabletop_center_camera_m=foot_center.round(4).tolist(),
            dimensions_mm=[round(dimensions[0]*1000,1),round(dimensions[1]*1000,1),round(top_height*1000,1)],
            valid_depth_points=int(len(cloud)),
            quality='partial_depth' if dimensions[0] < .012 else 'candidate',
            position_note='Center of observed top surface; may be biased by missing depth',
            dimensions_reliable=False)
        candidates.append(candidate)
        cv2.rectangle(rgb,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(rgb,'block candidate',(x,max(y-8,20)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    cv2.rectangle(rgb,(int(width*.28),int(height*.69)),(int(width*.98),int(height*.98)),(0,200,255),1)
    report = dict(status='one_candidate' if len(candidates)==1 else 'ambiguous' if candidates else 'not_detected',
        camera_axes='x right, y down, z forward; NOT robot coordinates',
        table_normal_camera=normal.tolist(),table_offset_m=float(offset),
        table_fit_median_error_mm=round(float(np.median(np.abs(table@normal+offset)))*1000,3),
        workspace_normalized=[.28,.69,.98,.98],candidates=candidates,
        limitations='Geometric block candidates, not semantic identity. Fixed-camera workspace. Visible top footprint can underestimate size. No camera-to-robot calibration; no motion authorized by this output.')
    (folder/'cube_detection.json').write_text(json.dumps(report,indent=2))
    cv2.imwrite(str(folder/'cube_detection.jpg'),rgb)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('capture',type=Path)
    args = parser.parse_args()
    print(json.dumps(detect(args.capture),indent=2))
