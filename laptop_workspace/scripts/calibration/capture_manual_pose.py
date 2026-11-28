"""Record one stationary calibration observation. Never writes motor registers.

Observations remain provisional while joint mapping is unverified. No calibration
is applied and no motor torque is enabled or disabled by this program.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'repos/grip/hardware'))
from grip_live.core import load_cfg, JointMap
from grip_live.kin import ARM
from grip_live.io_real import RSCamera
from grip_live.calib import detector, detect

parser = argparse.ArgumentParser()
parser.add_argument('--run', required=True, type=Path)
parser.add_argument('--calibration', type=Path, default=root/'config/calibration/grip_so101_follower.json')
args = parser.parse_args()
out = args.run.resolve()
out.mkdir(parents=True, exist_ok=True)
cfg = load_cfg()
cal = json.loads(args.calibration.read_text())
manifest = out/'session.json'
if manifest.exists():
    prior = json.loads(manifest.read_text())
    if prior.get('invalid_for_combined_calibration'):
        raise RuntimeError('Camera/base/marker moved in this session; start a new session')
    if prior['marker'] != cfg['marker'] or prior['jointmap'] != cfg['jointmap'] or prior['calibration'] != cal:
        raise RuntimeError('Marker, mapping, or encoder calibration changed; start a new session')
else:
    manifest.write_text(json.dumps(dict(marker=cfg['marker'], jointmap=cfg['jointmap'],
        calibration=cal, calibration_source=str(args.calibration.resolve()), mode='manual_read_only', provisional=True,
        instruction='Keep camera and marker mount fixed throughout collection; no automatic application.'), indent=2))
bus = FeetechMotorsBus(port=cfg['robot']['port'],
    motors={n:Motor(c['id'],'sts3215',MotorNormMode.RANGE_0_100 if n=='gripper' else MotorNormMode.DEGREES) for n,c in cal.items()},
    calibration={n:MotorCalibration(**c) for n,c in cal.items()})
cam = None
try:
    bus.connect()
    if any(bus.sync_read('Torque_Enable',normalize=False).values()):
        raise RuntimeError('Expected torque off; no motor settings changed')
    if not bus.is_calibrated:
        raise RuntimeError('Encoder calibration mismatch')
    c = cfg['cameras']['d415']
    cam = RSCamera(c['serial'], c['width'], c['height'], c['fps'], depth=True)
    det = detector(cfg['marker'])
    records, corners, joint_samples = [], [], []
    for _ in range(8):
        before = bus.sync_read('Present_Position')
        rgb, depth = cam.read()
        after = bus.sync_read('Present_Position')
        corner = detect(det, rgb, cfg['marker']['id'])
        joint_samples.extend([[before[n] for n in ARM], [after[n] for n in ARM]])
        records.append(dict(before=before,after=after,corner=None if corner is None else corner.tolist()))
        if corner is not None: corners.append(corner)
        time.sleep(.1)
    torque = bus.sync_read('Torque_Enable',normalize=False)
    spans = np.ptp(joint_samples,axis=0)
    reasons = []
    if any(torque.values()): reasons.append('Unexpected enabled torque')
    if len(corners) < 7: reasons.append('Marker detected in fewer than 7 of 8 frames')
    if max(spans) > .5: reasons.append('Arm moved more than 0.5 degree during capture')
    corner_jitter = float(np.max(np.linalg.norm(np.array(corners)-np.median(corners,axis=0),axis=2))) if corners else None
    if corner_jitter is not None and corner_jitter > 1.5: reasons.append('Marker corner movement exceeds 1.5 pixels')
    mean = np.mean(joint_samples,axis=0)
    q = JointMap(cfg['jointmap']).to_sim(mean, records[-1]['after']['gripper'])
    # Reject near-duplicates to prevent repeated stationary captures counting as diverse poses.
    for previous in out.glob('pose_*.json'):
        old = json.loads(previous.read_text())
        if old.get('accepted') and np.max(np.abs(mean-np.array(old['mean_arm_degrees']))) < 5:
            reasons.append('Pose too similar to an accepted observation'); break
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report = dict(accepted=not reasons,reasons=reasons,marker_frames=len(corners),total_frames=8,
        joint_span_deg=dict(zip(ARM,spans.tolist())),corner_jitter_px=corner_jitter,
        mean_arm_degrees=mean.tolist(),q_sim_provisional=q.tolist(),
        corners_px=np.median(corners,axis=0).tolist() if corners else None,
        camera=cam.info(),marker_size_m=cfg['marker']['size_m'],torque=torque,samples=records)
    (out/f'pose_{stamp}.json').write_text(json.dumps(report,indent=2))
    cv2.imwrite(str(out/f'pose_{stamp}.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    np.save(out/f'depth_{stamp}.npy',depth)
    accepted = sum(json.loads(p.read_text()).get('accepted',False) for p in out.glob('pose_*.json'))
    print(json.dumps(dict(run=str(out),accepted=not reasons,reasons=reasons,accepted_poses=accepted,
        marker_frames=len(corners),max_joint_span_deg=float(max(spans)),corner_jitter_px=corner_jitter,
        torque_off=not any(torque.values()),provisional=True),indent=2))
finally:
    try:
        if cam is not None: cam.close()
    finally:
        if bus.is_connected: bus.disconnect(disable_torque=False)
