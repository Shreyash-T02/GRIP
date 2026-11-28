"""Read-only mapping evidence: motor settings, raw angles, model views and camera."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import json
import cv2
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'repos/grip/hardware'))
from grip_live.core import load_cfg, JointMap
from grip_live.kin import ARM, load_model, Arm
from grip_live.io_real import RSCamera
from joint_check import render_sim

cfg=load_cfg()
path=ROOT/'config/calibration/grip_so101_motor_readback_20261128T004622Z.json'
cal=json.loads(path.read_text())
out=ROOT/'logs/diagnostics'/('recovered_mapping_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir(parents=True)
bus=FeetechMotorsBus(port=cfg['robot']['port'],motors={n:Motor(c['id'],'sts3215',MotorNormMode.RANGE_0_100 if n=='gripper' else MotorNormMode.DEGREES) for n,c in cal.items()},calibration={n:MotorCalibration(**c) for n,c in cal.items()})
try:
    bus.connect()
    torque=bus.sync_read('Torque_Enable',normalize=False)
    if any(torque.values()): raise RuntimeError('Expected torque off; no settings changed')
    actual={n:asdict(c) for n,c in bus.read_calibration().items()}
    if actual!=cal: raise RuntimeError('Recovered calibration no longer matches motors')
    raw=bus.sync_read('Present_Position',normalize=False)
    pos=bus.sync_read('Present_Position')
    settings={n:{reg:bus.read(reg,n,normalize=False) for reg in ['Operating_Mode','Phase','Present_Voltage','Status','Torque_Limit','P_Coefficient','I_Coefficient','D_Coefficient']} for n in cal}
finally:
    if bus.is_connected:bus.disconnect(disable_torque=False)
q=JointMap(cfg['jointmap']).to_sim([pos[n] for n in ARM],pos['gripper'])
m,d=load_model();arm=Arm(m,d)
views=[]
for title,campos in [('Oblique',[.45,-.55,.4]),('Side',[0,-.65,.2]),('Front',[.65,0,.2])]:
    im=cv2.cvtColor(render_sim(m,d,q,campos,[0,0,.16],w=480,h=360),cv2.COLOR_RGB2BGR)
    cv2.putText(im,title,(12,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2)
    views.append(im)
cv2.imwrite(str(out/'model_views.jpg'),np.concatenate(views,axis=1))
camera=cfg['cameras']['d415'];cam=RSCamera(camera['serial'],depth=True)
try:
    rgb,depth=cam.read();cv2.imwrite(str(out/'real.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
finally:cam.close()
report=dict(calibration_source=str(path),raw_positions=raw,normalized_positions=pos,sim_degrees=np.degrees(q).tolist(),
    model_tip_m=arm.fk(q[:5])[0].tolist(),settings=settings,torque=torque,jointmap=cfg['jointmap'],
    verified=False,note='Static evidence only. Requires visual and joint-direction review; no motor writes.')
(out/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'folder':str(out),**report},indent=2))
