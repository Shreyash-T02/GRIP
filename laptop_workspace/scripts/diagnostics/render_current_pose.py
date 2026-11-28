"""Render current encoder pose without enabling motor torque."""
import sys,json
from pathlib import Path
import numpy as np
import cv2
from lerobot.motors import Motor,MotorCalibration,MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
root=Path(__file__).resolve().parents[2]
hw=root/'repos/grip/hardware'
sys.path.insert(0,str(hw))
from grip_live.core import JointMap,load_cfg
from grip_live.kin import load_model,Arm,ARM
from joint_check import render_sim
cfg=load_cfg()
c=json.loads((root/'config/calibration/grip_so101_follower.json').read_text())
b=FeetechMotorsBus(port=cfg['robot']['port'],motors={n:Motor(v['id'],'sts3215',MotorNormMode.RANGE_0_100 if n=='gripper' else MotorNormMode.DEGREES) for n,v in c.items()},calibration={n:MotorCalibration(**v) for n,v in c.items()})
try:
 b.connect()
 assert not any(b.sync_read('Torque_Enable',normalize=False).values()),'Expected torque off'
 assert b.is_calibrated,'Calibration mismatch'
 pos=b.sync_read('Present_Position')
finally:
 if b.is_connected:b.disconnect(disable_torque=False)
q=JointMap(cfg['jointmap']).to_sim([pos[n] for n in ARM],pos['gripper'])
m,d=load_model()
im=render_sim(m,d,q,[.45,-.55,.40],[0,0,.12],w=640,h=480)
cv2.imwrite(str(root/'data/captures/current_encoder_pose.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
report={'joint_readings':pos,'sim_pose_rad':q.tolist(),'jointmap_verified':cfg['jointmap']['verified'],'note':'Read-only encoder snapshot. No torque enabled. Camera view is illustrative, not calibrated.'}
(root/'logs/diagnostics/current_encoder_pose.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))


