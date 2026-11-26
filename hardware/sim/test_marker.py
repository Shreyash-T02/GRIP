import sys; sys.path.insert(0,'.')
import numpy as np, cv2, mujoco
from grip_live.core import load_cfg
from grip_live.io_sim import build_with_marker, SimIO, SimCamera
from grip_live.kin import Arm, site_target
cfg=load_cfg(); m,d=build_with_marker(cfg); io=SimIO(m,d); cam=SimCamera(m,d,"d415")
a=Arm(m,d); det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
ims=[]
for xy,yaw,dz in [((0.22,0),0,0.08),((0.2,-0.08),0.4,0.12),((0.26,0.06),-0.5,0.06),((0.18,0.0),0.9,0.15)]:
    q,e,_=a.ik(site_target(np.array([xy[0],xy[1],0.015+dz]),yaw),yaw); io.set_q(np.r_[q,1.2])
    rgb,dep=cam.read(); c,ids,_=det.detectMarkers(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    print(xy,yaw,"ik",round(e,4),"ids",None if ids is None else ids.ravel(),"depth range",dep.min().round(2),dep.max().round(2))
    im=rgb.copy(); 
    if ids is not None: cv2.aruco.drawDetectedMarkers(im,c,ids)
    ims.append(cv2.resize(im,(320,240)))
cv2.imwrite("sim/test_marker.png",cv2.cvtColor(np.concatenate(ims,1),cv2.COLOR_RGB2BGR))
