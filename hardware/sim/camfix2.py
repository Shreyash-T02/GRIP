import sys; sys.path.insert(0,'sim')
import numpy as np, mujoco, twin
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
m,d=twin.build(); a=twin.Arm(m,d)
yaw=0.0; q,_,_=a.ik(twin.site_target(np.array([0.22,0,0.015]),yaw)+[0,0,0.04],yaw)
d.qpos[a.qadr]=q; d.qpos[m.jnt_qposadr[m.joint("gripper").id]]=1.2; mujoco.mj_forward(m,d)
cid=m.camera("d435").id
look=np.array([0,0,1.]); up=np.array([1.,0,0])
zc=-look; xc=np.cross(up,zc); xc/=np.linalg.norm(xc); yc=np.cross(zc,xc)
print("quat",Rot.from_matrix(np.c_[xc,yc,zc]).as_quat()[[3,0,1,2]].round(4))
m.cam_quat[cid]=Rot.from_matrix(np.c_[xc,yc,zc]).as_quat()[[3,0,1,2]]
r=mujoco.Renderer(m,240,320); ims=[]
for off in [0.01,0.02,0.03,0.04]:
    for upv in [[1,0,0],[0,1,0]]:
        up=np.array(upv,float); xc=np.cross(up,zc); xc/=np.linalg.norm(xc); yc=np.cross(zc,xc)
        m.cam_quat[cid]=Rot.from_matrix(np.c_[xc,yc,zc]).as_quat()[[3,0,1,2]]
        m.cam_pos[cid]=look*off; mujoco.mj_forward(m,d); r.update_scene(d,camera="d435"); ims.append(r.render())
Image.fromarray(np.concatenate([np.concatenate(ims[i:i+4],1) for i in (0,4)],0)).save("sim/camfix2.png")
