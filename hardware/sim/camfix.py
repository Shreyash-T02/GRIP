import sys; sys.path.insert(0,'sim')
import numpy as np, mujoco, twin
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
s=mujoco.MjSpec.from_file(str(twin.MJCF)); 
m,d=twin.build(); a=twin.Arm(m,d)
yaw=0.0; q,_,_=a.ik(twin.site_target(np.array([0.22,0,0.015]),yaw)+[0,0,0.05],yaw)
cq=m.jnt_qposadr[m.joint("cube_free").id]
d.qpos[a.qadr]=q; d.qpos[m.jnt_qposadr[m.joint("gripper").id]]=1.2; mujoco.mj_forward(m,d)
cid=m.camera("d435").id; b=m.cam_bodyid[cid]
print("wrist_camera body pos",d.xpos[b].round(3)," site",d.site_xpos[a.site].round(3))
Rb=d.xmat[b].reshape(3,3)
r=mujoco.Renderer(m,240,320); ims=[]
for name,ax in [("+x",[1,0,0]),("-x",[-1,0,0]),("+y",[0,1,0]),("-y",[0,-1,0]),("+z",[0,0,1]),("-z",[0,0,-1])]:
    look=np.array(ax,float)   # camera looks along this body axis
    # build camera frame: -z_cam = look; pick up = body axis least aligned
    up=np.array([0,0,1.]) if abs(look[2])<0.9 else np.array([1.,0,0])
    zc=-look; xc=np.cross(up,zc); xc/=np.linalg.norm(xc); yc=np.cross(zc,xc)
    quat=Rot.from_matrix(np.c_[xc,yc,zc]).as_quat()[[3,0,1,2]]
    m.cam_quat[cid]=quat; m.cam_pos[cid]=0; mujoco.mj_forward(m,d)
    print(name,"world look dir",(Rb@look).round(2))
    r.update_scene(d,camera="d435"); ims.append(r.render())
Image.fromarray(np.concatenate(ims,1)).save("sim/camfix.png")
