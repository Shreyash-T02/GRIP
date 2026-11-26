import sys; sys.path.insert(0,'sim')
import numpy as np, mujoco, twin
m,d=twin.build(); a=twin.Arm(m,d)
for xy in [(0.18,0),(0.22,0.0),(0.26,0.08),(0.20,-0.10),(0.30,0.0),(0.15,0.12)]:
  for yaw in [0,0.5]:
    q,pe,ae=a.ik(np.array([xy[0],xy[1],twin.CUBE/2]),yaw)
    print(xy,yaw,"pos_err %.4f ax_err %.1fdeg"%(pe,np.degrees(ae)),np.degrees(q).round(0))
# gripper direction
gid=m.joint("gripper").qposadr[0] if hasattr(m.joint("gripper"),'qposadr') else m.jnt_qposadr[m.joint("gripper").id]
for g in [-0.17,0.0,0.8,1.7]:
  d.qpos[:]=0; d.qpos[m.jnt_qposadr[m.joint("gripper").id]]=g; mujoco.mj_forward(m,d)
  print("grip",g,"jaw-site dist %.3f"%np.linalg.norm(d.xpos[m.body("moving_jaw_so101_v1").id]-d.site_xpos[a.site]))
