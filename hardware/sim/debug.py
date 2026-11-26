import sys; sys.path.insert(0,'sim')
import numpy as np, mujoco, twin
from PIL import Image
m,d=twin.build(); a=twin.Arm(m,d)
class Free:
    cams=["side","front"]
    def __init__(s): s.r=mujoco.Renderer(m,240,320); s.c=mujoco.MjvCamera(); s.c.lookat[:]=[0.22,0,0.03]; s.c.distance=0.22; s.c.elevation=-5
    def __call__(s,cam):
        s.c.azimuth=90 if cam=="side" else 180; s.r.update_scene(d,s.c); return s.r.render()
res=twin.grasp_trial(m,d,(0.22,0.0),0.0,dict(dx=0,dy=0,dz=0,dyaw=0),render=Free())
T=res["t_close"]; L=res["log"]; print("held",res["held"],"T",T)
idx=[T-10,T,T+5,T+12,T+24,T+40]
for i in idx: print(i,L["phase"][i],"q",np.degrees(L["q"][i]).round(0),"cube_z",round(L["cube_z"][i],3))
f=L["frames"]; Image.fromarray(np.concatenate([np.concatenate([f[c][i] for i in idx],1) for c in Free.cams],0)).save("sim/debug.png")
