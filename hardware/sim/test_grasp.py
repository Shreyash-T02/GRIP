import os, sys; sys.path.insert(0,'sim')
import numpy as np, mujoco, twin
from PIL import Image
m,d=twin.build(); R=twin.Renderer(m,d)
res=twin.grasp_trial(m,d,(0.22,0.0),0.3,dict(dx=0,dy=0,dz=0,dyaw=0),render=R)
print("held",res["held"],"ik_err",round(res["ik_err"],4),"t_close",res["t_close"],"n",len(res["log"]["q"]))
f=res["log"]["frames"]; T=res["t_close"]; idx=[T-15,T,T+20,len(f["d415"])-1]
rows=[np.concatenate([f[c][i] for i in idx],1) for c in ["d415","d435"]]
Image.fromarray(np.concatenate(rows,0)).save("sim/test_grasp.png")
g=np.array(res["log"]["q"])[:,5]; print("gripper joint at close..end", g[T], g[T+20], g[-1])
