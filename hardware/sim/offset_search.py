import sys; sys.path.insert(0,'sim')
import numpy as np, twin
m,d=twin.build()
out=[]
for ox in np.arange(-0.035,0.036,0.01):
  row=[]
  for oy in [-0.01,0,0.01]:
    for h in [0.010,0.020,0.030]:
      r=twin.grasp_trial(m,d,(0.22,0.0),0.0,dict(dx=ox,dy=oy,dz=h-twin.CUBE/2,dyaw=0))
      row.append((round(oy,3),h,int(r["held"]),round(r["log"]["cube_z"][-1],3)))
  print(round(ox,3),[x for x in row if x[2]] or "none", max(x[3] for x in row))
