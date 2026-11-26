import sys; sys.path.insert(0,'sim')
import numpy as np, twin
m,d=twin.build()
def run(**k):
    p=dict(dx=0,dy=0,dz=0,dyaw=0); p.update(k); return int(twin.grasp_trial(m,d,(0.22,0.0),0.0,p)["held"])
for xy,yaw in [((0.22,0),0),((0.25,0.08),0.7),((0.18,-0.1),-0.4)]:
    print("cube",xy,yaw, twin.grasp_trial(m,d,xy,yaw,dict(dx=0,dy=0,dz=0,dyaw=0))["held"])
print("dx  ",[(v,run(dx=v)) for v in np.round(np.arange(-0.03,0.031,0.005),3)])
print("dy  ",[(v,run(dy=v)) for v in np.round(np.arange(-0.03,0.031,0.005),3)])
print("dz  ",[(v,run(dz=v)) for v in np.round(np.arange(-0.01,0.021,0.0025),4)])
print("dyaw",[(v,run(dyaw=np.radians(v))) for v in range(-45,46,10)])
