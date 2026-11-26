import sys, time; sys.path.insert(0,'sim')
import numpy as np, pandas as pd, twin
m,d=twin.build(); rng=np.random.default_rng(0); rows=[]; t0=time.time()
for i in range(200):
    xy,yaw=twin.sample_cube(rng); p=twin.sample_pert(rng); r=twin.grasp_trial(m,d,xy,yaw,p)
    rows.append(dict(i=i,x=xy[0],y=xy[1],yaw=yaw,**p,held=r["held"],ik_err=r["ik_err"]))
df=pd.DataFrame(rows); print("trials",len(df),"held rate",df.held.mean().round(2),"max ik err",df.ik_err.max().round(4),"s/trial",round((time.time()-t0)/len(df),2))
nom=(df[["dx","dy","dz"]].abs().max(axis=1)<0.007)&(df.dyaw.abs()<np.radians(10))
print("nominal held",df[nom].held.mean().round(2),"n",nom.sum(),"| perturbed held",df[~nom].held.mean().round(2))
df.to_csv("sim/batch.csv",index=False)
