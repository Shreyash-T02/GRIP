import pandas as pd, numpy as np
pd.set_option('display.width',250)
b=pd.read_parquet('annotations/vision_boxes_pre.parquet'); b=b[(b['query']=='a white cube')&(b.score>=0.15)&~b.clamped].copy()
for c in ['x0','x1','y0','y1']: b[c]/=640
b['cx']=(b.x0+b.x1)/2; b['cy']=(b.y0+b.y1)/2; b['dist']=np.hypot(b.cx-0.555,b.cy-0.55)
g=pd.read_csv('annotations/gold_v2.csv'); gold=g[g.gold_split=='dev'].set_index('attempt_id').label
m=b.groupby('attempt_id').dist.min().reindex(gold.index)
print(pd.crosstab(gold,pd.cut(m.fillna(9),[0,.1,.2,.3,.4,.5,1,10]),dropna=False))
nvis=b.groupby('attempt_id').off.nunique().reindex(gold.index).fillna(0)
print(pd.crosstab(gold,nvis))
