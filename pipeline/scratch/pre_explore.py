import pandas as pd, numpy as np
b=pd.read_parquet('annotations/vision_boxes_pre.parquet'); b=b[(b['query']=='a white cube')&(b.score>=0.15)&~b.clamped].copy()
for c in ['x0','x1','y0','y1']: b[c]/=640
b['cx']=(b.x0+b.x1)/2; b['cy']=(b.y0+b.y1)/2
# distance from cube center to the finger-gap point where a held cube sits (0.555, 0.55)
b['dist']=np.hypot(b.cx-0.555,b.cy-0.55)
g=pd.read_csv('annotations/gold_v2.csv'); gold=g[g.gold_split=='dev'].set_index('attempt_id').label
for off in [-0.5,-0.25,0.0]:
    m=b[b.off>=off].groupby('attempt_id').dist.min().reindex(gold.index)
    print('min dist over [%.2f,0]'%off); print(pd.crosstab(gold,pd.cut(m.fillna(9),[0,.1,.15,.2,.25,.3,.4,10])))
