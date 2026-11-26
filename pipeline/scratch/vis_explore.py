import pandas as pd, numpy as np
b=pd.read_parquet('annotations/vision_boxes.parquet')
g=pd.read_csv('annotations/gold_v2.csv'); dev=g[g.gold_split=='dev'].set_index('attempt_id').label
w=b[(b.cam=='camera3')&b.attempt_id.isin(dev.index)].copy()
for c in ['x0','x1','y0','y1']: w[c]/=640
w['cx']=(w.x0+w.x1)/2; w['cy']=(w.y0+w.y1)/2; w['w']=w.x1-w.x0; w['h']=w.y1-w.y0
cube=w[w['query']=='a white cube']; bowl=w[w['query']=='a white bowl']
cb=cube.sort_values('score').groupby(['attempt_id','off']).tail(1)
cb['label']=cb.attempt_id.map(dev)
s=cb[(cb.label=='success')&(cb.off.between(0.25,1.5))]
print('SUCCESS held cube quantiles'); print(s[['cx','cy','w','h','y1','score']].quantile([.05,.25,.5,.75,.95]).round(2))
bb=bowl[bowl.off==0].sort_values('score').groupby('attempt_id').tail(1); bb['label']=bb.attempt_id.map(dev)
bb['area']=bb.w*bb.h
print('bowl at t_close (wrist), top box by label'); print(bb.groupby('label')[['score','area','cy']].describe().round(2).T)
