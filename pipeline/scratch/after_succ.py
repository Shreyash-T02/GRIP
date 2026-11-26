import pandas as pd, numpy as np
b=pd.read_parquet('annotations/vision_boxes.parquet')
w=b[(b.cam=='camera3')&(b['query']=='a white cube')&(b.score>=0.15)].copy()
for c in ['x0','x1','y0','y1']: w[c]/=640
w['cx']=(w.x0+w.x1)/2; w['w']=w.x1-w.x0
w['inhand']=w.cx.between(.50,.61)&w.y1.between(.58,.78)&w.w.between(.15,.30)
offs=np.round(np.arange(0,4.0001,.25),2)
a=pd.read_csv('annotations/alkatt_attempts.csv').sort_values(['set','episode_index','attempt_k'])
F=w.groupby(['attempt_id','off']).inhand.any().unstack().reindex(index=a.attempt_id,columns=offs).fillna(False).astype(bool)
def longest(r):
    m=c=0
    for v in r: c=c+1 if v else 0; m=max(m,c)
    return m
a['run']=a.attempt_id.map(F.apply(longest,axis=1)); a['vsucc']=a.run>=5
a['after_succ']=a.groupby(['set','episode_index']).vsucc.transform(lambda s:s.shift(1,fill_value=False).cummax())
g=pd.read_csv('annotations/gold_v2.csv'); d=g.merge(a,on=['attempt_id','set'])
for sp in ['dev']:
    x=d[d.gold_split==sp]; print(pd.crosstab(x.label,x.after_succ))
print('all attempts after a success:',a.after_succ.sum(),'| vision success',a.vsucc.sum(),'of',len(a))
print(a.groupby('set').vsucc.mean().round(2))
