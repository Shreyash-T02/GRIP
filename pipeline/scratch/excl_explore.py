import pandas as pd, numpy as np
b=pd.read_parquet('annotations/vision_boxes.parquet')
g=pd.read_csv('annotations/gold_v2.csv'); gold=g[g.gold_split=='dev'].set_index('attempt_id').label
a=pd.read_csv('annotations/alkatt_attempts.csv').sort_values(['set','episode_index','attempt_k'])
a['prev_gap']=(a.t_close-a.groupby(['set','episode_index']).t_close.shift(1))/30
a['nprev']=a.attempt_k
lf=pd.read_csv('annotations/labels_final.csv').set_index('attempt_id')
a['prev_id']=a.groupby(['set','episode_index']).attempt_id.shift(1)
a=a.set_index('attempt_id')
w=b[(b['query']=='a white cube')].copy()
for c in ['x0','x1','y0','y1']: w[c]/=640
w['cx']=(w.x0+w.x1)/2; w['cy']=(w.y0+w.y1)/2; w['w']=w.x1-w.x0
t0=w[(w.off==0)&(w.cam=='camera3')].sort_values('score').groupby('attempt_id').tail(1).set_index('attempt_id')
d=pd.DataFrame({'label':gold})
d['prev_gap']=a.prev_gap.reindex(d.index); d['k']=a.attempt_k.reindex(d.index)
d['cube_s0']=t0.score.reindex(d.index).fillna(0); d['cube_w0']=t0.w.reindex(d.index).fillna(0)
d['cube_dx0']=(t0.cx-0.555).abs().reindex(d.index)
gr=pd.read_csv('annotations/gripper_rule.csv').set_index('attempt_id'); d['g_close']=gr.g_close.reindex(d.index); d['gmin']=gr.gmin.reindex(d.index)
d['prev_gold']=a.prev_id.reindex(d.index).map(lf.label)
pd.set_option('display.width',200)
print(d.groupby('label')[['prev_gap','k','cube_s0','cube_w0','cube_dx0','g_close']].describe().T.loc[(slice(None),['count','25%','50%','75%']),:].round(2))
print(pd.crosstab(d.label,d.prev_gold.fillna('none')))
