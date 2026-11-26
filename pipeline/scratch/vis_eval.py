import pandas as pd, numpy as np, sys
b=pd.read_parquet('annotations/vision_boxes.parquet')
g=pd.read_csv('annotations/gold_v2.csv'); split=sys.argv[1] if len(sys.argv)>1 else 'dev'
gold=g[g.gold_split==split].set_index('attempt_id').label
w=b[(b.cam=='camera3')&(b['query']=='a white cube')&(b.score>=0.15)].copy()
for c in ['x0','x1','y0','y1']: w[c]/=640
w['cx']=(w.x0+w.x1)/2; w['w']=w.x1-w.x0
w['inhand']=w.cx.between(.50,.61)&w.y1.between(.58,.78)&w.w.between(.15,.30)
offs=np.round(np.arange(0,4.0001,.25),2)
F=w.groupby(['attempt_id','off']).inhand.any().unstack().reindex(columns=offs).fillna(False).astype(bool)
F=F.reindex(gold.index,fill_value=False)
def longest(r):
    m=c=0
    for v in r: c=c+1 if v else 0; m=max(m,c)
    return m
L=F.apply(longest,axis=1); N=F.sum(1)
print(pd.crosstab(gold,L.clip(upper=8)))
gr=pd.read_csv('annotations/gripper_rule.csv').set_index('attempt_id').rule
for lab,cond in [('fail',L>=5),('success',L<5)]:
    ids=gold[(gold==lab)&cond].index
    print(lab,'mismatch:',[(i,int(L[i]),gr.get(i)) for i in ids])
