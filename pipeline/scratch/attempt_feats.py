import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
def boxes(f):
    b=pd.read_parquet(f); b=b[(b['query']=='a white cube')&(b.score>=0.10)&~b.clamped].copy()
    for c in ['x0','x1','y0','y1']: b[c]/=640
    b['cx']=(b.x0+b.x1)/2; b['cy']=(b.y0+b.y1)/2; b['w']=b.x1-b.x0
    b['dgap']=np.hypot(b.cx-0.555,b.cy-0.62); return b
pre=boxes('annotations/vision_boxes_pre.parquet'); post=boxes('annotations/vision_boxes.parquet')
pw=post[post.cam=='camera3']; ps=post[post.cam=='camera2']
a=pd.read_csv('annotations/alkatt_attempts.csv').sort_values(['set','episode_index','attempt_k'])
a['prev_gap']=((a.t_close-a.groupby(['set','episode_index']).t_close.shift(1))/30).fillna(30).clip(upper=30)
a['gap_s']=((a.groupby(['set','episode_index']).t_close.shift(-1)-a.t_close)/30).fillna(30).clip(upper=30)
a['tail_s']=(a.ep_len-a.t_close)/30
X=a.set_index('attempt_id')[['attempt_k','prev_gap','gap_s','tail_s']].astype(float)
X['pre_mind']=pre.groupby('attempt_id').dgap.min(); X['pre_nvis']=pre[pre.score>=.2].groupby('attempt_id').off.nunique()
X['pre_maxs']=pre.groupby('attempt_id').score.max(); X['pre_maxw']=pre.groupby('attempt_id').w.max()
X['pre_mind_last']=pre[pre.off>=-0.5].groupby('attempt_id').dgap.min()
X['post_mind0']=pw[pw.off<=0.5].groupby('attempt_id').dgap.min(); X['post_nvis']=pw[pw.score>=.2].groupby('attempt_id').off.nunique()
gr=pd.read_csv('annotations/gripper_rule.csv').set_index('attempt_id')[['g_close','g05','gmin','gap05']]
X=X.join(gr)
for c in ['pre_mind','pre_mind_last','post_mind0']: X[c]=X[c].fillna(1.5)
X=X.fillna(0)
X.to_csv('results/vision_probe/attempt_feats.csv')
g=pd.read_csv('annotations/gold_v2.csv'); dev=g[g.gold_split=='dev']
y=(dev.label!='exclude').astype(int).values; Xd=X.loc[dev.attempt_id]
for cols in [['pre_mind','pre_nvis','pre_maxs','pre_maxw','pre_mind_last'],list(X.columns)]:
    m=make_pipeline(StandardScaler(),LogisticRegression(C=0.5,max_iter=2000))
    p=cross_val_predict(m,Xd[cols],y,groups=dev.group,cv=GroupKFold(5),method='predict_proba')[:,1]
    print(len(cols),'feats  AUC %.3f  bacc@.5 %.3f'%(roc_auc_score(y,p),balanced_accuracy_score(y,p>.5)))
m.fit(Xd,y); print(pd.Series(m[-1].coef_[0],index=X.columns).round(2).sort_values().to_string())
