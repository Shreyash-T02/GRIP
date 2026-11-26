import sys, glob; from pathlib import Path; sys.path.insert(0,str(Path.home()/'grip/pipeline'))
import grip_video as gv, pandas as pd, numpy as np
pd.set_option('display.width',250)
a=pd.read_csv('annotations/alkatt_attempts.csv').set_index('attempt_id')
g=pd.read_csv('annotations/gold_v2.csv'); gold=g[g.gold_split=='dev'].set_index('attempt_id').label
rows={}
for s in a.set.unique():
    d=pd.concat([pd.read_parquet(f,columns=['episode_index','frame_index','observation.state']) for f in sorted(glob.glob(str(Path.home()/'grip/datasets'/gv.DIRS[s]/'data/chunk-*/*.parquet')))])
    eps={e:np.stack(x.sort_values('frame_index')['observation.state'].values) for e,x in d.groupby('episode_index')}
    for aid in gold.index:
        r=a.loc[aid]
        if r.set!=s: continue
        st=eps[r.episode_index]; tc=int(r.t_close); p=st[max(0,tc-15):tc+1]
        rows[aid]=dict(**{f'j{j}':st[tc,j] for j in range(5)}, speed=np.abs(np.diff(st[max(0,tc-30):tc+1,:5],axis=0)).sum(1).mean())
X=pd.DataFrame(rows).T; X['label']=gold
print(X.groupby('label').describe().T.loc[(slice(None),['25%','50%','75%']),:].round(1).to_string())
