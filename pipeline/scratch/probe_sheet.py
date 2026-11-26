import sys; from pathlib import Path; sys.path.insert(0, str(Path.home()/"grip/pipeline"))
import grip_video as gv, pandas as pd, numpy as np
from PIL import Image
ANN=Path.home()/"grip/annotations"
lab=pd.read_csv(ANN/"labels_final.csv"); h=lab[(lab.source=="human")&lab.label.isin(["success","fail"])]
att=pd.read_csv(ANN/"alkatt_attempts.csv").set_index("attempt_id")
rows=[]
for lbl in ["success","fail"]:
    for aid in h[h.label==lbl].sample(3,random_state=1).attempt_id: rows.append((lbl,aid))
offs=[0,0.5,1.0,1.5,2.0]; tiles=[]
for lbl,aid in rows:
    a=att.loc[aid]; row=[]
    for cam in gv.CAMS:
        idx=[int(a.t_close+o*30) for o in offs]; idx=[min(i,int(a.ep_len)-1) for i in idx]
        fr=gv.frames(a.set,cam,int(a.episode_index),idx)
        row+= [Image.fromarray(fr[i]).resize((192,144)) for i in idx]
    tiles.append((lbl,aid,row))
W=192*15; H=144*len(tiles); sheet=Image.new("RGB",(W,H))
for r,(l,aid,row) in enumerate(tiles):
    for c,im in enumerate(row): sheet.paste(im,(c*192,r*144))
    print(r,l,aid)
sheet.save(Path.home()/"grip/results/vision_probe/sheet.png"); print(fr[idx[0]].shape)
