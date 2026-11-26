import sys; from pathlib import Path; sys.path.insert(0, str(Path.home()/"grip/pipeline"))
import grip_video as gv, pandas as pd
from PIL import Image, ImageDraw
ids=sys.argv[2].split(","); att=pd.read_csv(Path.home()/"grip/annotations/alkatt_attempts.csv").set_index("attempt_id")
offs=[float(x) for x in (sys.argv[3] if len(sys.argv)>3 else "-0.5,0,0.5,1.0,1.5,2.0,3.0").split(",")]; W,H=160,120; sheet=Image.new("RGB",(W*len(offs)*2,H*len(ids)))
for r,aid in enumerate(ids):
    a=att.loc[aid]; idx=[max(0,min(int(a.t_close+o*30),int(a.ep_len)-1)) for o in offs]
    for k,cam in enumerate(["camera3","camera2"]):
        fr=gv.frames(a.set,cam,int(a.episode_index),idx)
        for c,i in enumerate(idx): sheet.paste(Image.fromarray(fr[i]).resize((W,H)),((k*len(offs)+c)*W,r*H))
    ImageDraw.Draw(sheet).text((2,r*H+2),aid,fill=(255,0,0))
sheet.save(sys.argv[1])
