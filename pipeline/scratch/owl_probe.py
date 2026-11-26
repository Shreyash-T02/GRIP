import sys, json, time; from pathlib import Path; sys.path.insert(0, str(Path.home()/"grip/pipeline"))
import grip_video as gv, pandas as pd, numpy as np, torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection
ANN=Path.home()/"grip/annotations"; OUT=Path.home()/"grip/results/vision_probe"
lab=pd.read_csv(ANN/"labels_final.csv"); h=lab[(lab.source=="human")&lab.label.isin(["success","fail"])]
att=pd.read_csv(ANN/"alkatt_attempts.csv").set_index("attempt_id")
M="google/owlv2-base-patch16-ensemble"
proc=Owlv2Processor.from_pretrained(M); model=Owlv2ForObjectDetection.from_pretrained(M).cuda().eval().half()
Q=[["a white cube","a white bowl"]]; offs=[0.0,0.5,1.0,1.5,2.0]; res=[]; t=time.time()
for aid,lbl in zip(h.attempt_id,h.label):
    a=att.loc[aid]; idx=[min(int(a.t_close+o*30),int(a.ep_len)-1) for o in offs]
    for cam in ["camera3","camera2"]:
        fr=gv.frames(a.set,cam,int(a.episode_index),idx)
        ims=[fr[i] for i in idx]
        inp=proc(text=Q*len(ims),images=ims,return_tensors="pt").to("cuda")
        inp["pixel_values"]=inp["pixel_values"].half()
        with torch.no_grad(): o=model(**inp)
        # owlv2 pads to square: target size = max side
        S=max(ims[0].shape[:2]); r=proc.post_process_grounded_object_detection(o,threshold=0.05,target_sizes=[(S,S)]*len(ims))
        for off,rr in zip(offs,r):
            for s,l,b in zip(rr["scores"].tolist(),rr["labels"].tolist(),rr["boxes"].tolist()):
                res.append(dict(attempt_id=aid,label=lbl,cam=cam,off=off,q=l,score=s,x0=b[0],y0=b[1],x1=b[2],y1=b[3]))
pd.DataFrame(res).to_csv(OUT/"owl_boxes.csv",index=False); print("done",len(h),"attempts",time.time()-t,"s")
