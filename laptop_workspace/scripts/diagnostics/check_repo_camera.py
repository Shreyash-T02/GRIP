import sys, json
from pathlib import Path
import cv2
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'repos/grip/hardware'))
from grip_live.io_real import RSCamera
cam=RSCamera('916512061966',depth=True)
try:
 rgb,depth=cam.read()
 assert rgb.shape==(480,640,3)
 assert depth.shape==(480,640)
 out=root/'data/captures'
 cv2.imwrite(str(out/'d415_lr061_check.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
 print(json.dumps({'serial':cam.serial,'rgb_shape':list(rgb.shape),'depth_shape':list(depth.shape),'valid_depth_pixels':int((depth>0).sum())}))
finally:cam.close()
