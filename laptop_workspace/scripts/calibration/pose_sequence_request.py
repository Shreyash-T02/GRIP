"""Request one capture from the already-running positioning process. No device access."""
import argparse
import json
from pathlib import Path
import time
import uuid

def request_capture(run):
    state=json.loads((run/'status.json').read_text())
    if time.time()-state['heartbeat']>5:raise RuntimeError('Positioning process heartbeat is stale')
    if state['state']!='holding':raise RuntimeError('Arm is not holding a pose')
    if state['accepted']:raise RuntimeError('Pose already accepted; operator may advance')
    request={'action':'capture','pose_number':state['pose_number'],'session_id':state['session_id']}
    path=run/'requests'/(uuid.uuid4().hex+'.json');tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(request));tmp.replace(path)
    return request

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);a=p.parse_args()
    print(json.dumps(request_capture(a.session),indent=2))
