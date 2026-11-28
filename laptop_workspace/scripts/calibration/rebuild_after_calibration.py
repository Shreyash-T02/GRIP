"""Offline coordinate rebase and candidate planning; no robot/camera access."""
import argparse
from copy import deepcopy
import json
import numpy as np
from pose_sequence import ROOT,CAL,ARM,load_cfg,mapping_key,fingerprint,atomic_json,make_plan,PathChecks
from rest_transition import build_entry,validate_entry

def rebase(old,new,cfg):
    result=deepcopy(cfg);delta=[]
    for n in ARM:
        a,b=old[n],new[n]
        if a['id']!=b['id'] or a['drive_mode']!=b['drive_mode']:raise ValueError('Identity or direction changed')
        delta.append((a['homing_offset']-b['homing_offset']+(a['range_min']+a['range_max']-b['range_min']-b['range_max'])/2)*360/4095)
    result['jointmap']['offset_deg']=(np.array(cfg['jointmap']['offset_deg'])-np.array(cfg['jointmap']['sign'])*delta).tolist()
    a,b=old['gripper'],new['gripper']
    for name in ('gripper_closed','gripper_open'):
        old_raw=a['range_min']+cfg['jointmap'][name]*(a['range_max']-a['range_min'])/100
        new_raw=old_raw+a['homing_offset']-b['homing_offset']
        result['jointmap'][name]=(new_raw-b['range_min'])*100/(b['range_max']-b['range_min'])
    result['jointmap']['verified']=False
    return result,np.array(delta)

def main():
    p=argparse.ArgumentParser();p.add_argument('--calibration',type=__import__('pathlib').Path,required=True)
    p.add_argument('--snapshot',type=__import__('pathlib').Path,required=True);args=p.parse_args()
    old=json.loads(CAL.read_text());new=json.loads(args.calibration.read_text());oldcfg=load_cfg()
    oldplan=json.loads((ROOT/'config/calibration/pose_sequence_30.json').read_text())
    if oldplan['calibration_hash']!=fingerprint(old) or oldplan['mapping_hash']!=fingerprint(mapping_key(oldcfg)):
        raise ValueError('Source calibration/mapping no longer matches the old plan')
    snapshot=json.loads(args.snapshot.read_text())
    if __import__('pathlib').Path(snapshot['calibration_source']).resolve()!=args.calibration.resolve():raise ValueError('Snapshot calibration mismatch')
    cfg,delta=rebase(old,new,oldcfg);out=args.calibration.parent/'rebuilt';out.mkdir(exist_ok=True)
    atomic_json(out/'cell.json',cfg)
    atomic_json(out/'rebase_evidence.json',dict(old_calibration_hash=fingerprint(old),new_calibration_hash=fingerprint(new),
        normalization_shift_deg=delta.tolist(),mapping_hash=fingerprint(mapping_key(cfg)),
        note='Algebraic preservation of prior provisional physical mapping, not new visual validation.'))
    # Preserve old physical target where possible; new measured limits win.
    home=np.array(oldplan['home_degrees'])+delta
    for j,n in enumerate(ARM):
        c=new[n];mid=(c['range_min']+c['range_max'])/2
        home[j]=np.clip(home[j],(c['range_min']+64-mid)*360/4095,(c['range_max']-64-mid)*360/4095)
    candidate=deepcopy(snapshot)
    for n,v in zip(ARM,home):candidate['normalized_positions'][n]=float(v)
    candidate['note']='Synthetic planning seed transformed from prior raised reference; not a live robot reading.'
    atomic_json(out/'planning_seed.json',candidate)
    plan=make_plan(out/'planning_seed.json',cfg,new,30,cap_at_start=True)
    errors=[]
    for clearance in range(4):
        try:entry=build_entry(snapshot,plan,cfg,new,clearance);break
        except ValueError as e:errors.append(str(e));print(f'Route candidate {clearance}: {e}',flush=True)
    else:
        atomic_json(out/'planning_failure.json',dict(errors=errors,plan=plan));raise ValueError('No checked rest route found')
    entry['source_snapshot']=str(args.snapshot.resolve());validate_entry(entry,plan,cfg,new,False)
    plan.update(entry_from_rest=entry,calibration_source=str(args.calibration.resolve()),config_source=str((out/'cell.json').resolve()),
                reviewed=False,visibility_verified=False)
    atomic_json(out/'pose_sequence_30.json',plan)
    atomic_json(out/'rest_pose.json',{**snapshot,'calibration_hash':fingerprint(new),'mapping_hash':fingerprint(mapping_key(cfg)),'automatic_return_allowed':False})
    print(json.dumps(dict(folder=str(out.resolve()),poses=30,entry_steps=len(entry['waypoints_degrees'])-1,
        rest_in_range=True,legacy_elbow_correction=entry['startup_elbow_goal_raw'],home_degrees=home.tolist(),
        model_tip_height_cm=[min(x[2] for x in plan['tip_positions_m'])*100,max(x[2] for x in plan['tip_positions_m'])*100]),indent=2))

if __name__=='__main__':main()
