"""One supported wrist-bend move; bounded temporary integral, no return motion."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
import time
import numpy as np
from pose_sequence import ROOT,ARM,Hardware,load_cfg,atomic_json,fingerprint,mapping_key
from rest_transition import RestLiftChecks
from test_elbow_rest_drive import restore

JOINT='wrist_flex'
TRIAL={'Integral_Limit':32,'I_Coefficient':1,'Torque_Limit':200,'Acceleration':1,'Goal_Velocity':50}
FOLDER=ROOT/'config/calibration/verified_20261128T031737Z'

def checked_target(q,cfg,cal,plan,gripper,index=3,delta=-4):
    if np.max(np.abs(q-plan['entry_from_rest']['rest_degrees']))>5:raise ValueError('Pose changed more than 5 degrees; review needed')
    local=deepcopy(plan);local['gripper_reference']=gripper
    checks=RestLiftChecks(cfg,cal,local,q)
    target=q.copy();target[index]+=delta
    checks.path(q,target)
    return checks,target

def main(joint='wrist_flex',index=3,delta=-4,integral_limit=32,torque_cap=200,baseline_torque=500,snapshot=None):
    JOINT=joint
    TRIAL={'Integral_Limit':integral_limit,'I_Coefficient':1,'Torque_Limit':torque_cap,'Acceleration':1,'Goal_Velocity':50}
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
    cfg=load_cfg(FOLDER/'rebuilt/cell.json');cal=json.loads((FOLDER/'grip_so101_follower.json').read_text())
    plan=json.loads((FOLDER/'rebuilt/pose_sequence_30.json').read_text())
    if plan['calibration_hash']!=fingerprint(cal) or plan['mapping_hash']!=fingerprint(mapping_key(cfg)):raise ValueError('Stale plan')
    seed=np.array(plan['entry_from_rest']['rest_degrees']);grip_seed=plan['gripper_reference']
    if snapshot:
        report=json.loads(snapshot.read_text());seed=np.array([report['normalized_positions'][n] for n in ARM]);grip_seed=report['normalized_positions']['gripper']
    checked_target(seed,cfg,cal,plan,grip_seed,index,delta)
    if not a.execute:print(f'Offline {joint} path passed; no hardware accessed. Trial: I=1, integral limit={integral_limit}, torque cap={torque_cap/10}%, {delta} degrees.');return
    run=ROOT/'data/calibration'/((('wrist_integral_' if joint=='wrist_flex' else 'wrist_roll_integral_'))+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    run.mkdir(parents=True);result=dict(passed=False,trial=TRIAL,samples=[],calibration_hash=fingerprint(cal))
    hw=Hardware(cfg,cal,None);bus=hw.bus;modified=False;original={}
    try:
        q=hw.connect()
        grip=bus.read('Present_Position','gripper')
        checks,target=checked_target(q,cfg,cal,plan,grip,index,delta);hw.checks=checks;hw.health()
        bus.model_ctrl_table=deepcopy(bus.model_ctrl_table)
        bus.model_ctrl_table['sts3215']['Integral_Limit']=(25,1)
        bus.model_ctrl_table['sts3215']['Minimum_Startup_Force']=(24,1)
        # Restore tuning/profile settings, never replay a stale position target.
        original={r:bus.read(r,JOINT,normalize=False) for r in (*TRIAL,'Lock')}
        result['previous_goal_raw']=bus.read('Goal_Position',JOINT,normalize=False)
        baseline={r:bus.read(r,JOINT,normalize=False) for r in ('P_Coefficient','D_Coefficient','Minimum_Startup_Force')}
        if original['I_Coefficient']!=0 or original['Integral_Limit']!=0 or original['Torque_Limit']!=baseline_torque:
            raise RuntimeError('Unexpected baseline tuning')
        if baseline!={'P_Coefficient':16,'D_Coefficient':32,'Minimum_Startup_Force':0}:raise RuntimeError('Baseline gains changed')
        start_raw=bus.read('Present_Position',JOINT,normalize=False);target_raw=start_raw+round(delta*4095/360)
        c=cal[JOINT];target[index]=(target_raw-(c['range_min']+c['range_max'])/2)*360/4095
        checks.path(q,target)
        result.update(original=original,baseline=baseline,start_degrees=q.tolist(),target_degrees=target.tolist(),start_raw=start_raw,target_raw=target_raw)
        atomic_json(run/'result.json',result)
        modified=True
        bus.write('Lock',JOINT,1,normalize=False)
        if bus.read('Lock',JOINT,normalize=False)!=1:raise RuntimeError('Failed to lock EEPROM')
        for r,v in TRIAL.items():
            bus.write(r,JOINT,v,normalize=False)
            if bus.read(r,JOINT,normalize=False)!=v:raise RuntimeError(f'{r} readback mismatch')
        bus.write('Goal_Position',JOINT,start_raw,normalize=False)
        bus.write('Torque_Enable',JOINT,1,normalize=False)
        print(f'{JOINT} hold check, then {delta} degrees. Keep gripper supported.',flush=True)
        def sample(goal):
            current=hw.read()
            s={r:bus.read(r,JOINT,normalize=False) for r in ('Present_Position','Goal_Position','Present_Current','Present_Load','Present_Voltage','Status','Torque_Enable')}
            s.update(time=time.time(),all_arm_degrees=current.tolist());result['samples'].append(s)
            if not 65<=s['Present_Voltage']<=78 or s['Status']!=0:raise RuntimeError('Recorded voltage/status outside diagnostic bounds')
            hw.health()
            if s['Torque_Enable']!=1 or s['Goal_Position']!=goal:raise RuntimeError('Torque/goal changed')
            if abs(s['Present_Current'])>(40 if index==4 else 75) or abs(s['Present_Load'])>torque_cap+10:raise RuntimeError('Diagnostic current/drive bound exceeded')
            if np.max(np.abs((current-q)[[k for k in range(5) if k!=index]]))>.5:raise RuntimeError('Another supported joint drifted')
            lower=min(q[index],target[index])-(.3 if delta>0 else .5)
            upper=max(q[index],target[index])+(.5 if delta>0 else .3)
            if current[index]<lower or current[index]>upper:raise RuntimeError('Wrist left diagnostic envelope')
            torque=bus.sync_read('Torque_Enable',normalize=False)
            if any(v for n,v in torque.items() if n!=JOINT):raise RuntimeError('Another motor is enabled')
            return current
        for _ in range(5):
            if abs(sample(start_raw)[index]-q[index])>.3:raise RuntimeError('Unexpected movement while holding')
            time.sleep(.1)
        bus.write('Goal_Position',JOINT,target_raw,normalize=False)
        deadline=time.monotonic()+6;settled=[]
        while time.monotonic()<deadline:
            current=sample(target_raw)
            if abs(current[index]-target[index])<.3:settled.append(float(current[index]))
            else:settled=[]
            if len(settled)>=10:
                result.update(passed=True,settled_span_degrees=max(settled)-min(settled));break
            time.sleep(.1)
        result['final_error_degrees']=float(target[index]-current[index])
        if not result['passed']:result['error']='Did not hold within 0.3 degrees for ten samples'
    except BaseException as e:result['error']=str(e)
    finally:
        try:
            if modified:
                restore(bus,original,joint=JOINT)
                result['settings_restored']=all(bus.read(r,JOINT,normalize=False)==v for r,v in original.items())
                result['baseline_unchanged']=all(bus.read(r,JOINT,normalize=False)==v for r,v in baseline.items())
        except BaseException as e:result['cleanup_error']=str(e)
        finally:
            if bus.is_connected:
                try:
                    if modified:bus.write('Torque_Enable',JOINT,0,normalize=False)
                    result['torque_off']=not any(bus.sync_read('Torque_Enable',normalize=False).values())
                    if not result['torque_off']:result['cleanup_error']='Torque off not confirmed; switch off power'
                finally:bus.disconnect(disable_torque=False)
            atomic_json(run/'result.json',result)
            print(json.dumps(dict(run=str(run),**{k:v for k,v in result.items() if k!='samples'}),indent=2),flush=True)

if __name__=='__main__':main()
