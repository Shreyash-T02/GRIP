"""Isolated <=1.2 degree elbow recovery, temporary 6.4% minimum drive.
Default is offline. Only --execute accesses hardware. Never continues the lift.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import time
import numpy as np
from pose_sequence import ROOT, CAL, ARM, Hardware, load_cfg, atomic_json
from rest_transition import validate_entry

JOINT='elbow_flex'
TRIAL={'Minimum_Startup_Force':64,'Torque_Limit':100,'Acceleration':1,'Goal_Velocity':50}

def restore(bus,original,joint=JOINT):
    errors=[]
    try:
        # The library disable_torque also unlocks EEPROM. Keep the lock closed
        # until temporary EPROM values have been restored in volatile memory.
        bus.write('Torque_Enable',joint,0,normalize=False)
        if bus.read('Torque_Enable',joint,normalize=False)!=0:raise RuntimeError('Torque still on')
    except Exception as e:
        # Do not restore a larger torque limit while torque-off is unconfirmed.
        raise RuntimeError('Cannot confirm torque off; switch off arm power') from e
    for r,v in original.items():
        if r=='Lock':continue
        try:
            if bus.read(r,joint,normalize=False)!=v:bus.write(r,joint,v,normalize=False)
            if bus.read(r,joint,normalize=False)!=v:raise RuntimeError('readback mismatch')
        except Exception as e:errors.append(f'{r}: {e}')
    if errors:raise RuntimeError('Restoration failed: '+'; '.join(errors))
    if 'Lock' in original:
        bus.write('Lock',joint,original['Lock'],normalize=False)
        if bus.read('Lock',joint,normalize=False)!=original['Lock']:raise RuntimeError('Lock restoration failed')
    # Some restoration writes may alter torque state. Final off must follow
    # every register write, not just precede restoration.
    bus.write('Torque_Enable',joint,0,normalize=False)
    for _ in range(3):
        if bus.read('Torque_Enable',joint,normalize=False)!=0:raise RuntimeError('Final torque off verification failed')
        time.sleep(.05)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
    cfg=load_cfg();cal=json.loads(CAL.read_text())
    plan=json.loads((ROOT/'config/calibration/pose_sequence_30.json').read_text());entry=plan['entry_from_rest']
    checks=validate_entry(entry,plan,cfg,cal,require_review=False)
    print('Elbow only: same inward recovery; minimum drive 64, torque cap 100, five seconds maximum.',flush=True)
    if not a.execute:print('Offline route validation passed; no devices accessed.');return
    run=ROOT/'data/calibration'/('elbow_drive_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    run.mkdir(parents=True);report=dict(trial=TRIAL,samples=[],passed=False)
    hw=Hardware(cfg,cal,checks);bus=hw.bus;original={};modified=False
    try:
        current=hw.connect()
        bus.model_ctrl_table=deepcopy(bus.model_ctrl_table)
        bus.model_ctrl_table['sts3215']['Minimum_Startup_Force']=(24,1)
        bus.model_ctrl_table['sts3215']['Integral_Limit']=(25,1)
        if np.max(np.abs(current-entry['rest_degrees']))>1:raise RuntimeError('Rest changed; no motion')
        c=cal[JOINT];target_raw=entry['startup_elbow_goal_raw'];start_raw=bus.read('Present_Position',JOINT,normalize=False)
        if not target_raw<=start_raw<=c['range_max']+12:raise RuntimeError('Outside bounded recovery')
        target=current.copy();target[2]=(target_raw-(c['range_min']+c['range_max'])/2)*360/4095
        if abs(target[2]-current[2])>1.2:raise RuntimeError('Recovery exceeds 1.2 degrees')
        checks.path(current,target);hw.health()
        original={r:bus.read(r,JOINT,normalize=False) for r in (*TRIAL,'Goal_Position','Lock')}
        integral=bus.read('Integral_Limit',JOINT,normalize=False)
        if original['Minimum_Startup_Force']!=0 or original['Torque_Limit']!=1000:
            raise RuntimeError('Baseline drive settings changed')
        report.update(original=original,integral_before=integral,start_raw=start_raw,target_raw=target_raw)
        atomic_json(run/'result.json',report)
        modified=True
        bus.write('Lock',JOINT,1,normalize=False)
        if bus.read('Lock',JOINT,normalize=False)!=1:raise RuntimeError('Could not lock EEPROM')
        for r,v in TRIAL.items():
            bus.write(r,JOINT,v,normalize=False)
            if bus.read(r,JOINT,normalize=False)!=v:raise RuntimeError(f'{r} did not apply')
        if bus.read('Integral_Limit',JOINT,normalize=False)!=integral:raise RuntimeError('Adjacent register changed')
        bus.write('Goal_Position',JOINT,target_raw,normalize=False)
        print('Enabling only elbow for the small inward correction now.',flush=True)
        bus.write('Torque_Enable',JOINT,1,normalize=False);deadline=time.monotonic()+5;settled=0
        while time.monotonic()<deadline:
            q=hw.read()
            s={r:bus.read(r,JOINT,normalize=False) for r in ('Present_Position','Goal_Position','Present_Current','Present_Load','Present_Voltage','Torque_Enable','Status')}
            s.update(time=time.time(),position_degrees=float(q[2]));report['samples'].append(s)
            s['all_arm_degrees']=q.tolist()
            hw.health()
            if s['Torque_Enable']!=1 or s['Goal_Position']!=target_raw:raise RuntimeError('Torque/target changed')
            if abs(s['Present_Current'])>50:raise RuntimeError('Diagnostic current bound exceeded')
            if abs(s['Present_Load'])>110:raise RuntimeError('Diagnostic drive bound exceeded')
            if np.max(np.abs((q-current)[[0,1,3,4]]))>.5:raise RuntimeError('Another supported joint moved')
            if q[2]<target[2]-.5 or q[2]>current[2]+.3:raise RuntimeError('Elbow left diagnostic envelope')
            if any(bus.read('Torque_Enable',n,normalize=False)!=0 for n in ARM if n!=JOINT):raise RuntimeError('Another joint powered')
            settled=settled+1 if abs(q[2]-target[2])<.3 else 0
            if settled>=4:report['passed']=True;break
            time.sleep(.1)
        if not report['passed']:report['error']='Elbow did not settle within 0.3 degrees in five seconds'
    except BaseException as e:report['error']=str(e)
    finally:
        try:
            if bus.is_connected:
                if modified:
                    restore(bus,original)
                    report['settings_restored']=True
                    report['integral_unchanged']=bus.read('Integral_Limit',JOINT,normalize=False)==integral
                    if not report['integral_unchanged']:raise RuntimeError('Adjacent register mismatch')
                report['torque_off']=not any(bus.sync_read('Torque_Enable',normalize=False).values())
        except BaseException as e:report['cleanup_error']=str(e)
        finally:
            if bus.is_connected:
                try:
                    bus.write('Torque_Enable',JOINT,0,normalize=False)
                    report['torque_off']=not any(bus.sync_read('Torque_Enable',normalize=False).values())
                    if not report['torque_off']:report['cleanup_error']='Final torque off not confirmed; switch off power'
                except BaseException as e:report['final_off_error']=str(e)
            if bus.is_connected:bus.disconnect(disable_torque=False)
            atomic_json(run/'result.json',report)
            print(json.dumps({'run':str(run),**{k:v for k,v in report.items() if k!='samples'}},indent=2),flush=True)

if __name__=='__main__':main()
