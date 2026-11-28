"""Diagnostic single-target profile; no motion unless --execute is passed.
Uses STS3215 SRAM speed/acceleration controls. Restores both afterward.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import time
from pathlib import Path
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus as SerialMotorsBus
p=argparse.ArgumentParser()
p.add_argument('--execute',action='store_true')
p.add_argument('--joint', choices=['shoulder_lift','shoulder_pan','elbow_flex','wrist_flex','wrist_roll','gripper'], default='shoulder_lift')
p.add_argument('--require-midrange', action='store_true')
p.add_argument('--startup-force', type=int, choices=range(0,17), default=None)
p.add_argument('--position-p', type=int, choices=[16,24], default=None)
p.add_argument('--integral-trial', action='store_true')
p.add_argument('--degrees', type=int, choices=[3,10,45], default=3)
a=p.parse_args()
if a.degrees==10 and (a.joint != 'shoulder_lift' or not a.require_midrange or a.integral_trial or a.position_p is not None or a.startup_force is not None):
    p.error('10 degree check requires a midrange shoulder without tuning changes')
if a.degrees==45 and (a.joint not in ('wrist_roll','wrist_flex') or a.integral_trial or a.position_p is not None or a.startup_force is not None):
    p.error('45 degree direction check is wrist-only, without tuning changes')
if a.integral_trial and (a.joint != 'wrist_flex' or a.position_p is not None or a.startup_force is not None):
    p.error('Integral trial is wrist-only and must not be combined with other tuning changes')
if a.position_p is not None and a.joint != 'wrist_flex':
    p.error('Position-gain diagnostic is restricted to wrist bend')
if a.startup_force is not None and a.joint not in ('elbow_flex', 'wrist_flex'):
    p.error('Starting-force trial is restricted to elbow and wrist bend')
if not a.execute:
    print(f'Prepared {a.joint} {a.degrees} degree out-and-back profile; speed 50 ticks/s, acceleration 1. No hardware accessed.')
    raise SystemExit(0)
root=Path(__file__).resolve().parents[2]
cal=json.loads((root/'config/calibration/grip_so101_follower.json').read_text())
hardware=json.loads((root/'config/hardware.json').read_text(encoding='utf-8-sig'))
bus=SerialMotorsBus(port=hardware['port'], motors={n:Motor(c['id'],'sts3215',MotorNormMode.DEGREES) for n,c in cal.items()},calibration={n:MotorCalibration(**c) for n,c in cal.items()})
# The vendor table defines address 24 as ONE byte; LeRobot 0.6.1 lists two.
# Correct only this instance so a write cannot overwrite integral limit at 25.
bus.model_ctrl_table = deepcopy(bus.model_ctrl_table)
bus.model_ctrl_table['sts3215']['Minimum_Startup_Force'] = (24, 1)
# Vendor ST servo table: address 25 is a one-byte integral accumulator limit.
bus.model_ctrl_table['sts3215']['Integral_Limit'] = (25, 1)
joint=a.joint
report={'joint':joint,'passed':False,'samples':[]}
original={}
try:
    bus.connect()
    assert bus.is_calibrated, 'Calibration mismatch'
    assert not any(bus.sync_read('Torque_Enable',normalize=False).values()), 'Expected supported arm with all motors off'
    assert bus.read('Operating_Mode',joint,normalize=False)==0, 'Expected position mode'
    assert bus.read('Phase',joint,normalize=False)&4, 'Speed unit differs from tested configuration'
    # The multiplier applies when Acceleration=0; this test explicitly uses 1.
    assert bus.read('Status',joint,normalize=False)==0, 'Motor reports a fault'
    start=int(bus.read('Present_Position',joint,normalize=False))
    c=cal[joint]
    assert c['range_min']<=start<=c['range_max'], 'Start outside calibration'
    if a.require_midrange:
        fraction=(start-c['range_min'])/(c['range_max']-c['range_min'])
        assert 0.2 <= fraction <= 0.8, f'Position is not in the middle 60% of recorded travel: {fraction:.1%}'
    travel_ticks=round(a.degrees*4096/360)
    target=start+(travel_ticks if start<(c['range_min']+c['range_max'])/2 else -travel_ticks)
    assert c['range_min']+10<=target<=c['range_max']-10, 'Insufficient range margin'
    report.update(start=start,target=target,requested_degrees=a.degrees)
    clearance_check = None
    if a.degrees==45 and joint=='wrist_flex':
        import sys
        import numpy as np
        sys.path.insert(0,str(root/'repos/grip/hardware'))
        from grip_live.core import load_cfg,JointMap
        from grip_live.kin import load_model,Arm,ARM
        cfg=load_cfg()
        model,data=load_model()
        arm=Arm(model,data)
        baseline=bus.sync_read('Present_Position')
        jm=JointMap(cfg['jointmap'])
        predicted=[]
        for offset in np.linspace(0,(target-start)*360/4095,46):
            angles=[baseline[n] for n in ARM]
            angles[3]+=offset
            q=jm.to_sim(angles,50)
            tip,_=arm.fk(q[:5]);predicted.append(float(tip[2]))
        report['min_predicted_tip_height_cm']=min(predicted)*100
        assert min(predicted)>=.08, f'Predicted fingertip clearance {min(predicted)*100:.1f} cm is below 8 cm; raise arm'
        assert 70<=bus.read('Present_Voltage',joint,normalize=False)<=78, 'Voltage not suitable for larger test'
        def clearance_check():
            current=bus.sync_read('Present_Position')
            if any(abs(current[n]-baseline[n])>5 for n in ARM if n!='wrist_flex'):
                raise RuntimeError('Another supported joint moved more than 5 degrees')
            q=jm.to_sim([current[n] for n in ARM],50)
            tip,_=arm.fk(q[:5])
            if tip[2]<.08: raise RuntimeError('Predicted fingertip dropped below 8 cm')
    original={reg:bus.read(reg,joint,normalize=False) for reg in ['Acceleration','Goal_Velocity']}
    report['settings_before']={reg:bus.read(reg,joint,normalize=False) for reg in ['P_Coefficient','I_Coefficient','D_Coefficient','Minimum_Startup_Force','Torque_Limit','Max_Torque_Limit','Protection_Current','Overload_Torque']}
    if a.integral_trial:
        assert report['settings_before']['P_Coefficient']==16 and report['settings_before']['I_Coefficient']==0, 'Unexpected baseline tuning'
        original['I_Coefficient']=bus.read('I_Coefficient',joint,normalize=False)
        original['Integral_Limit']=bus.read('Integral_Limit',joint,normalize=False)
        bus.write('Integral_Limit',joint,16,normalize=False)
        assert bus.read('Integral_Limit',joint,normalize=False)==16
        bus.write('I_Coefficient',joint,1,normalize=False)
        assert bus.read('I_Coefficient',joint,normalize=False)==1
        report['integral_trial']={'I':1,'limit':16,'P':16}
    if a.position_p is not None:
        original['P_Coefficient']=bus.read('P_Coefficient',joint,normalize=False)
        assert original['P_Coefficient']==16, 'Expected baseline P=16; stop and review settings'
        report['position_p_trial']=a.position_p
        bus.write('P_Coefficient',joint,a.position_p,normalize=False)
        assert bus.read('P_Coefficient',joint,normalize=False)==a.position_p
    if a.startup_force is not None:
        original['Minimum_Startup_Force']=bus.read('Minimum_Startup_Force',joint,normalize=False)
        report['startup_force_trial']=a.startup_force
        bus.write('Minimum_Startup_Force',joint,a.startup_force,normalize=False)
        assert bus.read('Minimum_Startup_Force',joint,normalize=False)==a.startup_force
    bus.write('Goal_Position',joint,start,normalize=False)
    bus.write('Acceleration',joint,1,normalize=False)
    bus.write('Goal_Velocity',joint,50,normalize=False)
    assert bus.read('Acceleration',joint,normalize=False)==1
    assert bus.read('Goal_Velocity',joint,normalize=False)==50
    bus.enable_torque(joint)
    def sample(goal):
        r={reg:bus.read(reg,joint,normalize=False) for reg in ['Present_Position','Present_Voltage','Present_Current','Status','Torque_Enable','Goal_Position','Present_Load','Present_Velocity']}
        r.update(time=time.monotonic(),goal=goal)
        report['samples'].append(r)
        if clearance_check is not None: clearance_check()
        if r['Torque_Enable'] != 1: raise RuntimeError('Motor torque was not enabled')
        if r['Goal_Position'] != goal: raise RuntimeError('Motor goal read-back differs from command')
        if r['Status'] != 0: raise RuntimeError(f'Motor status fault: {r}')
        if not 65<=r['Present_Voltage']<=78: raise RuntimeError(f'Voltage outside diagnostic bounds: {r}')
        if not min(start,target)-21 <= r['Present_Position'] <= max(start,target)+21: raise RuntimeError('Motion exceeded test envelope')
        return r['Present_Position']
    hold_start=time.monotonic()
    while time.monotonic()-hold_start<0.5:
        if abs(sample(start)-start)>15: raise RuntimeError('Unexpected initial hold movement')
        time.sleep(.025)
    for label,goal in [('outward',target),('return',start)]:
        bus.write('Goal_Position',joint,goal,normalize=False)
        deadline=time.monotonic()+(max(3.0,travel_ticks/50*1.5+2) if a.degrees>3 else (5.0 if a.integral_trial else 3.0))
        while time.monotonic()<deadline:
            measured=sample(goal)
            time.sleep(.025)
        report[label+'_actual']=measured
        report[label+'_error_ticks']=measured-goal
        if abs(measured-goal)>(6 if a.integral_trial else 15): raise RuntimeError(f'{label} target not reached')
    report['encoder_check_passed']=True
    report['accuracy_within_half_degree']=all(abs(report[label+'_error_ticks'])<=6 for label in ['outward','return'])
    report['status']='Awaiting observed smoothness; not yet passed'
except Exception as error:
    report['error']=str(error)
    raise
finally:
    if bus.is_connected:
        try:
            bus.disable_torque(joint)
            report['torque_off_verified']=bus.read('Torque_Enable',joint,normalize=False)==0
            for reg,value in original.items(): bus.write(reg,joint,value,normalize=False)
            report['settings_restored']=all(bus.read(reg,joint,normalize=False)==value for reg,value in original.items())
        finally:
            bus.disconnect(disable_torque=False)
    (root/'logs/motion'/({'shoulder_lift':'shoulder_profile_test.json','shoulder_pan':'base_profile_test.json'}.get(joint,f'{joint}_profile_test.json'))).write_text(json.dumps(report,indent=2),encoding='utf-8')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (root/'logs/motion'/f'{joint}_{stamp}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
