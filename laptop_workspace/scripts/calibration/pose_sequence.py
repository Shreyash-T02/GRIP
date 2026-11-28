"""Plan/hold calibration poses; a single process owns the arm and D415.

Default is offline planning. --execute requires reviewed mapping evidence tied
to the exact calibration and mapping. Manual mode accepts chat capture requests
and operator Enter to advance. --automatic captures, validates and advances
without interaction, stopping on rejected captures or motion/visibility faults.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import uuid
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'repos/grip/hardware'))
from grip_live.core import JointMap, Safety, load_cfg
from grip_live.kin import Arm, ARM, load_model
from grip_live.calib import detector, detect
from guided_calibration import export_observations
CAL=ROOT/'config/calibration/grip_so101_motor_readback_20261128T004622Z.json'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def mapping_key(cfg):
    return {k:cfg['jointmap'][k] for k in ('sign','offset_deg','gripper_closed','gripper_open')}


def atomic_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2))
    temp.replace(path)


class PathChecks:
    def __init__(self,cfg,cal,gripper,max_tip_height=None):
        self.cal,self.gripper,self.jm=cal,gripper,JointMap(cfg['jointmap'])
        self.max_tip_height=max_tip_height
        self.arm=Arm(*load_model())
        sc=dict(cfg['safety']);sc.update(tip_z_min=.08,wrist_z_min=.08,joint_margin_deg=5)
        self.safety=Safety(sc,self.arm)

    def pose(self,deg):
        if len(deg)!=5 or not np.isfinite(deg).all(): raise ValueError('Invalid five-joint pose')
        for name,value in zip(ARM,deg):
            c=self.cal[name];raw=value*4095/360+(c['range_min']+c['range_max'])/2
            if not c['range_min']+57 <= raw <= c['range_max']-57:
                raise ValueError(f'{name}: less than 5 degrees from calibrated limit')
        tip=self.safety.check(self.jm.to_sim(deg,self.gripper))
        if self.max_tip_height is not None and tip[2]>self.max_tip_height:
            raise ValueError('Fingertip exceeds planned upper-height bound')
        return tip

    def path(self,start,target):
        # Execution changes one joint at a time; check that exact staircase path.
        current=np.array(start,float).copy()
        self.pose(current)
        for j in range(5):
            segment=[]
            for v in np.linspace(current[j],target[j],max(2,int(abs(target[j]-current[j])*2)+2)):
                q=current.copy();q[j]=v;self.pose(q);segment.append(q)
            current[j]=target[j]
        return True


def make_plan(snapshot,cfg,cal,count,cap_at_start=False):
    report=json.loads(snapshot.read_text())
    home=np.array([report['normalized_positions'][n] for n in ARM])
    grip=report['normalized_positions']['gripper']
    checks=PathChecks(cfg,cal,grip);checks.pose(home)
    if cap_at_start:checks.max_tip_height=float(checks.pose(home)[2])+.005
    rng=np.random.default_rng(42);candidates=[]
    # Local exploration around the operator-selected raised reference pose.
    for _ in range(1500):
        q=home+rng.uniform(-1,1,5)*np.array([12,12,12,12,18])
        try:checks.pose(q)
        except ValueError:continue
        except RuntimeError:continue
        candidates.append(q)
    poses=[home];pool=candidates
    while len(poses)<count:
        eligible=[]
        for q in pool:
            if np.max(np.abs(q-poses[-1]))>8:continue
            if min(np.linalg.norm(q-x) for x in poses)<5:continue
            score=min(np.linalg.norm((q-x)/[1,1,1,1,1.5]) for x in poses)
            eligible.append((score,q))
        if not eligible:raise ValueError('Not enough locally reachable poses; choose another raised home')
        chosen=None
        for _,q in sorted(eligible,key=lambda x:x[0],reverse=True):
            try:checks.path(poses[-1],q)
            except (ValueError,RuntimeError):continue
            chosen=q;break
        if chosen is None:raise ValueError('No checked path to another distinct candidate')
        poses.append(chosen)
        pool=[q for q in pool if q is not chosen]
    return dict(version=1,calibration_hash=fingerprint(cal),mapping_hash=fingerprint(mapping_key(cfg)),
        marker=cfg['marker'],home_degrees=home.tolist(),gripper_reference=grip,
        poses_degrees=[q.tolist() for q in poses],source_snapshot=str(snapshot.resolve()),
        tip_positions_m=[checks.pose(q).tolist() for q in poses],max_tip_height_m=checks.max_tip_height,
        reviewed=False,visibility_verified=False,mode='one_joint_at_a_time',
        note='Candidate poses, NOT an optimal or collision-free guarantee. Model clearance only; camera visibility and real workspace need review. Gripper is not actuated.')


def validate_authorization(plan,evidence,cfg,cal):
    for data in (plan,evidence):
        if data.get('calibration_hash')!=fingerprint(cal):raise ValueError('Calibration evidence/plan is stale')
        if data.get('mapping_hash')!=fingerprint(mapping_key(cfg)):raise ValueError('Joint mapping evidence/plan is stale')
    if not evidence.get('visual_pose_match') or not all(evidence.get('directions',{}).get(n) is True for n in ARM):
        raise ValueError('Recovered mapping review incomplete: visual pose and all five directions required')
    if not plan.get('reviewed'):raise ValueError('Pose plan has not been reviewed for the real workspace')
    if plan.get('marker')!=cfg['marker']:raise ValueError('Marker changed since planning')
    if len(plan.get('poses_degrees',[]))<1:raise ValueError('Empty pose plan')
    checks=PathChecks(cfg,cal,plan['gripper_reference'],plan.get('max_tip_height_m'))
    previous=plan['home_degrees']
    for q in plan['poses_degrees']:
        if np.max(np.abs(np.asarray(q)-previous))>8.001:raise ValueError('Pose transition exceeds 8 degree bound')
        checks.path(previous,q);previous=q
    if plan.get('entry_from_rest'):
        from rest_transition import validate_entry
        validate_entry(plan['entry_from_rest'],plan,cfg,cal)
    return checks


class CameraFeed:
    def __init__(self,cam,marker=None):
        self.cam=cam;self.lock=threading.Lock();self.latest=None;self.error=None;self.stop=threading.Event()
        self.marker=marker;self.marker_detector=detector(marker) if marker else None
        self.marker_log=[];self.last_marker_seq=None;self.last_marker_seen=None;self.first_missing_rgb=None
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()

    def loop(self):
        seq=0
        try:
            while not self.stop.is_set():
                rgb,depth=self.cam.read();seq+=1
                with self.lock:self.latest=(seq,time.monotonic(),rgb.copy(),depth.copy())
        except Exception as e:self.error=str(e)

    def frame(self):
        with self.lock:frame=self.latest
        if self.error:raise RuntimeError('Camera: '+self.error)
        if frame is None or time.monotonic()-frame[1]>1:raise RuntimeError('No fresh camera frame')
        if self.marker is not None and frame[0]!=self.last_marker_seq:
            self.last_marker_seq=frame[0]
            corners=detect(self.marker_detector,frame[2],self.marker['id'])
            self.marker_log.append(dict(sequence=frame[0],time=time.time(),detected=corners is not None,
                corners_px=corners.tolist() if corners is not None else None))
            if corners is not None:self.last_marker_seen=time.monotonic()
            else:
                if self.first_missing_rgb is None:self.first_missing_rgb=frame[2].copy()
                if self.last_marker_seen is None or time.monotonic()-self.last_marker_seen>2:
                    raise RuntimeError('Calibration marker not visible at startup or lost for over two seconds')
        return frame


class Hardware:
    def __init__(self,cfg,cal,checks):
        from lerobot.motors import Motor,MotorCalibration,MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
        self.bus=FeetechMotorsBus(port=cfg['robot']['port'],motors={n:Motor(c['id'],'sts3215',MotorNormMode.RANGE_0_100 if n=='gripper' else MotorNormMode.DEGREES) for n,c in cal.items()},calibration={n:MotorCalibration(**c) for n,c in cal.items()})
        self.cal,self.checks=cal,checks;self.original={};self.enabled=False;self.goal=None;self.raw_gripper=None

    def prepare_wrist_integral(self,n='wrist_flex'):
        from copy import deepcopy
        profiles={'wrist_flex':(500,32,200),'wrist_roll':(1000,16,100)}
        if n not in profiles:raise ValueError('Integral trials are wrist-only')
        baseline_cap,integral_limit,trial_cap=profiles[n]
        if any(self.bus.sync_read('Torque_Enable',normalize=False).values()):raise RuntimeError('Tuning requires torque off')
        self.bus.model_ctrl_table=deepcopy(self.bus.model_ctrl_table)
        self.bus.model_ctrl_table['sts3215']['Integral_Limit']=(25,1)
        expected={'I_Coefficient':0,'Integral_Limit':0,'Torque_Limit':baseline_cap,'P_Coefficient':16,'D_Coefficient':32}
        if any(self.bus.read(r,n,normalize=False)!=v for r,v in expected.items()):raise RuntimeError('Wrist baseline differs from tested tuning')
        trial={'Integral_Limit':integral_limit,'I_Coefficient':1,'Torque_Limit':trial_cap}
        self.original[n]={r:self.bus.read(r,n,normalize=False) for r in (*trial,'Lock')}
        self.bus.write('Lock',n,1,normalize=False)
        if self.bus.read('Lock',n,normalize=False)!=1:raise RuntimeError('Could not lock wrist EEPROM')
        for r,v in trial.items():
            self.bus.write(r,n,v,normalize=False)
            if self.bus.read(r,n,normalize=False)!=v:raise RuntimeError('Wrist trial setting did not apply')
        if any(self.bus.sync_read('Torque_Enable',normalize=False).values()):raise RuntimeError('Unexpected torque during tuning')

    def connect(self):
        self.bus.connect()
        if any(self.bus.sync_read('Torque_Enable',normalize=False).values()):raise RuntimeError('Expected all torque off')
        if {n:asdict(c) for n,c in self.bus.read_calibration().items()}!=self.cal:raise RuntimeError('Recovered calibration mismatch')
        for n in ARM:
            if self.bus.read('Operating_Mode',n,normalize=False)!=0:raise RuntimeError('Expected position mode')
            if not self.bus.read('Phase',n,normalize=False)&4:raise RuntimeError('Unexpected velocity units')
        self.raw_gripper=self.bus.read('Present_Position','gripper',normalize=False)
        return self.read()

    def read(self):
        p=self.bus.sync_read('Present_Position')
        return np.array([p[n] for n in ARM])

    def enable(self,startup_goals_raw=None):
        raw=self.bus.sync_read('Present_Position',normalize=False)
        current=self.read();self.checks.pose(current)
        self.goal=current.copy()
        if startup_goals_raw is not None:
            if set(startup_goals_raw)!={'elbow_flex'}:raise ValueError('Only bounded elbow recovery is allowed')
            c=self.cal['elbow_flex'];value=startup_goals_raw['elbow_flex']
            if value!=c['range_max']-1 or not value<=raw['elbow_flex']<=c['range_max']+12:
                raise ValueError('Elbow recovery outside measured startup bounds')
            recovery=current.copy();recovery[2]=(value-(c['range_min']+c['range_max'])/2)*360/4095
            if abs(recovery[2]-current[2])>1.2:raise ValueError('Elbow recovery exceeds 1.2 degrees')
            self.checks.path(current,recovery)
            raw['elbow_flex']=value;self.goal=recovery
        for n in ARM:
            self.original.setdefault(n,{}).update({r:self.bus.read(r,n,normalize=False) for r in ('Acceleration','Goal_Velocity')})
            self.bus.write('Goal_Position',n,raw[n],normalize=False)
            self.bus.write('Acceleration',n,1,normalize=False)
            self.bus.write('Goal_Velocity',n,50,normalize=False)
        self.enabled=True  # cleanup must also cover partial torque-enable failures
        self.bus.enable_torque(ARM)
        for _ in range(5):
            if np.max(np.abs(self.health()-current))>(1.2 if startup_goals_raw else 1):raise RuntimeError('Unexpected movement on torque enable')
            time.sleep(.1)

    def health(self):
        q=self.read();self.checks.pose(q)
        for register,test,message in [
            ('Present_Voltage',lambda x:65<=x<=78,'voltage outside 6.5–7.8 V'),
            ('Status',lambda x:x==0,'motor status fault'),
            ('Present_Temperature',lambda x:x<55,'motor temperature >=55 C'),
            ('Torque_Enable',lambda x:x==1,'torque unexpectedly disabled')]:
            if register=='Torque_Enable' and not self.enabled:continue
            values=self.bus.sync_read(register,ARM,normalize=False)
            if not all(test(v) for v in values.values()):raise RuntimeError(f'{message}: {values}')
        if self.enabled:
            if np.max(np.abs(q-self.goal))>10:raise RuntimeError('Tracking error >10 degrees')
            goals=self.bus.sync_read('Goal_Position',ARM)
            if max(abs(goals[n]-self.goal[j]) for j,n in enumerate(ARM))>.2:raise RuntimeError('Goal readback changed')
        if abs(self.bus.read('Present_Position','gripper',normalize=False)-self.raw_gripper)>12:
            raise RuntimeError('Unpowered gripper changed position; support it and restart')
        return q

    def move(self,target,feed,joints=None,tolerance=1):
        start=self.health();target=np.asarray(target)
        if np.max(np.abs(target-start))>9:raise RuntimeError('Unexpected starting pose')
        self.checks.path(start,target)
        for j,n in enumerate(ARM):
            if joints is not None and j not in joints:continue
            initial=self.health();self.goal[j]=target[j]
            self.bus.write('Goal_Position',n,float(target[j]))
            if not hasattr(self,'motion_diagnostics'):self.motion_diagnostics=[]
            trace=dict(joint=n,start_degrees=float(initial[j]),target_degrees=float(target[j]),samples=[])
            self.motion_diagnostics.append(trace)
            deadline=time.monotonic()+abs(target[j]-initial[j])/4.0+(6 if 'I_Coefficient' in self.original.get(n,{}) else 4)
            settled=0;observed=[]
            while time.monotonic()<deadline:
                feed.frame();q=self.health()
                observed.append(float(q[j]))
                trace['samples'].append(dict(time=time.time(),position_degrees=float(q[j]),
                    current_raw=self.bus.read('Present_Current',n,normalize=False),
                    load_raw=self.bus.read('Present_Load',n,normalize=False),
                    voltage_raw=self.bus.read('Present_Voltage',n,normalize=False)))
                if not 65<=trace['samples'][-1]['voltage_raw']<=78:raise RuntimeError('Recorded motor voltage outside 6.5–7.8 V')
                if q[j]<min(initial[j],target[j])-1.5 or q[j]>max(initial[j],target[j])+1.5:
                    raise RuntimeError('Movement exceeded commanded envelope')
                if any(abs(q[k]-initial[k])>1.5 for k in range(5) if k!=j):raise RuntimeError('Holding joint drifted')
                settled=settled+1 if abs(q[j]-target[j])<tolerance else 0
                if settled>=4:break
                time.sleep(.1)
            else:
                final=observed[-1] if observed else float(initial[j])
                span=max(observed)-min(observed) if observed else 0.0
                raise RuntimeError(
                    f'{n} did not settle within {tolerance} degrees; '
                    f'start={initial[j]:.3f}, target={target[j]:.3f}, '
                    f'final={final:.3f}, error={target[j]-final:.3f}, '
                    f'observed_span={span:.3f} degrees')
        return self.health()

    def close(self):
        if not self.bus.is_connected:return None
        try:
            if self.enabled:
                for n in ARM:self.bus.write('Torque_Enable',n,0,normalize=False)
                if any(self.bus.sync_read('Torque_Enable',ARM,normalize=False).values()):raise RuntimeError('Could not verify torque off')
            for n,regs in self.original.items():
                for reg,value in regs.items():
                    if reg!='Lock':self.bus.write(reg,n,value,normalize=False)
                if 'Lock' in regs:self.bus.write('Lock',n,regs['Lock'],normalize=False)
            for n,regs in self.original.items():
                for reg,value in regs.items():
                    if self.bus.read(reg,n,normalize=False)!=value:raise RuntimeError('Profile restoration failed')
            # A failed final off check below raises instead of reporting success.
            return True if self.enabled else not any(self.bus.sync_read('Torque_Enable',normalize=False).values())
        finally:
            try:
                if self.enabled or self.original:
                    # Final torque-off follows every profile-restoration write.
                    for n in ARM:self.bus.write('Torque_Enable',n,0,normalize=False)
                    for _ in range(3):
                        if any(self.bus.sync_read('Torque_Enable',normalize=False).values()):
                            raise RuntimeError('Final torque off verification failed; switch off power')
                        time.sleep(.05)
            finally:self.bus.disconnect(disable_torque=False)


def capture(hw,feed,cam,cfg,run,pose_number):
    det=detector(cfg['marker']);qs=[];cs=[];last_seq=-1;deadline=time.monotonic()+5
    while len(qs)<8 and time.monotonic()<deadline:
        before=hw.health();seq,stamp,rgb,depth=feed.frame()
        if seq==last_seq:time.sleep(.05);continue
        last_seq=seq;corner=detect(det,rgb,cfg['marker']['id']);after=hw.health()
        qs.append((before+after)/2)
        if np.max(np.abs(before-after))>.5:raise RuntimeError('Arm moved during frame capture')
        cs.append(corner);time.sleep(.1)
    good=[c for c in cs if c is not None];reasons=[]
    if len(qs)!=8 or len(good)<7:reasons.append('Marker not detected in enough frames')
    spans=np.ptp(qs,axis=0) if qs else np.full(5,np.inf)
    if max(spans)>.5:reasons.append('Joint movement >0.5 degrees')
    jitter=float(np.max(np.linalg.norm(np.array(good)-np.median(good,axis=0),axis=2))) if good else None
    if jitter is not None and jitter>1.5:reasons.append('Marker corner movement >1.5 pixels')
    mean=np.mean(qs,axis=0) if qs else hw.read()
    gripper=hw.bus.read('Present_Position','gripper')
    report=dict(accepted=not reasons,reasons=reasons,pose_number=pose_number,
        mean_arm_degrees=mean.tolist(),q_sim_provisional=JointMap(cfg['jointmap']).to_sim(mean,gripper).tolist(),
        corners_px=np.median(good,axis=0).tolist() if good else None,camera=cam.info(),
        marker_size_m=cfg['marker']['size_m'],joint_span_deg=spans.tolist(),corner_jitter_px=jitter,
        marker_frames=len(good),total_frames=len(qs),mode='powered_hold',provisional=True)
    stem='pose_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    atomic_json(run/(stem+'.json'),report)
    cv2.imwrite(str(run/(stem+'.jpg')),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    np.save(run/(stem+'_depth.npy'),depth)
    export_observations(run)
    return report


def automatic_capture(hw,feed,cam,cfg,run,pose_number,publish,max_attempts=3):
    # Retry only image capture at the same held pose; never retry a movement.
    for attempt in range(1,max_attempts+1):
        publish(state='settling',pose_number=pose_number,capture_attempt=attempt,accepted=False)
        until=time.monotonic()+1
        while time.monotonic()<until:
            feed.frame();hw.health();time.sleep(.1)
        publish(state='capturing')
        result=capture(hw,feed,cam,cfg,run,pose_number)
        publish(state='holding',accepted=result['accepted'],last_capture=result)
        if result['accepted']:return result
    raise RuntimeError(f'Pose {pose_number} rejected after {max_attempts} capture attempts: '+ '; '.join(result['reasons']))


def execute(plan,evidence,cfg,cal,run,commission_rest=False,automatic=False,ready=False,wrist_integral=False,wrist_roll_integral=False):
    import msvcrt
    from grip_live.io_real import RSCamera
    checks=validate_authorization(plan,evidence,cfg,cal)  # BEFORE devices or torque
    run.mkdir(parents=True,exist_ok=False);(run/'requests').mkdir()
    session_id=uuid.uuid4().hex;cam=None;feed=None;hw=Hardware(cfg,cal,checks)
    state=dict(session_id=session_id,state='starting',pose_number=0,accepted=False,heartbeat=time.time())
    def publish(**changes):
        state.update(changes);state['heartbeat']=time.time();atomic_json(run/'status.json',state)
    try:
        print('Support the arm throughout. On any fault, torque switches OFF. Keep the power switch reachable.')
        entry=plan.get('entry_from_rest')
        prompt='Folded rest pose' if entry else 'Raised home pose'
        if not ready and input(prompt+' clear, arm supported, camera/base/marker fixed? Type READY: ').strip().upper()!='READY':
            print('Cancelled before connecting devices.');return
        camera=cfg['cameras']['d415'];cam=RSCamera(camera['serial'],depth=True);feed=CameraFeed(cam,cfg['marker'])
        deadline=time.monotonic()+5
        while feed.latest is None and time.monotonic()<deadline:time.sleep(.05)
        feed.frame();current=hw.connect()
        atomic_json(run/'session.json',dict(marker=cfg['marker'],jointmap=cfg['jointmap'],calibration=cal,
            camera=cam.info(),mode='rest_commissioning' if commission_rest else 'powered_pose_sequence',
            provisional=True,plan=plan,session_id=session_id,automatic=automatic,wrist_integral_trial=wrist_integral,wrist_roll_integral_trial=wrist_roll_integral))
        print(f'SESSION FOLDER: {run}',flush=True)
        if wrist_integral:hw.prepare_wrist_integral()
        if wrist_roll_integral:hw.prepare_wrist_integral('wrist_roll')
        if entry:
            from rest_transition import run_entry
            run_entry(hw,feed,entry,plan,cfg,cal,publish)
        else:
            if np.max(np.abs(current-plan['home_degrees']))>2:raise RuntimeError('Arm not at reviewed starting pose')
            hw.health();hw.enable()
        if commission_rest:
            result=capture(hw,feed,cam,cfg,run,1)
            atomic_json(run/'rest_transition_result.json',dict(reached_start=True,capture=result,
                entry_hash=fingerprint(entry),note='Operator observation still required; full 30-pose plan remains unapproved.'))
            print('Rest lift finished. Support the arm: releasing torque. Full sequence remains locked.',flush=True)
            return
        for i,target in enumerate(plan['poses_degrees'],1):
            publish(state='moving',pose_number=i,accepted=False)
            hw.move(target,feed)
            if automatic:
                automatic_capture(hw,feed,cam,cfg,run,i,publish)
                print(f'POSE {i}/{len(plan["poses_degrees"])} CAPTURE ACCEPTED. Advancing automatically.',flush=True)
                continue
            # Discard any keys typed while the arm was moving.
            while msvcrt.kbhit():msvcrt.getwch()
            publish(state='holding',pose_number=i,accepted=False)
            print(f'POSE {i}/{len(plan["poses_degrees"])} HOLDING. Tell Codex pose {i} ready. Enter advances ONLY after its accepted capture; Q releases and exits.',flush=True)
            deadline=time.monotonic()+180
            while True:
                feed.frame();hw.health();publish()
                if time.monotonic()>deadline:raise RuntimeError('Three-minute hold timeout; torque will turn off')
                if msvcrt.kbhit():
                    key=msvcrt.getwch().lower()
                    if key=='q':return
                    if key=='\r':
                        if state['accepted']:break
                        print('Waiting for Codex to request and accept this pose capture.',flush=True)
                for request in sorted((run/'requests').glob('*.json')):
                    payload=json.loads(request.read_text());request.rename(request.with_suffix('.processing'))
                    if payload.get('session_id')!=session_id or payload.get('pose_number')!=i:
                        continue  # stale requests can never capture a different pose
                    if payload.get('action')!='capture' or state['accepted']:continue
                    publish(state='capturing');result=capture(hw,feed,cam,cfg,run,i)
                    publish(state='holding',accepted=result['accepted'],last_capture=result)
                    print('CAPTURE ACCEPTED. Enter = next pose.' if result['accepted'] else 'CAPTURE REJECTED: '+ '; '.join(result['reasons']),flush=True)
                time.sleep(.1)
        publish(state='complete',completed=True,accepted_pose_count=len(plan['poses_degrees']))
        print('All poses captured. Support arm: releasing torque. Calibration is NOT applied.')
    except BaseException as e:
        publish(state='fault',error=str(e));raise
    finally:
        try:
            off=hw.close();publish(state='stopped',torque_off=off)
        finally:
            if feed:feed.stop.set();feed.thread.join(timeout=2)
            if cam:cam.close()
            if feed and feed.marker_log:
                atomic_json(run/'marker_visibility.json',feed.marker_log)
                if feed.first_missing_rgb is not None:
                    cv2.imwrite(str(run/'marker_first_missing.jpg'),cv2.cvtColor(feed.first_missing_rgb,cv2.COLOR_RGB2BGR))
            if getattr(hw,'motion_diagnostics',None):atomic_json(run/'motion_diagnostics.json',hw.motion_diagnostics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',type=Path,default=CAL)
    parser.add_argument('--config',type=Path,help='Cell configuration paired with a recalibrated plan')
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--plan',type=Path,default=ROOT/'config/calibration/pose_sequence_30.json')
    parser.add_argument('--evidence',type=Path,default=ROOT/'config/calibration/recovered_mapping_review.json')
    parser.add_argument('--poses',type=int,default=30)
    parser.add_argument('--cap-at-start',action='store_true',help='Limit fingertip height to start plus 5 mm along every path')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--automatic',action='store_true',help='Capture and advance automatically; stop after three rejected captures at one pose')
    parser.add_argument('--ready',action='store_true',help='Confirm supported arm and clear workspace at launch; skip the READY prompt')
    parser.add_argument('--wrist-integral',action='store_true',help='Temporary tested wrist I=1, limit=32, torque cap=200; restore on exit')
    parser.add_argument('--wrist-roll-integral',action='store_true',help='Temporary wrist rotation I=1, limit=16, torque cap=100; restore on exit')
    parser.add_argument('--commission-rest',action='store_true',help='Supervised rest lift only; capture start pose and release. Does not approve the 30-pose plan.')
    args=parser.parse_args();cfg=load_cfg(args.config) if args.config else load_cfg();cal=json.loads(args.calibration.read_text())
    if (args.automatic or args.ready or args.wrist_integral or args.wrist_roll_integral) and not (args.execute or args.commission_rest):parser.error('Run options require --execute or --commission-rest')
    if args.automatic and args.commission_rest:parser.error('--automatic requires the full --execute sequence')
    if args.execute or args.commission_rest:
        evidence=json.loads(args.evidence.read_text())
        plan=json.loads(args.plan.read_text())
        if args.commission_rest:
            if args.execute:parser.error('Use --commission-rest alone for the first lift')
            if not plan.get('entry_from_rest'):parser.error('No rest entry was planned')
            # Explicit operator-invoked commissioning is scoped to entry only.
            # Never persist these flags or execute the 30-pose loop in this mode.
            plan['reviewed']=True;plan['entry_from_rest']['reviewed']=True
        run=ROOT/'data/calibration'/('positioned_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        execute(plan,evidence,cfg,cal,run,commission_rest=args.commission_rest,automatic=args.automatic,ready=args.ready,wrist_integral=args.wrist_integral,wrist_roll_integral=args.wrist_roll_integral)
    else:
        if args.snapshot is None:parser.error('--snapshot is required for offline planning')
        if not 2<=args.poses<=60:parser.error('--poses must be 2 to 60')
        plan=make_plan(args.snapshot,cfg,cal,args.poses,args.cap_at_start);atomic_json(args.plan,plan)
        print(f'Prepared {len(plan["poses_degrees"])} candidate poses: {args.plan}. NOT enabled for movement.')


if __name__=='__main__':main()
