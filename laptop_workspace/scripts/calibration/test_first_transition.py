"""Commission only the first planned transition and return; never unlock full plan."""
import argparse
import copy
from datetime import datetime, timezone
import json
import time
import numpy as np
from pose_sequence import ROOT, CAL, load_cfg, validate_authorization, Hardware, CameraFeed, capture, atomic_json, fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    cfg=load_cfg();cal=json.loads(CAL.read_text())
    plan=json.loads((ROOT/'config/calibration/pose_sequence_30.json').read_text())
    evidence=json.loads((ROOT/'config/calibration/recovered_mapping_review.json').read_text())
    # Scope the operator-authorized commissioning review to exactly two poses.
    # Neither the stored plan nor its review flag is altered by this test.
    scoped=copy.deepcopy(plan);scoped['poses_degrees']=scoped['poses_degrees'][:2];scoped['reviewed']=True
    if len(scoped['poses_degrees'])!=2:raise ValueError('Exactly two poses required')
    checks=validate_authorization(scoped,evidence,cfg,cal)
    home=np.array(scoped['home_degrees']);target=np.array(scoped['poses_degrees'][1])
    checks.path(target,home)
    print('First transition delta degrees:',(target-home).round(2).tolist(),flush=True)
    if not args.execute:
        print('Outward and return paths checked offline; no hardware accessed.');return
    from grip_live.io_real import RSCamera
    run=ROOT/'data/calibration'/('first_transition_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    run.mkdir(parents=True,exist_ok=False)
    atomic_json(run/'session.json',dict(marker=cfg['marker'],jointmap=cfg['jointmap'],calibration=cal,
        provisional=True,mode='commission_first_transition_only',source_plan_hash=fingerprint(plan)))
    result=dict(passed=False,plan_hash=fingerprint(plan),requested_delta_deg=(target-home).tolist(),
                operator_smoothness_confirmed=False)
    hw=Hardware(cfg,cal,checks);cam=None;feed=None
    try:
        # Check actual home and health before camera startup and before all writes.
        current=hw.connect();result['start_actual_deg']=current.tolist()
        if np.max(np.abs(current-home))>2:raise RuntimeError('Current pose differs from planned start by more than 2 degrees')
        hw.health();checks.path(current,target)
        c=cfg['cameras']['d415'];cam=RSCamera(c['serial'],depth=True);feed=CameraFeed(cam)
        deadline=time.monotonic()+5
        while feed.latest is None and time.monotonic()<deadline:time.sleep(.05)
        feed.frame()
        # Recheck after camera warmup, since the operator is supporting an unpowered arm.
        current=hw.health()
        if np.max(np.abs(current-home))>2:raise RuntimeError('Start changed during camera warmup')
        checks.path(current,target)
        print('Enabling hold at current position; support the arm.',flush=True)
        hw.enable()
        print('Moving to pose 2, one joint at a time.',flush=True)
        result['outward_actual_deg']=hw.move(target,feed).tolist()
        result['capture']=capture(hw,feed,cam,cfg,run,2)
        print('Returning to starting pose.',flush=True)
        result['return_actual_deg']=hw.move(home,feed).tolist()
        result['encoder_motion_passed']=True
        result['status']='Awaiting user smoothness observation; full sequence remains locked'
    except BaseException as e:
        result['error']=str(e)
        raise
    finally:
        try:
            result['torque_off_verified']=hw.close()
            result['settings_restored']=True
        except BaseException as e:
            result['cleanup_error']=str(e)
            raise
        finally:
            atomic_json(run/'transition_result.json',result)
            print(json.dumps({'run':str(run),**result},indent=2),flush=True)
            if feed:feed.stop.set();feed.thread.join(timeout=2)
            if cam:cam.close()


if __name__=='__main__':main()
