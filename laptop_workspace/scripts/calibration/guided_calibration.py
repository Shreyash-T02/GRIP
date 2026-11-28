"""Interactive manual capture orchestration; no motor writes or automatic movement.

Run from a local terminal. Starts a new camera-fixed session every time.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RECOVERED = ROOT/'config/calibration/grip_so101_motor_readback_20261128T004622Z.json'


def accepted_poses(run):
    return [(p,json.loads(p.read_text())) for p in sorted(run.glob('pose_*.json'))
            if json.loads(p.read_text()).get('accepted')]


def export_observations(run):
    import numpy as np
    poses = accepted_poses(run)
    if not poses:
        return 0
    manifest = json.loads((run/'session.json').read_text())
    if manifest.get('invalid_for_combined_calibration'):
        raise ValueError('Camera moved in this session; do not combine its poses')
    rows = [r for _,r in poses]
    first = rows[0]
    for row in rows:
        if row['camera'] != first['camera'] or row['marker_size_m'] != first['marker_size_m']:
            raise ValueError('Camera intrinsics or marker size changed during collection')
    np.savez(run/'calib_data.npz', q=np.array([r['q_sim_provisional'] for r in rows]),
        corners=np.array([r['corners_px'] for r in rows]),ok=np.ones(len(rows),dtype=bool),
        K=np.array(first['camera']['K']),dist=np.array(first['camera']['dist']),size=first['marker_size_m'])
    (run/'collection_summary.json').write_text(json.dumps(dict(accepted_poses=len(rows),
        provisional=True, automatic_apply_allowed=False, pose_files=[p.name for p,_ in poses],
        note='Snapshot acceptance does not establish pose diversity, joint mapping, or calibration accuracy.'),indent=2))
    return len(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poses',type=int,default=30,help='Number of accepted poses (default 30)')
    parser.add_argument('--calibration',type=Path,default=RECOVERED)
    parser.add_argument('--dry-run',action='store_true',help='Check files and print plan; no devices accessed')
    args=parser.parse_args()
    if not 1 <= args.poses <= 200: parser.error('--poses must be 1 to 200')
    if not args.calibration.is_file(): parser.error('Calibration file does not exist')
    capture=Path(__file__).with_name('capture_manual_pose.py')
    if args.dry_run:
        print(f'Manual, torque-off collection: {args.poses} accepted poses; calibration {args.calibration}')
        print('No hardware accessed. This mode does not hold the joints with motor power.')
        return
    print('MANUAL, TORQUE-OFF COLLECTION. Support the arm throughout.')
    print('This mode does not move or power-hold joints. Close teleoperation/serial apps first.')
    print('Secure camera, robot base, and marker. Any movement of their mounts requires a NEW session.')
    if input('Camera/base/marker fixed and ready? Type START: ').strip().upper()!='START': return
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=ROOT/'data/calibration'/f'guided_{stamp}'
    run.mkdir(parents=True)
    print(f'Saving to {run}')
    done=0
    try:
        while done < args.poses:
            print(f'\nPOSE {done+1} OF {args.poses}: position by hand, support, then hold still.')
            command=input('Enter = capture; Q = finish; MOVED = camera/base/marker mount moved: ').strip().upper()
            if command=='Q': break
            if command=='MOVED':
                manifest=run/'session.json'
                data=json.loads(manifest.read_text()) if manifest.exists() else {}
                data['invalid_for_combined_calibration']=True
                manifest.write_text(json.dumps(data,indent=2))
                print('Session invalidated. Restart after securing the camera/base/marker.')
                return
            if command: continue
            before={p.name for p in run.glob('pose_*.json')}
            result=subprocess.run([sys.executable,str(capture),'--run',str(run),
                                   '--calibration',str(args.calibration.resolve())])
            if result.returncode:
                print('Capture failed; no advancement. Resolve the displayed issue before retrying.')
                continue
            new=[p for p in run.glob('pose_*.json') if p.name not in before]
            if len(new)!=1: raise RuntimeError('Expected exactly one new observation')
            report=json.loads(new[0].read_text())
            if not report['accepted']:
                print('RETRY THIS POSE: '+'; '.join(report['reasons']))
                continue
            done=export_observations(run)
            print(f'Pose {done} saved. Torque remains off.')
            if done < args.poses:
                if input(f'Is capture of pose {done} done? Enter = next pose, Q = finish: ').strip().upper()=='Q': break
    except KeyboardInterrupt:
        print('\nStopped. Saved observations are retained; hardware capture closes its connections.')
    finally:
        # A moved-camera session must not be exported even on early return.
        manifest=run/'session.json'
        invalid=manifest.exists() and json.loads(manifest.read_text()).get('invalid_for_combined_calibration')
        if not invalid:
            print(f'Accepted poses saved: {export_observations(run)}. Folder: {run}')
            print('Collection only. Fit, held-out validation, and joint mapping review remain before use.')


if __name__=='__main__': main()
