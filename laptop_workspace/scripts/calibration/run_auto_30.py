"""Launch the current supported candidate in automatic collection mode."""
import sys
from pose_sequence import ROOT,main

if __name__=='__main__':
    folder=ROOT/'config/calibration/verified_20261128T031737Z'
    user_args=sys.argv[1:]
    if any(a not in ('--ready','--wrist-integral','--wrist-roll-integral','--help','-h') for a in user_args):
        raise SystemExit('Supported options: --ready, --wrist-integral, --wrist-roll-integral, --help')
    sys.argv=[sys.argv[0],'--execute','--automatic',
        '--calibration',str(folder/'grip_so101_follower.json'),
        '--config',str(folder/'rebuilt/cell.json'),
        '--plan',str(folder/'rebuilt/supported_trial_plan.json'),
        '--evidence',str(folder/'rebuilt/supported_trial_evidence.json'),*user_args]
    main()
