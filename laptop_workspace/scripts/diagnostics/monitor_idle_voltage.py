"""Read-only voltage monitoring. Requires all torque off; never writes motors."""
import json
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/calibration'))
from pose_sequence import Hardware,load_cfg,atomic_json

def main():
    f=ROOT/'config/calibration/verified_20261128T031737Z'
    hw=Hardware(load_cfg(f/'rebuilt/cell.json'),json.loads((f/'grip_so101_follower.json').read_text()),None)
    bus=hw.bus;report={'mode':'read_only_torque_off','samples':[],'anomalies':[]}
    out=ROOT/'logs/diagnostics'/('idle_voltage_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    try:
        hw.connect();deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            s=dict(time=time.time(),voltage=bus.sync_read('Present_Voltage',normalize=False),
                   current=bus.sync_read('Present_Current',normalize=False),
                   status=bus.sync_read('Status',normalize=False))
            torque=bus.sync_read('Torque_Enable',normalize=False)
            if any(torque.values()):raise RuntimeError('Unexpected powered joint; read-only monitor stopped')
            # Different read paths and closely spaced reads help expose transients.
            s['roll_voltage_single']=bus.read('Present_Voltage','wrist_roll',normalize=False)
            report['samples'].append(s)
            if any(v<65 or v>78 for v in s['voltage'].values()) or not 65<=s['roll_voltage_single']<=78:
                event=dict(sample=len(report['samples'])-1,first=s,rechecks=[])
                for _ in range(3):
                    event['rechecks'].append(dict(time=time.time(),voltage=bus.sync_read('Present_Voltage',normalize=False)))
                report['anomalies'].append(event)
            time.sleep(.04)
        report['torque_off']=not any(bus.sync_read('Torque_Enable',normalize=False).values())
    except BaseException as e:report['error']=str(e)
    finally:
        if bus.is_connected:bus.disconnect(disable_torque=False)
        if report['samples']:
            report['ranges_v']={n:[min(s['voltage'][n] for s in report['samples'])/10,max(s['voltage'][n] for s in report['samples'])/10] for n in report['samples'][0]['voltage']}
            report['roll_single_range_v']=[min(s['roll_voltage_single'] for s in report['samples'])/10,max(s['roll_voltage_single'] for s in report['samples'])/10]
        atomic_json(out,report)
        print(json.dumps(dict(file=str(out),samples=len(report['samples']),anomalies=len(report['anomalies']),**{k:v for k,v in report.items() if k not in ('samples','anomalies')}),indent=2),flush=True)

if __name__=='__main__':main()
