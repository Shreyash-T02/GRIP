"""Read-only elbow startup diagnosis. Never enables torque or writes registers."""
import json
from copy import deepcopy
from datetime import datetime, timezone
from dataclasses import asdict
from pose_sequence import ROOT, CAL, Hardware, load_cfg

def main():
    cal=json.loads(CAL.read_text());hw=Hardware(load_cfg(),cal,None)
    try:
        hw.connect()
        # Read individual bytes as well as the installed library's two-byte
        # definition; vendor/firmware tables disagree on address 25. No writes.
        hw.bus.model_ctrl_table=deepcopy(hw.bus.model_ctrl_table)
        hw.bus.model_ctrl_table['sts3215']['Raw_Address_24']=(24,1)
        hw.bus.model_ctrl_table['sts3215']['Raw_Address_25']=(25,1)
        compared=('Firmware_Major_Version','Firmware_Minor_Version','Model_Number',
            'Minimum_Startup_Force','Raw_Address_24','Raw_Address_25',
            'P_Coefficient','I_Coefficient','D_Coefficient','CW_Dead_Zone','CCW_Dead_Zone',
            'Max_Torque_Limit','Torque_Limit','Protection_Current','Protective_Torque',
            'Protection_Time','Overload_Torque','Phase','Operating_Mode','Status','Torque_Enable')
        drive_settings={n:{r:hw.bus.read(r,n,normalize=False) for r in compared} for n in cal}
        settings={r:hw.bus.read(r,'elbow_flex',normalize=False) for r in (
            'Present_Position','Goal_Position','Torque_Enable','CW_Dead_Zone','CCW_Dead_Zone',
            'P_Coefficient','I_Coefficient','D_Coefficient','Torque_Limit','Present_Load',
            'Present_Current','Present_Voltage','Present_Temperature','Status','Acceleration','Goal_Velocity')}
        raw=hw.bus.sync_read('Present_Position',normalize=False)
        normalized=hw.bus.sync_read('Present_Position')
        target=cal['elbow_flex']['range_max']-1
        report=dict(raw_positions=raw,normalized_positions=normalized,elbow=settings,
                    drive_settings=drive_settings,
                    startup_target_raw=target,delta_ticks=target-settings['Present_Position'],
                    delta_degrees=(target-settings['Present_Position'])*360/4095,
                    motor_calibration={n:asdict(c) for n,c in hw.bus.read_calibration().items()},
                    note='Read-only, torque off; current/load here do not describe the earlier powered test.')
    finally:
        if hw.bus.is_connected:hw.bus.disconnect(disable_torque=False)
    out=ROOT/'logs/diagnostics'/('rest_servo_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    out.write_text(json.dumps(report,indent=2));print(json.dumps({'file':str(out),**report},indent=2))

if __name__=='__main__':main()
