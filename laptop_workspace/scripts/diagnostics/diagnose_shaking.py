import json
from pathlib import Path
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus as SerialMotorsBus
root=Path(__file__).resolve().parents[2]
cal=json.loads((root/'config/calibration/grip_so101_follower.json').read_text())
bus=SerialMotorsBus(port='COM8',motors={n:Motor(c['id'],'sts3215',MotorNormMode.DEGREES) for n,c in cal.items()},calibration={n:MotorCalibration(**c) for n,c in cal.items()})
report={}
try:
    bus.connect()
    for n in cal:
        report[n]={}
        for reg in ['Torque_Enable','P_Coefficient','I_Coefficient','D_Coefficient','Acceleration','Maximum_Acceleration','Goal_Velocity','Goal_Velocity','Present_Voltage','Present_Temperature','Present_Current','Present_Load','Moving','Operating_Mode','CW_Dead_Zone','CCW_Dead_Zone','Min_Voltage_Limit','Max_Voltage_Limit']:
            if reg in bus.model_ctrl_table[bus.motors[n].model]:
                report[n][reg]=bus.read(reg,n,normalize=False)
finally:
    if bus.is_connected: bus.disconnect(disable_torque=False)
(root/'logs/diagnostics/motor_settings_latest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
