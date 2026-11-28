import json
from pathlib import Path
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus as SerialMotorsBus
root = Path(__file__).resolve().parents[2]
cal = json.loads((root/'config/calibration/grip_so101_follower.json').read_text())
for name, c in cal.items():
    assert 0 <= c['range_min'] < c['range_max'] <= 4095, (name,c)
    print(f"{name}: {c['range_min']} to {c['range_max']} (span {c['range_max']-c['range_min']})")
bus = SerialMotorsBus(port='COM8', motors={name: Motor(c['id'],'sts3215',MotorNormMode.RANGE_M100_100) for name,c in cal.items()}, calibration={name:MotorCalibration(**c) for name,c in cal.items()})
try:
    bus.connect()
    assert bus.is_calibrated, 'Motor calibration differs from saved file'
    print('PASS: all six motor calibrations match the saved file.')
finally:
    if bus.is_connected:
        bus.disconnect(disable_torque=False)
hardware_path = root/'config/hardware.json'
hardware = json.loads(hardware_path.read_text(encoding='utf-8-sig'))
hardware['calibrated'] = True
hardware['calibration_file'] = 'config/calibration/grip_so101_follower.json'
hardware_path.write_text(json.dumps(hardware,indent=2),encoding='utf-8')
