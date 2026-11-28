from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus as SerialMotorsBus
names = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
bus = SerialMotorsBus(port='COM8', motors={name: Motor(i, 'sts3215', MotorNormMode.RANGE_M100_100) for i,name in enumerate(names,1)})
try:
    bus.connect()
    print('All six SO-101 motors responded.')
    print(bus.sync_read('Present_Position', normalize=False))
finally:
    if bus.is_connected:
        bus.disconnect(disable_torque=False)
