"""Isolated supported wrist rotation, +3 degrees, temporary bounded integral."""
from test_wrist_integral import main,ROOT

if __name__=='__main__':
    main(joint='wrist_roll',index=4,delta=3,integral_limit=16,torque_cap=100,
         baseline_torque=1000,snapshot=ROOT/'logs/diagnostics/wrist_roll_before_integral.json')
