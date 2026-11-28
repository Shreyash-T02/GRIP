"""No-hardware tests of startup sequencing and failure behavior."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grip_live.io_real import _safe_configure

class Bus:
    def __init__(self, calibrated=True, fail=None):
        self.is_calibrated=calibrated
        self.fail=fail
        self.events=[]
        self.motors={'shoulder_pan':None,'gripper':None}
    def event(self,name,*args):
        self.events.append((name,*args))
        if self.fail==name: raise RuntimeError('injected failure')
    def disable_torque(self): self.event('disable')
    def enable_torque(self): self.event('enable')
    def configure_motors(self): self.event('configure')
    def write(self,*args,**kwargs): self.event('write',*args)
    def read(self,*args,**kwargs): return 12
    def sync_read(self,*args,**kwargs):
        assert kwargs['normalize'] is False
        self.event('read_positions')
        return {'shoulder_pan':2200,'gripper':2047}
    def sync_write(self,*args,**kwargs):
        assert kwargs['normalize'] is False
        self.event('seed',*args)

class StartupTests(unittest.TestCase):
    def robot(self,bus):
        return SimpleNamespace(bus=bus,config=SimpleNamespace(position_p_coefficient=16,position_i_coefficient=0,position_d_coefficient=32),_grip_motor_profiles={'shoulder_pan':{'acceleration':1,'speed_ticks_s':50}})
    def test_seed_before_enable_and_profiles_applied(self):
        b=Bus();_safe_configure(self.robot(b))
        names=[e[0] for e in b.events]
        self.assertLess(names.index('seed'),names.index('enable'))
        self.assertEqual(names[-1],'enable')
        self.assertIn(('write','Goal_Velocity','shoulder_pan',50),b.events)
        self.assertIn(('write','Acceleration','shoulder_pan',1),b.events)
    def test_no_torque_when_uncalibrated(self):
        b=Bus(calibrated=False)
        with self.assertRaises(RuntimeError):_safe_configure(self.robot(b))
        self.assertEqual(b.events,[])
    def test_configuration_failure_never_enables(self):
        b=Bus(fail='configure')
        with self.assertRaises(RuntimeError):_safe_configure(self.robot(b))
        self.assertNotIn('enable',[e[0] for e in b.events])
        self.assertEqual(b.events[-1],('disable',))
    def test_seed_failure_never_enables(self):
        b=Bus(fail='seed')
        with self.assertRaises(RuntimeError):_safe_configure(self.robot(b))
        self.assertNotIn('enable',[e[0] for e in b.events])
        self.assertEqual(b.events[-1],('disable',))

if __name__=='__main__':unittest.main()
