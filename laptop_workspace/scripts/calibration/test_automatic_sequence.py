"""Offline automatic collection and shutdown tests; no devices accessed."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,MagicMock
import numpy as np
import pose_sequence as ps
import grip_live.io_real as real

class Tests(unittest.TestCase):
    def run_fake(self,reject_pose=None,motion_fault=None):
        events=[];hw=MagicMock();hw.connect.return_value=np.zeros(5)
        def move(target,feed):
            i=int(target[0]);events.append(('move',i))
            if i==motion_fault:raise RuntimeError('tracking fault')
        hw.move.side_effect=move;hw.close.return_value=True;hw.motion_diagnostics=[]
        feed=MagicMock();feed.latest=(1,);feed.marker_log=[]
        cam=MagicMock();cam.info.return_value={}
        def capture(hw,feed,cam,cfg,run,i,publish):
            events.append(('capture',i))
            if i==reject_pose:raise RuntimeError('capture rejected')
            return {'accepted':True}
        plan={'home_degrees':[0]*5,'poses_degrees':[[i,0,0,0,0] for i in range(1,31)]}
        cfg={'cameras':{'d415':{'serial':'fake'}},'marker':{},'jointmap':{}}
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run'
            with patch.object(ps,'validate_authorization'),patch.object(ps,'Hardware',return_value=hw),patch.object(ps,'CameraFeed',return_value=feed),patch.object(real,'RSCamera',return_value=cam),patch.object(ps,'automatic_capture',side_effect=capture),patch('builtins.input',side_effect=AssertionError('Unexpected interactive prompt')),contextlib.redirect_stdout(io.StringIO()):
                if reject_pose or motion_fault:
                    with self.assertRaises(RuntimeError):ps.execute(plan,{},cfg,{},run,automatic=True,ready=True)
                else:ps.execute(plan,{},cfg,{},run,automatic=True,ready=True)
            state=json.loads((run/'status.json').read_text())
        hw.close.assert_called_once();cam.close.assert_called_once()
        self.assertTrue(state['torque_off'])
        return events,state

    def test_all_30_captures_before_next_move_without_prompts(self):
        events,state=self.run_fake()
        self.assertEqual(events,[(kind,i) for i in range(1,31) for kind in ('move','capture')])
        self.assertTrue(state['completed']);self.assertEqual(state['accepted_pose_count'],30)

    def test_capture_failure_never_advances(self):
        events,state=self.run_fake(reject_pose=4)
        self.assertEqual(events[-1],('capture',4));self.assertNotIn(('move',5),events)
        self.assertNotIn('completed',state)

    def test_tracking_failure_never_captures_or_retries(self):
        events,state=self.run_fake(motion_fault=2)
        self.assertEqual(events,[('move',1),('capture',1),('move',2)])

    def test_bounded_capture_retries_at_same_pose(self):
        hw=MagicMock();feed=MagicMock()
        bad={'accepted':False,'reasons':['unstable']};good={'accepted':True,'reasons':[]}
        with patch.object(ps.time,'monotonic',side_effect=range(100)),patch.object(ps,'capture',side_effect=[bad,bad,good]) as capture:
            self.assertTrue(ps.automatic_capture(hw,feed,None,{},None,7,lambda **kw:None)['accepted'])
            self.assertEqual(capture.call_count,3)
            self.assertTrue(all(call.args[-1]==7 for call in capture.call_args_list))
        hw.move.assert_not_called()
        with patch.object(ps.time,'monotonic',side_effect=range(100)),patch.object(ps,'capture',return_value=bad) as capture:
            with self.assertRaisesRegex(RuntimeError,'three|3 capture'):ps.automatic_capture(hw,feed,None,{},None,7,lambda **kw:None)
            self.assertEqual(capture.call_count,3)

    def test_optional_wrist_tuning_restores_after_pre_enable_failure(self):
        class Bus:
            is_connected=True
            model_ctrl_table={'sts3215':{}}
            def __init__(self):
                self.reg={'I_Coefficient':0,'Integral_Limit':0,'Torque_Limit':500,'P_Coefficient':16,'D_Coefficient':32,'Lock':0}
                self.torque={n:0 for n in ps.ARM};self.events=[];self.fail=True
            def sync_read(self,*a,**kw):return self.torque.copy()
            def read(self,r,n,normalize=False):return self.reg[r]
            def write(self,r,n,v,normalize=False):
                self.events.append((r,n,v))
                if r=='I_Coefficient' and v==1 and self.fail:
                    self.fail=False;raise RuntimeError('simulated tuning failure')
                if r=='Torque_Enable':self.torque[n]=v
                else:self.reg[r]=v
            def disconnect(self,disable_torque=False):self.is_connected=False
        hw=ps.Hardware.__new__(ps.Hardware);hw.bus=Bus();hw.original={};hw.enabled=False
        with self.assertRaisesRegex(RuntimeError,'tuning failure'):hw.prepare_wrist_integral()
        self.assertTrue(hw.close())
        for r,v in {'I_Coefficient':0,'Integral_Limit':0,'Torque_Limit':500,'Lock':0}.items():self.assertEqual(hw.bus.reg[r],v)
        self.assertEqual(hw.bus.events[-1],('Torque_Enable',ps.ARM[-1],0))
        self.assertFalse(hw.bus.is_connected)

    def test_both_wrist_profiles_restore_even_if_second_fails(self):
        class Bus:
            is_connected=True
            model_ctrl_table={'sts3215':{}}
            def __init__(self,fail):
                self.reg={n:{'I_Coefficient':0,'Integral_Limit':0,'Torque_Limit':cap,'P_Coefficient':16,'D_Coefficient':32,'Lock':0} for n,cap in [('wrist_flex',500),('wrist_roll',1000)]}
                self.torque={n:0 for n in ps.ARM};self.fail=fail;self.events=[]
            def sync_read(self,*a,**kw):return self.torque.copy()
            def read(self,r,n,normalize=False):return self.reg[n][r]
            def write(self,r,n,v,normalize=False):
                self.events.append((r,n,v))
                if self.fail and n=='wrist_roll' and r=='I_Coefficient' and v==1:
                    self.fail=False;raise RuntimeError('second wrist failure')
                if r=='Torque_Enable':self.torque[n]=v
                else:self.reg[n][r]=v
            def disconnect(self,disable_torque=False):self.is_connected=False
        for fail in (False,True):
            with self.subTest(fail=fail):
                hw=ps.Hardware.__new__(ps.Hardware);hw.bus=Bus(fail);hw.original={};hw.enabled=False
                hw.prepare_wrist_integral()
                self.assertEqual(hw.bus.reg['wrist_flex']['Integral_Limit'],32)
                if fail:
                    with self.assertRaisesRegex(RuntimeError,'second wrist'):hw.prepare_wrist_integral('wrist_roll')
                else:
                    hw.prepare_wrist_integral('wrist_roll')
                    self.assertEqual(hw.bus.reg['wrist_roll']['Integral_Limit'],16)
                    self.assertEqual(hw.bus.reg['wrist_roll']['Torque_Limit'],100)
                self.assertTrue(hw.close())
                for n,cap in [('wrist_flex',500),('wrist_roll',1000)]:
                    self.assertEqual(hw.bus.reg[n]['I_Coefficient'],0)
                    self.assertEqual(hw.bus.reg[n]['Integral_Limit'],0)
                    self.assertEqual(hw.bus.reg[n]['Torque_Limit'],cap)
                    self.assertEqual(hw.bus.reg[n]['Lock'],0)
                self.assertTrue(all(event[0]=='Torque_Enable' for event in hw.bus.events[-5:]))

if __name__=='__main__':unittest.main()
