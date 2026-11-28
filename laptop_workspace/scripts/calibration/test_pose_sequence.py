"""Offline safety/coordination tests; no physical devices are accessed."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
import pose_sequence as ps
from pose_sequence_request import request_capture


class Tests(unittest.TestCase):
    def setUp(self):
        self.cfg=ps.load_cfg();self.cal=json.loads(ps.CAL.read_text())
        self.plan=json.loads((ps.ROOT/'config/calibration/pose_sequence_30.json').read_text())
        self.evidence=dict(calibration_hash=ps.fingerprint(self.cal),mapping_hash=ps.fingerprint(ps.mapping_key(self.cfg)),
                           visual_pose_match=True,directions={n:True for n in ps.ARM})

    def test_unreviewed_plan_blocks(self):
        with self.assertRaisesRegex(ValueError,'reviewed'):
            ps.validate_authorization(self.plan,self.evidence,self.cfg,self.cal)

    def test_missing_direction_blocks(self):
        self.evidence['directions']['wrist_roll']=False
        with self.assertRaisesRegex(ValueError,'incomplete'):
            ps.validate_authorization(self.plan,self.evidence,self.cfg,self.cal)

    def test_calibration_change_blocks(self):
        self.cal['wrist_roll']['homing_offset']+=1
        with self.assertRaisesRegex(ValueError,'stale'):
            ps.validate_authorization(self.plan,self.evidence,self.cfg,self.cal)

    def test_all_planned_paths_and_large_transition_rejection(self):
        self.plan['reviewed']=True
        if self.plan.get('entry_from_rest'):self.plan['entry_from_rest']['reviewed']=True
        ps.validate_authorization(self.plan,self.evidence,self.cfg,self.cal)
        self.plan['poses_degrees'][1][0]+=40
        with self.assertRaisesRegex(ValueError,'8 degree'):
            ps.validate_authorization(self.plan,self.evidence,self.cfg,self.cal)

    def test_capture_request_locks_to_live_pose(self):
        with tempfile.TemporaryDirectory() as t:
            run=Path(t);(run/'requests').mkdir()
            state=dict(session_id='test-session',state='holding',pose_number=4,accepted=False,heartbeat=time.time())
            (run/'status.json').write_text(json.dumps(state))
            request=request_capture(run)
            self.assertEqual(request['pose_number'],4);self.assertEqual(request['session_id'],'test-session')
            for update,reason in [({'state':'moving'},'not holding'),({'state':'holding','accepted':True},'already accepted'),({'accepted':False,'heartbeat':0},'stale')]:
                state.update(update);(run/'status.json').write_text(json.dumps(state))
                with self.assertRaisesRegex(RuntimeError,reason):request_capture(run)

    def test_goals_seeded_and_profile_restored_on_partial_enable_fault(self):
        class Bus:
            is_connected=True
            def __init__(self):self.events=[];self.torque={n:0 for n in ps.ARM};self.reg={}
            def read(self,r,n,normalize=False):return self.reg.get((n,r),0)
            def sync_read(self,r,motors=None,normalize=False):
                return self.torque.copy() if r=='Torque_Enable' else {n:2000 for n in ps.ARM}
            def write(self,r,n,v,normalize=False):
                self.events.append((r,n,v));self.reg[n,r]=v
                if r=='Torque_Enable':self.torque[n]=v
            def enable_torque(self,names):
                self.events.append(('ENABLE',list(names)));self.torque[names[0]]=1
                raise RuntimeError('simulated partial enable failure')
            def disable_torque(self,names):
                self.events.append(('DISABLE',list(names)));self.torque={n:0 for n in ps.ARM}
            def disconnect(self,disable_torque=False):self.is_connected=False
        hw=ps.Hardware.__new__(ps.Hardware);hw.bus=Bus();hw.original={};hw.enabled=False
        hw.read=lambda:np.zeros(5);hw.checks=type('Checks',(),{'pose':lambda self,q:None})()
        with self.assertRaisesRegex(RuntimeError,'partial enable'):hw.enable()
        before_enable=hw.bus.events[:hw.bus.events.index(('ENABLE',ps.ARM))]
        self.assertEqual({x[1] for x in before_enable if x[0]=='Goal_Position'},set(ps.ARM))
        self.assertTrue(hw.close());self.assertFalse(hw.bus.is_connected)
        self.assertTrue(all(hw.bus.reg[n,'Acceleration']==0 and hw.bus.reg[n,'Goal_Velocity']==0 for n in ps.ARM))
        self.assertFalse(any(e[0] in ('Torque_Limit','Homing_Offset','P_Coefficient') for e in hw.bus.events))

    def test_rest_route_and_limits(self):
        import rest_transition as rt
        entry=self.plan['entry_from_rest']
        checks=rt.validate_entry(entry,self.plan,self.cfg,self.cal,require_review=False)
        self.assertEqual(len(self.plan['poses_degrees']),30)
        self.assertLessEqual(np.max(np.abs(np.diff(entry['waypoints_degrees'],axis=0))),5.1)
        with self.assertRaises(ValueError):checks.normal.pose(entry['rest_degrees'])
        with self.assertRaisesRegex(ValueError,'review'):rt.validate_entry(entry,self.plan,self.cfg,self.cal)
        altered=copy.deepcopy(entry);altered['source_rest_raw']['elbow_flex']=self.cal['elbow_flex']['range_max']+13
        with self.assertRaisesRegex(ValueError,'bounded'):rt.validate_entry(altered,self.plan,self.cfg,self.cal,False)
        altered=copy.deepcopy(entry);altered['startup_elbow_goal_raw']+=10
        with self.assertRaisesRegex(ValueError,'recovery'):rt.validate_entry(altered,self.plan,self.cfg,self.cal,False)

    def test_rest_lowering_rejected(self):
        import rest_transition as rt
        entry=self.plan['entry_from_rest'];q=np.array(entry['waypoints_degrees'][1])
        checks=rt.RestLiftChecks(self.cfg,self.cal,self.plan,entry['rest_degrees'])
        target=q.copy();target[1]+=4
        with self.assertRaisesRegex(ValueError,'lift'):checks.path(q,target)

    def test_invalid_startup_override_never_writes(self):
        class Bus:
            def sync_read(self,*a,**kw):return {n:2000 for n in ps.ARM}
            def write(self,*a,**kw):raise AssertionError('Invalid recovery wrote a motor')
        hw=ps.Hardware.__new__(ps.Hardware);hw.bus=Bus();hw.cal=self.cal
        hw.read=lambda:np.zeros(5);hw.checks=type('Checks',(),{'pose':lambda self,q:None})()
        for override in ({'shoulder_lift':2000},{'elbow_flex':4000}):
            with self.assertRaises(ValueError):hw.enable(override)

    def test_rest_runtime_moves_one_joint_and_reaches_start(self):
        import rest_transition as rt
        entry=copy.deepcopy(self.plan['entry_from_rest']);entry['reviewed']=True
        cal=self.cal
        class Fake:
            def __init__(self):
                self.q=np.array(entry['rest_degrees']);self.steps=0
                self.bus=type('Bus',(),{'read':lambda bus,*a,**kw:entry['source_rest_raw']['elbow_flex']})()
            def read(self):return self.q.copy()
            def health(self):self.checks.pose(self.q);return self.read()
            def enable(self,startup_goals_raw):self.q=np.array(entry['waypoints_degrees'][1])
            def move(self,target,feed,joints,tolerance):
                assert len(joints)==1
                assert all(target[k]==self.q[k] for k in range(5) if k not in joints)
                self.checks.path(self.q,target);self.q=np.array(target);self.steps+=1
        hw=Fake();rt.run_entry(hw,None,entry,self.plan,self.cfg,self.cal,lambda **kw:None)
        np.testing.assert_allclose(hw.q,self.plan['home_degrees'])
        self.assertEqual(hw.steps,len(entry['waypoints_degrees'])-1)


if __name__=='__main__':unittest.main()
