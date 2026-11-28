"""Offline tests for the post-recalibration candidate and coordinate conversion."""
import json
from copy import deepcopy
import unittest
import numpy as np
from pose_sequence import ROOT,CAL,ARM,load_cfg,JointMap,PathChecks
from rebuild_after_calibration import rebase
from rest_transition import validate_entry,run_entry

class Tests(unittest.TestCase):
    def setUp(self):
        folder=ROOT/'config/calibration/manual_20261127_185742'
        self.cal=json.loads((folder/'grip_so101_follower.json').read_text())
        self.cfg=load_cfg(folder/'rebuilt/cell.json')
        self.plan=json.loads((folder/'rebuilt/pose_sequence_30.json').read_text())

    def test_physical_coordinate_invariance(self):
        old=json.loads(CAL.read_text());oldcfg=load_cfg();newcfg,delta=rebase(old,self.cal,oldcfg)
        for q in np.random.default_rng(42).uniform(-80,80,(20,5)):
            np.testing.assert_allclose(JointMap(oldcfg['jointmap']).to_sim(q,0)[:5],JointMap(newcfg['jointmap']).to_sim(q+delta,0)[:5],atol=1e-12)
        for grip in (0,25,50,100):
            a,b=old['gripper'],self.cal['gripper']
            raw=a['range_min']+grip*(a['range_max']-a['range_min'])/100+a['homing_offset']-b['homing_offset']
            converted=(raw-b['range_min'])*100/(b['range_max']-b['range_min'])
            self.assertAlmostEqual(JointMap(oldcfg['jointmap']).to_sim(np.zeros(5),grip)[5],JointMap(newcfg['jointmap']).to_sim(delta,converted)[5])

    def test_all_paths_and_no_legacy_correction(self):
        entry=self.plan['entry_from_rest'];self.assertEqual(entry['version'],2)
        self.assertIsNone(entry['startup_elbow_goal_raw'])
        validate_entry(entry,self.plan,self.cfg,self.cal,False)
        checks=PathChecks(self.cfg,self.cal,self.plan['gripper_reference'],self.plan['max_tip_height_m'])
        prev=self.plan['home_degrees']
        for q in self.plan['poses_degrees']:checks.path(prev,q);prev=q
        self.assertEqual(len(self.plan['poses_degrees']),30)
        self.assertFalse(self.plan['reviewed'])
        with self.assertRaisesRegex(ValueError,'review'):validate_entry(entry,self.plan,self.cfg,self.cal)
        bad=deepcopy(entry);bad['startup_elbow_goal_raw']=3121
        with self.assertRaisesRegex(ValueError,'legacy'):validate_entry(bad,self.plan,self.cfg,self.cal,False)

    def test_runtime_enters_without_elbow_override(self):
        entry=deepcopy(self.plan['entry_from_rest']);entry['reviewed']=True
        class Fake:
            def __init__(self):self.q=np.array(entry['rest_degrees']);self.steps=0
            def read(self):return self.q.copy()
            def health(self):self.checks.pose(self.q);return self.read()
            def enable(self):self.health()
            def move(self,target,feed,joints,tolerance):
                assert len(joints)==1
                self.checks.path(self.q,target);self.q=np.array(target);self.steps+=1
        hw=Fake();run_entry(hw,None,entry,self.plan,self.cfg,self.cal,lambda **kw:None)
        np.testing.assert_allclose(hw.q,self.plan['home_degrees'])
        self.assertEqual(hw.steps,len(entry['waypoints_degrees'])-1)

if __name__=='__main__':unittest.main()
