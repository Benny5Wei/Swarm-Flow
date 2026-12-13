"""Synthetic contract checks, never independent or flight-capability evidence."""
import copy
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_formation_state import assess_snapshot, capture_formation_snapshot
from visual_instruction import canonical_hash, decompose
from test_visual_instruction import request, observation, FixtureBackend
from planner import compile_plan, InputError
from test_service import request as script_request

class FormationSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.r=request();self.r['source']={'type':'live_scene_rgb'}
        self.settings={'Vehicles':{n:{'X':100,'Y':i*3,'Z':4.5} for i,n in enumerate(self.r['fleet'])}}
        self.samples={n:{'timestamp_ns':1000000000,'position_local_ned_m':[0,0,0]} for n in self.r['fleet']}
        self.frames={n:{'simulation_timestamp_ns':1000000000,'camera_name':'0','rgb_sha256':'a'*64} for n in self.r['fleet']}
    def assess(self):return assess_snapshot(self.r,self.settings,self.samples,self.frames,{'scene_pid':123})
    def test_matches_only_snapshot_and_explicit_contract(self):
        result=self.assess();self.assertEqual(result['status'],'snapshot_match')
        self.assertEqual(result['contract_sha256'],canonical_hash(self.r['formation_contract']))
        self.assertEqual(result['binding']['self_state_sha256'],canonical_hash(self.samples))
        self.assertFalse(result['entire_maneuver_verified']);self.assertFalse(result['execution_authorized'])
        self.assertFalse(result['flight_readiness_verified']);self.assertFalse(result['independently_calibrated'])
    def test_actual_self_state_not_spawn_only(self):
        self.samples['Drone1']['position_local_ned_m']=[2,0,0]
        self.assertEqual(self.assess()['status'],'snapshot_mismatch')
    def test_named_roles_never_permuted(self):
        form=self.r['formation_contract']['offsets_m'];form['Drone1'],form['Drone3']=form['Drone3'],form['Drone1']
        self.assertEqual(self.assess()['status'],'snapshot_mismatch')
    def test_explicit_frame_rotation(self):
        self.r['formation_contract']['mission_yaw_rad']=math.pi/2
        self.r['formation_contract']['offsets_m']={'Drone1':[-3,0,0],'Drone2':[0,0,0],'Drone3':[3,0,0]}
        self.assertEqual(self.assess()['status'],'snapshot_match')
    def test_centroid_translation_invariant(self):
        for sample in self.samples.values():sample['position_local_ned_m']=[10,20,-3]
        self.assertEqual(self.assess()['status'],'snapshot_match')
    def test_stale_state_refused(self):
        self.samples['Drone1']['timestamp_ns']-=50000001
        self.assertEqual(self.assess()['status'],'unverified')
    def test_missing_home_not_zero_filled(self):
        del self.settings['Vehicles']['Drone1']['X']
        self.assertEqual(self.assess()['status'],'unverified')
    def test_nonfinite_state_refused(self):
        for value in (float('nan'),float('inf'),True):
            self.samples['Drone1']['position_local_ned_m']=[value,0,0]
            self.assertEqual(self.assess()['status'],'unverified')
    def test_wrong_fleet_refused(self):
        del self.samples['Drone3'];self.assertEqual(self.assess()['status'],'unverified')
    def test_no_contract_no_rpc_or_fabrication(self):
        self.r['formation_contract']=None
        result,samples=capture_formation_snapshot(object(),self.r,self.settings,self.frames,{})
        self.assertEqual(result['status'],'missing_contract');self.assertIsNone(result['snapshot_matches']);self.assertEqual(samples,{})
    def test_A_no_slots_or_rpc(self):
        self.r['formation_contract']=None;self.r['instruction_class']='A'
        result,_=capture_formation_snapshot(object(),self.r,self.settings,self.frames,{})
        self.assertEqual(result['status'],'not_applicable')
    def test_rpc_failure_does_not_create_match(self):
        result,samples=capture_formation_snapshot(object(),self.r,self.settings,self.frames,{})
        self.assertEqual(result['status'],'unverified');self.assertEqual(samples,{})
    def test_snapshot_does_not_leak_to_model_or_unlock_graph(self):
        obs=observation();obs['evidence']['formation_verification']=self.assess();backend=FixtureBackend()
        result=decompose(self.r,obs,backend)
        self.assertEqual(result['formation_verification']['status'],'snapshot_match')
        self.assertNotIn('formation_verification',backend.payload);self.assertNotIn('scene_pid',str(backend.payload))
        self.assertTrue(all(node['state']=='blocked_pending_evidence' for node in result['graph']['nodes']))
        self.assertIn('current_formation_snapshot_match',result['graph']['nodes'][1]['requires'])
        self.assertFalse(result['execution_authorized'])
    def test_replay_declared_contract_not_current_verification(self):
        result=decompose(request(),observation(),FixtureBackend())
        self.assertEqual(result['formation_verification']['status'],'unverified')
    def test_visual_draft_never_ignored_by_script_compiler(self):
        for key in ('visual_instruction_ui','instruction_mode','formation_contract','reference_view','formation_verification','execution_authorized'):
            r=script_request();r[key]={'mode':'visual'}
            with self.assertRaises(InputError):compile_plan(r)

if __name__=='__main__':unittest.main()
