"""Offline visibility gates. No UE, network, images, or aircraft control."""
import ast
import copy
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from test_single_target_phase import task, compile_plan
from test_landmark_framing import FakeSocketCamera, qyaw
from single_target_camera import SingleTargetCameraRig
from landmark_framing import yaw_degrees
from initial_visibility import make_policy, validate_policy, assess_geometry, run_gate


class VisibilityPolicy(unittest.TestCase):
    def setUp(self):
        self.plan=compile_plan(task(target='邮箱附近',formation='一字'))

    def test_contract_required_all_fleet_and_planned_heading(self):
        policy=validate_policy(self.plan)
        self.assertTrue(policy['required']);self.assertTrue(policy['all_vehicles_required'])
        phase=self.plan['phases'][policy['heading_phase_index']]
        self.assertEqual(phase['kind'],'move')
        for n,angle in policy['headings_degrees'].items():
            dx,dy=phase['heading_hint_xy'][n]
            self.assertAlmostEqual(angle,math.degrees(math.atan2(dy,dx)))
        self.assertFalse(policy['visual_processing_enabled']);self.assertFalse(policy['rgb_visibility_certified'])

    def test_no_client_downgrade_or_missing_contract(self):
        for key,value in [('required',False),('minimum_visible_rays',0),('minimum_bbox_width_fraction',0.)]:
            p=copy.deepcopy(self.plan);p['terminal_contract']['initial_visibility'][key]=value
            with self.assertRaises(ValueError):validate_policy(p)
        p=copy.deepcopy(self.plan);del p['terminal_contract']['initial_visibility']
        with self.assertRaises(ValueError):validate_policy(p)

    def test_invalid_first_navigation_is_not_default_body_yaw(self):
        p=copy.deepcopy(self.plan)
        for i in p['instruction_resolution']['outbound_phase_indices']:
            p['phases'][i]['heading_hint_xy']={n:[0,0] for n in make_policy(self.plan)['headings_degrees']}
        with self.assertRaises(ValueError):make_policy(p)

    def test_preview_fingerprint_changes_with_initial_policy(self):
        # The policy is in instruction_resolution.single_target_contract, not an un-hashed UI field.
        self.assertEqual(self.plan['instruction_resolution']['single_target_contract']['initial_visibility'],
                         self.plan['terminal_contract']['initial_visibility'])
        original=make_policy
        def changed(p):
            result=original(p);result['frame_margin_fraction']=.05;return result
        with patch('initial_visibility.make_policy',changed):
            other=compile_plan(task(target='邮箱附近',formation='一字'))
        self.assertNotEqual(self.plan['instruction_resolution']['resolution_sha256'],other['instruction_resolution']['resolution_sha256'])


class GeometryAssessment(unittest.TestCase):
    def setUp(self):
        self.plan=compile_plan(task(target='邮箱附近',formation='一字'))
        r=self.plan['instruction_resolution'];self.target=r['actor_world_ned_m']
        self.names=make_policy(self.plan)['headings_degrees']
        center=[self.target[0],self.target[1],self.target[2]-1]
        self.cameras={n:{'position_world_ned_m':[center[0]-15,center[1],center[2]],
            'quaternion_xyzw':qyaw(0),'horizontal_fov_degrees':90,'width':1920,'height':1080} for n in self.names}
        self.evidence={'nonce':'fresh','resolution_sha256':r['resolution_sha256'],
            'target':{'name':r['target_actor_name'],'actor_world_ned_m':self.target[:],
            'bounds_center_world_ned_m':center,'bounds_extent_m':[.5,.5,1.], 'hidden':False},'vehicles':{}}
        for n in self.names:
            self.evidence['vehicles'][n]={'body_registration_error_m':0.,'rays':[
                {'index':i,'sample_world_ned_m':center[:], 'traces':[
                {'complex':c,'blocking_hit':True,'actor_name':r['target_actor_name'],'start_penetrating':False} for c in (False,True)]}
                for i in range(9)]}
    def assess(self):return assess_geometry(self.plan,self.cameras,self.evidence,'fresh')
    def test_visible_whole_fleet_passes(self):
        r=self.assess();self.assertTrue(r['pass']);self.assertEqual(len(r['vehicles']),4)
    def test_one_occluded_drone_fails_whole_fleet(self):
        for ray in self.evidence['vehicles']['Drone4']['rays']:
            ray['traces'][1]['actor_name']='OtherDroneOrStreetSign'
        r=self.assess();self.assertFalse(r['pass']);self.assertTrue(r['vehicles']['Drone1']['pass']);self.assertFalse(r['vehicles']['Drone4']['pass'])
    def test_outside_fov_or_behind_rejected(self):
        for yaw in (75,180):
            self.cameras['Drone1']['quaternion_xyzw']=qyaw(yaw)
            self.assertFalse(self.assess()['pass'])
    def test_undersized_target_rejected(self):
        self.evidence['target']['bounds_extent_m']=[.01,.01,.01]
        self.assertIn('target_projection_too_small',self.assess()['vehicles']['Drone1']['reasons'])
    def test_unverified_clear_rays_do_not_mean_visible(self):
        for ray in self.evidence['vehicles']['Drone1']['rays']:
            for trace in ray['traces']:trace.update(blocking_hit=False,actor_name=None)
        self.assertFalse(self.assess()['pass'])
    def test_own_body_occlusion_is_not_target_visibility(self):
        for ray in self.evidence['vehicles']['Drone1']['rays']:
            for trace in ray['traces']:
                if trace['complex']: trace.update(actor_name='Drone1')
        self.assertFalse(self.assess()['pass'])

    def test_fewer_than_five_target_hits_rejected(self):
        for ray in self.evidence['vehicles']['Drone1']['rays'][4:]:ray['traces'][0]['start_penetrating']=True
        self.assertFalse(self.assess()['pass'])
    def test_stale_nonce_and_missing_drone_rejected(self):
        self.evidence['nonce']='old';self.assertFalse(self.assess()['pass'])
        self.evidence['nonce']='fresh';self.evidence['vehicles'].pop('Drone2');self.assertFalse(self.assess()['pass'])
    def test_moved_actor_hidden_and_invalid_bounds_rejected(self):
        for key,value in [('actor_world_ned_m',[0,0,0]),('hidden',True),('bounds_extent_m',[math.nan,1,1])]:
            old=self.evidence['target'][key];self.evidence['target'][key]=value
            self.assertFalse(self.assess()['pass']);self.evidence['target'][key]=old
    def test_duplicate_rays_and_bad_registration_rejected(self):
        self.evidence['vehicles']['Drone1']['rays'][0]['index']=1
        self.assertFalse(self.assess()['pass'])
        self.evidence['vehicles']['Drone1']['rays'][0]['index']=0
        self.evidence['vehicles']['Drone2']['body_registration_error_m']=1
        self.assertFalse(self.assess()['pass'])


class InitialCamera(unittest.TestCase):
    def setUp(self):
        self.plan=compile_plan(task(target='邮箱附近',formation='一字'))
        self.fake=FakeSocketCamera();self.fake.bp=[-118,-6,5.1];self.fake.bq=qyaw(-120)
        get=self.fake.getMultirotorState;self.velocity=[0,0,0]
        def state(**kwargs):
            s=get(**kwargs);s.kinematics_estimated.linear_velocity=self.fake.api.Vector3r(*self.velocity);return s
        self.fake.getMultirotorState=state
        self.rig=SingleTargetCameraRig(self.fake,self.fake.api,self.plan,['Drone1'],{'Drone1':[0,0,0]})
    def test_initial_navigation_then_actual_motion_and_hover(self):
        self.rig.initialize_before_arming({'Drone1':self.fake.getMultirotorState()},{'Drone1':self.fake.bp})
        angle=make_policy(self.plan)['headings_degrees']['Drone1']
        self.assertAlmostEqual(self.rig.records['Drone1']['camera_reference_heading_degrees'],angle)
        self.assertEqual(self.rig.records['Drone1']['camera_heading_source'],'verified_initial_navigation_heading')
        self.velocity=[0,0,-2]
        self.rig.prepare(0,.02,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.assertAlmostEqual(self.rig.records['Drone1']['camera_reference_heading_degrees'],angle)
        self.velocity=[0,-1,-1]
        self.rig.prepare(0,.04,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.assertAlmostEqual(self.rig.records['Drone1']['camera_reference_heading_degrees'],-90)
        self.velocity=[0,0,0]
        self.rig.prepare(0,.06,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.assertAlmostEqual(self.rig.records['Drone1']['camera_reference_heading_degrees'],-90)
        with self.assertRaises(RuntimeError):self.rig.initialize_before_arming({'Drone1':self.fake.getMultirotorState()},{'Drone1':self.fake.bp})


class Wiring(unittest.TestCase):
    def test_gate_before_arm_and_quality_requires_it(self):
        import runtime
        source=Path(runtime.__file__).read_text()
        self.assertLess(source.index('initial_visibility_report = run_gate('), source.index('c.armDisarm(True'))
        self.assertIn("checks['initial_target_geometric_visibility']",source)
    def test_ue_probe_includes_own_vehicle_and_does_not_control(self):
        import initial_visibility
        source=Path(initial_visibility.__file__).with_name('initial_visibility_ue.py').read_text()
        self.assertIn('ignored = [] if complex_trace else [byname[name]]',source)
        self.assertIn('query, complex_trace, ignored, unreal.DrawDebugTrace.NONE, False)',source)
        for forbidden in ('set_actor_location(', 'armDisarm(', 'simSetVehiclePose(', 'moveByVelocity'):
            self.assertNotIn(forbidden,source)
    def test_invalid_contract_persists_failure_without_rpc(self):
        p=compile_plan(task(target='邮箱附近'));p['terminal_contract']['initial_visibility']['required']=False
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):run_gate(None,None,p,{},None,d)
            import json
            r=json.loads((Path(d)/'initial-visibility-report.json').read_text())
            self.assertFalse(r['pass']);self.assertIn('error',r)
            with self.assertRaises(RuntimeError):run_gate(None,None,p,{},None,d)


if __name__=='__main__':unittest.main()
