"""Offline single-target contracts: no RPC, pixels, flight, or weakened safety gates."""
import copy
import math
import unittest
from test_landmark_maneuvers import request, compile_plan, InputError
from single_target_test_helpers import numeric_phases
from single_target_task import arrival_terminal_report, landing_centroid_report, registered_target_report
from single_target_camera import SingleTargetCameraRig
from test_landmark_framing import FakeSocketCamera, qyaw
from test_landing import LandingTests, grid
from avoidance import AvoidanceError


def task(kind='arrival_end', target='长椅附近', count=4, formation='纵队'):
    r=request(count,formation,target,'near_land' if kind=='near_land' else 'bypass')
    if kind=='arrival_end':
        r['instruction']=f'{count}架无人机{formation}编队起飞8米，飞到{target}，悬停3秒，结束任务。'
    elif kind=='bypass_end':
        r['instruction']=f'{count}架无人机{formation}编队起飞8米，从左侧绕过{target}，悬停3秒，结束任务。'
    else:
        r['instruction']=r['instruction'].replace('起飞4米','起飞8米')
    return r


class PhaseContracts(unittest.TestCase):
    def test_matrix_preserves_label_and_every_numerical_leg(self):
        for n,f in ((4,'纵队'),(5,'V字'),(6,'圆形')):
            for kind in ('arrival_end','bypass_end','near_land'):
                with self.subTest(count=n,kind=kind):
                    raw=task(kind,'长椅',n,f);before=copy.deepcopy(raw);p=compile_plan(raw)
                    self.assertEqual(raw,before);self.assertEqual(p['request']['instruction'],raw['instruction'])
                    nr=copy.deepcopy(raw);nr['instruction']=p['instruction_resolution']['numeric_instruction']
                    expected=compile_plan(nr,_allow_arrival_end=kind!='near_land')
                    self.assertEqual(numeric_phases(p),expected['phases'])
                    self.assertFalse(p['terminal_contract']['return_to_spawn'])
                    self.assertFalse(p['instruction_resolution']['visual_processing_enabled'])
                    self.assertTrue(p['instruction_resolution']['obstacle_avoidance_required'])
                    self.assertLessEqual(len(p['phases']),25)
                    if kind!='near_land':
                        self.assertNotIn('land',[x['kind'] for x in p['phases']])
                        self.assertEqual(p['phases'][-1]['single_target_role'],'forward_verify')
                        self.assertEqual(p['terminal_contract']['completion_cleanup'],'paused_simulation_keep_control')
                    for i,x in enumerate(p['phases']):
                        if 'numeric_phase_index' not in x:
                            self.assertEqual(x['kind'],'hover')
                            if i:self.assertEqual(x['targets'],p['phases'][i-1]['targets'])

    def test_all_phases_level_forward_without_target_gaze(self):
        for kind in ('arrival_end','bypass_end','near_land'):
            p=compile_plan(task(kind));c=p['terminal_contract']
            self.assertTrue(all(x['camera_mode']=='level_motion_forward' for x in p['phases']))
            self.assertEqual(c['camera_policy'],'constant_level_motion_forward')
            self.assertFalse(c['camera_reset_required'])
            self.assertEqual(p['instruction_resolution']['target_framing']['active_phase_indices'],[])
            self.assertNotIn('reset_phase_index',c)
            self.assertEqual(p['phases'][c['camera_verification_phase_index']]['single_target_role'],'forward_verify')

    def test_nearby_is_not_silently_same_as_overhead(self):
        near=compile_plan(task());over=compile_plan(task(target='长椅'))
        self.assertNotEqual(near['instruction_resolution']['goal_world_ned_xy_m'],over['instruction_resolution']['goal_world_ned_xy_m'])
        self.assertEqual(over['instruction_resolution']['goal_world_ned_xy_m'],[-102.,-6.])

    def test_bypass_stays_forward_in_fixed_side_frame(self):
        p=compile_plan(task('bypass_end','长椅'))
        self.assertTrue(any(x['single_target_role']=='bypass' for x in p['phases']))
        self.assertTrue(all(x['camera_mode']=='level_motion_forward' for x in p['phases']))
        self.assertEqual(p['instruction_resolution']['bypass_side_frame'],'fixed_at_bypass_entry_heading_world_positive_x')

    def test_formation_phase_uses_one_body_heading_without_changing_slots(self):
        p=compile_plan(task('arrival_end','长椅',5,'V字'))
        resolution=p['instruction_resolution']
        index=resolution['formation_phase_index']
        phase=p['phases'][index]
        expected=resolution['translation_world_ned_xy_m']
        hints=phase['body_heading_hint_xy']
        self.assertEqual(set(hints),set(phase['targets']))
        self.assertTrue(all(hint==expected for hint in hints.values()))
        numeric=copy.deepcopy(p['request'])
        numeric['instruction']=resolution['numeric_instruction']
        baseline=compile_plan(numeric,_allow_arrival_end=True)
        self.assertEqual(phase['targets'],baseline['phases'][phase['numeric_phase_index']]['targets'])
        self.assertFalse(p['terminal_contract']['return_to_spawn'])

    def test_all_outbound_move_phases_use_common_formation_heading(self):
        p=compile_plan(task('arrival_end','长椅',5,'V字'))
        resolution=p['instruction_resolution']
        expected=resolution['translation_world_ned_xy_m']
        for index in [resolution['formation_phase_index'], *resolution['outbound_phase_indices']]:
            phase=p['phases'][index]
            self.assertEqual(phase['kind'],'move')
            self.assertEqual(set(phase['body_heading_hint_xy']), set(phase['targets']))
            self.assertTrue(all(hint == expected for hint in phase['body_heading_hint_xy'].values()))

    def test_post_formation_hover_keeps_common_formation_heading(self):
        p=compile_plan(task('arrival_end','长椅',5,'V字'))
        resolution=p['instruction_resolution']
        expected=resolution['translation_world_ned_xy_m']
        for index,phase in enumerate(p['phases']):
            if index < resolution['formation_phase_index'] or phase['kind'] != 'hover':
                continue
            self.assertEqual(set(phase['body_heading_hint_xy']), set(phase['targets']))
            self.assertTrue(all(hint == expected for hint in phase['body_heading_hint_xy'].values()))

    def test_near_land_keeps_landing_and_centroid_constraint(self):
        p=compile_plan(task('near_land'));c=p['terminal_contract']
        self.assertEqual(p['phases'][-1]['kind'],'land');self.assertEqual(c['terminal_mode'],'near_land')
        self.assertTrue(all(x['camera_mode']=='level_motion_forward' for x in p['phases']))
        self.assertEqual(c['landing_centroid_tolerance_m'],.5)

    def test_fingerprint_roundtrip_and_stale_rejection(self):
        r=task();p=compile_plan(r);r['landmark_resolution_sha256']=p['instruction_resolution']['resolution_sha256']
        self.assertEqual(compile_plan(r),p)
        r['instruction']=r['instruction'].replace('8米','6米')
        with self.assertRaises(InputError):compile_plan(r)

    def test_reject_multitask_unknown_actions_and_client_contracts(self):
        for text in ('4架无人机纵队编队起飞8米，飞到长椅再飞到邮箱，悬停3秒，结束任务。',
                     '4架无人机纵队编队起飞8米，飞到长椅，拍照，悬停3秒，结束任务。'):
            r=task();r['instruction']=text
            with self.assertRaises(InputError):compile_plan(r)
        for field in ('terminal_contract','single_target_contract','camera_phase_contract','instruction_resolution'):
            r=task();r[field]={}
            with self.assertRaises(InputError):compile_plan(r)

    def test_ordinary_numeric_still_requires_landing(self):
        r=task();r['instruction']='4架无人机纵队编队起飞8米，向前飞10米，悬停3秒，结束任务。'
        with self.assertRaises(InputError):compile_plan(r)

    def test_registered_actor_live_pose_required(self):
        p=compile_plan(task());expected=p['instruction_resolution']['actor_world_ned_m']
        self.assertTrue(registered_target_report(p,expected)['pass'])
        self.assertEqual(p['instruction_resolution']['target_actor_name'],'LMHubV1_bench')
        for actual in ([float('nan')]*3,[expected[0]+1,*expected[1:]],[],None):
            self.assertFalse(registered_target_report(p,actual)['pass'])

    def test_avoidance_cannot_be_disabled(self):
        r=task();r['capture']['obstacle_avoidance_enabled']=False
        with self.assertRaises(InputError):compile_plan(r)


class TerminalContracts(unittest.TestCase):
    def setUp(self):
        self.p=compile_plan(task());self.pos=copy.deepcopy(self.p['phases'][-1]['targets'])
        self.speeds={n:0. for n in self.pos};self.stamps={n:1000000000 for n in self.pos}

    def report(self,**kw):
        args=dict(paused=True,camera_verified=True,completed=True);args.update(kw)
        return arrival_terminal_report(self.p,self.pos,self.speeds,self.stamps,**args)

    def test_full_fleet_pass_does_not_claim_landing_or_disarm(self):
        r=self.report();self.assertTrue(r['pass']);self.assertFalse(r['landing_claimed']);self.assertFalse(r['disarm_requested'])

    def test_requires_pause_reset_and_completion(self):
        for k in ('paused','camera_verified','completed'):
            self.assertFalse(self.report(**{k:False})['pass'])

    def test_first_vehicle_is_not_whole_fleet(self):
        for n in list(self.pos)[1:]:self.pos[n][0]+=3
        self.assertFalse(self.report()['pass'])

    def test_missing_unsynced_nonfinite_and_speed_rejected(self):
        originals=copy.deepcopy((self.pos,self.speeds,self.stamps))
        for fail in ('missing','unsynced','nonfinite','speed','slot'):
            self.pos,self.speeds,self.stamps=copy.deepcopy(originals)
            if fail=='missing':del self.pos['Drone4']
            elif fail=='unsynced':self.stamps['Drone4']+=1
            elif fail=='nonfinite':self.pos['Drone4'][0]=float('nan')
            elif fail=='speed':self.speeds['Drone4']=.2
            else:self.pos['Drone1'][0]-=.3;self.pos['Drone4'][0]+=.3
            self.assertFalse(self.report()['pass'],fail)

    def test_landing_centroid_requires_full_fleet(self):
        p=compile_plan(task('near_land'));pos=copy.deepcopy(p['phases'][-1]['targets'])
        self.assertTrue(landing_centroid_report(p,pos)['pass'])
        for n in list(pos)[1:]:pos[n][0]+=2
        self.assertFalse(landing_centroid_report(p,pos)['pass'])
        del pos['Drone4'];self.assertFalse(landing_centroid_report(p,pos)['pass'])

    def test_landing_search_preserves_centroid(self):
        fixture=LandingTests().fixture(blocked=(40,));fixture[0].centroid_constraint={'goal_xy':[0,4.5],'tolerance_m':.5}
        c=LandingTests().begin(fixture)
        center=[sum(p[k] for p in c.targets.values())/4 for k in (0,1)]
        self.assertLessEqual(math.dist(center,[0,4.5]),.5)
        self.assertTrue(all(math.dist(c.targets[n][:2],fixture[-1][n][:2])>.5 for n in c.targets))

    def test_no_centroid_preserving_landing_fails_closed(self):
        fixture=LandingTests().fixture();fixture[0].centroid_constraint={'goal_xy':[100,100],'tolerance_m':.5}
        with self.assertRaises(AvoidanceError):LandingTests().begin(fixture)


class CameraContracts(unittest.TestCase):
    def setUp(self):
        self.p=compile_plan(task());self.fake=FakeSocketCamera();self.fake.bp=[-118.,-6.,-3.5]
        get=self.fake.getMultirotorState
        self.velocity=[0.,0.,0.]
        def state(**kw):
            s=get(**kw);s.kinematics_estimated.linear_velocity=self.fake.api.Vector3r(*self.velocity);return s
        self.fake.getMultirotorState=state
        self.rig=SingleTargetCameraRig(self.fake,self.fake.api,self.p,['Drone1'],{'Drone1':[0,0,0]})
        self.t=0.

    def phase(self,role):return next(i for i,p in enumerate(self.p['phases']) if p['single_target_role']==role)

    def step(self,phase):
        self.rig.prepare(phase,self.t,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.rig.observe('Drone1',self.fake.response(),phase)
        row=self.rig.records['Drone1'];self.fake.bq=qyaw(row['actual_yaw_degrees']+row['yaw_rate_deg_s']*.02);self.t+=.02
        return row

    def test_camera_state_readback_preserves_alignment_between_rgb_samples(self):
        phase=self.phase('arrival_hold')
        self.velocity=[0,0,0]
        for _ in range(1000):
            self.step(phase)
            if self.rig.aligned():break
        self.assertTrue(self.rig.aligned())
        image_count=self.rig.measurement_counts['rgb_frames']
        self.rig.prepare(phase,self.t,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.assertFalse(self.rig.aligned())
        self.rig.observe_state('Drone1',phase)
        self.assertTrue(self.rig.aligned())
        self.assertEqual(self.rig.records['Drone1']['measurement_source'],'camera_state')
        self.assertEqual(self.rig.measurement_counts['rgb_frames'],image_count)
        self.assertEqual(self.rig.measurement_counts['camera_state_readbacks'],1)

    def test_camera_state_readback_cannot_certify_the_first_video_frame(self):
        phase=self.phase('arrival_hold')
        self.rig.initial_visibility_verified=True
        self.rig.prepare(phase,0.,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.rig.observe_state('Drone1',phase)
        self.assertEqual(self.rig.first_frame_verified,set())

    def test_level_forward_closed_loop_and_terminal_pose(self):
        transit=self.phase('transit');self.velocity=[0,1,0];self.fake.bq=qyaw(90)
        self.assertTrue(self.step(transit)['motion_forward_aligned'])
        self.velocity=[0,0,0]
        for role in ('arrival_gate','arrival_hold','forward_verify'):
            phase=self.phase(role)
            for _ in range(1000):
                self.step(phase)
                if self.rig.aligned():break
            self.assertTrue(self.rig.aligned(),role);self.rig.phase_completed(phase)
        self.assertAlmostEqual(self.rig.records['Drone1']['camera_reference_heading_degrees'],90)
        self.rig.restore();self.assertTrue(self.rig.report()['pass'])

    def test_arbitrary_body_roll_pitch_and_yaw_do_not_set_view(self):
        from landmark_framing import multiply
        from single_target_camera import orientation_error
        for yaw in (-170,-45,0,90,179):
            for pitch in (-30,0,25):
                for roll in (-20,0,35):
                    heading=yaw+70;self.velocity=[math.cos(math.radians(heading)),math.sin(math.radians(heading)),.7]
                    y=math.radians(pitch)/2;x=math.radians(roll)/2
                    self.fake.bq=multiply(multiply(qyaw(yaw),[0,math.sin(y),0,math.cos(y)]),[math.sin(x),0,0,math.cos(x)])
                    self.rig.prepare(self.phase('transit'),self.t,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
                    self.rig.observe('Drone1',self.fake.response(),self.phase('transit'));self.t+=.02
                    row=self.rig.records['Drone1']
                    self.assertTrue(row['level_forward_verified']);self.assertTrue(row['motion_forward_aligned'])
                    self.assertLess(orientation_error(row['actual_camera_quaternion_xyzw'],qyaw(heading)),.00001)
        self.rig.restore();self.assertTrue(self.rig.restore_verified)

    def test_lateral_backward_and_low_speed_motion_track_velocity_not_nose(self):
        from landmark_framing import yaw_degrees
        for velocity,heading in (([0,1,0],90),([-1,0,0],180),([0,-.1,1],-90)):
            self.fake.bq=qyaw(0);self.velocity=velocity
            row=self.step(self.phase('transit'))
            self.assertTrue(row['motion_forward_aligned']);self.assertTrue(self.rig.aligned())
            self.assertAlmostEqual(abs(yaw_degrees(row['actual_camera_quaternion_xyzw'])),abs(heading))
            self.assertAlmostEqual(row['motion_heading_error_degrees'],0)

    def test_formation_body_yaw_uses_common_route_not_slot_velocity(self):
        p=copy.deepcopy(self.p)
        phase=self.phase('transit')
        goal=[1.,1.]
        p['phases'][phase]['body_heading_hint_xy']={'Drone1':goal}
        rig=SingleTargetCameraRig(self.fake,self.fake.api,p,['Drone1'],{'Drone1':[0,0,0]})
        expected=math.degrees(math.atan2(goal[1],goal[0]))
        self.velocity=[0.,1.,0.]
        rig.prepare(phase,0.,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        row=rig.records['Drone1']
        self.assertEqual(row['body_heading_source'],'formation_target_vector')
        self.assertAlmostEqual(row['body_heading_target_degrees'],expected)
        self.assertNotAlmostEqual(row['body_heading_target_degrees'],90.)
        self.assertAlmostEqual(row['camera_reference_heading_degrees'],90.)

    def test_hover_and_vertical_motion_retain_last_measured_heading(self):
        from landmark_framing import yaw_degrees
        self.fake.bq=qyaw(0);self.velocity=[0,1,0];self.step(self.phase('transit'))
        for vel in ([0,0,0],[0,0,2],[.01,0,0]):
            self.fake.bq=qyaw(-90);self.velocity=vel
            row=self.step(self.phase('arrival_hold'))
            self.assertAlmostEqual(yaw_degrees(row['actual_camera_quaternion_xyzw']),90)
            self.assertEqual(row['camera_heading_source'],'last_motion_or_initial_body')
            self.assertTrue(self.rig.aligned())

    def test_reinitialization_accepts_last_motion_camera_not_body_forward(self):
        self.fake.cq=qyaw(90)
        rig=SingleTargetCameraRig(self.fake,self.fake.api,self.p,['Drone1'],{'Drone1':[0,0,0]})
        self.assertIn('Drone1',rig.mounts)
        self.assertEqual(rig.command_offsets['Drone1'],[0,0,0])

    def test_actual_tilted_capture_rejected(self):
        from landmark_framing import multiply
        phase=self.phase('transit');self.step(phase)
        self.fake.cq=multiply(self.fake.cq,[0,math.sin(.1),0,math.cos(.1)])
        self.rig.observe('Drone1',self.fake.response(),phase)
        self.assertFalse(self.rig.aligned())
        with self.assertRaises(RuntimeError):self.rig.phase_completed(phase)

    def test_actual_camera_not_command_is_audited(self):
        phase=self.phase('transit');self.velocity=[0,1,0];self.fake.bq=qyaw(0)
        self.rig.prepare(phase,self.t,{'Drone1':self.fake.bp},{'Drone1':self.fake.getMultirotorState()})
        self.fake.cq=qyaw(0) # Sensor says camera stayed at body-forward: reject.
        self.rig.observe('Drone1',self.fake.response(),phase)
        row=self.rig.records['Drone1']
        self.assertFalse(row['motion_forward_aligned']);self.assertAlmostEqual(row['motion_heading_error_degrees'],90)
        with self.assertRaises(RuntimeError):self.rig.phase_completed(phase)

    def test_no_translation_braking_for_camera_or_body_alignment(self):
        self.step(self.phase('transit'))
        original={'Drone1':[0.,1.,0.]};before=copy.deepcopy(original)
        self.assertEqual(self.rig.limit_translation(original),before)
        self.assertEqual(original,before)
        self.rig.note_safe_commands({'Drone1':[0,1,0]})
        row=self.step(self.phase('transit'))
        # An intended next direction is not actual motion; no speculative pan.
        self.assertAlmostEqual(row['camera_reference_heading_degrees'],0)

    def test_avoidance_output_is_observed_not_overwritten(self):
        self.step(self.phase('transit'));safe={'Drone1':[-.5,1.,.2]};before=copy.deepcopy(safe)
        self.rig.note_safe_commands(safe);self.assertEqual(safe,before)
        self.assertEqual(self.rig.records['Drone1']['safe_velocity_command_ned_mps'],safe['Drone1'])

    def test_target_coordinates_do_not_affect_camera(self):
        phase=self.phase('arrival_hold');first=self.step(phase)
        self.rig.controller.target=[self.fake.bp[0]+.46,self.fake.bp[1],500.]
        second=self.step(phase)
        self.assertEqual(first['desired_camera_world_quaternion_xyzw'],second['desired_camera_world_quaternion_xyzw'])
        self.assertEqual(first['desired_yaw_degrees'],second['desired_yaw_degrees'])
        self.assertIsNone(second['look_at_world_ned_m'])
        self.assertTrue(self.rig.aligned())

if __name__=='__main__':unittest.main()
