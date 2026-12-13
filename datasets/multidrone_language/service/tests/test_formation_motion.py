"""Route-tangent fleet regression: slots AND bodies, turns, holds and exact centroid."""
import copy
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formation_motion import FormationMotion, rotate_slots, validate_rotated_targets, wrap
from swarm_navigation import SwarmNavigation
from motion_guard import MotionGuard
from planner import offsets, compile_plan
from landmark_arrival import LandmarkArrival
from single_target_task import arrival_terminal_report
from test_single_target_phase import task
from test_landmark_framing import FakeSocketCamera, qyaw
from single_target_camera import SingleTargetCameraRig


def states_for(names, positions, velocities, yaw, stamp):
    q = qyaw(yaw)
    return {n:NS(timestamp=int(stamp*1e9), kinematics_estimated=NS(
        position=NS(**dict(zip(('x_val','y_val','z_val'),positions[n]))),
        linear_velocity=NS(**dict(zip(('x_val','y_val','z_val'),velocities[n]))),
        orientation=NS(**dict(zip(('x_val','y_val','z_val','w_val'),q))))) for n in names}


class MotionFrameTests(unittest.TestCase):
    def test_vertical_waypoint_does_not_advance_before_safe_horizontal_departure(self):
        # Recorded mailbox failure: 22 cm arrival tolerance skipped the last
        # 13 cm of descent, violating the unchanged final-zone descent guard.
        # The valid vertical-then-horizontal route then replanned every 0.5 s.
        nav=SwarmNavigation();nav.names=['Drone1','Drone2','Drone3']
        nav.phase=0;nav.enabled=True;nav.slots=np.array(offsets('triangle',3))
        nav.motion=FormationMotion(nav.slots,0.)
        nav.goal=np.array([4.,0.,-2.]);nav.phase_start_z=-2.13
        nav.final_approach_no_descent_radius_m=3.
        nav.path=np.array([[0.,0.,-2.13],[0.,0.,-2.],[4.,0.,-2.]])
        nav.index=1;nav.stats['replans']=1;nav.aligned_leg_key=(1,1)
        nav.flight_corridor.begin(nav.names,nav.slots,0)
        center=nav.path[0].copy()
        positions={n:center+nav.slots[i] for i,n in enumerate(nav.names)}
        targets={n:nav.goal+nav.slots[i] for i,n in enumerate(nav.names)}
        velocities={n:np.zeros(3) for n in nav.names}
        self.assertTrue(nav._remaining_route_clear(center))
        self.assertFalse(nav._route_clear(center,nav.goal))
        commands,_=nav.update(states_for(nav.names,positions,velocities,0.,1.),
            positions,velocities,targets,0,'move')
        self.assertEqual(nav.index,1,'Do not abandon a valid route while its departure is unsafe')
        self.assertTrue(nav._remaining_route_clear(center))
        self.assertTrue(all(v[2]>0 and abs(v[0])<1e-9 for v in commands.values()))
        # Once the real fleet finishes enough of the vertical leg, the same
        # path may advance; no replanning, larger margin tolerance or goal shift.
        center=np.array([0.,0.,-2.01])
        positions={n:center+nav.slots[i] for i,n in enumerate(nav.names)}
        nav.update(states_for(nav.names,positions,velocities,0.,1.1),positions,velocities,targets,0,'move')
        self.assertEqual(nav.index,2)
        self.assertTrue(nav._remaining_route_clear(center))
        self.assertEqual(nav.stats['replans'],1)

    def test_final_approach_rejects_descent_inside_landmark_zone(self):
        nav=SwarmNavigation();nav.goal=np.array([10.,0.,-3.]);nav.slots=np.zeros((1,3))
        nav.final_approach_no_descent_radius_m=3.
        self.assertFalse(nav._route_clear([8.,0.,-5.],[10.,0.,-3.],points=np.empty((0,3))))
        self.assertTrue(nav._route_clear([4.,0.,-5.],[6.,0.,-3.],points=np.empty((0,3))))
        self.assertTrue(nav._route_clear([7.,0.,-3.],[10.,0.,-3.],points=np.empty((0,3))))

    def test_planning_rejects_gap_rejected_by_live_braking_envelope(self):
        # Real failure: a 1.41 m endpoint clearance passed 1.35 m planning,
        # then failed 1.45 m execution after every repeated turn.
        nav = SwarmNavigation()
        nav.goal = np.array([3., 0., 0.]); nav.slots = np.zeros((1, 3))
        nav.names = ['Drone1']; nav.enabled = True
        nav.remember_obstacles([[3., 1.41, 0.]])
        start = np.zeros(3)
        self.assertFalse(nav._route_clear(start, nav.goal))
        positions = {'Drone1': start}; velocities = {'Drone1': np.zeros(3)}
        states = states_for(nav.names, positions, velocities, 0., 1.)
        self.assertTrue(nav.map_motion_blocked(states, positions, {'Drone1': [1.5, 0., 0.]}))
        motion = FormationMotion(nav.slots, 0.)
        self.assertFalse(motion.route_clear([start, nav.goal], nav._route_clear))

    def test_recheck_uses_active_tangent_and_retains_future_obstacle_detection(self):
        nav = SwarmNavigation(); nav.slots = np.array(offsets('v', 3))
        nav.motion = FormationMotion(nav.slots, 0., 90.)
        nav.path = np.array([[0., 0., 0.], [0., 5., 0.], [5., 5., 0.]])
        nav.index = 1; nav.stats['replans'] = 1; nav.aligned_leg_key = (1, 1)
        center = np.array([.1, 4.9, 0.])
        check = Mock(return_value=True); nav._route_clear = check
        self.assertTrue(nav._remaining_route_clear(center))
        first = check.call_args_list[0]
        np.testing.assert_allclose(first.args[0], center)
        np.testing.assert_allclose(first.kwargs['slots'], nav.motion.slots_at(90.))
        # A new obstacle on a future translation still invalidates this route.
        check.side_effect = lambda a, b, **kw: not (np.allclose(a, nav.path[1]) and np.allclose(b, nav.path[2]))
        self.assertFalse(nav._remaining_route_clear(center))

    def test_active_turn_recheck_uses_frozen_pivot_and_checks_rotation(self):
        nav = SwarmNavigation(); nav.slots = np.array(offsets('v', 3))
        nav.motion = FormationMotion(nav.slots, 0., 30.)
        nav.path = np.array([[0., 0., 0.], [0., 5., 0.]])
        nav.index = 1; nav.stats['replans'] = 1; nav.aligned_leg_key = None
        nav.motion.turn_key = (1, 1); nav.motion.turn_center = np.array([.1, .1, 0.])
        nav._route_clear = Mock(return_value=True)
        nav.motion.rotation_clear = Mock(return_value=True)
        self.assertTrue(nav._remaining_route_clear(np.array([.11, .09, 0.])))
        call = nav.motion.rotation_clear.call_args
        np.testing.assert_allclose(call.args[0], nav.motion.turn_center)
        self.assertEqual(call.args[1:3], (30., 90.))
        nav.motion.rotation_clear.return_value = False
        self.assertFalse(nav._remaining_route_clear(np.array([.11, .09, 0.])))

    def test_three_to_five_line_and_v_preserve_centroid_and_spacing(self):
        for n in (3,4,5):
            for kind in ('line','v'):
                base = np.array(offsets(kind,n))
                for angle in (-170,-45,0,26.565,90,179):
                    slots = rotate_slots(base,angle)
                    np.testing.assert_allclose(slots.mean(axis=0),base.mean(axis=0),atol=1e-10)
                    for i in range(n):
                        for j in range(i):
                            self.assertAlmostEqual(np.linalg.norm(slots[i]-slots[j]), np.linalg.norm(base[i]-base[j]))
                    forward=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))])
                    if kind=='line':
                        self.assertLess(np.max(np.abs(slots[:,:2]@forward)),1e-10)
                    else:
                        np.testing.assert_allclose(slots[:,:2]@forward,base[:,0],atol=1e-10)

    def test_rigid_targets_reject_shift_shear_swap_and_missing_peer(self):
        original={str(i):p for i,p in enumerate(offsets('v',5))}
        rotated={n:p.tolist() for n,p in zip(original,rotate_slots(list(original.values()),57))}
        self.assertEqual(validate_rotated_targets(original,rotated),rotated)
        for bad in ({n:[p[0]+.1,*p[1:]] for n,p in rotated.items()},
                    {**rotated,'0':[0,0,0]}, {n:p for n,p in rotated.items() if n!='0'},
                    {**rotated,'0':rotated['1'],'1':rotated['0']}):
            with self.assertRaises(ValueError):validate_rotated_targets(original,bad)

    def test_turn_checks_swept_arc_not_just_endpoints(self):
        nav=SwarmNavigation();nav.goal=np.array([0.,0.,-2.]);nav.slots=np.array(offsets('line',5))
        m=FormationMotion(nav.slots,0.)
        nav.remember_obstacles([[-4.2426,4.2426,-2.]])
        self.assertTrue(nav._route_clear(nav.goal,nav.goal,slots=m.slots_at(0)))
        self.assertTrue(nav._route_clear(nav.goal,nav.goal,slots=m.slots_at(90)))
        self.assertFalse(m.rotation_clear(nav.goal,0.,90.,nav._route_clear))

    def test_smooth_turn_freezes_if_real_slots_lag(self):
        m=FormationMotion(offsets('line',5),0.)
        center=np.array([1.,2.,-3.]);positions=center+m.slots;last=m.heading
        for i in range(1,500):
            goals,aligned=m.align(1,center,[1,1],positions,[0]*5,[m.heading]*5,i*.02)
            self.assertLessEqual(abs(wrap(m.heading-last)),8*.02+1e-10)
            positions=goals;last=m.heading
        lagging=positions.copy();lagging[0,0]+=1.
        m.align(1,center,[0,1],lagging,[0]*5,[m.heading]*5,10.02)
        self.assertEqual(m.heading,last)
        np.testing.assert_allclose(goals.mean(axis=0),center,atol=1e-10)

    def test_rotation_feedforward_tracks_real_slots_with_velocity_lag(self):
        # A proportional controller alone takes over 200 s to rotate this
        # recorded five-aircraft route. Verify physical tracking, not just yaw.
        for count in (3, 4, 5):
            for kind in ('line', 'v'):
                with self.subTest(count=count, kind=kind):
                    names = [f'Drone{i+1}' for i in range(count)]
                    m = FormationMotion(offsets(kind, count), 0.)
                    nav = SwarmNavigation(); nav.names = names
                    center = np.array([2., -3., -4.])
                    positions = {n:center+m.slots[i] for i,n in enumerate(names)}
                    velocities = {n:np.zeros(3) for n in names}
                    yaw = 0.
                    for tick in range(1, 1501):
                        states = states_for(names, positions, velocities, yaw, tick*.02)
                        goals, aligned = m.align(1, center, [0., 1., 0.],
                            [positions[n] for n in names],
                            [np.linalg.norm(velocities[n]) for n in names], [yaw]*count, tick*.02)
                        if aligned:
                            break
                        commands = nav._commands_to_goals(states, positions,
                            {n:goals[i] for i,n in enumerate(names)},
                            {n:m.slot_velocities[i] for i,n in enumerate(names)})
                        for n in names:
                            velocities[n] += .02/.25*(np.array(commands[n])-velocities[n])
                            positions[n] += velocities[n]*.02
                        yaw += np.clip(wrap(m.heading-yaw), -45*.02, 45*.02)
                        self.assertLess(np.linalg.norm(np.mean(list(positions.values()), axis=0)-center), .02)
                        self.assertLessEqual(max(np.linalg.norm(v) for v in commands.values()), 1.5+1e-9)
                    self.assertTrue(aligned, 'rotation must finish within its estimated budget')
                    self.assertLess(tick*.02, m.turn_seconds(90.))
                    self.assertAlmostEqual(m.heading, 90.)
                    np.testing.assert_allclose(m.slot_velocities, 0., atol=1e-10)

    def test_vertical_and_stationary_motion_keep_last_heading(self):
        m=FormationMotion(offsets('v',5),0.,73.)
        for tangent in ([0,0,0],[0,0,-4]):
            goals,aligned=m.align(str(tangent),[0,0,-2],tangent,
                np.array([0,0,-2])+m.slots,[0]*5,[73]*5,1.)
            self.assertEqual(m.heading,73.)
            self.assertTrue(aligned)

    def test_bounded_approach_preserves_goal_and_checks_all_rotated_segments(self):
        m=FormationMotion(offsets('line',5),-20.)
        start=np.array([0.,0.,-2.]);goal=np.array([12.,5.,-4.])
        route=m.bounded_approach(start,goal,lambda *a,**k:True,30.)
        np.testing.assert_array_equal(route[0],start)
        np.testing.assert_array_equal(route[-1],goal)
        self.assertLessEqual(max(np.linalg.norm(b-a) for a,b in zip(route,route[1:])),6.+1e-10)
        self.assertTrue(m.route_clear(route,lambda *a,**k:True))
        self.assertIsNone(m.bounded_approach(start,goal,lambda *a,**k:False,30.))

    def test_physical_guard_sweeps_rotation_goals_not_far_future_leg(self):
        nav=SwarmNavigation();nav.enabled=True;nav.names=['Drone1'];nav.slots=np.zeros((1,3));nav.path=np.array([[0,0,0],[50,0,0]]);nav.index=1
        guard=MotionGuard();guard.ready={'Drone1'};guard.remember=Mock()
        guard.read=Mock(return_value=np.zeros((3,13)))
        pos={'Drone1':[0,0,0]};states=states_for(['Drone1'],pos,{'Drone1':[0,0,0]},0,1.)
        guard.check(None,states,pos,{'Drone1':[.1,0,0]},nav,{'control_targets_world_ned_m':{'Drone1':[0,.1,0]}})
        np.testing.assert_allclose(guard.read.call_args.args[2][-1],[0,.1,0])

    def test_measurement_detects_reported_fixed_heading_bug(self):
        m=FormationMotion(rotate_slots(offsets('line',5),-20.7256),-20.7256)
        row=m.observation(m.slots,[[1.4278,.0009,0]]*5,[-20.7256]*5)
        self.assertGreater(row['frame_motion_error_degrees'],20)
        self.assertGreater(row['maximum_body_motion_error_degrees'],20)

    def test_runtime_turns_slots_on_every_detour_leg_and_retains_final_frame(self):
        path=np.array([[0.,0.,-2.],[4.,0.,-2.],[4.,4.,-2.],[8.,6.,-2.]])
        reference=math.degrees(math.atan2(6,8))
        for count in (3,4,5):
            for kind in ('line','v'):
                with self.subTest(count=count,kind=kind):
                    nav=SwarmNavigation()
                    nav.configure_motion_frame({'instruction_resolution':{'formation_motion_policy':{
                        'schema':'safe-route-tangent-formation-v1','phase_indices':[2],
                        'initial_heading_degrees':reference}}})
                    names=[f'Drone{i+1}' for i in range(count)]
                    slots=rotate_slots(offsets(kind,count),reference)
                    positions={n:path[0]+slots[i] for i,n in enumerate(names)}
                    targets={n:path[-1]+slots[i] for i,n in enumerate(names)}
                    velocities={n:np.zeros(3) for n in names}
                    def planned(p,stamp):
                        nav.path=path.copy();nav.index=1;nav.mode='following';nav.stats['replans']+=1
                    nav._plan=planned
                    visited=set()
                    for tick in range(1,5001):
                        yaw=nav.body_heading_degrees if nav.motion is not None else reference
                        states=states_for(names,positions,velocities,yaw,tick*.05)
                        commands,info=nav.update(states,positions,velocities,targets,2,'move')
                        if info['mode']=='following':
                            visited.add(nav.index)
                            expected=math.degrees(math.atan2(*(path[nav.index]-path[nav.index-1])[[1,0]]))
                            self.assertLess(abs(wrap(nav.motion.heading-expected)),.01)
                        velocities={n:np.array(commands[n]) for n in names}
                        positions={n:positions[n]+velocities[n]*.05 for n in names}
                        if nav.mode=='goal_reached':break
                    self.assertEqual(nav.mode,'goal_reached')
                    self.assertEqual(visited,{1,2,3})
                    self.assertAlmostEqual(nav.motion.heading,math.degrees(math.atan2(2,4)),places=5)
                    final=nav.effective_targets(3,'hover',targets)
                    self.assertLess(max(np.linalg.norm(positions[n]-final[n]) for n in names),.22)
                    np.testing.assert_allclose(np.mean(list(final.values()),axis=0),path[-1],atol=1e-8)
                    self.assertEqual(nav.stats['motion_frame_audit']['misaligned_samples'],0)
                    for tick in range(10):
                        nav.update(states,positions,{n:[0,0,0] for n in names},final,3,'hover')
                    self.assertAlmostEqual(nav.motion.heading,math.degrees(math.atan2(2,4)),places=5)


class MotionContractTests(unittest.TestCase):
    def test_normal_plan_enables_dynamic_outbound_only_without_return_or_landing(self):
        p=compile_plan(task('arrival_end','长椅',5,'V字'))
        r=p['instruction_resolution'];policy=r['formation_motion_policy']
        self.assertEqual(policy['phase_indices'],r['outbound_phase_indices'])
        self.assertNotIn(r['formation_phase_index'],policy['phase_indices'])
        self.assertFalse(p['terminal_contract']['return_to_spawn'])
        self.assertFalse(any(x['kind']=='land' for x in p['phases']))
        self.assertEqual(p['terminal_contract']['completion_cleanup'],'paused_simulation_keep_control')

    def test_centroid_arrival_and_terminal_accept_only_rigid_final_frame(self):
        p=compile_plan(task('arrival_end','长椅',5,'V字'));audit=LandmarkArrival(p)
        target=p['phases'][-1]['targets'];names=list(target)
        center=np.mean(list(target.values()),axis=0)
        rotated=rotate_slots(np.array(list(target.values()))-center,75.)+center
        end={n:x.tolist() for n,x in zip(names,rotated)};speeds={n:0. for n in names}
        for i in range(1,180):
            stamps={n:int(i*.02*1e9) for n in names}
            self.assertTrue(audit.observe(audit.phase,i*.02,end,speeds,stamps,motion_targets=end))
        self.assertTrue(audit.report()['pass'])
        terminal=arrival_terminal_report(p,end,speeds,stamps,paused=True,camera_verified=True,completed=True,motion_targets=end)
        self.assertTrue(terminal['pass']);self.assertFalse(terminal['landing_claimed'])
        bad=copy.deepcopy(end);bad[names[0]][0]+=1
        self.assertFalse(audit.observe(audit.phase,4.,bad,speeds,{n:4000000000 for n in names},motion_targets=bad))

    def test_body_uses_common_dynamic_heading_not_individual_slot_velocity(self):
        p=compile_plan(task());fake=FakeSocketCamera();velocity=[0.,1.,0.]
        old=fake.getMultirotorState
        def state(**kw):
            s=old(**kw);s.kinematics_estimated.linear_velocity=fake.api.Vector3r(*velocity);return s
        fake.getMultirotorState=state
        rig=SingleTargetCameraRig(fake,fake.api,p,['Drone1'],{'Drone1':[0,0,0]})
        phase=p['instruction_resolution']['outbound_phase_indices'][0]
        rig.formation_motion_heading=0.
        rig.prepare(phase,0.,{'Drone1':fake.bp},{'Drone1':state()})
        row=rig.records['Drone1']
        self.assertEqual(row['body_heading_target_degrees'],0.)
        self.assertEqual(row['camera_reference_heading_degrees'],90.)
        self.assertEqual(row['body_heading_source'],'safe_route_tangent_formation_frame')
        velocity[:]=[0,0,0];rig.formation_motion_heading=67.
        rig.prepare(phase,.02,{'Drone1':fake.bp},{'Drone1':state()})
        self.assertEqual(rig.records['Drone1']['body_heading_target_degrees'],67.)


if __name__=='__main__':unittest.main()
