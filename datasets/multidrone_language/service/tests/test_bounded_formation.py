"""Bounded shape changes share preview sweeps and measured runtime control."""
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError
from formation_motion import (BOUNDED_ADJUSTMENT_POLICY, FormationMotion, MAP_CLEARANCE_M,
                              heading, validate_rotated_targets, wrap)
from planner import offsets
from swarm_navigation import SwarmNavigation
from volume_navigation import GridCapacityError


def motion(kind='line', count=3):
    return FormationMotion(offsets(kind,count),0.,adjustment_policy=BOUNDED_ADJUSTMENT_POLICY)


def states_for(names, velocities, stamp, yaw=0.):
    half = math.radians(yaw)/2
    return {n:NS(timestamp=int(stamp*1e9),kinematics_estimated=NS(
        linear_velocity=NS(**dict(zip(('x_val','y_val','z_val'),velocities[n]))),
        orientation=NS(x_val=0.,y_val=0.,z_val=math.sin(half),w_val=math.cos(half))))
        for n in names}


def navigation(wall=False):
    nav=SwarmNavigation();nav.names=['Drone1','Drone2','Drone3']
    nav.motion=motion();nav.slots=nav.motion.slots
    nav.motion_policy={'schema':'safe-route-tangent-formation-v1','phase_indices':[0],
        'initial_heading_degrees':0.,'bounded_adjustment':copy.deepcopy(BOUNDED_ADJUSTMENT_POLICY)}
    nav.phase=0;nav.phase_started=0.;nav.enabled=True
    nav.goal=np.array([10.,0.,-3.]);nav.phase_start_z=-3.;nav.phase_floor_z=-2.6
    nav.flight_corridor.begin(nav.names,nav.slots,0)
    if wall:
        # A measured wall seals the bounded search domain except a 8.5 m opening.
        # A 6 m full-size lateral formation needs 8.9 m including unchanged margin;
        # 0.9 compression fits, with clear original-size rooms at both ends.
        ys=np.r_[np.arange(-75.,-4.25+.001,.25),np.arange(4.25,75.001,.25)]
        nav.remember_obstacles([[5.,float(y),-3.] for y in ys])
    center=np.array([0.,0.,-3.])
    positions={n:center+nav.slots[i] for i,n in enumerate(nav.names)}
    return nav,positions


class BoundedShapeGeometryTests(unittest.TestCase):
    def test_policy_preserves_original_slots_centroid_and_z(self):
        m=motion('v',3);base=m.base.copy()
        for factor in m.candidate_scales():
            candidate=m.clone(factor)
            self.assertLess(factor,1.)
            np.testing.assert_allclose(candidate.slots.mean(axis=0),0.,atol=1e-12)
            np.testing.assert_array_equal(candidate.slots[:,2],base[:,2])
            self.assertLessEqual(np.max(np.linalg.norm(candidate.slots-base,axis=1)),.6+1e-9)
            self.assertTrue(candidate.peer_transition_clear(base,candidate.slots,2.1))
        np.testing.assert_array_equal(m.base,base)
        self.assertEqual(m.scale,1.)

    def test_large_v_candidates_clip_instead_of_disappearing(self):
        for count in (4,5):
            m=motion('v',count)
            self.assertGreater(np.max(np.linalg.norm(m.base[:,:2],axis=1))*.1,.6)
            candidates=m.candidate_scales()
            self.assertTrue(candidates)
            self.assertEqual(len(candidates),1)
            self.assertGreater(candidates[0],.9)
            self.assertTrue(m.valid_scale(candidates[0]))
            self.assertAlmostEqual(np.max(np.linalg.norm(m.base[:,:2],axis=1))*(1-candidates[0]),.6)

    def test_out_of_bounds_scale_and_unknown_policy_rejected(self):
        m=motion()
        for factor in (.79,1.01,float('nan')):
            self.assertFalse(m.valid_scale(factor))
            with self.assertRaises(ValueError):m.clone(factor)
        bad=copy.deepcopy(BOUNDED_ADJUSTMENT_POLICY);bad['maximum_slot_displacement_m']=6.
        with self.assertRaises(ValueError):m.configure_adjustment(bad)
        rigid=FormationMotion(offsets('line',3),0.)
        self.assertEqual(rigid.candidate_scales(),[])
        self.assertFalse(rigid.valid_scale(.9))

    def test_peer_transition_checks_interior_not_only_endpoints(self):
        before=np.array([[0.,-2.,0.],[0.,2.,0.]])
        after=before[::-1]
        self.assertGreater(np.linalg.norm(before[0]-before[1]),2.1)
        self.assertGreater(np.linalg.norm(after[0]-after[1]),2.1)
        self.assertFalse(FormationMotion.peer_transition_clear(before,after,2.1))

    def test_transition_sweeps_interior_with_unchanged_radius(self):
        m=motion();nav,_=navigation()
        center=np.array([0.,0.,-3.])
        nav.remember_obstacles([[1.445,2.85,-3.]])
        self.assertTrue(nav._geometry_route_clear(center,center,slots=m.slots_at(0.,1.)))
        self.assertTrue(nav._geometry_route_clear(center,center,slots=m.slots_at(0.,.9)))
        self.assertFalse(m.transition_clear(center,0.,1.,.9,nav._geometry_route_clear))
        self.assertEqual(MAP_CLEARANCE_M,1.45)

    def test_blocked_restoration_rejects_compressed_route(self):
        nav,_=navigation();m=nav.motion.clone(.9)
        path=np.array([[0.,0.,-3.],nav.goal])
        nav.remember_obstacles([[10.,4.35,-3.]])
        self.assertTrue(m.route_clear(path,nav._planning_route_clear))
        self.assertFalse(m.trajectory_clear(path,nav._planning_route_clear))
        np.testing.assert_array_equal(path[-1],nav.goal)

    def test_shared_segments_start_and_end_nominal_and_remain_continuous(self):
        m=motion().clone(.9)
        path=np.array([[0.,0.,-3.],[5.,0.,-3.],[5.,5.,-3.]])
        parts=m.trajectory_segments(path)
        self.assertEqual(parts[0]['kind'],'formation_adjustment')
        self.assertEqual(parts[-1]['kind'],'formation_adjustment')
        np.testing.assert_allclose(parts[0]['start_world_ned_m'],path[0]+m.nominal_slots_at(0.))
        np.testing.assert_allclose(parts[-1]['end_world_ned_m'],path[-1]+m.nominal_slots_at(90.),atol=1e-10)
        for a,b in zip(parts,parts[1:]):
            np.testing.assert_allclose(a['end_world_ned_m'],b['start_world_ned_m'],atol=1e-10)
        for part in parts:
            self.assertGreaterEqual(part['radius_m'],1.45)
        self.assertGreater(m.trajectory_cost(path),m.route_cost(path))

    def test_compressed_final_targets_still_fail_rigid_arrival_validation(self):
        m=motion()
        original={str(i):p.tolist() for i,p in enumerate(m.slots)}
        compressed={str(i):p.tolist() for i,p in enumerate(m.slots_at(0.,.9))}
        with self.assertRaises(ValueError):validate_rotated_targets(original,compressed)

    def test_finer_final_heading_is_searched_after_every_coarse_failure(self):
        m=motion();goal=np.array([10.,0.,-3.]);start=np.array([0.,0.,-3.])
        def clear(a,b,slots=None,radius=1.45):
            slots=m.slots if slots is None else np.asarray(slots)
            if np.linalg.norm(np.asarray(b)-goal)<1e-8 and len(slots)==3:
                angle=wrap(heading(slots[-1],0.)-90.)
                return abs(wrap(angle-22.5))<1e-6
            return True
        route=m.bounded_approach(start,goal,clear,0.)
        self.assertIsNotNone(route)
        self.assertAlmostEqual(heading(route[-1]-route[-2],0.),22.5)
        self.assertTrue(m.trajectory_clear(route,clear))


class BoundedShapeRuntimeTests(unittest.TestCase):
    def restoration_case(self, drift=(0.,0.,-.2), *, entered=True, periodic=False):
        nav,_=navigation()
        nav.motion.scale=.9;nav.slots=nav.motion.slots
        nav.planned_motion=nav.motion.clone(.9)
        nav.path=np.array([[0.,0.,-3.],nav.goal]);nav.index=1
        nav.stats['replans']=1;nav.aligned_leg_key=(1,1)
        nav.final_approach_no_descent_radius_m=3.
        nav.adjustment_stage='restoring_formation' if entered else None
        nav.last_checked=-math.inf if periodic else 1.
        positions={n:nav.goal+nav.slots[i]+np.asarray(drift) for i,n in enumerate(nav.names)}
        targets={n:nav.goal+nav.motion.base[i] for i,n in enumerate(nav.names)}
        velocities={n:np.zeros(3) for n in nav.names}
        return nav,positions,targets,velocities

    def test_restoration_rejects_twenty_cm_height_error_on_entry_and_every_tick(self):
        for entered,periodic in ((False,False),(True,False),(True,True)):
            with self.subTest(entered=entered,periodic=periodic):
                nav,positions,targets,velocities=self.restoration_case(entered=entered,periodic=periodic)
                center=np.mean(list(positions.values()),axis=0)
                self.assertFalse(nav._planning_route_clear(center,nav.goal))
                self.assertFalse(nav._level_tracking_route_clear(center,positions,0.))
                if entered:self.assertFalse(nav._remaining_route_clear(center,positions))
                commands,info=nav.update(states_for(nav.names,velocities,1.),positions,velocities,targets,0,'move')
                self.assertTrue(all(v==[0.,0.,0.] for v in commands.values()))
                self.assertEqual(info['mode'],'braking')
                self.assertTrue(info['bounded_adjustment_guard_hold'])
                self.assertIsNone(nav.path);self.assertIsNone(nav.adjustment_stage)
                self.assertEqual(nav.motion.scale,.9)
                for n in nav.names:np.testing.assert_allclose(info['control_targets_world_ned_m'][n],positions[n])
                self.assertAlmostEqual(nav.stats['last_bounded_adjustment_tracking']['maximum_body_height_error_m'],.2)
                self.assertEqual(nav.stats['last_bounded_adjustment_tracking']['height_tracking_bound_m'],.15)

    def test_restoration_allows_five_cm_feedback_and_keeps_measured_audit(self):
        for entered in (False,True):
            with self.subTest(entered=entered):
                nav,positions,targets,velocities=self.restoration_case((0.,0.,-.05),entered=entered)
                if entered:self.assertTrue(nav._remaining_route_clear(np.mean(list(positions.values()),axis=0),positions))
                commands,info=nav.update(states_for(nav.names,velocities,1.),positions,velocities,targets,0,'move')
                self.assertEqual(info['mode'],'restoring_formation')
                self.assertTrue(all(0.<v[2]<=.2 for v in commands.values()))
                audit=nav.stats['bounded_formation_adjustments']
                self.assertAlmostEqual(audit['planned_max_slot_displacement_m'],.3)
                self.assertAlmostEqual(audit['measured_max_slot_tracking_error_m'],.05)
                self.assertAlmostEqual(audit['measured_max_body_height_error_m'],.05)
                self.assertAlmostEqual(audit['measured_min_peer_separation_m'],2.7)
                self.assertNotIn('maximum_slot_displacement_m',audit)
                # The next safe tick may advance only horizontal scale, while
                # retaining the original observation-plane altitude.
                nav.update(states_for(nav.names,velocities,1.02),positions,velocities,targets,0,'move')
                self.assertGreater(nav.motion.scale,.9)
                np.testing.assert_array_equal(nav.motion.slots[:,2],0.)

    def test_shape_feedback_applies_total_3d_and_relative_slot_bounds(self):
        for drift in ((.221,0.,0.),(.18,0.,-.14)):
            nav,positions,targets,velocities=self.restoration_case(drift)
            commands,info=nav.update(states_for(nav.names,velocities,1.),positions,velocities,targets,0,'move')
            self.assertTrue(info['bounded_adjustment_guard_hold'])
            self.assertTrue(all(v==[0.,0.,0.] for v in commands.values()))
        nav,positions,targets,velocities=self.restoration_case((0.,0.,0.))
        positions['Drone1'][0]+=.21;positions['Drone2'][0]+=.21;positions['Drone3'][0]-=.21
        self.assertFalse(nav._adjustment_tracking_clear(positions))
        self.assertGreater(nav.stats['last_bounded_adjustment_tracking']['maximum_relative_slot_tracking_error_m'],.22)

    def test_new_restoration_geometry_is_checked_on_fast_control_tick(self):
        nav,positions,targets,velocities=self.restoration_case((0.,0.,-.05))
        nav.update(states_for(nav.names,velocities,1.),positions,velocities,targets,0,'move')
        nav.remember_obstacles([[11.445,2.85,-3.]])
        previous=nav.motion.scale
        commands,info=nav.update(states_for(nav.names,velocities,1.02),positions,velocities,targets,0,'move')
        self.assertEqual(info['mode'],'braking');self.assertEqual(nav.motion.scale,previous)
        self.assertTrue(all(v==[0.,0.,0.] for v in commands.values()))
        self.assertEqual(nav.stats['last_bounded_adjustment_tracking']['reason'],'planned_shape_transition_blocked')

    def test_guard_hold_replans_from_measured_positions_without_downward_command(self):
        nav,positions,targets,velocities=self.restoration_case()
        nav.update(states_for(nav.names,velocities,1.),positions,velocities,targets,0,'move')
        with patch.object(nav,'_plan') as replan:
            commands,info=nav.update(states_for(nav.names,velocities,1.5),positions,velocities,targets,0,'move')
        replan.assert_called_once()
        self.assertIs(replan.call_args.args[0],positions)
        self.assertTrue(all(v==[0.,0.,0.] for v in commands.values()))
        self.assertEqual(nav.motion.scale,.9)
        self.assertNotEqual(info['mode'],'goal_reached')

    def test_adjustment_waits_for_stopped_fleet_before_advancing(self):
        m=motion();center=np.array([0.,0.,-3.]);actual=center+m.slots
        m.adjust_scale('test',center,.9,actual,[.2]*3,1.)
        m.adjust_scale('test',center,.9,actual,[.18]*3,1.02)
        self.assertEqual(m.scale,1.)
        self.assertFalse(m.adjustment_started)
        m.adjust_scale('test',center,.9,actual,[.14]*3,1.04)
        self.assertLess(m.scale,1.)
        self.assertTrue(m.adjustment_started)

    def test_restore_failure_still_tries_different_final_heading(self):
        nav,positions=navigation();nav.motion=nav.motion.clone(.9);nav.slots=nav.motion.slots
        nav.route_start_scale=1.
        nav.remember_obstacles([[10.,4.35,-3.]])
        start=np.mean(list(positions.values()),axis=0)
        unsafe=nav.motion.subdivide([start,nav.goal])
        safe=nav.motion.subdivide([start,[10.,-5.,-3.],nav.goal])
        self.assertTrue(nav.motion.route_clear(unsafe,nav._planning_route_clear))
        self.assertFalse(nav.motion.trajectory_clear(unsafe,nav._planning_route_clear))
        self.assertTrue(nav.motion.trajectory_clear(safe,nav._planning_route_clear))
        grid=NS(step=.5,simplify=lambda raw:raw,clear=lambda a,b:True)
        nav._grid=Mock(return_value=grid)
        nav.native.search=Mock(return_value=unsafe[:,:2])
        nav.motion.optimize_route=Mock(return_value=unsafe)
        nav.motion.bounded_approach=Mock(return_value=safe)
        nav._plan_for_motion(positions,1.,search_only=True)
        nav.motion.bounded_approach.assert_called_once()
        np.testing.assert_allclose(nav.path,safe)

    def test_capacity_failure_of_nominal_shape_does_not_skip_smaller_direct_route(self):
        nav,positions=navigation(wall=True)
        original=nav._plan_for_motion
        def candidate(*args,**kwargs):
            if nav.motion.scale==1.:
                raise GridCapacityError('nominal candidate capacity')
            return original(*args,**kwargs)
        with patch.object(nav,'_plan_for_motion',side_effect=candidate):
            nav._plan(positions,1.)
        self.assertEqual(nav.planned_motion.scale,.9)
        self.assertEqual(nav.stats['bounded_adjustment_search'][0]['result'],'search_capacity_exhausted')
        self.assertEqual(nav.stats['bounded_adjustment_capacity_rejections'][0]['scale'],1.)

    def test_new_transition_obstacle_holds_and_preserves_partial_scale(self):
        nav,positions=navigation(wall=True);nav._plan(positions,1.)
        nav.motion.scale=.95;nav.slots=nav.motion.slots
        positions={n:nav.adjustment_center+nav.slots[i] for i,n in enumerate(nav.names)}
        nav.remember_obstacles([[1.445,2.7,-3.]])
        self.assertFalse(nav._remaining_route_clear(nav.adjustment_center,positions))
        nav.request_replan()
        self.assertIsNone(nav.path);self.assertIsNone(nav.adjustment_stage)
        self.assertEqual(nav.motion.scale,.95)
        self.assertEqual(nav.mode,'braking')

    def test_virtual_shape_advances_only_when_measured_bodies_follow(self):
        m=motion();center=np.array([1.,2.,-3.]);actual=center+m.slots
        first,done=m.adjust_scale('test',center,.9,actual,[0.]*3,1.)
        np.testing.assert_array_equal(first,actual)
        self.assertFalse(done)
        following,done=m.adjust_scale('test',center,.9,actual,[0.]*3,1.02)
        self.assertLess(m.scale,1.)
        self.assertLessEqual(np.max(np.linalg.norm(following-first,axis=1)),.2*.02+1e-10)
        previous=m.scale
        lagging=following.copy();lagging[0,0]+=.16
        m.adjust_scale('test',center,.9,lagging,[0.]*3,1.04)
        self.assertEqual(m.scale,previous)
        np.testing.assert_allclose(following.mean(axis=0),center,atol=1e-12)

    def test_planner_finds_compressed_corridor_without_changing_live_shape(self):
        nav,positions=navigation(wall=True)
        self.assertFalse(nav.motion.route_clear([np.mean(list(positions.values()),axis=0),nav.goal],nav._planning_route_clear))
        nav._plan(positions,1.)
        self.assertIsNotNone(nav.path)
        self.assertEqual(nav.motion.scale,1.)
        self.assertEqual(nav.planned_motion.scale,.9)
        self.assertEqual(nav.adjustment_stage,'adjusting_formation')
        self.assertTrue(nav.planned_motion.trajectory_clear(nav.path,nav._planning_route_clear,nav.route_start_scale))
        np.testing.assert_allclose(nav.path[-1],nav.goal)
        self.assertEqual(nav.stats['routes'][-1]['route_optimization']['objective'],'estimated_travel_and_turn_seconds_then_length')

    def test_rigid_route_remains_preferred(self):
        nav,positions=navigation()
        nav._plan(positions,1.)
        self.assertEqual(nav.planned_motion.scale,1.)
        self.assertIsNone(nav.adjustment_stage)
        self.assertEqual(nav.stats['bounded_adjustment_search'],[{'scale':1.,'result':'verified'}])

    def test_partial_adjustment_replan_preserves_actual_factor(self):
        nav,positions=navigation()
        nav.motion.scale=.95;nav.slots=nav.motion.slots
        positions={n:np.array([0.,0.,-3.])+nav.slots[i] for i,n in enumerate(nav.names)}
        nav._plan(positions,1.)
        self.assertEqual(nav.motion.scale,.95)
        self.assertEqual(nav.route_start_scale,.95)
        self.assertEqual(nav.planned_motion.scale,1.)
        self.assertEqual(nav.adjustment_stage,'adjusting_formation')
        parts=nav.planned_motion.trajectory_segments(nav.path,nav.route_start_scale)
        np.testing.assert_allclose(parts[0]['start_world_ned_m'],list(positions.values()))

    def test_effective_endpoint_stays_nominal_during_adjustment(self):
        nav,_=navigation();nominal=nav.motion.slots.copy()
        nav.motion.scale=.9;nav.slots=nav.motion.slots
        targets={n:(nav.goal+nominal[i]).tolist() for i,n in enumerate(nav.names)}
        self.assertEqual(nav.effective_targets(0,'move',targets),targets)
        with self.assertRaises(AvoidanceError):
            nav.complete_phase(0,{n:nav.goal+nav.slots[i] for i,n in enumerate(nav.names)})

    def test_runtime_compresses_flies_and_restores_before_goal_reached(self):
        nav,positions=navigation(wall=True)
        nominal=nav.motion.base.copy();goal=nav.goal.copy()
        targets={n:goal+nominal[i] for i,n in enumerate(nav.names)}
        velocities={n:np.zeros(3) for n in nav.names};stages=set();minimum_scale=1.
        completed=False
        for tick in range(1,1601):
            states=states_for(nav.names,velocities,tick*.02)
            commands,info=nav.update(states,positions,velocities,targets,0,'move')
            stages.add(info.get('bounded_adjustment_stage',info['mode']))
            minimum_scale=min(minimum_scale,nav.motion.scale)
            if info.get('bounded_adjustment_stage'):
                self.assertLessEqual(max(np.linalg.norm(v) for v in commands.values()),.2+1e-9)
            if info['mode']=='goal_reached':
                self.assertAlmostEqual(nav.motion.scale,1.)
                self.assertIsNone(nav.adjustment_stage)
                nav.complete_phase(0,positions);completed=True;break
            for n in nav.names:
                velocities[n]+=.02/.25*(np.asarray(commands[n])-velocities[n])
                positions[n]+=velocities[n]*.02
        self.assertTrue(completed,'Actual velocity-lag model must settle and restore within its bounded budget')
        self.assertAlmostEqual(minimum_scale,.9)
        self.assertIn('adjusting_formation',stages);self.assertIn('restoring_formation',stages)
        self.assertEqual(nav.stats['completed_phases'],[0])
        self.assertEqual(nav.stats['bounded_formation_adjustments']['completed_restorations'],1)
        np.testing.assert_array_equal(nav.goal,goal)
        np.testing.assert_array_equal(nav.motion.base,nominal)
        self.assertLess(max(np.linalg.norm(positions[n]-targets[n]) for n in nav.names),.25)


if __name__=='__main__':unittest.main()
