"""Preview decisions with explicit synthetic geometry, never live-flight evidence."""
import copy
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from manual_selection import SelectionStore, write_json
from formation_motion import FormationMotion, MAP_CLEARANCE_M
from selection_preview import (GeometryBridge, PreviewError, PreviewUnverified, prepare_plan,
    preview_route, route_sweeps, display_paths)
from swarm_navigation import SwarmNavigation
from test_manual_selection_contract import selection_fixture


class SyntheticGeometry:
    """Explicitly empty or blocked synthetic scene, not a runtime fallback."""
    def __init__(self, blocker=None):
        self.checked_segments = 0
        self.queries = []
        self.blocker = blocker

    def check_current(self):
        pass

    def query(self, segments):
        self.queries.extend(copy.deepcopy(segments))
        self.checked_segments += len(segments)
        result = []
        for item in segments:
            point = self.blocker(item) if self.blocker else None
            result.append({'blocked':point is not None,'start_penetrating':False,
                           'hit_position_world_ned_m':point})
        return result


class SelectionPreviewTests(unittest.TestCase):
    def plan(self):
        result, session = selection_fixture()
        offsets = {f'Drone{i+1}':[.46,0.,0.] for i in range(3)}
        plan, report = prepare_plan(result,session,offsets,Path(__file__).resolve().parents[2])
        return plan, report

    def long_plan(self, shift=150.):
        """Compile a real multi-phase request using synthetic selected geometry."""
        result, session = selection_fixture()
        result['approach']['world_ned_m'][0] += shift
        result['preflight']['approach_preview_center_world_ned_m'][0] += shift
        traces = [result['approach']['hit_record']]
        for row in result['preflight']['approach_slots']:
            row['position_world_ned_m'][0] += shift
            traces.append(row['support_hit'])
        for trace in traces:
            for key in ('impact_world_ned_m','trace_start_world_ned_m','trace_end_world_ned_m'):
                trace[key][0] += shift
        offsets = {f'Drone{i+1}':[.46,0.,0.] for i in range(3)}
        plan, _ = prepare_plan(result,session,offsets,Path(__file__).resolve().parents[2])
        self.assertGreater(len(plan['instruction_resolution']['outbound_phase_indices']),1)
        return plan

    def test_preview_uses_original_goal_and_production_altitude_with_actual_offsets(self):
        result, session = selection_fixture()
        before = copy.deepcopy(result)
        offsets = {f'Drone{i+1}':[.46,0.,.3] for i in range(3)}
        plan, altitude = prepare_plan(result,session,offsets,Path(__file__).resolve().parents[2])
        self.assertEqual(result,before)
        # A nonzero camera mount does not move the airborne formation to the
        # object middle. Start from the saved airborne formation plane.
        np.testing.assert_allclose(plan['instruction_resolution']['goal_world_ned_m'],[-75.,60.,3.])
        self.assertEqual(altitude['camera_offsets_body_m'],offsets)
        self.assertTrue(altitude['runtime_remeasurement_required'])
        self.assertFalse(altitude['flight_verified'])

    def test_missing_one_camera_measurement_rejects(self):
        result, session = selection_fixture()
        with self.assertRaisesRegex(PreviewError,'全部无人机'):
            prepare_plan(result,session,{'Drone1':[0.,0.,0.]},Path(__file__).resolve().parents[2])

    def test_terminal_anchor_warning_uses_individual_slots_without_extra_scene_queries(self):
        from single_target_camera import level_orientation
        from landmark_framing import rotate
        plan, _ = self.plan()
        route = preview_route(plan, SyntheticGeometry(), sample_route_visibility=False)
        vehicle = 'Drone2'
        heading = route['phases'][-1]['final_heading_degrees']
        q, _ = level_orientation([0.,0.,0.,1.], heading)
        offset = rotate(q, [.46,0.,0.])
        end = route['vehicle_paths'][vehicle][-1]
        anchor = [p+d for p,d in zip(end, offset)]
        anchor[2] += 1.
        plan['instruction_resolution']['target_framing']['look_at_world_ned_m'] = anchor
        bridge = SyntheticGeometry()
        bridge.camera_fovs = dict.fromkeys(route['vehicle_paths'], 90.)
        predicted = preview_route(plan, bridge, sample_route_visibility=False)
        view = predicted['terminal_fpv']
        self.assertIs(predicted['static_geometry_verified'], True)
        self.assertEqual(predicted['geometry_checked_segments'], route['geometry_checked_segments'])
        self.assertEqual(view['status'], 'risk')
        self.assertEqual([n for n,v in view['vehicles'].items() if v['outside_envelope']], [vehicle])
        self.assertAlmostEqual(view['vehicles'][vehicle]['max_view_elevation_degrees'], 59.36, places=2)
        self.assertIn('Drone2', view['warning'])

    def test_selected_heading_is_final_centroid_translation_not_only_slot_yaw(self):
        from approach_course import course, error, suffix_matches
        p,_=self.plan(); selected=73.78038206364491
        p['instruction_resolution']['selected_approach_heading_degrees']=selected
        out=preview_route(p,SyntheticGeometry())
        a=out['phases'][-1]; line=out['center_route_world_ned_m']
        self.assertAlmostEqual(a['final_heading_degrees'],selected)
        self.assertAlmostEqual(course(*line[-2:]),selected)
        self.assertTrue(suffix_matches(line,selected))
        self.assertTrue(error(-179.9,179.9)<1.)
        self.assertFalse(suffix_matches([[0,0,0],[0,2,0],[.01,2,0]],0.))
        self.assertFalse(suffix_matches([[0,0,0],[2,0,0],[2,0,-1]],0.))
        np.testing.assert_allclose(line[-1],p['instruction_resolution']['goal_world_ned_m'])

    def test_only_final_outbound_phase_is_constrained(self):
        plan=self.long_plan();r=plan['instruction_resolution'];r['selected_approach_heading_degrees']=-35.
        nav=SwarmNavigation();nav.configure_motion_frame(plan)
        for idx in r['outbound_phase_indices'][:-1]:
            nav.phase=idx;self.assertIsNone(nav.required_course)
        nav.phase=r['outbound_phase_indices'][-1];self.assertEqual(nav.required_course,-35.)

    def test_blocked_selected_direction_cannot_pass_with_another_clear_direction(self):
        plan,_=self.plan();resolution=plan['instruction_resolution'];resolution['selected_approach_heading_degrees']=0.
        # Explicit synthetic oracle: allow every segment except the selected inbound leg.
        orig=SwarmNavigation._planning_route_clear
        def clear(nav,a,b,*args,**kwargs):
            if np.allclose(b,nav.goal) and b[0]>a[0] and abs(b[1]-a[1])<1e-6:
                return False
            return orig(nav,a,b,*args,**kwargs)
        with patch.object(SwarmNavigation,'_planning_route_clear',clear):
            with self.assertRaises(PreviewUnverified) as exc:preview_route(plan,SyntheticGeometry())
        self.assertEqual(exc.exception.reason,'selected_approach_course_unverified')

    def test_wrong_measured_direction_rejected_even_with_exact_terminal_slots(self):
        from avoidance import AvoidanceError
        p,_=self.plan();p['instruction_resolution']['selected_approach_heading_degrees']=0.
        nav=SwarmNavigation();nav.configure_motion_frame(p);nav.phase=nav.approach_phase
        nav.enabled=True;nav.names=['Drone1','Drone2','Drone3'];nav.goal=np.array([1.,0.,0.]);
        nav.slots=np.array([[2.,0.,0.],[-1.,-2.,0.],[-1.,2.,0.]])
        nav.motion=FormationMotion(nav.slots,0.,0.)
        pos={n:nav.goal+slot for n,slot in zip(nav.names,nav.slots)}
        nav.approach_entry=np.array([2.,0.,0.])
        with self.assertRaisesRegex(AvoidanceError,'进场方向'):nav.complete_phase(nav.phase,pos)
        nav.approach_entry=np.zeros(3);nav.complete_phase(nav.phase,pos)
        self.assertTrue(nav.stats['terminal_approach_course']['pass'])

    def test_empty_synthetic_scene_returns_swept_full_fleet_not_capture_success(self):
        plan,_ = self.plan()
        bridge = SyntheticGeometry()
        original = copy.deepcopy(plan)
        report = preview_route(plan,bridge)
        self.assertEqual(report['status'],'ready')
        self.assertTrue(report['static_geometry_verified'])
        self.assertFalse(report['flight_verified'])
        self.assertEqual(set(report['vehicle_paths']),{'Drone1','Drone2','Drone3'})
        np.testing.assert_allclose(report['center_route_world_ned_m'][-1],[-75.,60.,3.])
        self.assertEqual(plan,original)
        sweeps = [s for s in bridge.queries if s['radius_m'] > 0]
        self.assertTrue(sweeps)
        self.assertTrue(all(s['radius_m'] >= MAP_CLEARANCE_M for s in sweeps))
        center = np.asarray(report['center_route_world_ned_m'][0])
        self.assertTrue(any(math.dist(s['start_world_ned_m'],center)>1. for s in sweeps))

    def test_long_compiled_request_previews_all_phases_to_original_final_goal(self):
        plan = self.long_plan()
        before = copy.deepcopy(plan)
        indices = plan['instruction_resolution']['outbound_phase_indices']
        self.assertEqual([p['kind'] for p in plan['phases']],['move','move','hover'])
        bridge = SyntheticGeometry()
        report = preview_route(plan,bridge)
        self.assertEqual(report['status'],'ready')
        self.assertEqual(report['phase_count'],2)
        self.assertEqual(report['outbound_phase_indices'],indices)
        self.assertEqual(report['candidate_attempts'],2)
        self.assertEqual(report['candidate_budget_scope'],'entire_outbound_route')
        np.testing.assert_allclose(report['goal_world_ned_m'],[75.,60.,3.])
        np.testing.assert_allclose(report['center_route_world_ned_m'][-1],[75.,60.,3.])
        self.assertGreaterEqual(report['route_length_m']+1e-8,math.dist([-77.,28.5,3.],[75.,60.,3.]))
        self.assertAlmostEqual(report['route_length_m'],sum(p['route_length_m'] for p in report['phases']))
        for phase in report['phases']:
            expected = np.mean(list(plan['phases'][phase['phase_index']]['targets'].values()),axis=0)
            np.testing.assert_allclose(phase['goal_world_ned_m'],expected)
            np.testing.assert_allclose(report['center_route_world_ned_m'][phase['center_route_end_index']],expected)
        np.testing.assert_allclose(np.mean([p[-1] for p in report['vehicle_paths'].values()],axis=0),[75.,60.,3.])
        self.assertTrue(any(s['radius_m']>0 and s['end_world_ned_m'][0]>50. for s in bridge.queries))
        self.assertEqual(plan,before)
        self.assertFalse(report['flight_verified'])

    def test_obstacle_only_in_second_phase_prevents_complete_ready_result(self):
        plan = self.long_plan()
        wall_x = 20.
        blocked_hits = []
        def later_wall(item):
            a,b = np.asarray(item['start_world_ned_m']),np.asarray(item['end_world_ned_m'])
            # Synthetic missed ray observation: only the subsequent full-body
            # sweeps reveal an impenetrable half-space beyond the first phase.
            if item['radius_m'] and max(a[0],b[0]) >= wall_x:
                point = a if a[0]>=wall_x else a+(b-a)*(wall_x-a[0])/(b[0]-a[0])
                blocked_hits.append(point.tolist())
                return point.tolist()
        bridge = SyntheticGeometry(later_wall)
        with patch('selection_preview.MAX_ATTEMPTS',2), self.assertRaisesRegex(PreviewError,'预算'):
            preview_route(plan,bridge)
        self.assertTrue(blocked_hits)
        self.assertTrue(all(p[0]>=wall_x-1e-6 for p in blocked_hits))
        self.assertTrue(any(s['radius_m']>0 and s['end_world_ned_m'][0]<0. for s in bridge.queries))

    def test_full_final_goal_range_is_checked_before_partial_phase_queries(self):
        plan = self.long_plan(shift=300.)
        bridge = SyntheticGeometry()
        with self.assertRaisesRegex(PreviewError,'240米'):
            preview_route(plan,bridge)
        self.assertEqual(bridge.queries,[])

    def test_phase_transition_preserves_heading_slots_and_observed_map(self):
        plan = self.long_plan()
        seen = []
        def corner_route(nav,positions,stamp):
            center = np.mean(list(positions.values()),axis=0)
            seen.append({'phase':nav.phase,'heading':nav.motion.heading,
                         'positions':copy.deepcopy(positions),'slots':nav.slots.copy(),
                         'memory':list(nav.memory.values())})
            # First phase ends along +Y. Second phase must turn from that
            # settled frame, not reset the fleet to its original 85 degrees.
            points = [center,[nav.goal[0],center[1],center[2]],nav.goal] if nav.phase==0 else [center,nav.goal]
            nav.path = np.asarray(points)
        class ObservedGeometry(SyntheticGeometry):
            def query(self,segments):
                rows = super().query(segments)
                if segments and segments[0]['radius_m']==0.:
                    rows[0].update(blocked=True,hit_position_world_ned_m=segments[0]['end_world_ned_m'])
                return rows
        with patch.object(SwarmNavigation,'_plan',new=corner_route):
            report = preview_route(plan,ObservedGeometry())
        self.assertEqual([p['phase'] for p in seen],[0,1])
        self.assertAlmostEqual(seen[0]['heading'],85.)
        self.assertAlmostEqual(seen[1]['heading'],90.)
        self.assertEqual(len(seen[0]['memory']),1)
        self.assertEqual(len(seen[1]['memory']),2)
        self.assertIn(seen[0]['memory'][0],seen[1]['memory'])
        center = np.mean(list(seen[1]['positions'].values()),axis=0)
        np.testing.assert_allclose(np.asarray(list(seen[1]['positions'].values()))-center,seen[1]['slots'],atol=1e-9)
        self.assertAlmostEqual(report['phases'][0]['final_heading_degrees'],90.)
        self.assertAlmostEqual(report['phases'][1]['initial_heading_degrees'],90.)
        boundary = report['phases'][0]['goal_world_ned_m']
        transitions = [t for t in report['turns'] if t['phase_index']==1]
        self.assertEqual(len(transitions),1)
        np.testing.assert_allclose(transitions[0]['center_world_ned_m'],boundary)
        self.assertLess(transitions[0]['degrees'],-70.)

    def test_partial_later_phase_path_is_rejected(self):
        plan = self.long_plan()
        def truncated(nav,positions,stamp):
            start = np.mean(list(positions.values()),axis=0)
            nav.path = np.asarray([start,nav.goal if nav.phase==0 else (start+nav.goal)/2])
        with patch.object(SwarmNavigation,'_plan',new=truncated), self.assertRaisesRegex(PreviewError,'原始起终点'):
            preview_route(plan,SyntheticGeometry())

    def test_each_outbound_phase_keeps_its_own_final_no_descent_zone(self):
        plan = self.long_plan()
        def descending(nav,positions,stamp):
            start = np.mean(list(positions.values()),axis=0)
            above = start.copy()
            above[2] -= .1
            nav.path = np.asarray([start,above,nav.goal])
        with patch.object(SwarmNavigation,'_plan',new=descending), self.assertRaisesRegex(PreviewError,'最终接近约束'):
            preview_route(plan,SyntheticGeometry())

    def test_rotation_preview_covers_outer_body_arc_with_sagitta(self):
        nav = SwarmNavigation()
        nav.slots = np.array([[0.,2.,0.],[0.,-2.,0.],[0.,0.,0.]])
        nav.goal = np.array([0.,4.,-3.])
        motion = FormationMotion(nav.slots,0.)
        path = np.array([[0.,0.,-3.],nav.goal])
        checks = route_sweeps(motion,path,nav._planning_route_clear)
        self.assertTrue(any(s['radius_m']>MAP_CLEARANCE_M for s in checks))
        paths,turns = display_paths(motion,path,['a','b','c'])
        self.assertAlmostEqual(turns[0]['degrees'],90.)
        self.assertGreater(len(paths['a']),45)
        self.assertTrue(any(abs(p[0])>1.4 and abs(p[1])>1.3 for p in paths['a']))

    def test_final_zone_descent_cannot_be_previewed_as_valid(self):
        nav = SwarmNavigation()
        nav.slots = np.zeros((1,3))
        nav.goal = np.array([4.,0.,-3.])
        nav.final_approach_no_descent_radius_m = 3.
        motion = FormationMotion(nav.slots,0.)
        with self.assertRaisesRegex(PreviewError,'严格'):
            route_sweeps(motion,np.array([[0.,0.,-3.1],nav.goal]),nav._planning_route_clear)

    def test_finite_clear_zigzag_over_sweep_budget_is_unverified(self):
        motion=FormationMotion(np.array([[-1.,-2.,0.],[2.,0.,0.],[-1.,2.,0.]]),0.)
        path=np.array([[i*.5,float(i%2),-3.] for i in range(101)])
        with self.assertRaises(PreviewUnverified) as caught:
            route_sweeps(motion,path,lambda *a,**k:True)
        self.assertEqual(caught.exception.reason,'sweep_budget_exhausted')
        self.assertGreater(caught.exception.diagnostics['required_segments'],8192)

    def test_blocked_scene_never_returns_success_or_moves_endpoint(self):
        plan,_ = self.plan()
        original = copy.deepcopy(plan['instruction_resolution']['goal_world_ned_m'])
        # Occupy every body sweep's start; ray samples do not fabricate free space.
        bridge = SyntheticGeometry(lambda s: s['start_world_ned_m'] if s['radius_m'] else None)
        with self.assertRaises((PreviewError,RuntimeError)):
            preview_route(plan,bridge)
        self.assertEqual(plan['instruction_resolution']['goal_world_ned_m'],original)

    def test_stale_selection_aborts_before_geometry_is_treated_as_free(self):
        plan,_ = self.plan()
        bridge = SyntheticGeometry()
        bridge.check_current = lambda: (_ for _ in ()).throw(PreviewError('selection changed'))
        with self.assertRaisesRegex(PreviewError,'selection changed'):
            preview_route(plan,bridge)

    def test_no_candidate_is_explicitly_unknown_not_geometrically_impossible(self):
        plan,_ = self.plan()
        with patch.object(SwarmNavigation,'_plan',return_value=None):
            with self.assertRaises(PreviewUnverified) as caught:
                preview_route(plan,SyntheticGeometry())
        self.assertEqual(caught.exception.reason,'search_exhausted')
        self.assertEqual(caught.exception.diagnostics['phase_index'],0)

    def test_grid_capacity_is_not_reported_as_an_obstacle(self):
        from volume_navigation import GridCapacityError
        plan,_ = self.plan()
        with patch.object(SwarmNavigation,'_plan',side_effect=GridCapacityError('synthetic capacity')):
            with self.assertRaises(PreviewUnverified) as caught:
                preview_route(plan,SyntheticGeometry())
        self.assertEqual(caught.exception.reason,'search_capacity_exhausted')

    def test_compressed_multiphase_preview_sweeps_both_transitions_and_restores_labels(self):
        plan = self.long_plan()
        original = copy.deepcopy(plan)
        maneuvers = []
        def compressed(nav,positions,stamp):
            center = np.mean(list(positions.values()),axis=0)
            nav.planned_motion = nav.motion.clone(scale=.8)
            nav.path = nav.planned_motion.subdivide([center,nav.goal])
            maneuvers.extend(nav.planned_motion.trajectory_segments(nav.path))
        bridge = SyntheticGeometry()
        with patch.object(SwarmNavigation,'_plan',new=compressed):
            report = preview_route(plan,bridge)
        self.assertTrue(report['static_geometry_verified'])
        self.assertFalse(report['flight_verified'])
        self.assertTrue(report['nominal_formation_restored'])
        self.assertEqual(len(report['formation_adjustments']),4)
        self.assertEqual([a['scale_after'] for a in report['formation_adjustments']],[.8,1.,.8,1.])
        self.assertTrue(all(a['maximum_slot_shift_m'] <= .6 for a in report['formation_adjustments']))
        names=list(report['vehicle_paths'])
        for piece in maneuvers:
            if piece['kind'] != 'formation_adjustment':
                continue
            for a,b in zip(piece['start_world_ned_m'],piece['end_world_ned_m']):
                self.assertTrue(any(s['radius_m'] >= MAP_CLEARANCE_M and
                    np.allclose(s['start_world_ned_m'],a) and np.allclose(s['end_world_ned_m'],b)
                    for s in bridge.queries))
        from formation_motion import validate_rotated_targets
        targets=plan['phases'][plan['instruction_resolution']['arrival_hover_phase_index']]['targets']
        validate_rotated_targets(targets,{n:report['vehicle_paths'][n][-1] for n in names})
        for p in plan['request']['spawn_positions_ned_m']:
            np.testing.assert_allclose(report['vehicle_paths'][p['vehicle_name']][0],[p[k] for k in ('x','y','z')])
        self.assertEqual(plan,original)

    def test_colliding_shape_transition_cannot_certify_route(self):
        plan,_ = self.plan()
        def compressed(nav,positions,stamp):
            nav.planned_motion=nav.motion.clone(scale=.8)
            nav.path=np.asarray([np.mean(list(positions.values()),axis=0),nav.goal])
        # Only a short shape transition hits this synthetic obstacle.
        hits=[]
        def blocker(s):
            distance=math.dist(s['start_world_ned_m'],s['end_world_ned_m'])
            if s['radius_m'] == MAP_CLEARANCE_M and .35 < distance < .5:
                point=((np.asarray(s['start_world_ned_m'])+s['end_world_ned_m'])/2).tolist()
                hits.append(point)
                return point
        with patch.object(SwarmNavigation,'_plan',new=compressed), patch('selection_preview.MAX_ATTEMPTS',1):
            with self.assertRaises(PreviewUnverified):
                preview_route(plan,SyntheticGeometry(blocker))
        self.assertTrue(hits)


class GeometryProtocolTests(unittest.TestCase):
    def exercise(self, change):
        with tempfile.TemporaryDirectory() as temporary:
            store = SelectionStore(temporary)
            ident = store.create({'scene_id':'citysample'})['id']
            bridge = GeometryBridge(store,ident,1,lambda:None,time.monotonic()+1.)
            actual_write = write_json
            def reply(path,value):
                actual_write(path,value)
                if Path(path).name=='geometry-request.json':
                    response={'schema':'manual-selection-geometry-response-v1','session_id':ident,
                        'revision':1,'nonce':value['nonce'],'complete':True,'streaming_complete':True,
                        'segments':[{'blocked':False,'start_penetrating':False,
                                     'hit_position_world_ned_m':None} for s in value['segments']]}
                    change(response)
                    actual_write(store.directory(ident)/'geometry-response.json',response)
            with patch('selection_preview.write_json',side_effect=reply):
                return bridge.query([{'start_world_ned_m':[0,0,0],'end_world_ned_m':[1,0,0],'radius_m':1.45}])

    def test_current_complete_response_passes(self):
        self.assertFalse(self.exercise(lambda r:None)[0]['blocked'])

    def test_other_revision_cannot_certify_geometry(self):
        with self.assertRaisesRegex(PreviewError,'不一致'):
            self.exercise(lambda r:r.update(revision=2))

    def test_unloaded_geometry_cannot_certify_route(self):
        with self.assertRaisesRegex(PreviewError,'完整加载'):
            self.exercise(lambda r:r.update(streaming_complete=False))

    def test_missing_hit_position_cannot_be_used_to_replan(self):
        with self.assertRaisesRegex(PreviewError,'命中缺少有效位置'):
            self.exercise(lambda r:r['segments'][0].update(blocked=True))

    def test_start_penetration_cannot_certify_clear_geometry(self):
        with self.assertRaisesRegex(PreviewError,'穿透误标'):
            self.exercise(lambda r:r['segments'][0].update(start_penetrating=True))

    def test_invalid_segment_response_is_rejected(self):
        with self.assertRaisesRegex(PreviewError,'格式无效'):
            self.exercise(lambda r:r.update(segments=[None]))


if __name__ == '__main__':
    unittest.main()
