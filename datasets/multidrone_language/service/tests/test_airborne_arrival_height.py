"""Altitude/route regressions; synthetic geometry is not a flight certificate."""
import copy
from pathlib import Path
import unittest

import numpy as np

from automatic_altitude import resolve, require_resolved
from landmark_altitude import observation_candidates
from planner import compile_plan
from selection_preview import prepare_plan
from test_manual_selection_contract import selection_fixture


class AirborneArrivalHeightTests(unittest.TestCase):
    def example(self, *, high_spawn=False):
        result, session = selection_fixture()
        if high_spawn:
            result['spawn']['center_world_ned_m'][2] -= 5.
            for row in result['preflight']['spawn_slots']:
                row['position_world_ned_m'][2] -= 5.
                row['surface_clearance_m'] += 5.
        # Same selected body position, but the target is a low local surface.
        geometry = result['landmark']['geometry_3d']
        geometry['middle_world_ned_m'][2] = 4.8
        geometry['top_world_ned_z_m'] = 4.3
        geometry['bottom_world_ned_z_m'] = 5.3
        result['landmark']['hit_record']['impact_world_ned_m'][2] = 4.8
        for row in result['landmark']['surface_samples']:
            for key in ('impact_world_ned_m','trace_start_world_ned_m','trace_end_world_ned_m'):
                row[key][2] += 1.8
        offsets = {f'Drone{i+1}':[.46,0.,0.] for i in range(3)}
        plan, report = prepare_plan(result,session,offsets,Path(__file__).resolve().parents[2])
        return plan, report, offsets

    def resolve(self, plan, offsets, cloud=None, preferred=None):
        pending = compile_plan(plan['request'], _selection_snapshot=plan['selection_snapshot'])
        origins = {p['vehicle_name']:[p[k] for k in ('x','y','z')]
                   for p in pending['request']['spawn_positions_ned_m']}
        ground = {n:6. for n in origins}
        clouds = {n:np.empty((0,3)) for n in origins}
        if cloud is not None:
            clouds['Drone1'] = np.asarray(cloud,dtype=float).reshape(-1,3)
        sensors = {n:dict(motion_compensated=True,lidar_timestamp_ns=123,lidar_age_s=0.) for n in origins}
        report = {}
        resolved = resolve(pending,ground,origins,origins,clouds,sensors,report,camera_offsets=offsets,
                                   preferred_candidate_index=preferred)
        return resolved, report

    def test_saved_spawn_plane_matches_runtime_preview_without_fixed_landmark_offset(self):
        plan, preview, offsets = self.example()
        runtime, report = self.resolve(plan,offsets)
        require_resolved(runtime)
        np.testing.assert_allclose(plan['instruction_resolution']['goal_world_ned_m'],[-75.,60.,3.])
        np.testing.assert_allclose(runtime['instruction_resolution']['goal_world_ned_m'],[-75.,60.,3.])
        self.assertEqual(preview['selection_reason'],'keep_spawn_plane')
        self.assertAlmostEqual(report['selected_height_m'],3.)
        self.assertFalse(report['target_visibility_certified'])
        self.assertFalse(report['observed_route']['static_geometry_verified'])
        self.assertTrue(all(p['kind'] != 'land' for p in runtime['phases']))
        self.assertFalse(runtime['terminal_contract']['return_to_spawn'])
        self.assertEqual(runtime['request']['instruction'],plan['request']['instruction'])

    def test_blocked_plane_retries_height_without_changing_center_or_clearance(self):
        plan, _, offsets = self.example()
        # A dense target-local slab blocks every nominal endpoint heading on
        # the spawn plane, while leaving the original departure clear.
        cloud = [[x,y,3.] for x in np.arange(-79.,-70.9,.5)
                 for y in np.arange(56.,64.1,.5)]
        result, report = self.resolve(plan,offsets,cloud)
        self.assertGreater(len(report['candidates']),1)
        self.assertGreaterEqual(report['selected_height_m'],4.5)
        self.assertEqual(report['clearance_m'],1.45)
        np.testing.assert_allclose(result['instruction_resolution']['goal_world_ned_xy_m'],[-75.,60.])
        self.assertTrue(report['candidates'][0]['observed_collision'])

    def test_mounted_camera_offsets_cannot_distort_body_formation(self):
        plan, _, offsets = self.example()
        offsets['Drone2'][2] = -.3
        result, report = self.resolve(plan,offsets)
        heights = [v[2] for v in result['phases'][-1]['targets'].values()]
        self.assertLess(max(heights)-min(heights),1e-8)
        self.assertAlmostEqual(report['selected_height_m'],3.)

    def test_candidates_ignore_spawn_height_and_respect_landmark_and_ground(self):
        policy = {'arrival_height_strategy':'registered_landmark_top_plus_2m',
                  'landmark_reference_world_ned_z_m':4.0324254, 'height_above_landmark_m':2.,
                  'minimum_height_m':2.,'maximum_height_m':30.,'candidate_step_m':.5}
        ground = {'a':5.42,'b':5.62}
        offsets = {'a':[.46,0.,0.],'b':[.46,0.,-.2]}
        positions = {'a':[0.,0.,.222757],'b':[2.,0.,.222757]}
        before = copy.deepcopy(positions)
        candidates = observation_candidates(policy,ground,offsets,positions)
        self.assertEqual(positions,before)
        for c in candidates:
            self.assertEqual(c['body_z']['a'],c['body_z']['b'])
            for n in ground:
                self.assertLessEqual(c['body_z'][n],4.0324254-2.)
                self.assertGreaterEqual(c['heights'][n],2.)
                self.assertLessEqual(c['heights'][n],30.+1e-8)
        self.assertAlmostEqual(candidates[0]['body_z']['a'],2.0324254)
        for z in (-4.,3.):
            changed = {n:[*p[:2],z] for n,p in positions.items()}
            self.assertEqual(observation_candidates(policy,ground,offsets,changed),candidates)

    def test_all_candidates_blocked_rejects_and_retains_evidence(self):
        plan, _, offsets = self.example()
        cloud = [[x,y,z] for x in np.arange(-79.,-70.9,1.)
                 for y in np.arange(56.,64.1,1.) for z in np.arange(-29.,35.,1.)]
        with self.assertRaisesRegex(ValueError,'未验证出'):
            self.resolve(plan,offsets,cloud)

    def test_preferred_static_altitude_is_revalidated_before_reuse(self):
        plan, _, offsets = self.example()
        result, report = self.resolve(plan, offsets, preferred=1)
        self.assertEqual(report['preferred_static_candidate_index'], 1)
        self.assertEqual(report['selected_candidate_index'], 1)
        self.assertAlmostEqual(result['instruction_resolution']['goal_world_ned_m'][2], 2.5)

    def test_high_spawn_does_not_require_descent(self):
        plan, _, offsets = self.example(high_spawn=True)
        result, report = self.resolve(plan,offsets)
        goal = np.asarray(result['instruction_resolution']['goal_world_ned_m'])
        path = np.asarray(report['observed_route']['center_route_world_ned_m'])
        self.assertAlmostEqual(goal[2], -2.)
        np.testing.assert_allclose(path[:,2], -2.)
        np.testing.assert_allclose(path[-1],goal)

    def test_selected_goal_is_not_rejected_by_home_ground_height(self):
        from airborne_start import resolve_surfaces
        plan, _, _ = self.example()
        # Home support is not terrain at the selected approach XY.
        result = resolve_surfaces(plan, {n:2. for n in plan['phases'][-1]['targets']})
        self.assertEqual(result['phases'], plan['phases'])


if __name__ == '__main__':
    unittest.main()
