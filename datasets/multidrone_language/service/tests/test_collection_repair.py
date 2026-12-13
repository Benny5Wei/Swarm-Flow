"""Regression cases from failed collection; offline only."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from automatic_altitude import resolve, require_resolved
from planner import compile_plan
from swarm_navigation import SwarmNavigation
from formation_motion import FormationMotion

DATA = Path(__file__).resolve().parents[2]


class CollectionRepairTests(unittest.TestCase):
    def recorded(self, episode):
        cfg = DATA / 'staging' / episode / 'config'
        if not (cfg / 'automatic-altitude-observations.json').exists():
            self.skipTest('recorded observations unavailable')
        plan = json.loads((cfg / 'execution-plan.json').read_text())
        obs = json.loads((cfg / 'automatic-altitude-observations.json').read_text())
        offsets = json.loads((cfg / 'camera-mount-altitude-measurements.json').read_text())['body_offsets_m']
        origins = {p['vehicle_name']: [p[k] for k in ('x', 'y', 'z')] for p in plan['request']['spawn_positions_ned_m']}
        args = [compile_plan(plan['request']), obs['ground'], origins, obs['positions'],
                {n: np.asarray(p).reshape(-1, 3) for n, p in obs['obstacles_world_ned_m'].items()}, obs['sensors']]
        return args, offsets

    def test_midroute_obstacle_reaches_live_planner_with_original_goal_and_altitude(self):
        args, offsets = self.recorded('UI_70a061a5ba114dd5')
        report = {}
        result = resolve(*args, report, camera_offsets=offsets)
        require_resolved(result)
        self.assertTrue(report['live_routing_required'])
        self.assertFalse(report['route_feasibility_certified'])
        self.assertEqual(result['instruction_resolution']['goal_world_ned_xy_m'], args[0]['instruction_resolution']['goal_world_ned_xy_m'])
        self.assertEqual(len(report['candidates']), 1)
        self.assertEqual(report['clearance_m'], 1.45)

    def test_recorded_low_endpoint_uses_safe_airborne_plane_and_observed_route(self):
        args, offsets = self.recorded('UI_4d0fc16a56b94d4c')
        report = {}
        result = resolve(*args, report, camera_offsets=offsets)
        require_resolved(result)
        self.assertEqual(result['instruction_resolution']['goal_world_ned_xy_m'],
                         args[0]['instruction_resolution']['goal_world_ned_xy_m'])
        self.assertFalse(report['route_feasibility_certified'])
        self.assertFalse(report['observed_route']['static_geometry_verified'])
        for name, target in result['phases'][-1]['targets'].items():
            self.assertLessEqual(target[2],
                result['instruction_resolution']['landmark_geometry_3d']['top_world_ned_z_m']-2.+1e-8)
        from automatic_altitude import blocked_segment
        points = np.concatenate(list(args[4].values()))
        for path in report['observed_route']['vehicle_paths'].values():
            for start, end in zip(path,path[1:]):
                self.assertFalse(blocked_segment(points,start,end))

    def test_routing_cannot_defer_spawn_collision(self):
        args, offsets = self.recorded('UI_70a061a5ba114dd5')
        name = next(iter(args[3]))
        args[4][name] = np.asarray([args[3][name]])
        with self.assertRaisesRegex(ValueError, 'start_clearance|initial_formation_geometry_blocked'):
            resolve(*args, {}, camera_offsets=offsets)

    def test_subdivision_cannot_hide_final_zone_descent(self):
        nav = SwarmNavigation()
        nav.goal = np.array([13., 0., 3.14])
        nav.slots = np.zeros((1, 3))
        nav.final_approach_no_descent_radius_m = 3.
        motion = FormationMotion(nav.slots, 0.)
        direct = np.asarray([[0., 0., 3.03], nav.goal])
        # Previously the 11cm descent was split into <5cm pieces and passed.
        self.assertFalse(motion.route_clear(motion.subdivide(direct), nav._route_clear))
        corrected = motion.optimize_route(direct, nav._planning_route_clear)
        self.assertIsNotNone(corrected)
        self.assertTrue(motion.route_clear(corrected, nav._route_clear))
        np.testing.assert_allclose(corrected[-1], nav.goal)
        self.assertTrue(any(np.allclose(p, [0., 0., 3.14]) for p in corrected))

    def test_planner_cannot_spend_live_altitude_tracking_tolerance(self):
        nav = SwarmNavigation()
        nav.goal = np.array([13., 0., 3.14])
        nav.slots = np.zeros((1, 3))
        nav.final_approach_no_descent_radius_m = 3.
        motion = FormationMotion(nav.slots, 0.)
        source = np.array([[0., 0., 3.03], [0., 0., 3.103], nav.goal])
        self.assertTrue(motion.route_clear(source, nav._route_clear))
        self.assertFalse(motion.route_clear(source, nav._planning_route_clear))
        result = motion.optimize_route(source, nav._planning_route_clear)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result[1], [0., 0., 3.14])
        self.assertTrue(motion.route_clear(result, nav._planning_route_clear))

    def test_partial_descent_near_target_rejected_without_relaxing_geometry(self):
        nav = SwarmNavigation()
        nav.goal = np.array([10., 0., 3.14])
        nav.slots = np.zeros((1, 3))
        nav.final_approach_no_descent_radius_m = 3.
        self.assertFalse(nav._route_clear([7., 0., 3.03], [8., 0., 3.06]))
        self.assertTrue(nav._route_clear([0., 0., 3.03], [0., 0., 3.14]))

    def test_obstacle_climb_recovers_height_before_final_zone(self):
        nav = SwarmNavigation()
        nav.goal = np.array([20., 0., 0.])
        nav.slots = np.zeros((1, 3))
        nav.final_approach_no_descent_radius_m = 3.
        nav.remember_obstacles([[5., float(y), 0.] for y in np.arange(-12., 12.01, .25)])
        motion = FormationMotion(nav.slots, 0.)
        self.assertFalse(motion.route_clear([np.zeros(3), nav.goal], nav._planning_route_clear))
        route = motion.bounded_approach(np.zeros(3), nav.goal, nav._planning_route_clear, 4.)
        self.assertIsNotNone(route)
        self.assertTrue(motion.route_clear(route, nav._planning_route_clear))
        np.testing.assert_allclose(route[0], np.zeros(3))
        np.testing.assert_allclose(route[-1], nav.goal)
        self.assertGreater(-float(min(route[:, 2])), 1.45)
        for a, b in zip(route, route[1:]):
            if b[2] > a[2]+1e-6:
                delta = b[:2]-a[:2]
                t = np.clip((nav.goal[:2]-a[:2])@delta/max(float(delta@delta), 1e-12), 0., 1.)
                self.assertGreater(np.linalg.norm(a[:2]+t*delta-nav.goal[:2]), 3.)

    def test_recorded_advert_has_safe_approach_between_coarse_distances(self):
        from obstacle_map import SpatialObstacleMap
        cfg = DATA/'staging/UI_7e121c61a51341e5/config'
        if not (cfg/'swarm-obstacle-map.json').exists():
            self.skipTest('recorded advert map unavailable')
        plan = json.loads((cfg/'resolved-execution-plan.json').read_text())
        stats = json.loads((cfg/'swarm-navigation.json').read_text())
        points = json.loads((cfg/'swarm-obstacle-map.json').read_text())['points']
        nav = SwarmNavigation()
        nav.configure_motion_frame(plan)
        targets = np.asarray(list(plan['phases'][0]['targets'].values()))
        nav.goal = targets.mean(axis=0)
        nav.slots = targets-nav.goal
        nav.memory = SpatialObstacleMap(enumerate(points))
        motion = FormationMotion(nav.slots, nav.motion_policy['initial_heading_degrees'],
                                 stats['last_motion_heading_degrees'])
        start = np.asarray(stats['last_no_route']['start_world_ned_m'])
        route = motion.bounded_approach(start, nav.goal, nav._planning_route_clear, 30.)
        self.assertIsNotNone(route)
        self.assertTrue(motion.route_clear(route, nav._planning_route_clear))
        np.testing.assert_allclose(route[-1], nav.goal)
        self.assertLess(motion.route_rank(route)[1], 18.)


if __name__ == '__main__':
    unittest.main()
