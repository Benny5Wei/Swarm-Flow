"""Repeated planning protection must not truncate normal detours or progress."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from navigation_progress import RepeatedRouteGuard


class RepeatedRouteGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = RepeatedRouteGuard()
        self.path = [[0., 0., -2.], [-1., 0., -2.], [-1., 0., -3.], [3., 0., -3.]]
        self.goal = [3., 0., -3.]
        self.stamp = 0.

    def observe(self, **kwargs):
        self.stamp += 10.
        values = dict(phase=0, path=self.path, goal=self.goal,
                      heading_degrees=20., simulation_time_s=self.stamp)
        values.update(kwargs)
        return self.guard.observe(**values)

    def test_third_matching_plan_is_second_retry_not_third_completed_loop(self):
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        diagnostic = self.observe()
        self.assertEqual(diagnostic['matching_plan_count'], 3)
        self.assertEqual(diagnostic['same_path_retry_count'], 2)
        self.assertEqual(diagnostic['matching_plan_span_simulation_s'], 20.)
        self.assertTrue(diagnostic['original_goal_preserved'])
        self.assertFalse(diagnostic['global_impossibility_proven'])
        self.assertIn('not evidence of executed complete loops', diagnostic['scope'])

    def test_small_noise_matches_fixed_anchor(self):
        self.assertIsNone(self.observe())
        changed = copy.deepcopy(self.path)
        changed[0][1] += .025
        changed[1][0] -= .02
        self.assertIsNone(self.observe(path=changed))
        changed[0][1] = -.025
        self.assertIsNotNone(self.observe(path=changed))

    def test_chained_drift_is_compared_to_first_anchor(self):
        for delta in (0., .04, .08):
            changed = copy.deepcopy(self.path)
            changed[0][1] += delta
            self.assertIsNone(self.observe(path=changed))
        self.assertIsNone(self.observe(path=changed))
        self.assertIsNotNone(self.observe(path=changed))

    def test_meaningful_progress_towards_original_goal_restarts_count(self):
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        changed = copy.deepcopy(self.path)
        changed[0][0] += .1
        self.assertIsNone(self.observe(path=changed))

    def test_changed_waypoint_or_order_restarts_count(self):
        for change in ('waypoint', 'order', 'count'):
            with self.subTest(change=change):
                self.guard.reset()
                self.assertIsNone(self.observe())
                self.assertIsNone(self.observe())
                changed = copy.deepcopy(self.path)
                if change == 'waypoint':
                    changed[1][1] += .1
                elif change == 'order':
                    changed[1:3] = reversed(changed[1:3])
                else:
                    changed.insert(1, [-.5, 0., -2.])
                self.assertIsNone(self.observe(path=changed))

    def test_goal_has_tighter_match_tolerance_than_path(self):
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        goal = [3.01, 0., -3.]
        changed = copy.deepcopy(self.path)
        changed[-1] = goal
        self.assertIsNone(self.observe(path=changed, goal=goal))

    def test_heading_wrap_matches_but_changed_heading_restarts(self):
        self.assertIsNone(self.observe(heading_degrees=179.8))
        self.assertIsNone(self.observe(heading_degrees=-179.8))
        self.assertIsNotNone(self.observe(heading_degrees=180.))
        self.assertIsNone(self.observe(heading_degrees=170.))
        self.assertIsNone(self.observe(heading_degrees=170.))
        self.assertIsNotNone(self.observe(heading_degrees=170.))

    def test_heading_drift_uses_fixed_anchor(self):
        for heading in (0., .8, 1.6):
            self.assertIsNone(self.observe(heading_degrees=heading))

    def test_none_heading_only_matches_none(self):
        self.assertIsNone(self.observe(heading_degrees=None))
        self.assertIsNone(self.observe(heading_degrees=None))
        self.assertIsNone(self.observe(heading_degrees=0.))
        self.assertIsNone(self.observe(heading_degrees=None))
        self.assertIsNone(self.observe(heading_degrees=None))
        self.assertIsNotNone(self.observe(heading_degrees=None))

    def test_phase_change_resets_counter_and_clock(self):
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe(phase=1, simulation_time_s=0.))
        self.assertIsNone(self.observe(phase=1))
        self.assertIsNotNone(self.observe(phase=1))

    def test_long_route_is_ignored_even_when_repeated(self):
        route = [[0., 0., -2.], [-10., 0., -2.], self.goal]
        for _ in range(5):
            self.assertIsNone(self.observe(path=route))

    def test_long_route_breaks_short_route_retry_sequence(self):
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe(path=[[0., 0., -2.], [-10., 0., -2.], self.goal]))
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        self.assertIsNotNone(self.observe())

    def test_phase_change_after_ignored_long_route_resets_clock(self):
        self.assertIsNone(self.observe(path=[[0., 0., -2.], [-10., 0., -2.], self.goal]))
        self.assertIsNone(self.observe(phase=1, simulation_time_s=0.))

    def test_exact_length_boundary_is_inclusive(self):
        route = [[0., 0., 0.], [6., 0., 0.], [0., 0., 0.]]
        self.assertIsNone(self.observe(path=route, goal=[0., 0., 0.]))
        self.assertIsNone(self.observe(path=route, goal=[0., 0., 0.]))
        self.assertIsNotNone(self.observe(path=route, goal=[0., 0., 0.]))

    def test_numpy_inputs_are_copied_and_diagnostic_is_json_serializable(self):
        route = np.array(self.path)
        goal = np.array(self.goal)
        self.assertIsNone(self.observe(path=route, goal=goal, phase=np.int64(0)))
        route[0][0] = 1.
        goal[0] = 4.
        self.assertIsNone(self.observe())
        diagnostic = self.observe()
        self.assertEqual(diagnostic['anchor_center_route_world_ned_m'], self.path)
        self.assertEqual(diagnostic['anchor_goal_center_world_ned_m'], self.goal)
        self.assertEqual(json.loads(json.dumps(diagnostic, allow_nan=False)), diagnostic)
        diagnostic['anchor_center_route_world_ned_m'][0][0] = 100.
        diagnostic['goal_center_world_ned_m'][0] = 100.
        self.assertIsNotNone(self.observe())
        self.assertEqual(self.path[0][0], 0.)
        self.assertEqual(self.goal[0], 3.)

    def test_invalid_inputs_are_rejected_without_changing_counter(self):
        self.assertIsNone(self.observe())
        bad = [
            {'path': []}, {'path': None}, {'path': [[0., 0.]]},
            {'path': [[0., 0., float('nan')]]}, {'goal': [0., 0.]},
            {'goal': [float('inf'), 0., 0.]}, {'heading_degrees': float('nan')},
            {'simulation_time_s': float('inf')}, {'simulation_time_s': -1.},
            {'phase': -1}, {'phase': 0.5}, {'phase': True},
        ]
        for invalid in bad:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.observe(**invalid)
        self.assertIsNone(self.observe())
        self.assertIsNotNone(self.observe())

    def test_backwards_time_is_rejected(self):
        self.assertIsNone(self.observe(simulation_time_s=20.))
        with self.assertRaisesRegex(ValueError, 'must not decrease'):
            self.observe(simulation_time_s=19.)
        self.assertIsNone(self.observe(simulation_time_s=20.))
        self.assertIsNotNone(self.observe(simulation_time_s=21.))


class NavigationProgressIntegrationTests(unittest.TestCase):
    def test_repeated_plan_stops_before_extending_budget_and_preserves_goal(self):
        from avoidance import AvoidanceError
        from formation_motion import FormationMotion
        from swarm_navigation import SwarmNavigation

        nav = SwarmNavigation()
        nav.names = ['Drone1']
        nav.slots = np.zeros((1, 3))
        nav.motion = FormationMotion(nav.slots, 0.)
        nav.phase = 0
        nav.phase_started = 0.
        nav.goal = np.array([3., 0., -2.])
        positions = {'Drone1': np.array([0., 0., -2.])}
        original_goal = nav.goal.copy()
        nav._plan(positions, 1.)
        nav._plan(positions, 100.)
        previous_budget = nav.phase_budget_s
        previous_count = nav.stats['replans']
        with self.assertRaisesRegex(AvoidanceError, '重复规划'):
            nav._plan(positions, 200.)
        self.assertEqual(nav.phase_budget_s, previous_budget)
        self.assertEqual(nav.stats['phase_budgets_s']['0'], previous_budget)
        self.assertEqual(nav.stats['replans'], previous_count)
        np.testing.assert_array_equal(nav.goal, original_goal)
        diagnostic = nav.stats['repeated_route_guard']
        self.assertEqual(diagnostic['same_path_retry_count'], 2)
        self.assertTrue(diagnostic['original_goal_preserved'])
        self.assertFalse(diagnostic['global_impossibility_proven'])
        json.dumps(diagnostic, allow_nan=False)

    def test_repeated_reverse_corridor_stops_before_extending_budget(self):
        from avoidance import AvoidanceError
        from swarm_navigation import SwarmNavigation

        nav = SwarmNavigation()
        nav.names = ['Drone1', 'Drone2', 'Drone3']
        nav.slots = np.array([[0., -2., 0.], [0., 0., 0.], [0., 2., 0.]])
        nav.flight_corridor.begin(nav.names, nav.slots, phase=0)
        # Build a completed corridor through the real recorder, then request
        # return to its original start. No corridor candidate is mocked.
        for x in np.arange(0., 4.01, .5):
            positions = {name: slot + [x, 0., -2.]
                         for name, slot in zip(nav.names, nav.slots)}
            nav.flight_corridor.record(positions)
        nav.flight_corridor.finish(positions)
        self.assertIsNotNone(nav.flight_corridor.completed)
        nav.phase = 1
        nav.phase_started = 0.
        nav.goal = np.array([0., 0., -2.])
        original_goal = nav.goal.copy()

        nav._plan(positions, 1.)
        nav._plan(positions, 100.)
        previous_budget = nav.phase_budget_s
        self.assertEqual(nav.stats['verified_corridor_reuses'], 2)
        self.assertTrue(all(route['route_space'] == 'verified_flown_corridor_retrace'
                            for route in nav.stats['routes']))
        np.testing.assert_allclose(nav.path, [[4., 0., -2.], [0., 0., -2.]])
        with self.assertRaisesRegex(AvoidanceError, '重复规划'):
            nav._plan(positions, 200.)
        self.assertEqual(nav.phase_budget_s, previous_budget)
        self.assertEqual(nav.stats['phase_budgets_s']['1'], previous_budget)
        self.assertEqual(nav.stats['replans'], 2)
        self.assertEqual(nav.stats['verified_corridor_reuses'], 2)
        self.assertEqual(len(nav.stats['routes']), 2)
        np.testing.assert_array_equal(nav.goal, original_goal)
        diagnostic = nav.stats['repeated_route_guard']
        self.assertEqual(diagnostic['same_path_retry_count'], 2)
        self.assertEqual(diagnostic['route_length_m'], 4.)
        self.assertTrue(diagnostic['original_goal_preserved'])
        self.assertFalse(diagnostic['global_impossibility_proven'])
        json.dumps(diagnostic, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
