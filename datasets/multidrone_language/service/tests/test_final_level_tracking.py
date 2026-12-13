"""Separate intended final-approach policy from bounded measured tracking error."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formation_motion import FormationMotion, MAP_CLEARANCE_M
from swarm_navigation import SwarmNavigation


class FinalLevelTrackingTests(unittest.TestCase):
    def navigation(self):
        nav = SwarmNavigation()
        nav.names = ['Drone1', 'Drone2', 'Drone3']
        nav.slots = np.array([[0., 2., 0.], [0., -2., 0.], [0., 0., 0.]])
        nav.motion = FormationMotion(nav.slots, 0.)
        nav.goal = np.array([4., 0., -2.])
        nav.path = np.array([[0., 0., -2.], nav.goal])
        nav.index = 1
        nav.stats['replans'] = 1
        nav.aligned_leg_key = (1, 1)
        nav.final_approach_no_descent_radius_m = 3.
        nav.phase = 0
        nav.enabled = True
        nav.flight_corridor.begin(nav.names, nav.slots, nav.phase)
        return nav

    def positions(self, nav, center=(1., 0., -2.06)):
        return {n:np.asarray(center)+slot for n,slot in zip(nav.names, nav.slots)}

    def clear(self, nav, positions):
        center = np.mean(list(positions.values()), axis=0)
        return nav._remaining_route_clear(center, positions)

    def test_level_acceleration_residual_retains_route_and_forward_commands(self):
        nav = self.navigation()
        positions = self.positions(nav)
        center = np.mean(list(positions.values()), axis=0)
        original_path, original_goal = nav.path.copy(), nav.goal.copy()
        self.assertFalse(nav._route_clear(center, nav.goal))
        self.assertTrue(nav._planning_route_clear(nav.path[0], nav.goal))
        self.assertTrue(self.clear(nav, positions))
        states = {n:NS(timestamp=10**9, kinematics_estimated=NS(
            linear_velocity=NS(x_val=0.,y_val=0.,z_val=0.),
            orientation=NS(x_val=0.,y_val=0.,z_val=0.,w_val=1.))) for n in nav.names}
        targets = {n:nav.goal+slot for n,slot in zip(nav.names,nav.slots)}
        commands, _ = nav.update(states, positions, {n:np.zeros(3) for n in nav.names},
                                 targets, 0, 'move')
        self.assertTrue(all(v[0] > 0 and v[2] > 0 for v in commands.values()))
        self.assertEqual(nav.stats['replans'], 1)
        np.testing.assert_array_equal(nav.path, original_path)
        np.testing.assert_array_equal(nav.goal, original_goal)
        self.assertFalse(nav._route_clear(center, nav.goal), 'Generic descent policy must not change')

    def test_planned_descent_cannot_spend_tracking_tolerance(self):
        nav = self.navigation()
        nav.path[0,2] -= .04
        self.assertFalse(nav._planning_route_clear(nav.path[0], nav.goal))
        self.assertFalse(self.clear(nav, self.positions(nav)))

    def test_nominal_route_must_stay_on_original_final_altitude(self):
        nav = self.navigation()
        nav.path[:,2] -= .06
        self.assertFalse(self.clear(nav, self.positions(nav, (1.,0.,-2.12))))

    def test_existing_tracking_bound_rejects_excess_height_residual(self):
        nav = self.navigation()
        bound = FormationMotion.TRACKING_TOLERANCE_M
        self.assertTrue(self.clear(nav, self.positions(nav, (1.,0.,-2.-bound+.001))))
        self.assertFalse(self.clear(nav, self.positions(nav, (1.,0.,-2.-bound-.001))))

    def test_unaligned_turn_cannot_use_level_feedback_permission(self):
        nav = self.navigation()
        nav.aligned_leg_key = None
        self.assertFalse(self.clear(nav, self.positions(nav)))

    def test_body_measurements_required(self):
        nav = self.navigation()
        self.assertFalse(nav._remaining_route_clear(np.array([1.,0.,-2.06])))

    def test_lateral_tracking_error_is_also_bounded(self):
        nav = self.navigation()
        self.assertFalse(self.clear(nav, self.positions(nav, (1.,.221,-2.06))))

    def test_combined_axes_cannot_expand_existing_3d_translation_envelope(self):
        nav = self.navigation()
        self.assertTrue(self.clear(nav, self.positions(nav, (1.,.18,-2.06))))
        self.assertFalse(self.clear(nav, self.positions(nav, (1.,.21,-2.14))))

    def test_one_body_cannot_hide_excess_altitude_in_centroid_average(self):
        nav = self.navigation()
        positions = self.positions(nav)
        positions['Drone1'][2] -= .10
        positions['Drone2'][2] += .10
        self.assertAlmostEqual(np.mean(list(positions.values()), axis=0)[2], -2.06)
        self.assertFalse(self.clear(nav, positions))

    def test_longitudinal_slot_shear_cannot_hide_on_same_line(self):
        nav = self.navigation()
        positions = self.positions(nav)
        positions['Drone1'][0] += .221
        positions['Drone2'][0] -= .221
        self.assertFalse(self.clear(nav, positions))

    def test_actual_body_sweep_preserves_full_geometry_clearance(self):
        nav = self.navigation()
        positions = self.positions(nav)
        positions['Drone1'][2] -= .08
        positions['Drone2'][2] += .04
        positions['Drone3'][2] += .04
        center = np.mean(list(positions.values()), axis=0)
        nav.remember_obstacles([[1.,2.,-3.52]])
        self.assertEqual(MAP_CLEARANCE_M, 1.45)
        self.assertTrue(nav._planning_route_clear(nav.path[0], nav.goal))
        self.assertTrue(nav._geometry_route_clear(center, nav.goal))
        self.assertFalse(self.clear(nav, positions), 'Real body is inside 1.45 m despite clear ideal slots')

    def test_future_geometry_still_invalidates_route(self):
        nav = self.navigation()
        nav.path = np.array([[0.,0.,-2.],[2.,0.,-2.],[4.,0.,-2.]])
        nav.remember_obstacles([[3.8,0.,-2.]])
        self.assertFalse(self.clear(nav, self.positions(nav)))

    def test_early_fly_through_handoff_keeps_same_certified_level_segment(self):
        nav = self.navigation()
        nav.goal = np.array([10.,0.,-2.])
        nav.path = np.array([[0.,0.,-2.],[5.,0.,-2.],nav.goal])
        original_path = nav.path.copy()
        positions = self.positions(nav, (3.1,0.,-2.06))
        targets = {n:nav.goal+slot for n,slot in zip(nav.names,nav.slots)}
        states = {n:NS(timestamp=10**9, kinematics_estimated=NS(
            linear_velocity=NS(x_val=0.,y_val=0.,z_val=0.),
            orientation=NS(x_val=0.,y_val=0.,z_val=0.,w_val=1.))) for n in nav.names}
        self.assertTrue(self.clear(nav, positions))
        self.assertTrue(nav._can_fly_through(positions))
        commands, _ = nav.update(states, positions, {n:np.zeros(3) for n in nav.names},
                                 targets, 0, 'move')
        self.assertEqual(nav.index, 2)
        self.assertEqual(nav.aligned_leg_key, (1,2))
        self.assertEqual(nav.stats['fly_through_waypoints'], 1)
        # Force the next periodic recheck while the aircraft are still before
        # the old waypoint, as permitted by the normal 2 m fly-through handoff.
        for state in states.values():
            state.timestamp = 1_300_000_000
        commands, _ = nav.update(states, positions, commands, targets, 0, 'move')
        self.assertEqual(nav.stats['replans'], 1)
        self.assertEqual(nav.index, 2)
        self.assertEqual(nav.mode, 'following')
        self.assertTrue(all(v[0] > 0 and v[2] > 0 for v in commands.values()))
        np.testing.assert_array_equal(nav.path, original_path)
        self.assertGreater(nav.stats['final_level_tracking_corrections'], 0)

    def test_corner_or_reversal_cannot_supply_a_previous_projection_segment(self):
        for first in ([5.,-5.,-2.],[10.,0.,-2.]):
            with self.subTest(first=first):
                nav = self.navigation()
                nav.goal = np.array([10.,0.,-2.])
                nav.path = np.array([first,[5.,0.,-2.],nav.goal])
                nav.index = 2
                nav.aligned_leg_key = (1,2)
                self.assertFalse(self.clear(nav, self.positions(nav,(3.1,0.,-2.06))))

    def test_previous_projection_segment_stops_at_original_route_start(self):
        nav = self.navigation()
        nav.goal = np.array([10.,0.,-2.])
        nav.path = np.array([[0.,0.,-2.],[5.,0.,-2.],nav.goal])
        nav.index = 2
        nav.aligned_leg_key = (1,2)
        self.assertFalse(self.clear(nav, self.positions(nav,(-.3,0.,-2.06))))

    def test_collinear_prefix_must_pass_fresh_obstacle_checks(self):
        nav = self.navigation()
        nav.goal = np.array([10.,0.,-2.])
        nav.path = np.array([[0.,0.,-2.],[5.,0.,-2.],nav.goal])
        nav.index = 2
        nav.aligned_leg_key = (1,2)
        positions = self.positions(nav,(3.1,0.,-2.06))
        self.assertTrue(self.clear(nav,positions))
        nav.remember_obstacles([[0.,2.,-2.]])
        self.assertTrue(nav._geometry_route_clear(np.array([3.1,0.,-2.06]),nav.goal))
        self.assertFalse(self.clear(nav,positions), 'Previously traversed prefix is not exempt from fresh geometry')


if __name__ == '__main__':
    unittest.main()
