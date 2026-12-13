"""Time-ranked routes and current (not historical) centroid completion."""
import unittest
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from formation_motion import FormationMotion
from landmark_arrival import LandmarkArrival
from single_target_task import arrival_terminal_report
from planner import compile_plan
from test_automatic_altitude import request


class PathEndpointTests(unittest.TestCase):
    def plan(self):
        req = request()
        req['instruction'] = req['instruction'].replace('悬停3秒', '停止')
        return compile_plan(req)

    def test_time_precedes_distance(self):
        m = FormationMotion([[0., 0., 0.]], 0.)
        short = np.array([[0., 0., 0.], [5., 2., 0.], [10., 0., 0.]])
        long = np.array([[0., 0., 0.], [0., 0., -8.], [10., 0., -8.], [10., 0., 0.]])
        self.assertLess(m.route_cost(long), m.route_cost(short))
        self.assertLess(m.route_rank(long), m.route_rank(short))

    def test_f899_terminal_turn_requires_measured_center_on_course(self):
        from swarm_navigation import SwarmNavigation
        # Last two legs of UI_f899693e3f534ba8, with its recorded turn-entry centroid.
        nav = SwarmNavigation()
        nav.path = np.array([[699.66386182,449.50613899,1.70944],
                             [698.03334943,454.23281111,1.70944],
                             [696.73413086,453.48312378,1.70944]])
        nav.phase = nav.approach_phase = 0
        nav.selected_course = -150.01378954
        nav.index = 1
        nav.goal = nav.path[-1]
        measured = np.array([698.08421898,454.08527640,1.70944])
        self.assertLess(np.linalg.norm(measured-nav.path[1]), nav.TRANSLATION_TRACKING_TOLERANCE_M)
        with patch.object(nav,'_route_clear',return_value=True):
            self.assertFalse(nav._waypoint_departure_clear(measured))
            self.assertTrue(nav._waypoint_departure_clear(nav.path[1]))
        with patch.object(nav,'_route_clear',return_value=False):
            self.assertFalse(nav._waypoint_departure_clear(nav.path[1]))

    def test_fallback_must_run_full_route_shortcuts(self):
        m = FormationMotion([[0., 0., 0.]], 0.)
        start, goal = np.zeros(3), np.array([10., 0., 0.])
        with patch.object(m, 'optimize_route', wraps=m.optimize_route) as opt:
            path = m.bounded_approach(start, goal, lambda *a, **kw: True, 30.)
        opt.assert_called_once()
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], goal)
        self.assertAlmostEqual(m.route_rank(path)[1], 10.)
        self.assertLessEqual(max(np.linalg.norm(np.diff(path, axis=0), axis=1)), 6.)

    def test_fallback_cannot_change_goal_or_weaken_clearance(self):
        m = FormationMotion([[0., 0., 0.]], 0.)
        goal = np.array([10., 0., 0.])
        def blocked(a, b, **kwargs):
            self.assertGreaterEqual(kwargs.get('radius', 1.45), 1.45)
            return not np.allclose(b, goal)
        self.assertIsNone(m.bounded_approach(np.zeros(3), goal, blocked, 30.))

    def test_archived_final_obstacle_map_shortens_safe_fallback(self):
        # Final observed map only: does not claim to reconstruct either live replan.
        from swarm_navigation import SwarmNavigation
        from obstacle_map import SpatialObstacleMap
        folder = Path(__file__).resolve().parents[2] / 'staging/UI_bb39fc3b29374fd3/config'
        if not (folder / 'swarm-obstacle-map.json').exists():
            self.skipTest('archived flight geometry is not present')
        event = json.loads((folder / 'swarm-navigation.json').read_text())['routes'][0]
        points = json.loads((folder / 'swarm-obstacle-map.json').read_text())['points']
        nav = SwarmNavigation(); nav.memory = SpatialObstacleMap(enumerate(points))
        nav.goal = np.array(event['goal_center_world_ned_m'])
        nav.slots = np.array(event['formation_offsets_ned_m'])
        start = np.array(event['center_route_world_ned_m'][0])
        motion = FormationMotion(nav.slots, 68.14715805032111)
        self.assertFalse(motion.route_clear([start, nav.goal], nav._route_clear))
        path = motion.bounded_approach(start, nav.goal, nav._route_clear, 30.)
        self.assertIsNotNone(path)
        self.assertTrue(motion.route_clear(path, nav._route_clear))
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], nav.goal)
        self.assertLess(motion.route_rank(path)[1], 30.1)  # pre-fix: 33.01982m
        self.assertLessEqual(nav.goal[2]-min(path[:, 2]), 6.5+1e-8)

    def settled(self):
        p = self.plan(); audit = LandmarkArrival(p)
        targets = p['phases'][-1]['targets']; speeds = {n: 0. for n in targets}
        for i in range(7):
            audit.observe(audit.phase, i*.05, targets, speeds,
                          {n: 1000000000+i*50000000 for n in targets})
        self.assertTrue(audit.report()['pass'])
        return p, audit, targets, speeds

    def test_prior_arrival_cannot_mask_later_departure(self):
        p, audit, targets, speeds = self.settled()
        moved = {n: [v[0]+1., v[1], v[2]] for n, v in targets.items()}
        audit.observe(audit.phase, .35, moved, speeds, {n: 1350000000 for n in targets})
        self.assertGreaterEqual(audit.best_stable_s, .25)
        self.assertFalse(audit.report()['pass'])
        # Returning for one sample does not re-use the previous stable interval.
        audit.observe(audit.phase, .4, targets, speeds, {n: 1400000000 for n in targets})
        self.assertFalse(audit.report()['pass'])

    def test_prior_arrival_cannot_mask_later_motion(self):
        p, audit, targets, speeds = self.settled()
        speeds[next(iter(speeds))] = .3
        audit.observe(audit.phase, .35, targets, speeds, {n: 1350000000 for n in targets})
        self.assertFalse(audit.report()['pass'])

    def test_terminal_explicit_xyz_and_registered_standoff(self):
        p, audit, targets, speeds = self.settled()
        stamps = {n: 1350000000 for n in targets}
        args = dict(paused=True, camera_verified=True, completed=True)
        report = arrival_terminal_report(p, targets, speeds, stamps, **args)
        self.assertTrue(report['pass'])
        self.assertEqual(report['centroid_xyz_error_m'], 0.)
        np.testing.assert_allclose(report['centroid_world_ned_m'], np.mean(list(targets.values()), axis=0))
        semantic = report['semantic_arrival']
        self.assertFalse(semantic['endpoint_is_landmark_anchor_xy'])
        self.assertAlmostEqual(semantic['expected_landmark_standoff_xy_m'], 5.)
        wrong_height = {n: [v[0], v[1], v[2]+1.] for n, v in targets.items()}
        report = arrival_terminal_report(p, wrong_height, speeds, stamps, **args)
        self.assertFalse(report['pass'])
        self.assertAlmostEqual(report['centroid_xy_error_m'], 0., places=8)
        self.assertAlmostEqual(report['centroid_xyz_error_m'], 1.)


if __name__ == '__main__':
    unittest.main()
