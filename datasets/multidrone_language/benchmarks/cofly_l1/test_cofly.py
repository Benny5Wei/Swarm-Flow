import copy
import math
import unittest
from unittest.mock import patch

import numpy as np

from fly import approach_score, definition, run
from field_task import NAMES, check_framing, evaluate, reference


class TestArrival(unittest.TestCase):
    def setUp(self):
        self.task = definition('stadium')
        self.rows = []
        for i in range(12):
            stamp = i * 200_000_000
            agents = {}
            for j, (name, spec) in enumerate(self.task['agents'].items()):
                agents[name] = dict(actor=name, world_cm=spec['goal_cm' if i else 'start_cm'],
                                    velocity_cm_s=[0] * 3, ryp_deg=[0, spec['yaw_deg'], 0],
                                    navigation='Succeeded' if i else 'Idle', overlaps=[],
                                    camera=dict(id=j, simulation_timestamp_ns=stamp))
            self.rows.append(dict(frame=i, simulation_timestamp_ns=stamp, level=self.task['map'],
                                  agents=agents, overview_camera_id=4))

    def test_late_arrival_despite_joint_hold(self):
        self.assertTrue(approach_score(self.task, self.rows)['success'])
        for row in self.rows[1:4]:
            row['agents']['Drone3']['world_cm'] = self.task['agents']['Drone3']['start_cm']
        score = approach_score(self.task, self.rows)
        self.assertTrue(score['checks']['navigation_and_hold'])
        self.assertFalse(score['success'])

    def test_hold_gap_and_overlap(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]['agents']['Drone1']['velocity_cm_s'] = [100, 0, 0]
        self.assertFalse(approach_score(self.task, rows)['success'])
        rows[-1]['simulation_timestamp_ns'] += 300_000_000
        with self.assertRaises(ValueError):
            approach_score(self.task, rows)
        self.rows[1]['agents']['Drone2']['overlaps'] = ['obstacle']
        with self.assertRaises(ValueError):
            approach_score(self.task, self.rows)


def demo(case):
    """Ideal commands as synthetic measurements for unit tests only; never written to disk."""
    task = definition(case)
    rows = []
    for i in range(round((task['motion_s'] + 3) * 25)):
        p, yaw = reference(task, i / 25)
        v = (reference(task, (i + 1) / 25)[0] - p) * 25
        a = math.radians(yaw) / 2
        agents = {n: dict(position_world_ned_m=x.tolist(), velocity_world_ned_mps=y.tolist(),
                          collision=False, quaternion_xyzw=[0, 0, math.sin(a), math.cos(a)])
                  for n, x, y in zip(NAMES, p, v)}
        rows.append(dict(step=i, simulation_timestamp_ns=i * 40_000_000, agents=agents))
    return task, rows


class TestFields(unittest.TestCase):
    def test_case_name_does_not_authorize_a_frozen_map(self):
        with patch('fly.installed', return_value=False) as assets:
            for case, scene in [('orbit', 'coast'), ('retreat', 'coast'), ('expand', 'canyon')]:
                self.assertEqual(definition(case)['scene_id'], scene)  # Offline scoring stays available.
                with self.assertRaisesRegex(ValueError, '已冻结'):
                    run(case)
                with self.assertRaisesRegex(ValueError, '已冻结'):
                    run(case, user_requested_scene='forest')
            assets.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'assets unavailable'):
                run('expand', user_requested_scene='canyon')

    def test_shape_and_axis_separate_from_endpoint(self):
        task, rows = demo('retreat')
        self.assertTrue(evaluate(task, rows)['success'])
        for state in rows[100]['agents'].values():
            state['position_world_ned_m'][1] += 0.6
        self.assertFalse(evaluate(task, rows)['checks']['axis'])
        rows[100]['agents']['Drone2']['position_world_ned_m'][0] += 0.9
        self.assertFalse(evaluate(task, rows)['checks']['fixed_slots'])

    def test_intermediate_radius_and_reverse(self):
        task, rows = demo('orbit')
        self.assertTrue(evaluate(task, rows)['success'])
        bad = copy.deepcopy(rows)
        for state in bad[120]['agents'].values():
            state['position_world_ned_m'][0] += 1
        self.assertFalse(evaluate(task, bad)['checks']['radius'])
        rows[143]['agents'] = rows[124]['agents']
        self.assertFalse(evaluate(task, rows)['checks']['direction'])

    def test_motion_and_deadline_for_shape(self):
        task, rows = demo('expand')
        result = evaluate(task, rows)
        self.assertTrue(result['success'])
        for state in rows[214]['agents'].values():
            state['velocity_world_ned_mps'][0] = 0
        self.assertFalse(evaluate(task, rows)['checks']['continuous_forward'])
        i = round(result['interval_s'][1] * 25) - 1
        a = rows[i]['agents']
        a['Drone1'], a['Drone3'] = a['Drone3'], a['Drone1']
        self.assertFalse(evaluate(task, rows)['checks']['line_before_exit'])

    def test_framing(self):
        frame = dict(frame=4, overview=dict(size_px=[1280, 720], hfov_deg=90,
                     position_world_ned_m=[0, 0, 0], quaternion_xyzw=[0, 0, 0, 1]),
                     agents={'Drone1': dict(position_world_ned_m=[10., 0., 0.])})
        check_framing(frame)
        for point in [[10, 0, 5.5], [-10, 0, 0]]:
            frame['agents']['Drone1']['position_world_ned_m'] = point
            with self.assertRaises(ValueError):
                check_framing(frame)

    def test_bad_evidence(self):
        task, rows = demo('expand')
        for field, value in [('position_world_ned_m', [0, np.nan, 1]), ('collision', True)]:
            bad = copy.deepcopy(rows)
            bad[20]['agents']['Drone1'][field] = value
            with self.assertRaises(ValueError):
                evaluate(task, bad)
        rows[-1]['simulation_timestamp_ns'] += 80_000_000
        with self.assertRaises(ValueError):
            evaluate(task, rows)
