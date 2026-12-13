"""Synthetic-only unit fixtures: no simulator, real landmark coordinates or flights."""
import copy
import csv
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from landmark_semantics import prepare, bind, file_digest, plan_for


class LandmarkSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.base = {'scene_id': 'citysample', 'instruction_class': 'A',
                     'instruction': '1架无人机起飞4米，悬停3秒，然后落地。', 'drone_count': 1,
                     'spawn_positions_ned_m': [{'vehicle_name': 'Drone1', 'x': 0, 'y': 0, 'z': 0}],
                     'safety_confirmed': False,
                     'capture': {'third_person_native_resolution': '1920×1080',
                                 'fpv_native_resolution': '1920×1080', 'min_fps': 30,
                                 'retain_raw_frames': False, 'review_required': True,
                                 'obstacle_avoidance_enabled': True}}
        self.landmark = {'landmark_id': 'synthetic.test_gate', 'scene_id': 'citysample',
                         'semantic_destination_zh': '测试门前方',
                         'teacher_metadata': {'safe_standoff_world_ned_m': [4., -3., -3.7],
                                              'goal_coordinate_frame': 'airsim_world_ned_m',
                                              'goal_registration_source': 'synthetic unit fixture only'}}
        self.annotation = {'revision': 4, 'notes': '保留旧备注', 'tags': ['original'],
                           'markers': [{'time_s': 0., 'note': '保留旧标记'}], 'reason': ''}

    def package(self, **kwargs):
        return prepare(self.base, self.landmark, ground_z=.3, tolerance_m=.5, **kwargs)

    def episode(self, root, package):
        root.mkdir()
        (root / 'config').mkdir()
        (root / 'trajectory').mkdir()
        raw = copy.deepcopy(package['request'])
        raw['safety_confirmed'] = True
        for name, value in {
            'manifest.json': {'id': 'UI_synthetic_test_only', 'status': 'pending_review', 'request': raw},
            'quality_report.json': {'pass': True, 'checks': {'execution_completed': True}},
            'config/resolved-execution-plan.json': {'request': raw, 'phases': package['preview_phases']},
        }.items():
            (root / name).write_text(json.dumps(value))
        columns = ['simulation_elapsed_s', 'drone_id', 'x_ned_m', 'y_ned_m', 'z_ned_m', 'phase']
        with (root / 'trajectory/all_drones.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            for i, phase in enumerate(package['preview_phases']):
                xyz = phase['targets']['Drone1']
                w.writerow(dict(zip(columns, [float(i), 'Drone1', *xyz, i])))
        return root

    def test_pair_uses_existing_parser_and_preserves_base(self):
        before = copy.deepcopy(self.base)
        p = self.package()
        self.assertEqual(self.base, before)
        self.assertEqual(p['request']['capture'], before['capture'])
        self.assertEqual(p['request']['spawn_positions_ned_m'], before['spawn_positions_ned_m'])
        self.assertEqual(p['request']['instruction'],
                         '1架无人机起飞4米，向前飞行4米，向左飞行3米，悬停3秒，向右飞行3米，向后飞行4米，然后落地。')
        self.assertIn('飞到测试门前方', p['semantic']['semantic_instruction'])
        self.assertNotIn('测试门', p['request']['instruction'])
        self.assertFalse(p['request']['safety_confirmed'])
        self.assertFalse(p['semantic']['visual_processing_enabled'])
        self.assertFalse(p['semantic']['arrival_verified'])
        self.assertEqual(p['semantic']['semantic_outbound_phase_indices'], [1, 2])
        self.assertEqual(p['preview_phases'][3]['targets']['Drone1'], [4., -3., -3.7])
        self.assertEqual(p['preview_phases'][-1]['targets']['Drone1'], [0., 0., .3])
        self.assertEqual(len(plan_for(p['request'])['phases']), 7)

    def xy_landmark(self):
        landmark = copy.deepcopy(self.landmark)
        landmark['teacher_metadata']['safe_standoff_world_ned_m'] = None
        # Map object's Z is deliberately below ground, not a flight altitude.
        landmark['teacher_metadata']['target_world_ned_m'] = [4., -3., 10.]
        return landmark

    def test_xy_needs_no_ground_or_standoff_and_preserves_capture(self):
        landmark = self.xy_landmark()
        base_before, landmark_before = copy.deepcopy(self.base), copy.deepcopy(landmark)
        p = prepare(self.base, landmark)
        self.assertEqual(self.base, base_before)
        self.assertEqual(landmark, landmark_before)
        self.assertEqual(p['request'], self.package()['request'])
        self.assertEqual(p['semantic']['goal_world_ned_xy_m'], [4., -3.])
        self.assertEqual(p['semantic']['landmark_position_world_ned_m'], [4., -3., 10.])
        self.assertEqual(p['semantic']['altitude_mode'], 'height_above_runtime_home_ground')
        self.assertEqual(p['semantic']['takeoff_height_m'], 4.)
        self.assertTrue(p['semantic']['goal_z_is_preview_only'])
        for key in ('arrival_verified', 'execution_authorized', 'visual_processing_enabled'):
            self.assertFalse(p['semantic'][key])

    def test_xy_explicit_height_does_not_use_map_object_z(self):
        landmark = self.xy_landmark()
        first = prepare(self.base, landmark, takeoff_height_m=6.)
        landmark['teacher_metadata']['target_world_ned_m'][2] = -200.
        second = prepare(self.base, landmark, takeoff_height_m=6.)
        self.assertEqual(first['request'], second['request'])
        self.assertTrue(first['request']['instruction'].startswith('1架无人机起飞6米'))
        self.assertEqual(first['preview_phases'][3]['targets']['Drone1'], [4., -3., -5.7])

    def test_xy_inherits_existing_parser_default_height(self):
        self.base['instruction'] = '1架无人机起飞，悬停3秒，然后落地。'
        self.assertEqual(prepare(self.base, self.xy_landmark())['semantic']['takeoff_height_m'], 20.)

    def test_xy_uses_world_delta_from_nonzero_spawn(self):
        self.base['spawn_positions_ned_m'][0].update(x=12., y=-8., z=4.5)
        p = prepare(self.base, self.xy_landmark(), axis_order='yx')
        self.assertIn('向右飞行5米，向后飞行8米', p['request']['instruction'])
        self.assertEqual(p['semantic']['takeoff_height_m'], 4.)
        self.assertAlmostEqual(p['preview_phases'][3]['targets']['Drone1'][2], .8)
        self.assertEqual(p['preview_phases'][-1]['targets']['Drone1'][:2], [12., -8.])

    def test_xy_does_not_gate_on_visual_or_extra_preflight_metadata(self):
        landmark = self.xy_landmark()
        landmark['teacher_metadata'].update(target_geometry_verified=False,
                                            line_of_sight_geometry_verified=False,
                                            approach_path_verified=False,
                                            new_live_preflight_pass=False)
        self.assertEqual(prepare(self.base, landmark)['semantic']['status'], 'planned_not_collected')

    def test_xy_invalid_coordinate_height_frame_or_source_is_rejected(self):
        for value in (True, float('nan'), float('inf'), 0., 61.):
            with self.subTest(height=value), self.assertRaises(ValueError):
                prepare(self.base, self.xy_landmark(), takeoff_height_m=value)
        for key, value in [('target_world_ned_m', [True, 2., 3.]),
                           ('target_world_ned_m', [1., float('nan'), 3.]),
                           ('target_world_ned_m', [1., 2.]),
                           ('goal_coordinate_frame', 'unreal_cm'),
                           ('goal_registration_source', None)]:
            with self.subTest(key=key, value=value):
                landmark = self.xy_landmark()
                landmark['teacher_metadata'][key] = value
                with self.assertRaises(ValueError):
                    prepare(self.base, landmark)

    def test_xy_preview_ground_does_not_change_ordinary_instruction(self):
        first = prepare(self.base, self.xy_landmark())
        second = prepare(self.base, self.xy_landmark(), ground_z=5.)
        self.assertEqual(first['request'], second['request'])
        self.assertEqual(second['preview_phases'][3]['targets']['Drone1'], [4., -3., 1.])

    def test_xy_optional_bind_accepts_runtime_ground_adjustment(self):
        p = prepare(self.base, self.xy_landmark())
        runtime = copy.deepcopy(p)
        for phase in runtime['preview_phases']:
            phase['targets']['Drone1'][2] += 2.
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', runtime)
            result = bind(p, root, self.annotation, 'tester')
            self.assertTrue(result['semantic']['arrival_verified'])
            self.assertEqual(result['semantic']['resolved_goal_world_ned_m'][:2], [4., -3.])
            self.assertAlmostEqual(result['semantic']['resolved_goal_world_ned_m'][2], -1.7)
            self.assertEqual(p['semantic']['goal_world_ned_m'], [4., -3., -3.7])

    def test_legacy_absolute_waypoint_still_requires_ground_and_rejects_height_override(self):
        with self.assertRaisesRegex(ValueError, 'ground_z'):
            prepare(self.base, self.landmark)
        with self.assertRaisesRegex(ValueError, '不会覆盖旧三维航点'):
            self.package(takeoff_height_m=4.)

    def test_cli_xy_defaults_emit_original_collection_request(self):
        tool = Path(__file__).resolve().parents[2] / 'tools/landmark_semantics.py'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / 'catalog.json'
            base = root / 'base.json'
            out = root / 'out'
            catalog.write_text(json.dumps({'landmarks': [self.xy_landmark()]}))
            base.write_text(json.dumps(self.base))
            result = subprocess.run([sys.executable, str(tool), 'prepare',
                                     '--catalog', str(catalog), '--landmark-id', self.landmark['landmark_id'],
                                     '--base-request', str(base), '--output', str(out)],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(result.stdout)['flight_submitted'])
            self.assertEqual(json.loads((out / 'request.json').read_text()),
                             prepare(self.base, self.xy_landmark())['request'])
            self.assertEqual({f.name for f in out.iterdir()}, {'request.json', 'semantic.json', 'package.json'})

    def test_reverse_axis_order_and_signs(self):
        self.landmark['teacher_metadata']['safe_standoff_world_ned_m'] = [-4., 3., -3.7]
        p = self.package(axis_order='yx')
        self.assertIn('向右飞行3米，向后飞行4米', p['request']['instruction'])
        self.assertEqual(p['preview_phases'][3]['targets']['Drone1'], [-4., 3., -3.7])

    def test_long_moves_split_without_short_tail(self):
        self.landmark['teacher_metadata']['safe_standoff_world_ned_m'] = [100.1, 0., -3.7]
        p = self.package()
        self.assertIn('向前飞行50.05米，向前飞行50.05米', p['request']['instruction'])
        self.assertAlmostEqual(p['preview_phases'][3]['targets']['Drone1'][0], 100.1)

    def test_missing_goal_is_blocked(self):
        self.landmark['teacher_metadata']['safe_standoff_world_ned_m'] = None
        with self.assertRaisesRegex(ValueError, '已标定'):
            self.package()

    def test_wrong_frame_and_missing_registration_are_blocked(self):
        for key, value in [('goal_coordinate_frame', 'unreal_cm'), ('goal_registration_source', None)]:
            with self.subTest(key=key):
                old = self.landmark['teacher_metadata'][key]
                self.landmark['teacher_metadata'][key] = value
                with self.assertRaises(ValueError):
                    self.package()
                self.landmark['teacher_metadata'][key] = old

    def test_nonfinite_and_boolean_coordinates_are_rejected(self):
        for value in [float('nan'), float('inf'), True]:
            with self.subTest(value=value):
                self.landmark['teacher_metadata']['safe_standoff_world_ned_m'][0] = value
                with self.assertRaises(ValueError):
                    self.package()

    def test_cannot_label_hover_as_flight_to_landmark(self):
        self.landmark['teacher_metadata']['safe_standoff_world_ned_m'] = [0., 0., -3.7]
        with self.assertRaisesRegex(ValueError, '原地悬停'):
            self.package()

    def test_subminimum_leg_not_silently_dropped(self):
        self.landmark['teacher_metadata']['safe_standoff_world_ned_m'][0] = .1
        with self.assertRaisesRegex(ValueError, '不能静默忽略'):
            self.package()

    def test_wrong_scene_and_formation_rejected(self):
        self.landmark['scene_id'] = 'soulcity'
        with self.assertRaises(ValueError):
            self.package()
        self.landmark['scene_id'] = 'citysample'
        self.base['instruction_class'] = 'F'
        with self.assertRaisesRegex(ValueError, '单机 A'):
            self.package()

    def test_higher_goal_gives_negative_takeoff_and_is_rejected(self):
        self.landmark['teacher_metadata']['safe_standoff_world_ned_m'][2] = 3.
        with self.assertRaisesRegex(ValueError, 'takeoff_height'):
            self.package()

    def test_bind_checks_telemetry_preserves_source_and_annotations(self):
        p = self.package()
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            before = {str(f.relative_to(root)): file_digest(f) for f in root.rglob('*') if f.is_file()}
            old = copy.deepcopy(self.annotation)
            result = bind(p, root, self.annotation, 'unit-test-reviewer')
            self.assertTrue(result['semantic']['arrival_verified'])
            self.assertFalse(result['semantic']['dataset_accepted'])
            self.assertFalse(result['semantic']['annotation_submitted'])
            self.assertEqual(result['semantic']['outbound_segment_simulation_s'], [1., 3.])
            self.assertEqual(result['annotation_request']['revision'], 4)
            self.assertIn('保留旧备注', result['annotation_request']['notes'])
            self.assertEqual(result['annotation_request']['markers'][0], old['markers'][0])
            self.assertIn('original', result['annotation_request']['tags'])
            self.assertEqual(self.annotation, old)
            self.assertEqual(before, {str(f.relative_to(root)): file_digest(f) for f in root.rglob('*') if f.is_file()})

    def test_existing_different_mission_cannot_be_relabelled(self):
        p = self.package()
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            f = root / 'manifest.json'
            m = json.loads(f.read_text())
            m['request']['instruction'] = self.base['instruction']
            f.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, '禁止误改标'):
                bind(p, root, self.annotation, 'tester')

    def test_failed_or_running_episode_is_rejected(self):
        p = self.package()
        for file, key, value in [('manifest.json', 'status', 'collecting'),
                                 ('manifest.json', 'status', 'rejected'),
                                 ('quality_report.json', 'pass', False)]:
            with self.subTest(file=file, value=value), tempfile.TemporaryDirectory() as tmp:
                root = self.episode(Path(tmp) / 'episode', p)
                f = root / file
                obj = json.loads(f.read_text()); obj[key] = value; f.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    bind(p, root, self.annotation, 'tester')

    def test_actual_ground_adjusted_goal_is_checked(self):
        p = self.package()
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            f = root / 'config/resolved-execution-plan.json'
            obj = json.loads(f.read_text()); obj['phases'][3]['targets']['Drone1'][2] += 2
            f.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, '更新高度'):
                bind(p, root, self.annotation, 'tester')

    def test_actual_arrival_must_match_not_only_plan(self):
        p = self.package()
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            f = root / 'trajectory/all_drones.csv'
            text = f.read_text().replace('3.0,Drone1,4.0,-3.0,-3.7,3', '3.0,Drone1,20.0,-3.0,-3.7,3')
            f.write_text(text)
            with self.assertRaisesRegex(ValueError, '实测轨迹未'):
                bind(p, root, self.annotation, 'tester')

    def test_annotation_limits_do_not_drop_existing_notes(self):
        p = self.package()
        self.annotation['notes'] = 'x' * 6000
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            with self.assertRaisesRegex(ValueError, '不会丢弃原标注'):
                bind(p, root, self.annotation, 'tester')

    def test_existing_safe_landing_xy_correction_is_allowed(self):
        p = self.package()
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            f = root / 'config/resolved-execution-plan.json'
            obj = json.loads(f.read_text())
            obj['phases'][-1]['targets']['Drone1'][1] += .03
            f.write_text(json.dumps(obj))
            self.assertTrue(bind(p, root, self.annotation, 'tester')['semantic']['arrival_verified'])

    def test_far_landing_xy_change_is_rejected(self):
        p = self.package()
        with tempfile.TemporaryDirectory() as tmp:
            root = self.episode(Path(tmp) / 'episode', p)
            f = root / 'config/resolved-execution-plan.json'
            obj = json.loads(f.read_text())
            obj['phases'][-1]['targets']['Drone1'][1] += 3
            f.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, 'XY 目标被修改'):
                bind(p, root, self.annotation, 'tester')

    def test_request_hash_detects_tamper(self):
        p = self.package(); p['request']['instruction'] = self.base['instruction']
        with self.assertRaisesRegex(ValueError, '哈希不匹配'):
            bind(p, '/unused', self.annotation, 'tester')


if __name__ == '__main__':
    unittest.main()
