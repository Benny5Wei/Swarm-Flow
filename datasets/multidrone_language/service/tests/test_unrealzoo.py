"""Offline UnrealZoo scene, synchronized camera, trial ownership and scoring tests."""
import base64
from copy import deepcopy
from io import BytesIO
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / 'service'))
from field_preview import capture_preview
from planner import InputError, compile_plan
from scene_catalog import SCENES, UNREALZOO_SCENES, available, preview_request
from server import App, Conflict
from unrealzoo_preview import UnrealZooPreviewWorker
from unrealzoo_scene_worker import configure_scene
from unrealzoo_task import evaluate, make_task


class UnrealZooScenes(unittest.TestCase):
    def test_catalog_and_separate_backend(self):
        expected = {
            '工业与场馆': {'cargo_port': 'ContainerYard_Night', 'industrial_plant': 'Map_ChemicalPlant_1',
                       'stadium': 'Stadium'},
            '地形与遗迹': {'pyramid': 'Pyramid', 'ridge_ruins': 'AncientRuins', 'arctic': 'Arctic'},
            '乡村': {'farmstead': 'StonePineForest', 'snow_village': 'PostSoviet_Village',
                   'fishing_village': 'Cabin_Lake'},
        }
        for group, levels in expected.items():
            for key, level in levels.items():
                self.assertEqual((SCENES[key]['preview_group'], SCENES[key]['map']), (group, level))
        with self.assertRaises(ValueError):
            preview_request('medieval')
        for key in UNREALZOO_SCENES:
            scene = SCENES[key]
            self.assertFalse(scene['collection_supported'])
            self.assertEqual(scene['backend'], 'unrealzoo')
            self.assertEqual(Path(scene['gym_setting']).stem, scene['map'])
            self.assertEqual(len({tuple(row[1:4]) for row in scene['stations']}), 3)
            with Image.open(DATA / 'frontend/bench' / (key + '.jpg')) as cover:
                self.assertEqual(cover.size, (960, 540))
            req = preview_request(key)
            with self.assertRaisesRegex(InputError, 'AirSim'):
                compile_plan(req)
            manager = Mock()
            with patch('field_preview.managed_client') as airsim:
                capture_preview(manager, req, None)
                manager.capture_unrealzoo_preview.assert_called_once_with(cancel=None)
                airsim.assert_not_called()

    def test_three_distinct_observation_legs_per_level(self):
        for key in UNREALZOO_SCENES:
            with self.subTest(scene=key):
                scene = SCENES[key]
                task = make_task(scene)
                agents = task['agents']
                self.assertEqual(set(agents), {'Drone1', 'Drone2', 'Drone3'})
                self.assertEqual(len({a['landmark'] for a in agents.values()}), 3)
                for view in [scene['overview'], *(s[1:] for s in scene['stations'])]:
                    self.assertEqual(len(view), 6)
                    self.assertTrue(all(map(math.isfinite, view)))
                    self.assertTrue(0 < view[5] < 180)
                for a in agents.values():
                    self.assertAlmostEqual(math.dist(a['start_cm'], a['goal_cm']), 800)
                    self.assertEqual(a['start_cm'][2], a['goal_cm'][2])
                for a, b in combinations(agents.values(), 2):
                    for point in ('start_cm', 'goal_cm'):
                        self.assertGreaterEqual(math.dist(a[point], b[point]), task['min_spacing_cm'])

    def test_setting_identity_and_original_preserved(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for package in ['unrealcv', 'gym']:
                (root / package).mkdir()
            fixture = root / 'setting.json'
            scene = dict(SCENES['farmstead'], gym_package=tmp, runtime_packages=tmp,
                         runtime_python=sys.executable, binary=sys.executable, gym_setting=str(fixture))
            worker = UnrealZooPreviewWorker(root, scene, root)
            for invalid in ['[]', '{', '{"env_map":"Other", "agents":{"drone":{}}}']:
                fixture.write_text(invalid)
                self.assertFalse(available(scene))
            with self.assertRaisesRegex(ValueError, '不一致'):
                worker._write_settings()
            original = json.dumps(dict(env_map=scene['map'], agents=dict(drone={})))
            fixture.write_text(original)
            self.assertTrue(available(scene))
            worker._write_settings()
            actual = json.loads(worker.settings_path.read_text())
            self.assertEqual(actual['agents']['drone']['class_name'], ['BP_Drone_customized_C'])
            self.assertEqual(actual['swarmflow']['stations'], scene['stations'])
            self.assertEqual(fixture.read_text(), original)

    def test_wrong_running_level_rejected_before_camera_setup(self):
        base = Mock()
        base.unrealcv.client.request.return_value = 'OtherMap'
        with self.assertRaisesRegex(RuntimeError, '关卡不匹配'):
            configure_scene(base, 'StonePineForest', [], {})
        base.unrealcv.set_new_camera.assert_not_called()

    def test_preview_checks_all_four_ids_and_map(self):
        image = Image.new('L', (960, 540))
        image.paste(255, (0, 0, 480, 540))
        out = BytesIO()
        image.save(out, 'JPEG')
        encoded = base64.b64encode(out.getvalue()).decode()
        message = dict(frames=dict.fromkeys(['Drone1', 'Drone2', 'Drone3', 'overview'], encoded),
                       camera_ids=[2, 3, 4], scene_view=dict(level='StonePineForest', overview_camera_id=5))
        worker = UnrealZooPreviewWorker(DATA, SCENES['farmstead'], DATA)
        worker.process = Mock()
        worker.process.poll.return_value = None
        with patch.object(worker, '_await_message', return_value=message):
            self.assertEqual(len(worker.preview()[0]), 4)
            message['scene_view']['overview_camera_id'] = 3
            with self.assertRaisesRegex(RuntimeError, '独立 ID'):
                worker.preview()
            message['scene_view'].update(overview_camera_id=5, level='Cabin_Lake')
            with self.assertRaisesRegex(RuntimeError, '关卡'):
                worker.preview()
            del message['frames']['Drone1']
            with self.assertRaisesRegex(RuntimeError, '不完整'):
                worker.preview()

    def test_trial_requires_consent_current_owner_and_idle_scene(self):
        with TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            req = dict(preview_id='valid', safety_confirmed=True)
            with self.assertRaises(InputError):
                app.start_field_trial(dict(req, safety_confirmed=False))
            with self.assertRaises(InputError):
                app.start_field_trial(dict(req, goals=[]))
            with self.assertRaises(Conflict):
                app.start_field_trial(req)
            worker = Mock()
            worker.process.poll.return_value = None
            app.scenes.state.update(status='ready', scene_id='farmstead')
            app.scenes.unrealzoo_worker = worker
            app.scenes.process = worker.process
            app.field_preview = ('valid', worker.process, {})
            with self.assertRaises(Conflict):
                app.start_field_trial(dict(req, preview_id='stale'))
            with patch.object(app, 'busy', return_value=True), self.assertRaises(Conflict):
                app.start_field_trial(req)
            with (patch('unrealzoo_bench.run', return_value=Path(tmp)/'runs/day/trial') as run,
                  patch('server.Collector') as collector):
                app.start_field_trial(req)
                app.job.join(3)
                run.assert_called_once_with('farmstead', root=Path(tmp), worker=worker, cancel=app.cancel)
                worker.stop.assert_called_once()
                collector.assert_not_called()
                self.assertIsNone(app.field_preview)
                self.assertEqual(app.scenes.status()['trial_output'], 'runs/day/trial')
                self.assertEqual(app.store.list(), [])
                with self.assertRaises(Conflict):
                    app.start_field_trial(req)


class TrialScoring(unittest.TestCase):
    def setUp(self):
        self.task = make_task(SCENES['farmstead'])
        self.rows = []
        for i in range(7):
            stamp = i * 200_000_000
            agents = {}
            for cam, (name, spec) in enumerate(self.task['agents'].items()):
                agents[name] = dict(world_cm=spec['goal_cm' if i else 'start_cm'][:], actor=name,
                                    velocity_cm_s=[0, 0, 0], ryp_deg=[0, spec['yaw_deg'], 0], overlaps=[],
                                    navigation='Succeeded' if i else 'Idle',
                                    camera=dict(id=cam, simulation_timestamp_ns=stamp))
            self.rows.append(dict(frame=i, simulation_timestamp_ns=stamp, overview_camera_id=5,
                                  level=self.task['map'], agents=agents))

    def test_hold_must_be_simultaneous(self):
        self.assertTrue(evaluate(self.task, self.rows)['success'])
        for change in [dict(velocity_cm_s=[0, 0, 50]), dict(ryp_deg=[0, 60, 0]),
                       dict(navigation='Flying'), dict(world_cm=[0, 0, 0])]:
            data = deepcopy(self.rows)
            data[-2]['agents']['Drone2'].update(change)
            self.assertFalse(evaluate(self.task, data)['success'])

    def test_missing_evidence_collision_or_time_gap(self):
        for change in [dict(level='Cabin_Lake'), dict(simulation_timestamp_ns=1), dict(agents={})]:
            data = deepcopy(self.rows)
            data[3].update(change)
            with self.assertRaises(ValueError):
                evaluate(self.task, data)
        for change in [dict(overlaps=['Fence']), dict(navigation='Failed'), dict(world_cm=[0, 1, float('nan')]),
                       dict(actor='Drone1'),
                       dict(camera={'id': 2, 'simulation_timestamp_ns': 0})]:
            data = deepcopy(self.rows)
            data[3]['agents']['Drone3'].update(change)
            with self.assertRaises(ValueError):
                evaluate(self.task, data)
