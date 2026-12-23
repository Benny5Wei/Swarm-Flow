"""Offline AirSim binding checks plus re-scoring of historical UE-cm records."""
from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / 'service'))
from manual_selection import SelectionStore, selection_launch_request, prepare_ue_request
from runtime import launch_args_for, settings_for
from planner import InputError, compile_plan
from scene_catalog import SCENES, UNREALZOO_SCENES, airsim_binding, scene_entry, preview_request
from server import App, Conflict
from unrealzoo_task import evaluate, make_task


class UnrealZooScenes(unittest.TestCase):
    def test_airsim_only_catalog(self):
        expected = {
            '工业与场馆': {'cargo_port': 'ContainerYard_Night', 'industrial_plant': 'Map_ChemicalPlant_1',
                       'stadium': 'Stadium'},
            '地形与遗迹': {'pyramid': 'Pyramid', 'ridge_ruins': 'AncientRuins', 'arctic': 'Arctic'},
            '乡村': {'farmstead': 'StonePineForest', 'snow_village': 'PostSoviet_Village',
                   'fishing_village': 'Cabin_Lake'},
        }
        for group, levels in expected.items():
            for key, level in levels.items():
                self.assertEqual((SCENES[key]['preview_group'], SCENES[key]['source_map']), (group, level))
        with self.assertRaises(ValueError):
            preview_request('medieval')
        for key in UNREALZOO_SCENES:
            scene = SCENES[key]
            self.assertFalse(scene['frozen'])
            self.assertTrue(scene['site_selection_supported'])
            self.assertEqual(scene['backend'], 'airsim')
            self.assertFalse({'trial_supported','gym_setting','binary','stations'} & scene.keys())
            with Image.open(DATA / 'frontend/bench' / (key + '.jpg')) as cover:
                self.assertEqual(cover.size, (960, 540))

    def test_unbound_maps_never_launch_or_replace_a_preview(self):
        with TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            for key in UNREALZOO_SCENES:
                scene = dict(SCENES[key], **airsim_binding(key, Path(tmp)))
                with self.subTest(scene=key), patch.dict(SCENES, {key:scene}), patch.object(app.scenes, 'ensure') as launch:
                    entry = scene_entry(scene)
                    self.assertFalse(entry['available'] or entry['site_selection_available'] or entry['collection_supported'])
                    with self.assertRaisesRegex(Conflict, 'AirSim'):
                        app.start_selection(dict(scene_id=key, mode='site_auto'))
                    with self.assertRaisesRegex(ValueError, 'AirSim'):
                        app.submit(dict(preview_scene=key), scene_only=True)
                    with self.assertRaisesRegex(InputError, 'AirSim'):
                        compile_plan(dict(scene_id=key))
                    launch.assert_not_called()
                    self.assertIsNone(app.selection_active)
            self.assertFalse(app.selections.root.exists())

    def test_all_nine_native_bindings_use_their_own_map_and_ned(self):
        from site_collection import SiteStore, site_ref, verify_imported_site
        from test_site_collection import picker
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SelectionStore(root)
            sites = SiteStore(root)
            project = root/'Example.uproject'
            plugins = ['AirSim', 'ManualSceneSelection', 'PythonScriptPlugin']
            project.write_text(json.dumps(dict(Plugins=[dict(Name=n, Enabled=True) for n in plugins])))
            for name in plugins[:2]:
                module = root/f'Plugins/{name}/Binaries/Linux/libUnrealEditor-{name}.so'
                module.parent.mkdir(parents=True)
                module.write_bytes(b'offline fixture')
            (root/'Content/Maps').mkdir(parents=True)
            for i, (key, source) in enumerate(UNREALZOO_SCENES.items()):
                level = source['map']
                config = dict(project=str(project), map='/Game/Maps/'+level,
                              preview_spawn=[30+i, 42, -1], preview_view=[0, 0, -20, -25, 90])
                (root/(key+'.json')).write_text(json.dumps(config))
                scene = dict(SCENES[key], **airsim_binding(key, root))
                scene.pop('binding_error', None)
                with self.subTest(scene=key), patch.dict(SCENES, {key: scene}):
                    self.assertFalse(scene_entry(scene)['available'])
                    (root/'Content/Maps'/(level+'.umap')).write_bytes(b'offline fixture')
                    self.assertFalse(scene_entry(scene)['site_selection_available'])  # No valid plugin manifest.
                    with patch('selection_plugin.verify_plugin', return_value={}) as verify:
                        self.assertTrue(scene_entry(scene)['site_selection_available'])
                        verify.assert_called_once_with(root/'Plugins/ManualSceneSelection')
                    self.assertEqual(len(settings_for(preview_request(key))['Vehicles']), 3)
                    session = store.create(dict(scene_id=key, mode='site_auto'))
                    req = selection_launch_request(session)
                    self.assertEqual(req['scene_id'], key)
                    self.assertEqual(req['spawn_positions_ned_m'], [dict(vehicle_name='Drone1',x=30+i,y=42,z=-1)])
                    request_path = prepare_ue_request(store, session)
                    self.assertEqual(json.loads(request_path.read_text())['observer_ned_m'], [30+i,42,-5])
                    cmd = launch_args_for(scene, 'settings.json', 'log', selection_request=request_path)
                    self.assertEqual(cmd[1:3], [str(project), config['map']+'?game=/Script/AirSim.AirSimGameMode'])
                    self.assertIn('-ManualSelectionRequest='+str(request_path), cmd)
                    evidence = picker(session)
                    evidence.update(scene_id=key, map_asset=config['map'])
                    del evidence['preflight']['scene_population']
                    saved = sites.load(site_ref(sites.save(evidence, session)))
                    verify_imported_site(saved)
                    self.assertEqual((saved['scene_id'], saved['map_asset']), (key, config['map']))
                    self.assertIsNone(saved['scene_population'])
                    with self.assertRaisesRegex(ValueError, '关卡'):
                        sites.save(dict(evidence, map_asset=SCENES['citysample']['map']), session)

    def test_bad_binding_rejected_before_any_launch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(map='/Game/Maps/Stadium', preview_spawn=[0,0,0],preview_view=[0,0,-20,-25,90])
            for change in [dict(map='/Game/Maps/Cabin_Lake'),dict(map='/Game/../Stadium'),
                           dict(preview_spawn=[0,0,float('nan')]),dict(preview_view=[0,0,0,120,0]),
                           dict(project='wrong.pak'),dict(backend='other')]:
                (root/'stadium.json').write_text(json.dumps(dict(config, **change)))
                self.assertIn('binding_error', airsim_binding('stadium',root))

    def test_three_distinct_observation_legs_per_level(self):
        for key in UNREALZOO_SCENES:
            with self.subTest(scene=key):
                scene = dict(UNREALZOO_SCENES[key], id=key)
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


class ArchivedScoring(unittest.TestCase):
    def setUp(self):
        self.task = make_task(dict(UNREALZOO_SCENES['farmstead'], id='farmstead'))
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
