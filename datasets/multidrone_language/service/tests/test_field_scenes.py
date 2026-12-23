"""Offline field-scene routing and ownership checks. Never launches Unreal."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from field_preview import VIEWS
from planner import InputError, compile_plan
from runtime import SceneManager, launch_args_for, settings_for
from scene_catalog import FIELD_SCENES, SCENES, available, installed, preview_request, scene_entry
from server import App, Conflict


def flight(key):
    return dict(preview_request(key, user_requested_scene=key), instruction_class='F', safety_confirmed=True,
                instruction='3架无人机一字起飞，向前飞行8米，悬停1秒，然后落地。')


class FieldScenes(unittest.TestCase):
    def test_three_distinct_levels_and_previews(self):
        self.assertEqual(set(FIELD_SCENES), {'forest','canyon','coast'})
        self.assertEqual(set(VIEWS), set(FIELD_SCENES) | {'citysample', 'soulcity'})
        self.assertEqual(len({s['map'] for s in SCENES.values()}), len(SCENES))
        for key in FIELD_SCENES:
            scene = SCENES[key]
            self.assertEqual(scene['project'],SCENES['soulcity']['project'])
            path = Path(__file__).resolve().parents[2]/'frontend/bench'/(key+'.jpg')
            with Image.open(path) as image:
                self.assertEqual(image.size,(960,540))
            with self.assertRaisesRegex(ValueError, '已冻结'):
                launch_args_for(scene, 'settings.json', 'ue.log')
            cmd = launch_args_for(scene, 'settings.json', 'ue.log', user_requested_scene=key)
            self.assertEqual(cmd[2],scene['map']+'?game=/Script/AirSim.AirSimGameMode')
            self.assertNotIn('-CollectionPopulation',cmd)

    def test_citysample_uses_the_registered_junction_without_arming(self):
        city = SCENES['citysample']
        self.assertEqual(city['preview_group'], '城市')
        with Image.open(Path(__file__).resolve().parents[2]/'frontend/bench/citysample.jpg') as image:
            self.assertEqual(image.size, (960, 540))
        req = preview_request('citysample')
        self.assertNotIn('user_requested_scene', req)
        vehicles = settings_for(req)['Vehicles']
        self.assertEqual(list(vehicles), ['Drone1', 'Drone2', 'Drone3'])
        x, y, z = city['default_spawn']
        for v, dy in zip(vehicles.values(), (-3, 0, 3)):
            self.assertEqual((v['X'], v['Y'], v['Z'], v['Yaw']), (x, y+dy, z, 90))
            self.assertNotEqual(v.get('DefaultVehicleState'), 'Armed')

    def test_soulcity_preview_uses_its_own_unarmed_rooftop_preset(self):
        scene = SCENES['soulcity']
        self.assertEqual(scene['preview_group'], '城市')
        self.assertEqual(scene['backend'], 'airsim')
        self.assertFalse(scene.get('trial_supported'))
        self.assertEqual(scene['map'], '/Game/SoulCity/Maps/LV_Soul_Slum')
        self.assertEqual(Path(scene['project']).name, 'Blocks.uproject')
        with Image.open(Path(__file__).resolve().parents[2]/'frontend/bench/soulcity.jpg') as image:
            self.assertEqual(image.size, (960, 540))
        req = preview_request('soulcity')
        self.assertEqual(scene['default_spawn'], [0, 0, -.3])
        self.assertNotIn('user_requested_scene', req)
        vehicles = settings_for(req)['Vehicles']
        self.assertEqual(list(vehicles), ['Drone1', 'Drone2', 'Drone3'])
        for v, y in zip(vehicles.values(), (-12, -9, -6)):
            self.assertEqual((v['X'], v['Y'], v['Z']), (65, y, -2.1))
            self.assertNotEqual(v.get('DefaultVehicleState'), 'Armed')

    def test_freeze_blocks_presets_and_direct_runtime_even_if_installed(self):
        manager = SceneManager()
        with (patch('scene_catalog.installed', return_value=True),
              patch('runtime.installed') as probe, patch.object(manager, 'stop') as stop):
            for key in FIELD_SCENES:
                entry = scene_entry(SCENES[key])
                self.assertTrue(entry['frozen'] and entry['installed'])
                self.assertFalse(entry['available'] or entry['collection_supported'])
                raw = flight(key)
                del raw['user_requested_scene']
                with self.assertRaisesRegex(ValueError, '已冻结'):
                    preview_request(key)
                with self.assertRaisesRegex(InputError, '已冻结'):
                    compile_plan(raw)
                for other in (None, True, '*', 'all', 'coast' if key != 'coast' else 'canyon'):
                    with self.subTest(key=key, other=other):
                        attempted = dict(raw, user_requested_scene=other)
                        with self.assertRaisesRegex(InputError, '已冻结'):
                            compile_plan(attempted)
                        with self.assertRaisesRegex(ValueError, '已冻结'):
                            manager.ensure(attempted)
            probe.assert_not_called()
            stop.assert_not_called()

    def test_compiler_and_air_sim_settings(self):
        for key in FIELD_SCENES:
            plan = compile_plan(flight(key))
            self.assertEqual(plan['request']['scene_id'],key)
            self.assertEqual(plan['request']['user_requested_scene'],key)
            with self.assertRaisesRegex(ValueError, '已冻结'):
                preview_request(key)  # The previous request did not unfreeze the scene.
            config = settings_for(plan['request'])
            vehicles = config['Vehicles']
            self.assertEqual([v['Y'] for v in vehicles.values()],[-3,0,3])
            self.assertTrue(all(v['X']==v['Z']==0 for v in vehicles.values()))
            self.assertEqual(plan['phases'][0]['name'],'起飞至 5 m')
            self.assertEqual(config['CameraDefaults']['CaptureSettings'][0]['AutoExposureCompensation'],-.45)
            self.assertEqual(plan['phases'][-1]['kind'],'land')
            self.assertEqual(plan['phases'][-1]['targets']['Drone2'][:2],[8,0])
            self.assertEqual(plan['request']['capture']['rgb_hz'],5)

    def test_missing_map_never_falls_back_or_stops_an_existing_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)/'Blocks.uproject'
            project.write_text('{}')
            scene = dict(SCENES['coast'],project=str(project))
            level = project.parent/'Content/SwarmFlow/Field/Coast.umap'
            level.parent.mkdir(parents=True)
            self.assertFalse(installed(scene))
            level.touch()
            self.assertFalse(installed(scene))
            manager = SceneManager(tmp)
            with patch.dict(SCENES,coast=scene), patch.object(manager,'stop') as stop:
                with self.assertRaisesRegex(RuntimeError,'未安装'):
                    manager.ensure(preview_request('coast', user_requested_scene='coast'))
                stop.assert_not_called()
            level.write_bytes(b'fixture')
            self.assertTrue(installed(scene))
            self.assertFalse(available(scene))

    def test_city_landmark_cannot_be_resolved_in_field(self):
        city = dict(flight('citysample'), capture={'obstacle_avoidance_enabled':True},
                    instruction='三角编队起飞，飞到广场圆形树池前方，停止。',
                    spawn_positions_ned_m=[dict(vehicle_name=f'Drone{i+1}', x=x, y=y, z=4.5)
                                           for i,(x,y) in enumerate([(-80,26.5),(-78,30.5),(-70,28.5)])])
        self.assertEqual(compile_plan(city)['instruction_resolution']['landmark_id'],
                         'citysample.junction_v1.tree_planter')
        for key in (*FIELD_SCENES, 'soulcity'):
            with self.assertRaisesRegex(InputError, '仅适用于 City Sample'):
                compile_plan(dict(city,scene_id=key,user_requested_scene=key))

    def test_new_maps_do_not_expand_the_atomic_protocol(self):
        from atomic_pilot import bind
        for template, params in [('SFAT-M01-default',{'duration_s':2}),('SFAT-F01-expand',{'spacing_m':4})]:
            spec = dict(case_id='field_check', formation='column', drone_count=3, template_id=template,
                        parameters=params, center_world_ned_m=[0,0,-5], heading_degrees=0)
            for key in (*FIELD_SCENES, 'citysample', 'soulcity'):
                req = dict(atomic_spec=dict(spec,scene_id=key), safety_confirmed=True)
                if key in FIELD_SCENES:
                    with self.assertRaisesRegex(InputError, '原子任务协议'):
                        bind(req)
                else:
                    self.assertEqual(bind(req)['request']['scene_id'], key)
                    self.assertEqual(compile_plan(dict(flight('citysample'),scene_id=key))['request']['scene_id'],key)

    def test_invalid_scene_and_safety_are_rejected(self):
        raw = flight('coast')
        with self.assertRaises(InputError):
            compile_plan(dict(raw,safety_confirmed=False))
        for key in ['../forest', None, ['coast'], 'unknown']:
            with self.assertRaises(InputError):
                compile_plan(dict(raw,scene_id=key))
        for key in ['unknown', '../coast']:
            with self.assertRaises(ValueError):
                preview_request(key)

    def test_preview_is_not_a_flight_and_only_owner_can_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            owned = Mock()
            def ensure(*args):
                app.scenes.process = owned
                app.scenes.state.update(status='ready',scene_id='citysample',settings=tmp+'/settings.json')
            with (patch('server.installed',return_value=True), patch.object(app.scenes,'ensure',side_effect=ensure),
                  patch('server.capture_preview',return_value=({'overview':Image.new('RGB',(32,32))},{})),
                  patch('server.Collector') as flight, patch.object(app.scenes,'stop') as stop):
                response = app.submit({'preview_scene':'citysample'},scene_only=True)
                self.assertNotIn('phases',response['plan'])
                self.assertNotIn('safety_confirmed',response['plan']['request'])
                app.job.join(timeout=3)
                self.assertFalse(app.busy())
                flight.assert_not_called()
                self.assertEqual(app.store.list(),[])
                token = app.health()['field_preview_id']
                self.assertTrue(token)
                with self.assertRaises(Conflict):
                    app.stop_scene_load('stale')
                app.scenes.process = Mock()
                with self.assertRaises(Conflict):
                    app.stop_scene_load(token)
                app.scenes.process = owned
                with patch.object(app,'busy',return_value=True), self.assertRaises(Conflict):
                    app.stop_scene_load(token)
                stop.assert_not_called()
                self.assertEqual(app.stop_scene_load(token)['status'],'stopped')
                stop.assert_called_once()
                self.assertIsNone(app.field_preview)
