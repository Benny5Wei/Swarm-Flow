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
from scene_catalog import FIELD_SCENES, SCENES, available, preview_request
from server import App, Conflict


def flight(key):
    return dict(preview_request(key), instruction_class='F', safety_confirmed=True,
                instruction='3架无人机一字起飞，向前飞行8米，悬停1秒，然后落地。')


class FieldScenes(unittest.TestCase):
    def test_three_distinct_levels_and_previews(self):
        self.assertEqual(set(FIELD_SCENES), {'forest','canyon','coast'})
        self.assertEqual(set(VIEWS), set(FIELD_SCENES))
        self.assertEqual(len({s['map'] for s in SCENES.values()}), len(SCENES))
        for key in FIELD_SCENES:
            scene = SCENES[key]
            self.assertEqual(scene['project'],SCENES['soulcity']['project'])
            path = Path(__file__).resolve().parents[2]/'frontend/bench'/(key+'.jpg')
            with Image.open(path) as image:
                self.assertEqual(image.size,(960,540))
            cmd = launch_args_for(scene,'settings.json','ue.log')
            self.assertEqual(cmd[2],scene['map']+'?game=/Script/AirSim.AirSimGameMode')
            self.assertNotIn('-CollectionPopulation',cmd)

    def test_compiler_and_air_sim_settings(self):
        for key in FIELD_SCENES:
            plan = compile_plan(flight(key))
            self.assertEqual(plan['request']['scene_id'],key)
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
            self.assertFalse(available(scene))
            level.touch()
            self.assertFalse(available(scene))
            manager = SceneManager(tmp)
            with patch.dict(SCENES,coast=scene), patch.object(manager,'stop') as stop:
                with self.assertRaisesRegex(RuntimeError,'未安装'):
                    manager.ensure(preview_request('coast'))
                stop.assert_not_called()
            level.write_bytes(b'fixture')
            self.assertTrue(available(scene))

    def test_city_landmark_cannot_be_resolved_in_field(self):
        city = dict(flight('forest'), scene_id='citysample', capture={'obstacle_avoidance_enabled':True},
                    instruction='三角编队起飞，飞到广场圆形树池前方，停止。',
                    spawn_positions_ned_m=[dict(vehicle_name=f'Drone{i+1}', x=x, y=y, z=4.5)
                                           for i,(x,y) in enumerate([(-80,26.5),(-78,30.5),(-70,28.5)])])
        self.assertEqual(compile_plan(city)['instruction_resolution']['landmark_id'],
                         'citysample.junction_v1.tree_planter')
        for key in (*FIELD_SCENES, 'soulcity'):
            with self.assertRaisesRegex(InputError, '仅适用于 City Sample'):
                compile_plan(dict(city,scene_id=key))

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
                    self.assertEqual(compile_plan(dict(flight('forest'),scene_id=key))['request']['scene_id'],key)

    def test_invalid_scene_and_safety_are_rejected(self):
        raw = flight('coast')
        with self.assertRaises(InputError):
            compile_plan(dict(raw,safety_confirmed=False))
        for key in ['../forest', None, ['coast'], 'unknown']:
            with self.assertRaises(InputError):
                compile_plan(dict(raw,scene_id=key))
        for key in ['citysample','soulcity','../coast']:
            with self.assertRaises(ValueError):
                preview_request(key)

    def test_preview_is_not_a_flight_and_only_owner_can_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            owned = Mock()
            def ensure(*args):
                app.scenes.process = owned
                app.scenes.state.update(status='ready',scene_id='forest',settings=tmp+'/settings.json')
            with (patch('server.available',return_value=True), patch.object(app.scenes,'ensure',side_effect=ensure),
                  patch('server.capture_preview',return_value=({'overview':Image.new('RGB',(32,32))},{})),
                  patch('server.Collector') as flight, patch.object(app.scenes,'stop') as stop):
                response = app.submit({'preview_scene':'forest'},scene_only=True)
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
