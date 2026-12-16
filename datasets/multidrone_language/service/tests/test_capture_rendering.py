"""UE bridge policy tests with explicit fake objects; not a GPU rendering test."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capture_rendering_ue import apply_policy, FLAGS
from capture_rendering import configure_capture_rendering
from runtime import CAPTURE_ANTIALIASING_DPCVARS, SCENES, launch_args_for


class Component:
    def __init__(self, name='SceneCaptureComponent', writable=True):
        self.name=name; self.writable=writable
        self.flags={'capture_every_frame':True,'capture_on_movement':True,'always_persist_rendering_state':False}
    def get_name(self):return self.name
    def get_path_name(self):return 'Camera.'+self.name
    def __getattr__(self,key):
        if key in FLAGS:return self.flags[key]
        raise AttributeError(key)
    def __setattr__(self,key,value):
        if key in FLAGS:
            if self.writable:self.flags[key]=value
        else:object.__setattr__(self,key,value)
    def set_editor_property(self,key,value):
        raise AssertionError('Editor mutation must not reconstruct live cameras')


class RenderPolicyTests(unittest.TestCase):
    def engine(self, components):
        actors=[NS(get_components_by_class=lambda cls,cs=cs:cs,
                   get_name=lambda:'PIPCamera', get_path_name=lambda:'World.PIPCamera') for cs in components]
        return NS(load_class=lambda *args:object, SceneCaptureComponent2D=object,
                  GameplayStatics=NS(get_all_actors_of_class=lambda *args:actors))

    def test_only_airsim_scene_capture_changes_and_history_persists(self):
        scene=Component();other=Component('DepthCaptureComponent')
        engine=self.engine([[scene,other]])
        result=apply_policy(engine,object(),1)
        self.assertTrue(result['pass']);self.assertEqual(scene.flags,FLAGS)
        self.assertTrue(other.flags['capture_every_frame'])
        self.assertTrue(apply_policy(engine,object(),1,True)['pass'])
        scene.flags['capture_on_movement']=True
        with self.assertRaises(RuntimeError):apply_policy(engine,object(),1,True)
        self.assertTrue(scene.flags['capture_on_movement'])  # verification must not silently repair

    def test_missing_duplicate_or_unwritable_components_fail(self):
        for components in ([],[[]],[[Component(),Component()]],[[Component(writable=False)]]):
            with self.subTest(components=components),self.assertRaises(RuntimeError):
                apply_policy(self.engine(components),object(),1)

    def test_bridge_records_nonce_bound_evidence_and_requires_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            client=Mock();client.simIsPause.return_value=True
            def execute(command):
                script=Path(command.removeprefix('py '))
                req=json.loads((script.parent/'request.json').read_text())
                self.assertEqual(req['world_path'],'/Game/SoulCity/Maps/LV_Soul_Slum.LV_Soul_Slum')
                Path(req['result_path']).write_text(json.dumps({'nonce':req['nonce'],'pass':True}))
                return True
            client.simRunConsoleCommand.side_effect=execute
            result=configure_capture_rendering(client,tmp,'/Game/SoulCity/Maps/LV_Soul_Slum',4)
            self.assertTrue(Path(result['evidence']).is_file())
            client.simIsPause.return_value=False
            with self.assertRaises(RuntimeError):configure_capture_rendering(client,tmp,'/Game/Map',4)

    def test_launch_args_enable_tsr_anti_flickering_and_anisotropy(self):
        for scene_id in ('citysample', 'soulcity'):
            with self.subTest(scene_id=scene_id):
                args = launch_args_for(SCENES[scene_id], Path('/tmp/settings.json'), Path('/tmp/ue.log'))
                self.assertIn(f'-dpcvars={CAPTURE_ANTIALIASING_DPCVARS}', args)
                dpcvars = dict(item.split('=', 1) for item in CAPTURE_ANTIALIASING_DPCVARS.split(','))
                self.assertEqual(dpcvars['r.AntiAliasingMethod'], '4')
                self.assertEqual(dpcvars['r.PostProcessAAQuality'], '6')
                self.assertEqual(dpcvars['r.TSR.History.ScreenPercentage'], '200')
                self.assertEqual(dpcvars['r.TSR.ShadingRejection.Flickering'], '1')
                self.assertEqual(dpcvars['r.MaxAnisotropy'], '16')
                self.assertEqual(dpcvars['r.AirSim.SceneCaptureSupersample'], '2')


if __name__=='__main__':unittest.main()
