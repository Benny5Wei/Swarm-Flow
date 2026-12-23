"""Collection must not replace the lighting used to choose CitySample points."""
import copy
import math
import unittest
from unittest.mock import Mock, patch

from runtime import airsim, apply_collection_lighting, launch_args_for, preserve_authored_lighting, SCENES


class SceneLightingTests(unittest.TestCase):
    def client(self):
        client = Mock()
        client.simIsPause.return_value = True
        client.simListSceneObjects.return_value = ['DirectionalLight2']
        client.simGetObjectPose.return_value = airsim.Pose(
            airsim.Vector3r(1.,2.,3.), airsim.euler_to_quaternion(0.,-.3,1.2))
        return client

    def test_citysample_preserves_original_light_and_never_sends_daytime_event(self):
        client = self.client()
        before = copy.deepcopy(client.simGetObjectPose.return_value)
        with patch('runtime.apply_fixed_daylight') as fixed:
            report = apply_collection_lighting(client, {'scene_id':'citysample'})
        fixed.assert_not_called()
        self.assertEqual(report['policy'],'preserve_authored_picker_lighting')
        self.assertFalse(report['sun_overridden'])
        self.assertFalse(report['daytime_event_sent'])
        self.assertEqual(report['directional_lights']['DirectionalLight2']['orientation_xyzw'],
            [before.orientation.x_val,before.orientation.y_val,before.orientation.z_val,before.orientation.w_val])
        self.assertEqual([call[0] for call in client.mock_calls],
                         ['simIsPause','simSetTimeOfDay','simListSceneObjects','simGetObjectPose'])
        client.simSetTimeOfDay.assert_called_once_with(False, '', False, 0.0, 0.1, False)
        self.assertFalse(report['time_progression_enabled'])

    def test_selected_reference_is_kept_as_evidence_not_rewritten(self):
        request = {'scene_id':'citysample','selection_ref':{'id':'SEL_'+'1'*16,'revision':15,'sha256':'a'*64}}
        before = copy.deepcopy(request)
        report = apply_collection_lighting(self.client(),request)
        self.assertEqual(request,before)
        self.assertEqual(report['selection_ref'],request['selection_ref'])
        self.assertIsNot(report['selection_ref'],request['selection_ref'])

    def test_other_scene_retains_its_existing_policy(self):
        client = self.client()
        with patch('runtime.apply_fixed_daylight') as fixed:
            report = apply_collection_lighting(client,{'scene_id':'soulcity'})
        fixed.assert_called_once_with(client)
        self.assertEqual(report['policy'],'legacy_fixed_daylight')

    def test_soulcity_preview_verifies_immovable_sun_without_rotating_it(self):
        client = self.client()
        client.simListSceneObjects.return_value = ['DirectionalLight_1']
        report = preserve_authored_lighting(client, {'scene_id':'soulcity'})
        self.assertIn('DirectionalLight_1', report['directional_lights'])
        self.assertFalse(report['sun_overridden'])
        client.simSetObjectPose.assert_not_called()

    def test_missing_or_invalid_light_never_silently_claims_verified(self):
        client = self.client()
        client.simListSceneObjects.return_value = []
        with self.assertRaisesRegex(RuntimeError,'未加载'):
            apply_collection_lighting(client,{'scene_id':'citysample'})
        client = self.client()
        client.simGetObjectPose.return_value.orientation.x_val = math.nan
        with self.assertRaisesRegex(RuntimeError,'姿态无效'):
            apply_collection_lighting(client,{'scene_id':'citysample'})
        client.simSetObjectPose.assert_not_called()

    def test_live_simulation_not_inspected_as_frozen_baseline(self):
        client = self.client(); client.simIsPause.return_value = False
        with self.assertRaisesRegex(RuntimeError,'暂停'):
            apply_collection_lighting(client,{'scene_id':'citysample'})
        client.simListSceneObjects.assert_not_called()

    def test_preview_and_capture_launch_same_project_map_and_renderer_overrides(self):
        scene = SCENES['citysample']
        preview = launch_args_for(scene,'/tmp/settings.json','/tmp/ue.log',selection_request='/tmp/selection.json')
        capture = launch_args_for(scene,'/tmp/settings.json','/tmp/ue.log')
        self.assertEqual(preview[:3],capture[:3])
        for args in (preview,capture):
            self.assertIn('-noraytracing',args)
            self.assertIn('-FixedSeed',args)
            self.assertIn('-CollectionPopulation',args)
            self.assertIn('-ForceDPCVars=r.RHICmd.ParallelTranslate.Enable=0',args)


if __name__ == '__main__':
    unittest.main()
