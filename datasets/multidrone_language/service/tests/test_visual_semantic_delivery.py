"""Evidence checker negative tests; synthetic results are not model accuracy."""
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_visual_instruction import request, observation, proposal, FixtureBackend
from visual_instruction import decompose

path = Path(__file__).resolve().parents[2] / 'tools/verify_visual_semantic_delivery.py'
spec = importlib.util.spec_from_file_location('semantic_delivery', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DeliveryTests(unittest.TestCase):
    def test_safe_paths_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'ok').write_text('abc'); (root/'alias').symlink_to(root/'ok')
            self.assertEqual(module.safe(root, 'ok'), root/'ok')
            for relative in ('../outside', '/etc/passwd', 'alias', 'missing'):
                with self.subTest(relative=relative), self.assertRaises(ValueError):
                    module.safe(root, relative)

    def test_hash_changes_on_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'value';path.write_bytes(b'original');before=module.digest(path)
            path.write_bytes(b'tampered');self.assertNotEqual(module.digest(path),before)

    def test_contract_and_expected_slots_are_checked(self):
        result = decompose(request(), observation(), FixtureBackend())
        expected = {'status': 'decomposed_preview', 'intent': {'action': 'bypass', 'target_relation': 'left', 'route_side': 'unspecified'}}
        self.assertTrue(module.validate_preview(result, request(), expected))
        for key, value in [('execution_authorized', True), ('grounding_verified', True),
                           ('feasibility_verified', True), ('research_accepted', True),
                           ('task_success', True), ('metric_geometry', {})]:
            altered=copy.deepcopy(result);altered['task_contract'][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.validate_preview(altered, request(), expected)
        for key, value in [('action', 'approach'), ('target_relation', 'right'), ('route_side', 'left')]:
            altered=copy.deepcopy(result);altered['task_contract'][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.validate_preview(altered, request(), expected)

    def test_no_control_fields_or_disconnected_graph(self):
        result = decompose(request(), observation(), FixtureBackend())
        for key in module.FORBIDDEN:
            altered=copy.deepcopy(result);altered['task_contract'][key]=[]
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.validate_preview(altered)
        for key,value in [('control_output', True), ('state','ready'), ('depends_on',[])]:
            altered=copy.deepcopy(result);altered['task_contract']['semantic_steps'][3][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.validate_preview(altered)

    def test_changed_request_or_missing_guard_rejected(self):
        result = decompose(request(), observation(), FixtureBackend())
        altered=copy.deepcopy(result);altered['request']['instruction']='another instruction'
        with self.assertRaises(ValueError):module.validate_preview(altered, request())
        altered=copy.deepcopy(result);del altered['execution_authorized']
        with self.assertRaises(ValueError):module.validate_preview(altered)


class SequenceDeliveryTests(unittest.TestCase):
    def fixture(self):
        req = request()
        seed = decompose(req, observation(), FixtureBackend())
        # Synthetic contract exercises the checker, not visual model accuracy.
        for node in (seed['proposal']['intent'], seed['task_contract']):
            node['route_side'] = 'right'
        body = {'episode_id': 'UI_' + '1' * 16, 'request': req,
                'frame_indices': [180, 190, 200, 210]}
        result = {key: False for key in (
            'execution_authorized', 'grounding_verified', 'feasibility_verified',
            'target_identity_verified', 'research_accepted', 'online_tracking_verified',
            'geometry_available')}
        result.update(sequence_request=body, processed_frame_indices=body['frame_indices'],
                      task_success=None, status='association_candidate', seed_preview=seed,
                      steps=[{'frame_index': frame, 'target_identity_verified': False}
                             for frame in body['frame_indices'][1:]])
        return result, body

    def test_sequence_remains_a_diagnostic(self):
        result, body = self.fixture()
        self.assertTrue(module.validate_sequence(result, body, [180, 190, 200, 210]))

    def test_sequence_claim_promotions_are_rejected(self):
        result, body = self.fixture()
        for key in ('execution_authorized', 'grounding_verified', 'feasibility_verified',
                    'target_identity_verified', 'research_accepted', 'online_tracking_verified',
                    'geometry_available', 'task_success'):
            altered = copy.deepcopy(result); altered[key] = True
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.validate_sequence(altered, body, [180, 190, 200, 210])
        altered = copy.deepcopy(result); altered['steps'][0]['target_identity_verified'] = True
        with self.assertRaises(ValueError):
            module.validate_sequence(altered, body, [180, 190, 200, 210])

    def test_sequence_reselection_or_missing_frames_are_rejected(self):
        result, body = self.fixture()
        for key, value in [('processed_frame_indices', [180, 190]), ('steps', []),
                           ('sequence_request', {}), ('status', 'identity_verified')]:
            altered = copy.deepcopy(result); altered[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.validate_sequence(altered, body, [180, 190, 200, 210])


class ReplaySourceTests(unittest.TestCase):
    def observation(self):
        return {'source_kind': 'historical_lossy_fpv_video_replay', 'source_read_only': True,
                'manifest_sha256': 'a' * 64, 'camera_settings_sha256': 'b' * 64,
                'frames': {'Drone1': {'camera_name': '0', 'video_path': 'video/Drone1/video.mp4',
                    'video_sha256': 'c' * 64, 'timestamp_index_sha256': 'd' * 64}}}

    def test_single_frame_source_binding_uses_actual_schema(self):
        obs = self.observation()
        self.assertNotIn('source_binding', obs)
        self.assertEqual(module.replay_source_hashes(obs, ['Drone1']), {
            'manifest.json': 'a' * 64, 'config/airsim-settings.json': 'b' * 64,
            'video/Drone1/video.mp4': 'c' * 64, 'video/Drone1/timestamps.csv': 'd' * 64})

    def test_wrong_camera_path_or_non_readonly_source_rejected(self):
        for key, value in [('camera_name', 'depth'), ('video_path', '../outside'), ('video_sha256', 'not-a-hash')]:
            obs = self.observation(); obs['frames']['Drone1'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.replay_source_hashes(obs, ['Drone1'])
        obs = self.observation(); obs['source_read_only'] = False
        with self.assertRaises(ValueError):
            module.replay_source_hashes(obs, ['Drone1'])
