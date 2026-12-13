"""Independent checker negative tests; synthetic fixtures, never model accuracy."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_unified_instruction_delivery as checker
from test_visual_instruction import FixtureBackend, observation, request
from visual_instruction import decompose


def preview():
    return decompose(request(), observation(), FixtureBackend())


def raw_request():
    req = request()
    return {'scene_id': 'citysample', 'instruction': req['instruction'], 'instruction_class': 'F', 'drone_count': 3,
            'visual_context': {'schema': 'rgb-instruction-context-v1',
                **{k: copy.deepcopy(req[k]) for k in ('source', 'reference_view', 'formation_contract', 'continuation')}}}


def paused_state(speed=7.5):
    vehicles = {f'Drone{i}': {'api_control': False, 'speed_m_s': speed, 'linear_velocity_m_s': [0, 0, speed],
                'local_position_ned_m': [0, 0, 9], 'timestamp_ns': 1793295884073337344, 'landed_state': 0}
                for i in (1, 2, 3)}
    health = {'mode': 'real', 'any_busy': False, 'error': None, 'scene': {'status': 'ready', 'pid': 123}}
    samples = [{'paused': True, 'recorded_at_utc': f'2026-10-29T18:00:0{i}+00:00',
                'vehicles': copy.deepcopy(vehicles), 'health': copy.deepcopy(health)} for i in (0, 2)]
    return {'read_only': True, 'paused': True, 'flight_submitted_this_stage': False, 'flight_readiness_verified': False,
            'samples': samples, 'vehicles': vehicles, 'health': health, 'paused_state_unchanged': True,
            'zero_velocity_verified': speed == 0}


class IndexTests(unittest.TestCase):
    def test_path_escape_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'ok').write_bytes(b'original')
            (root / 'link').symlink_to(root / 'ok')
            (root / 'dir-link').symlink_to(root, target_is_directory=True)
            self.assertEqual(checker.safe(root, 'ok'), root / 'ok')
            for name in ('../ok', '/etc/passwd', 'link', 'dir-link/ok', 'missing'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    checker.safe(root, name)

    def test_symlink_bundle_root_is_not_resolved_away(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); real = root / 'real'; real.mkdir()
            (real / 'evidence-index.json').write_text('{}')
            (root / 'alias').symlink_to(real, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'unsafe evidence path'):
                checker.verify(root / 'alias')

    def test_empty_missing_and_invalid_hash_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'ok').write_bytes(b'original')
            valid = {'files_sha256': {'ok': checker.digest(root / 'ok')}}
            self.assertEqual(checker.verify_index(root, valid, ['ok']), valid['files_sha256'])
            for index, required in [({'files_sha256': {}}, []), (valid, ['absent']),
                                    ({'files_sha256': {'ok': 'not-a-hash'}}, [])]:
                with self.subTest(index=index), self.assertRaises(ValueError):
                    checker.verify_index(root, index, required)

    def test_configuration_fingerprint_is_canonical_not_file_bytes(self):
        value = {'z': 2, '中文': {'camera': 0}}
        raw = json.dumps(value, ensure_ascii=False, indent=2).encode()
        self.assertNotEqual(checker.canonical_hash(value), checker.hashlib.sha256(raw).hexdigest())
        self.assertEqual(checker.canonical_hash(value), checker.canonical_hash({'中文': {'camera': 0}, 'z': 2}))
        self.assertNotEqual(checker.canonical_hash(value), checker.canonical_hash({'中文': {'camera': 1}, 'z': 2}))

    def test_nonfinite_configuration_fingerprint_rejected(self):
        with self.assertRaises(ValueError):
            checker.canonical_hash({'value': float('nan')})

    def test_changed_file_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'ok').write_bytes(b'original')
            index = {'files_sha256': {'ok': checker.digest(root / 'ok')}}
            (root / 'ok').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                checker.verify_index(root, index)


class SemanticTests(unittest.TestCase):
    def test_nonexecuting_preview(self):
        checker.nonexecuting(preview())

    def test_promoted_or_missing_flags_rejected(self):
        for key in checker.FLAGS:
            for missing in (True, False):
                value = preview()
                if missing:
                    del value[key]
                else:
                    value[key] = True
                with self.subTest(key=key, missing=missing), self.assertRaises(ValueError):
                    checker.nonexecuting(value)

    def test_success_geometry_and_execution_rejected(self):
        for key, value in [('metric_geometry', {}), ('task_success', True), ('phases', [])]:
            result = preview(); result[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                checker.nonexecuting(result)

    def test_full_request_binding(self):
        checker.bind_visual_request(raw_request(), preview())
        changes = {'instruction': '另一条指令', 'instruction_class': 'A', 'fleet': ['Drone1'],
                   'reference_view': {'vehicle_name': 'Drone2', 'camera_name': '0'},
                   'formation_contract': None, 'continuation': 'await_next_instruction',
                   'source': {'type': 'fpv_video', 'frame_index': 1}}
        for key, value in changes.items():
            result = preview(); result['request'][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'binding mismatch'):
                checker.bind_visual_request(raw_request(), result)

    def test_contract_guard_and_graph_reused(self):
        for field, value in [('grounding_verified', True), ('metric_geometry', {}), ('execution_authorized', True)]:
            result = preview(); result['task_contract'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                checker.validate_preview(result)
        result = preview(); result['task_contract']['semantic_steps'][3]['depends_on'] = []
        with self.assertRaises(ValueError):
            checker.validate_preview(result)

    def test_record_id_and_outer_index_required(self):
        with tempfile.TemporaryDirectory() as temp:
            for ident in ('../../escape', 'VI_' + 'a' * 16):
                result = preview(); result['diagnostic_record_id'] = ident
                with self.subTest(ident=ident), self.assertRaises(ValueError):
                    checker.verify_record(Path(temp), result, {})


class WireTests(unittest.TestCase):
    def test_exact_nanosecond_integer_preserved(self):
        wire = b'{"simulation_timestamp_ns":1793295884073337344}'
        self.assertEqual(checker.exact_wire_response(wire, wire)['simulation_timestamp_ns'], 1793295884073337344)
        with self.assertRaisesRegex(ValueError, 'exact wire'):
            checker.exact_wire_response(wire, b'{"simulation_timestamp_ns":1793295884073337300}')

    def test_even_semantically_equivalent_reserialization_rejected(self):
        with self.assertRaises(ValueError):
            checker.exact_wire_response(b'{"a":1}', b'{ "a": 1 }')


class FinalStateTests(unittest.TestCase):
    def test_stable_paused_is_not_zero_velocity_or_flight_readiness(self):
        checker.validate_final_state(paused_state())
        checker.validate_final_state(paused_state(0))

    def test_changed_paused_state_rejected(self):
        for key, value in [('timestamp_ns', 42), ('local_position_ned_m', [0, 0, 10])]:
            result = paused_state(); result['samples'][0]['vehicles']['Drone1'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                checker.validate_final_state(result)

    def test_unpaused_busy_control_or_scene_change_rejected(self):
        for condition in ('unpaused', 'busy', 'controlled', 'scene'):
            result = paused_state()
            if condition == 'unpaused':
                result['samples'][0]['paused'] = False
            elif condition == 'busy':
                result['samples'][0]['health']['any_busy'] = True
            elif condition == 'controlled':
                for vehicles in [result['vehicles'], *(sample['vehicles'] for sample in result['samples'])]:
                    vehicles['Drone1']['api_control'] = True
            else:
                result['samples'][0]['health']['scene']['pid'] = 456
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                checker.validate_final_state(result)

    def test_zero_velocity_promotion_rejected(self):
        result = paused_state(); result['zero_velocity_verified'] = True
        with self.assertRaisesRegex(ValueError, 'silently'):
            checker.validate_final_state(result)

    def test_readiness_or_flight_claim_rejected(self):
        for key in ('flight_readiness_verified', 'flight_submitted_this_stage'):
            result = paused_state(); result[key] = True
            with self.subTest(key=key), self.assertRaises(ValueError):
                checker.validate_final_state(result)

    def test_forged_speed_nonfinite_and_bad_timestamp_rejected(self):
        for key, value in [('speed_m_s', 0), ('speed_m_s', float('nan')),
                           ('linear_velocity_m_s', [0, 0, float('inf')]), ('timestamp_ns', 1.0)]:
            result = paused_state()
            for vehicles in [result['vehicles'], *(sample['vehicles'] for sample in result['samples'])]:
                vehicles['Drone1'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                checker.validate_final_state(result)

    def test_instantaneous_duplicate_not_stability_evidence(self):
        result = paused_state(); result['samples'][1]['recorded_at_utc'] = result['samples'][0]['recorded_at_utc']
        with self.assertRaisesRegex(ValueError, 'interval'):
            checker.validate_final_state(result)


if __name__ == '__main__':
    unittest.main()
