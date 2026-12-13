"""Contract shape/security tests; these are not visual-model accuracy evidence."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visual_task_contract import (SCHEMA, VisualContractError,
                                  build_task_contract, validate_task_contract)


def request(instruction_class='F', with_formation=True):
    formation = {
        'frame': 'mission_yaw_at_instruction',
        'mission_yaw_rad': 0,
        'offsets_m': {
            'Drone1': [0, -3, 0],
            'Drone2': [0, 0, 0],
            'Drone3': [0, 3, 0],
        },
        'max_error_m': .2,
        'scope': 'entire_maneuver',
        'deformation': 'forbidden',
    }
    return {
        'schema': 'rgb-grounded-instruction-request-v1',
        'instruction': '编队从右侧绕过左侧房屋' if instruction_class == 'F' else '从右侧绕过左侧房屋',
        'instruction_class': instruction_class,
        'fleet': ['Drone1', 'Drone2', 'Drone3'],
        'reference_view': {'vehicle_name': 'Drone1', 'camera_name': '0'},
        'formation_contract': formation if instruction_class == 'F' and with_formation else None,
        'continuation': 'hold_after_clearance',
        'source': {'type': 'fpv_video', 'frame_index': 0},
    }


def proposal(instruction_class='F'):
    return {
        'status': 'grounded',
        'intent': {
            'action': 'bypass',
            'target_phrase': '左侧房屋',
            'target_category': 'building',
            'target_relation': 'left',
            'relation_frame': 'reference_image',
            'route_side': 'right',
            'route_phrase': '右侧',
            'route_frame': 'reference_heading',
            'formation_requirement': 'maintain_current' if instruction_class == 'F' else 'unconstrained',
        },
        'candidates': [{
            'id': 'c1',
            'vehicle_name': 'Drone1',
            'bbox_xyxy': [.1, .1, .5, .8],
            'description': 'synthetic contract fixture',
            'matches_target': True,
        }],
        'selected_candidate_id': 'c1',
        'ambiguities': [],
    }


def result(instruction_class='F', with_formation=True, status='decomposed_preview', use_proposal=True):
    value = {
        'request': request(instruction_class, with_formation),
        'status': status,
        'proposal': proposal(instruction_class) if use_proposal else None,
    }
    if use_proposal and status == 'decomposed_preview':
        value['graph'] = {
            'target_binding': {
                'id': 'c1',
                'vehicle_name': 'Drone1',
                'bbox_xyxy': [.1, .1, .5, .8],
                'description': 'synthetic contract fixture',
                'identity_scope': 'single_observation_only',
                'independently_verified': False,
            },
        }
    return value


class VisualTaskContractTests(unittest.TestCase):
    def test_explicit_target_fields_and_separate_route_side(self):
        contract = build_task_contract(result())
        self.assertEqual(contract['schema'], SCHEMA)
        self.assertEqual(contract['target_phrase'], '左侧房屋')
        self.assertEqual(contract['target_category'], 'building')
        self.assertEqual(contract['target_relation'], 'left')
        self.assertEqual(contract['route_side'], 'right')
        self.assertEqual(contract['route_phrase'], '右侧')
        self.assertEqual(contract['target']['vehicle_name'], 'Drone1')
        self.assertFalse(contract['execution_authorized'])
        self.assertFalse(contract['grounding_verified'])
        self.assertFalse(contract['feasibility_verified'])
        self.assertIsNone(contract['task_success'])
        self.assertFalse(contract['research_accepted'])
        self.assertTrue(all(step['state'] == 'blocked_pending_evidence'
                            for step in contract['semantic_steps']))

    def test_target_relation_does_not_invent_route_direction(self):
        value = result()
        value['proposal']['intent']['route_side'] = 'unspecified'
        value['proposal']['intent']['route_phrase'] = None
        value['proposal']['intent']['route_frame'] = 'unspecified'
        contract = build_task_contract(value)
        self.assertEqual(contract['target_relation'], 'left')
        self.assertEqual(contract['route_side'], 'unspecified')
        self.assertIsNone(contract['route_phrase'])

    def test_model_error_still_has_contract_with_nullable_target(self):
        contract = build_task_contract(result(status='model_unavailable', use_proposal=False))
        self.assertIsNone(contract['target_phrase'])
        self.assertIsNone(contract['target_category'])
        self.assertIsNone(contract['target'])
        self.assertEqual(contract['contract_status'], 'blocked_contract_or_model')
        self.assertFalse(contract['execution_authorized'])

    def test_A_contract_has_no_formation_slots(self):
        contract = build_task_contract(result('A', with_formation=False))
        self.assertEqual(contract['formation_status'], 'not_applicable')
        self.assertIsNone(contract['formation_contract'])
        self.assertNotIn('FORMATION', contract['failure_conditions'])

    def test_missing_F_contract_remains_blocked(self):
        contract = build_task_contract(result('F', with_formation=False))
        self.assertEqual(contract['formation_status'], 'missing')
        self.assertIn('formation_contract_complete', contract['blocked_predicates'])
        self.assertFalse(contract['execution_authorized'])

    def test_action_steps_retain_target_route_and_continuation(self):
        contract=build_task_contract(result())
        action=next(s for s in contract['semantic_steps'] if s['id']=='perform_visual_action')
        self.assertIn('左侧房屋',action['description'])
        self.assertIn('从右侧',action['description'])
        self.assertIn('保持已声明具名编队',action['description'])
        self.assertEqual(action['completion_predicates'],['all_vehicles_passed_target_then_clear'])
        self.assertIn('current_formation_snapshot_match',contract['blocked_predicates'])
        value=result();value['formation_verification']={'snapshot_matches':True}
        self.assertNotIn('current_formation_snapshot_match',build_task_contract(value)['blocked_predicates'])
        self.assertIn('formation_compliance_entire_maneuver_verified',build_task_contract(value)['blocked_predicates'])

    def test_validator_rejects_missing_target_field(self):
        contract = build_task_contract(result())
        del contract['target_category']
        with self.assertRaises(VisualContractError):
            validate_task_contract(contract)

    def test_validator_rejects_execution_and_executable_fields(self):
        contract = build_task_contract(result())
        unsafe = copy.deepcopy(contract)
        unsafe['semantic_steps'][0]['state'] = 'ready'
        with self.assertRaises(VisualContractError):
            validate_task_contract(unsafe)

        unsafe = copy.deepcopy(contract)
        unsafe['waypoints'] = []
        with self.assertRaises(VisualContractError):
            validate_task_contract(unsafe)

        unsafe = copy.deepcopy(contract)
        unsafe['execution_authorized'] = True
        with self.assertRaises(VisualContractError):
            validate_task_contract(unsafe)


if __name__ == '__main__':
    unittest.main()
