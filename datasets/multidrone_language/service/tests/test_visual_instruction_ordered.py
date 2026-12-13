"""Synthetic ordered-protocol/security tests, NOT real RGB/model capability evidence."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_visual_instruction import request, proposal, observation, FixtureBackend
from visual_instruction import decompose, parse_proposal, InstructionError
from visual_instruction_stages import combine_steps, validate_language, CompositionBlocked
from visual_task_contract import ORDERED_SCHEMA, VisualContractError, validate_task_contract


def ordered_case(mode='F', count=2):
    r = request(mode)
    first = proposal(mode)
    clauses = ['编队绕过左侧房屋，然后' if mode == 'F' else '绕过左侧房屋，然后',
               '观察车辆' if count == 2 else '观察车辆，随后', '靠近右侧树木'][:count]
    steps = []
    for index, source in enumerate(clauses, start=1):
        p = copy.deepcopy(first)
        if index == 2:
            p['intent'].update(action='observe', target_phrase='车辆', target_category='car',
                               target_relation='none', relation_frame='unspecified')
            p['candidates'][0].update(bbox_xyxy=[.5, .5, .8, .9], description='synthetic car, not model evidence')
        if index == 3:
            p['intent'].update(action='approach', target_phrase='右侧树木', target_category='tree',
                               target_relation='right')
            p['candidates'][0].update(bbox_xyxy=[.8, .1, .95, .5], description='synthetic tree, not model evidence')
        steps.append({'index': index, 'source_text': source, **p})
    r['instruction'] = ''.join(clauses)
    return r, combine_steps(steps)


def language_steps(p):
    return [{'source_text': s['source_text'], **{k: s['intent'][k] for k in
             ('action', 'target_phrase', 'target_category', 'target_relation', 'formation_requirement')}}
            for s in p['steps']]


class OrderedTests(unittest.TestCase):
    def run_case(self, r=None, p=None):
        if r is None:
            r, p = ordered_case()
        return decompose(r, observation(), FixtureBackend(p))

    def test_two_independent_targets_and_no_route_side_invention(self):
        out = self.run_case()
        self.assertEqual(out['status'], 'decomposed_preview', out['issues'])
        c = out['task_contract']
        self.assertEqual(c['schema'], ORDERED_SCHEMA)
        steps = c['instruction_steps']
        self.assertEqual([s['intent']['action'] for s in steps], ['bypass', 'observe'])
        self.assertEqual([s['target']['observation_id'] for s in steps], ['c1', 'c1'])
        self.assertNotEqual(steps[0]['target']['bbox_xyxy'], steps[1]['target']['bbox_xyxy'])
        self.assertEqual(steps[0]['intent']['route_side'], 'unspecified')
        self.assertEqual(c['target'], steps[0]['target'])
        self.assertEqual(out['graph']['instruction_steps'][1]['target_binding']['bbox_xyxy'], steps[1]['target']['bbox_xyxy'])
        self.assertEqual(len(out['graph']['nodes']), 11)
        self.assertEqual(len(c['semantic_steps']), 11)
        self.assertEqual(out['graph']['nodes'][5]['depends_on'], ['step_1_verify_completion'])
        self.assertEqual(c['semantic_steps'][-1]['depends_on'], ['step_2_verify_completion'])
        self.assertEqual([s['id'] for s in c['semantic_steps'] if s['kind'] == 'continuation'], ['continue'])
        self.assertFalse(out['execution_authorized'])
        self.assertIsNone(c['metric_geometry'])
        self.assertEqual(validate_task_contract(c), c)

    def test_three_steps(self):
        r, p = ordered_case(count=3)
        out = self.run_case(r, p)
        self.assertEqual(out['status'], 'decomposed_preview', out['issues'])
        self.assertEqual(len(out['graph']['nodes']), 16)
        self.assertEqual(out['graph']['nodes'][-1]['depends_on'], ['step_3_verify_completion'])

    def test_single_ordered_still_has_six_nodes(self):
        r, p = request(), proposal()
        p = combine_steps([{'index': 1, 'source_text': r['instruction'], **p}])
        out = self.run_case(r, p)
        self.assertEqual(out['status'], 'decomposed_preview')
        self.assertEqual(len(out['graph']['nodes']), 6)
        self.assertEqual(out['graph']['nodes'][0]['id'], 'confirm_target')

    def test_second_step_blocks_entire_graph(self):
        for kind, expected in [('ambiguous', 'needs_clarification'), ('not_visible', 'target_not_visible'),
                               ('unsupported', 'unsupported'), ('relation', 'needs_clarification'),
                               ('deformation', 'unsupported')]:
            r, p = ordered_case()
            s = p['steps'][1]
            if kind in ('ambiguous', 'not_visible', 'unsupported'):
                s.update(status=kind, candidates=[], selected_candidate_id=None, ambiguities=['synthetic blocker'])
            if kind == 'unsupported':
                s['intent']['action'] = 'unsupported'
                s['source_text'] = '修理车辆'
                r['instruction'] = ''.join(v['source_text'] for v in p['steps'])
            if kind == 'relation':
                s['intent'].update(target_relation='left', relation_frame='unspecified')
            if kind == 'deformation':
                s['intent']['formation_requirement'] = 'change_requested'
            p = combine_steps(p['steps'])
            out = self.run_case(r, p)
            with self.subTest(kind=kind):
                self.assertEqual(out['status'], expected, out['issues'])
                self.assertIsNone(out['graph'])
                self.assertEqual(out['step_results'][0]['status'], 'decomposed_preview')
                self.assertEqual(out['step_results'][1]['status'], expected)
                self.assertTrue(any('第 2 步' in issue for issue in out['issues']))
                self.assertFalse(out['task_contract']['execution_authorized'])

    def test_second_A_step_cannot_introduce_F_constraint(self):
        r, p = ordered_case('A')
        p['steps'][1]['intent']['formation_requirement'] = 'maintain_current'
        out = self.run_case(r, combine_steps(p['steps']))
        self.assertEqual(out['status'], 'contract_conflict')
        self.assertIsNone(out['graph'])
        self.assertIsNone(out['task_contract']['formation_contract'])

    def test_invalid_partition_indices_targets_and_root_mirrors(self):
        mutations = [lambda p: p['steps'][1].update(source_text='车辆'),
                     lambda p: p['steps'].reverse(),
                     lambda p: p['steps'][1].update(index=True),
                     lambda p: p['steps'][1]['intent'].update(target_phrase='左侧房屋'),
                     lambda p: p['steps'][1]['candidates'][0].update(vehicle_name='Drone2'),
                     lambda p: p['steps'][1].update(source_text=None),
                     lambda p: p['steps'].append(copy.deepcopy(p['steps'][1])),
                     lambda p: p.update(ambiguities=['lost later blocker']),
                     lambda p: p.update(intent={**p['intent'], 'target_category': 'wrong'})]
        for mutation in mutations:
            r, p = ordered_case()
            mutation(p)
            with self.subTest(mutation=mutation):
                self.assertEqual(self.run_case(r, p)['status'], 'invalid_model_output')

    def test_cross_step_route_evidence_cannot_be_borrowed(self):
        r, p = ordered_case()
        p['steps'][0]['intent'].update(route_side='right', route_phrase='右侧', route_frame='reference_heading')
        p['steps'][1]['source_text'] = '观察右侧车辆'
        p['steps'][1]['intent'].update(target_phrase='右侧车辆', target_relation='right', relation_frame='reference_image')
        r['instruction'] = ''.join(s['source_text'] for s in p['steps'])
        self.assertEqual(self.run_case(r, combine_steps(p['steps']))['status'], 'invalid_model_output')

    def test_legacy_response_must_not_swallow_later_action(self):
        for instruction in ('编队绕过左侧房屋，然后观察车辆', '编队绕过左侧房屋后绕过车辆',
                            '编队绕过左侧房屋然后降落'):
            r = request(); r['instruction'] = instruction
            self.assertEqual(self.run_case(r, proposal())['status'], 'invalid_model_output')

    def test_conditional_negated_parallel_and_over_limit_blocked(self):
        r, p = ordered_case()
        for composition in ('conditional', 'negated', 'parallel', 'over_limit', 'unsupported'):
            with self.subTest(composition=composition), self.assertRaises(CompositionBlocked):
                validate_language({'composition': composition, 'steps': language_steps(p)}, r['instruction'])
        for prefix in ('不要', '如果有空间就', '同时', '一旦有空间就', '当安全时'):
            r, p = ordered_case()
            p['steps'][0]['source_text'] = prefix + p['steps'][0]['source_text']
            r['instruction'] = ''.join(s['source_text'] for s in p['steps'])
            out = self.run_case(r, combine_steps(p['steps']))
            self.assertEqual(out['status'], 'unsupported', out['issues'])
            self.assertIsNone(out['graph'])

    def test_language_types_and_long_source_limit(self):
        r, p = ordered_case()
        for bad in (None, [], 5, ''):
            steps = language_steps(p); steps[1]['source_text'] = bad
            with self.subTest(bad=bad), self.assertRaises(InstructionError):
                validate_language({'composition': 'sequential', 'steps': steps}, r['instruction'])
        r = request(); r['instruction'] = '请' * 250 + r['instruction']
        self.assertEqual(self.run_case(r, proposal())['status'], 'decomposed_preview')
        r, p = request(), proposal()
        phrase = '左侧' + '高' * 125 + '房屋'
        r['instruction'] = '编队绕过' + phrase
        p['intent']['target_phrase'] = phrase
        out = self.run_case(r, combine_steps([{'index': 1, 'source_text': r['instruction'], **p}]))
        self.assertEqual(out['status'], 'decomposed_preview')

    def test_runtime_protocol_errors_are_not_hidden_by_valid_text(self):
        for blocked, expected in [(True, 'unsupported'), (False, 'invalid_model_output')]:
            backend = FixtureBackend()
            with patch.object(backend, 'infer', return_value={'text': json.dumps(proposal()), 'identity': {
                'backend': 'synthetic_test_fixture', 'runtime': {'blocked_composition': blocked,
                    'protocol_error': 'synthetic stage error', 'stages': [{'raw_output': 'retained'}]}}}):
                out = decompose(request(), observation(), backend)
            self.assertEqual(out['status'], expected)
            self.assertEqual(out['issues'], ['synthetic stage error'])
            self.assertIsNone(out['graph'])
            self.assertEqual(out['model']['runtime']['stages'][0]['raw_output'], 'retained')

    def test_contract_tampering_and_nested_privilege_are_rejected(self):
        mutations = [lambda c: c['instruction_steps'][1].update(index=1),
                     lambda c: c['instruction_steps'][1].update(source_text='观察房屋'),
                     lambda c: c['instruction_steps'][1].update(status='target_not_visible'),
                     lambda c: c['instruction_steps'][1]['target'].update(independently_verified=True),
                     lambda c: c['instruction_steps'][1]['target'].update(bbox_xyxy=[0, 0, 1, True]),
                     lambda c: c['instruction_steps'][1]['intent'].update(target_phrase='左侧房屋'),
                     lambda c: c['semantic_steps'][5].update(depends_on=[]),
                     lambda c: c['semantic_steps'][5].update(extra={'execution_authorized': True}),
                     lambda c: c.update(target=copy.deepcopy(c['instruction_steps'][1]['target']))]
        c = self.run_case()['task_contract']
        for mutation in mutations:
            altered = copy.deepcopy(c); mutation(altered)
            with self.subTest(mutation=mutation), self.assertRaises(VisualContractError):
                validate_task_contract(altered)

    def test_acceptance_runner_accepts_and_validates_ordered_graph_topology(self):
        import importlib.util
        from pathlib import Path
        runner_path = Path(__file__).resolve().parents[2] / 'tools/run_visual_semantic_acceptance.py'
        spec = importlib.util.spec_from_file_location('visual_acceptance_runner', runner_path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        r, p = ordered_case('A', 3)
        result = self.run_case(r, p)
        contract = result['task_contract']
        self.assertEqual(contract['schema'], 'rgb-visual-semantic-task-contract-v2')
        self.assertEqual(len(contract['semantic_steps']), 16)
        self.assertTrue(runner.semantic_graph_is_blocked(contract))
        case = {'request': r, 'expected': {
            'status': result['status'],
            'intent': {key: result['proposal']['steps'][0]['intent'][key]
                       for key in ('action', 'target_relation', 'route_side')},
            'steps': [{'source_text': step['source_text'], 'intent': step['intent']}
                      for step in result['proposal']['steps']],
        }}
        checks = runner.checks_for(result, case)
        self.assertTrue(checks['blocked_semantic_graph'])
        self.assertTrue(checks['contract_integrity'])
        self.assertTrue(checks['ordered_step_semantics'])
        self.assertTrue(checks['step_3_intent'])
        one_step = self.run_case()
        self.assertTrue(runner.semantic_graph_is_blocked(one_step['task_contract']))
        altered = copy.deepcopy(contract)
        altered['semantic_steps'][5]['depends_on'] = []
        self.assertFalse(runner.semantic_graph_is_blocked(altered))
        altered = copy.deepcopy(contract)
        altered['semantic_steps'][5]['control_output'] = True
        self.assertFalse(runner.semantic_graph_is_blocked(altered))

    def test_multitarget_sequence_stops_before_reading_future_frames(self):
        from visual_instruction_sequence import sequence_preview
        from test_visual_instruction_sequence import observations
        r, p = ordered_case('A')
        raw = {'episode_id': 'UI_0123456789abcdef', 'request': r, 'frame_indices': [0, 5]}
        def stream():
            yield observations()[0]
            self.fail('must not read another frame for an unsupported multi-target tracker')
        out = sequence_preview(raw, stream(), FixtureBackend(p))
        self.assertEqual(out['status'], 'seed_blocked')
        self.assertEqual(out['stop_reason'], 'ordered_multi_target_tracking_not_supported')
        self.assertEqual(out['processed_frame_indices'], [0])
        self.assertEqual(out['steps'], [])


if __name__ == '__main__':
    unittest.main()
