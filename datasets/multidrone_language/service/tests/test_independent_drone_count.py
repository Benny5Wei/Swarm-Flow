"""Fleet count is independent configuration; these checks never start a simulator."""
import copy
import re
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner import compile_plan, InputError
from test_junction_targets import ROWS, request, arrival_request
from test_landmark_maneuvers import request as maneuver_request
from test_single_target_phase import task as phase_request


def without_count(raw, noun=False):
    result = copy.deepcopy(raw)
    result['instruction'] = re.sub(r'^\d+架无人机', '无人机' if noun else '', raw['instruction'])
    return result


class IndependentDroneCountTests(unittest.TestCase):
    def assert_equivalent(self, legacy, noun=False):
        raw = without_count(legacy, noun)
        original = copy.deepcopy(raw)
        plan = compile_plan(raw)
        old_plan = compile_plan(legacy)
        self.assertEqual(raw, original)
        self.assertEqual(plan['request']['instruction'], raw['instruction'])
        self.assertEqual(plan['request']['drone_count'], raw['drone_count'])
        self.assertEqual(plan['phases'], old_plan['phases'])
        resolution = plan['instruction_resolution']
        self.assertEqual(resolution['original_instruction'], raw['instruction'])
        self.assertEqual(resolution['drone_count'], raw['drone_count'])
        self.assertNotRegex(resolution['numeric_instruction'], r'\d+架')
        for phase in plan['phases']:
            self.assertEqual(len(phase['targets']), raw['drone_count'])
        return plan

    def test_junction_roundtrips_use_configured_fleet_without_count_words(self):
        for row in ROWS:
            for count in (1, 3, 4, 5, 6):
                for noun in (False, True):
                    with self.subTest(target=row['name_zh'], count=count, noun=noun):
                        self.assert_equivalent(request(row, count), noun)

    def test_junction_arrival_end_uses_configured_fleet(self):
        for row in ROWS:
            for count in (3, 4, 5, 6):
                with self.subTest(target=row['name_zh'], count=count):
                    plan = self.assert_equivalent(arrival_request(row, count))
                    self.assertEqual(plan['terminal_contract']['terminal_mode'], 'arrive_hold')
                    self.assertFalse(plan['instruction_resolution']['return_to_spawn'])

    def test_same_semantic_label_drives_different_selected_counts(self):
        small = self.assert_equivalent(request(ROWS[0], 3))
        large = self.assert_equivalent(request(ROWS[0], 6))
        self.assertEqual(small['request']['instruction'], large['request']['instruction'])
        self.assertNotEqual(small['instruction_resolution']['resolution_sha256'],
                            large['instruction_resolution']['resolution_sha256'])

    def test_numeric_commands_accept_independent_counts_one_to_ten(self):
        for count in range(1, 11):
            for category in ('F', 'A'):
                raw = request(ROWS[0], count)
                raw['instruction_class'] = category
                raw['instruction'] = ('一字编队' if category == 'F' else '') + '起飞4米，向前飞行3米，悬停1秒，然后落地。'
                with self.subTest(count=count, category=category):
                    plan = compile_plan(raw)
                    self.assertEqual(plan['request']['instruction'], raw['instruction'])
                    for phase in plan['phases']:
                        self.assertEqual(len(phase['targets']), count)

    def test_registered_old_maneuvers_also_accept_count_free_labels(self):
        for kind in ('bypass', 'near_land'):
            with self.subTest(kind=kind):
                self.assert_equivalent(maneuver_request(4, '纵队', '长椅', kind))
        for kind in ('arrival_end', 'bypass_end', 'near_land'):
            with self.subTest(kind=kind):
                legacy = phase_request(kind, '长椅', 4, '纵队')
                # Existing geometry refusals must stay refusals, not become flight plans.
                try:
                    compile_plan(legacy)
                except InputError as error:
                    with self.assertRaisesRegex(InputError, re.escape(str(error))):
                        compile_plan(without_count(legacy))
                else:
                    self.assert_equivalent(legacy)

    def test_legacy_explicit_count_conflicts_are_still_rejected(self):
        for prefix in ('3架', '三架'):
            raw = request(ROWS[0], 4)
            raw['instruction'] = raw['instruction'].replace('4架', prefix)
            with self.subTest(prefix=prefix), self.assertRaises(InputError):
                compile_plan(raw)

    def test_unsupported_landmark_fleet_sizes_remain_rejected(self):
        for count in (2, 7, 10):
            with self.subTest(count=count), self.assertRaises(InputError):
                compile_plan(without_count(request(ROWS[0], count)))

    def test_no_implicit_single_vehicle_fallback(self):
        raw = without_count(request(ROWS[0], 3))
        raw['instruction_class'] = 'A'
        raw['instruction'] = raw['instruction'].replace('一字编队', '')
        with self.assertRaises(InputError):
            compile_plan(raw)

    def test_spawn_registration_and_safety_gates_remain_enforced(self):
        raw = without_count(request(ROWS[0]))
        raw['spawn_positions_ned_m'][0]['x'] += 1
        with self.assertRaises(InputError):
            compile_plan(raw)
        raw = without_count(request(ROWS[0]))
        raw['safety_confirmed'] = False
        with self.assertRaises(InputError):
            compile_plan(raw)

    def test_unknown_actions_are_not_discarded(self):
        raw = without_count(request(ROWS[0]))
        raw['instruction'] = raw['instruction'].replace('悬停3秒', '绕目标一圈，悬停3秒')
        with self.assertRaises(InputError):
            compile_plan(raw)

    def test_invalid_configuration_count_is_not_inferred(self):
        for value in (None, True, 0, 3.5, 11):
            raw = without_count(request(ROWS[0]))
            raw['drone_count'] = value
            with self.subTest(count=value), self.assertRaises(InputError):
                compile_plan(raw)


if __name__ == '__main__':
    unittest.main()
