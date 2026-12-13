"""Language-only regressions: synthetic fixtures, not simulator flight evidence."""
import copy
import tempfile
import unittest

from english_landmark_instruction import arrival_instruction, internal_instruction, LANDMARK_NAMES
from manual_selection import SelectionStore, write_json
from map_landmark_instruction import load_catalog
from planner import compile_plan, InputError
from selection_contract import build_snapshot, capture_request, digest, selection_ref, validate_snapshot
import test_airborne_landmark as airborne_tests
from test_manual_selection_contract import selection_fixture, selected_request
from test_selection_library import refresh_slots


class EnglishLandmarkInstruction(unittest.TestCase):
    def snapshot(self, formation='triangle', count=3, existing=False):
        result, session = selection_fixture(existing=existing)
        session.update(formation=formation, drone_count=count)
        result['spawn'].update(formation=formation, drone_count=count)
        refresh_slots(result)
        return build_snapshot(result, session)

    def assert_same_execution(self, english, chinese):
        self.assertEqual(english['phases'], chinese['phases'])
        self.assertEqual(english['terminal_contract'], chinese['terminal_contract'])
        for key in ('landmark_id', 'goal_world_ned_xy_m', 'automatic_altitude',
                    'formation_motion_policy', 'arrival_contract', 'semantic_arrival'):
            self.assertEqual(english['instruction_resolution'][key], chinese['instruction_resolution'][key])
        self.assertEqual(english['terminal_contract']['completion_trigger'],
                         'complete_fleet_centroid_arrived_and_stopped')
        self.assertFalse(english['terminal_contract']['return_to_spawn'])
        self.assertEqual([p['kind'] for p in english['phases']], ['move', 'hover'])
        self.assertTrue(all(p['hold_s'] == 0 for p in english['phases']))
        self.assertFalse(english['execution_ready'])  # No bypass of live geometry gates.

    def test_exact_requested_label_and_all_selected_formations(self):
        for formation, zh in (('triangle', '三角'), ('v', 'V形'), ('circle', '圆形')):
            for count in ((3,) if formation == 'triangle' else (3, 4, 5)):
                with self.subTest(formation=formation, count=count):
                    snapshot = self.snapshot(formation, count)
                    req = selected_request(snapshot)
                    self.assertTrue(req['instruction'].isascii())
                    if formation == 'triangle':
                        self.assertEqual(req['instruction'], 'Fly in a triangular formation to the position '
                                         'in front of the selected surface region, then stop.')
                    english = compile_plan(req, _selection_snapshot=snapshot)
                    chinese = compile_plan(dict(req, instruction=f'{zh}编队，飞到手选广告牌可见区域前方，停止。'),
                                           _selection_snapshot=snapshot)
                    self.assert_same_execution(english, chinese)
                    self.assertEqual(english['request']['instruction'], req['instruction'])
                    self.assertEqual(english['instruction_resolution']['original_instruction'], req['instruction'])

    def test_registered_target_with_and_without_selection(self):
        snapshot = self.snapshot(existing=True)
        self.assertIn('circular tree planter in the plaza', snapshot['request']['instruction'])
        compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
        original = airborne_tests.airborne_request(airborne_tests.AirborneLandmark().request())
        record = next(r for r in load_catalog()['landmarks'] if r['landmark_id'] == 'citysample.junction_v1.tree_planter')
        english = compile_plan(dict(original, instruction=arrival_instruction('triangle', record)))
        self.assert_same_execution(english, compile_plan(original))

    def test_catalog_english_names_are_unique_and_exact(self):
        records = load_catalog()['landmarks']
        self.assertEqual({r['landmark_id'] for r in records}, set(LANDMARK_NAMES))
        self.assertEqual(len(LANDMARK_NAMES), len(set(n.casefold() for n in LANDMARK_NAMES.values())))
        for record in records:
            self.assertEqual(internal_instruction(arrival_instruction('triangle', record), records),
                             f'三角编队，飞到{record["name_zh"]}前方，停止。')

    def test_no_extra_actions_wrong_target_or_formation_are_swallowed(self):
        snapshot = self.snapshot()
        req = selected_request(snapshot)
        text = req['instruction']
        invalid = [text + ' Return to spawn.', text + ' Land.', text + ' Take a photo.',
                   text.replace('stop.', 'land.'), text.replace('stop.', 'hover for 3 seconds.'),
                   text.replace('selected surface region', 'unknown surface region'),
                   text.replace('triangular', 'V-shaped'), text.replace('Fly in a', 'Take off and fly in a'),
                   text.replace('Fly in a', 'Fly 3 drones in a'), text.replace(', then stop.', ''),
                   text.replace('stop.', 'stop and return to spawn.')]
        for instruction in invalid:
            with self.subTest(instruction=instruction), self.assertRaises(InputError):
                compile_plan(dict(req, instruction=instruction), _selection_snapshot=snapshot)
        without_selection = airborne_tests.airborne_request(airborne_tests.AirborneLandmark().request())
        with self.assertRaises(InputError):
            compile_plan(dict(without_selection, instruction=text))

    def test_case_and_optional_period_preserve_original_label(self):
        snapshot = self.snapshot()
        req = selected_request(snapshot)
        for text in (req['instruction'].upper(), req['instruction'].rstrip('.')):
            plan = compile_plan(dict(req, instruction=text), _selection_snapshot=snapshot)
            self.assertEqual(plan['request']['instruction'], text)

    def test_old_frozen_snapshot_is_not_rewritten_when_loaded_in_english(self):
        snapshot = self.snapshot()
        snapshot['request']['instruction'] = '三角编队，飞到手选广告牌可见区域前方，停止。'
        snapshot.pop('sha256')
        snapshot['sha256'] = digest(snapshot)
        before = copy.deepcopy(snapshot)
        validate_snapshot(snapshot)
        old = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
        request = dict(capture_request(snapshot), safety_confirmed=True, selection_ref=selection_ref(snapshot))
        self.assert_same_execution(compile_plan(request, _selection_snapshot=snapshot), old)
        self.assertEqual(snapshot, before)
        with tempfile.TemporaryDirectory() as root:
            store = SelectionStore(root)
            write_json(store.directory(snapshot['id'])/'session.json', {
                'id': snapshot['id'], 'status': 'created', 'created_at': '2026-11-18T00:00:00Z'})
            store.save_snapshot(snapshot)
            path = store.directory(snapshot['id'])/'selection.json'
            frozen_bytes = path.read_bytes()
            saved = store.saved(snapshot['id'])
            self.assertEqual(saved['request']['instruction'], request['instruction'])
            self.assertEqual(saved['original_instruction'], before['request']['instruction'])
            self.assertEqual(saved['selection_ref'], selection_ref(before))
            self.assertEqual(store.list_saved()[0]['instruction'], request['instruction'])
            self.assertEqual(store.load_snapshot(saved['selection_ref']), before)
            self.assertEqual(path.read_bytes(), frozen_bytes)


if __name__ == '__main__':
    unittest.main()
