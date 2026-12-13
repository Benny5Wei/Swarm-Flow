"""English picker names, including spaces, retain immutable geometry and identity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from english_landmark_instruction import normalize_landmark_name, landmark_name
from manual_selection import SelectionStore, prepare_ue_request, write_json
from planner import compile_plan, InputError
from selection_contract import build_snapshot, selection_ref, validate_snapshot
from test_manual_selection_contract import selection_fixture, selected_request


class EnglishLandmarkNames(unittest.TestCase):
    def fixture(self, name):
        result, session = selection_fixture()
        result['landmark'].pop('name_zh')
        result['landmark']['name_en'] = name
        return result, session

    def test_names_with_spaces_flow_to_label_and_compile_without_losing_spaces(self):
        for name in ('Blue Mailbox Surface', 'Blue Mailbox Group', 'red  pillar surface 2',
                     "West-side Shop's Window (Panel 2)", '  selected surface region  '):
            with self.subTest(name=name):
                result, session = self.fixture(name)
                evidence = copy.deepcopy(result)
                snapshot = build_snapshot(result, session)
                expected = name.strip(' ')
                self.assertEqual(snapshot['landmark_record']['name_en'], expected)
                self.assertEqual(landmark_name(snapshot['landmark_record']), expected)
                self.assertEqual(snapshot['ue_evidence'], evidence)
                self.assertEqual(result, evidence)
                self.assertIn('the ' + expected + ', then stop.', snapshot['request']['instruction'])
                plan = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
                self.assertEqual(plan['request']['instruction'], snapshot['request']['instruction'])
                self.assertEqual(plan['instruction_resolution']['landmark_name_en'], expected)
                self.assertEqual(plan['instruction_resolution']['goal_world_ned_xy_m'], [-75., 60.])
                self.assertEqual(plan['terminal_contract']['completion_trigger'],
                                 'complete_fleet_centroid_arrived_and_stopped')
                self.assertFalse(plan['terminal_contract']['return_to_spawn'])
                self.assertFalse(plan['execution_ready'])
                self.assertEqual([p['kind'] for p in plan['phases']], ['move', 'hover'])
                self.assertTrue(all(p['hold_s'] == 0 for p in plan['phases']))

    def test_name_change_only_changes_label_not_flight(self):
        result, session = self.fixture('Blue Mailbox Surface')
        snapshot = build_snapshot(result, session)
        first = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
        changed = copy.deepcopy(result)
        changed['landmark']['name_en'] = 'West Mailbox Group'
        renamed = build_snapshot(changed, session)
        second = compile_plan(selected_request(renamed), _selection_snapshot=renamed)
        self.assertEqual(first['phases'], second['phases'])
        self.assertEqual(first['terminal_contract'], second['terminal_contract'])
        self.assertEqual(snapshot['landmark_record']['teacher_metadata'], renamed['landmark_record']['teacher_metadata'])
        self.assertNotEqual(snapshot['sha256'], renamed['sha256'])
        req = selected_request(renamed)
        with self.assertRaises(InputError):
            compile_plan(dict(req, instruction=first['request']['instruction']), _selection_snapshot=renamed)
        for suffix in (' Return to spawn.', ' Land.', ' Take off.'):
            with self.assertRaises(InputError):
                compile_plan(dict(req, instruction=req['instruction']+suffix), _selection_snapshot=renamed)

    def test_invalid_names_cannot_hide_commands_or_bypass_english_field(self):
        for name in ('', '   ', '123', 'A'*61, '蓝色邮箱', 'Blue\tMailbox', 'Blue\nMailbox',
                     'Blue Mailbox, then land', 'Blue;stop', 'Blue.Mailbox', '<Mailbox>', None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                result, session = self.fixture(name)
                result['landmark']['name_zh'] = '选中表面区域'  # No fallback from invalid English.
                build_snapshot(result, session)
        self.assertEqual(normalize_landmark_name('A'*60), 'A'*60)

    def test_saved_library_and_reuse_keep_english_name_and_original_snapshot(self):
        result, session = self.fixture('Blue Mailbox Surface')
        snapshot = build_snapshot(result, session)
        with tempfile.TemporaryDirectory() as root:
            store = SelectionStore(root)
            write_json(store.directory(snapshot['id'])/'session.json', {
                'id': snapshot['id'], 'status': 'created', 'created_at': '2026-11-18T00:00:00Z'})
            store.save_snapshot(snapshot)
            path = store.directory(snapshot['id'])/'selection.json'
            before = path.read_bytes()
            self.assertEqual(store.list_saved()[0]['landmark_name'], 'Blue Mailbox Surface')
            restored = store.create({'scene_id': 'citysample', 'source_selection_ref': selection_ref(snapshot), 'reuse': 'all'})
            request = json.loads(prepare_ue_request(store, restored).read_text())
            self.assertEqual(request['initial_selection']['landmark']['name_en'], 'Blue Mailbox Surface')
            self.assertEqual(request['initial_selection'], result)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(validate_snapshot(store.load_snapshot(selection_ref(snapshot))), snapshot)

    def test_ue_source_uses_english_default_field_and_does_not_reject_spaces(self):
        source = (Path(__file__).resolve().parents[2] /
                  'ue/ManualSceneSelection/Source/ManualSceneSelection/Private/ManualSceneSelection.cpp').read_text()
        self.assertIn('Name = TEXT("selected surface region")', source)
        self.assertIn('SetStringField(TEXT("name_en")', source)
        self.assertIn("C == ' '", source)
        self.assertNotIn('FChar::IsWhitespace(C)', source)
        self.assertIn('!Active || Finished || HasTextFocus()', source)


if __name__ == '__main__':
    unittest.main()
