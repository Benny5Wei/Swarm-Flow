"""Saved options persist independently of the live picker and never collect."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from airborne_start import normalize_initial
from manual_selection import prepare_ue_request, selection_launch_request, write_json
from server import App, Conflict
from test_manual_selection_contract import hit, selection_fixture


def refresh_slots(result):
    """Synthetic geometry for offline tests only; never real flight evidence."""
    spawn = result['spawn']
    center = spawn['center_world_ned_m']
    _, slots = normalize_initial({'mode':'airborne_formation',
        'formation':spawn['formation'], 'center_world_ned_m':center,
        'heading_degrees':spawn['heading_degrees']}, spawn['drone_count'])
    destination = result['preflight']['approach_preview_center_world_ned_m']
    for key, target in (('spawn_slots', center), ('approach_slots', destination)):
        rows = []
        for slot in slots:
            point = [slot[k]-center[i]+target[i] for i,k in enumerate(('x','y','z'))]
            rows.append({'vehicle_name':slot['vehicle_name'], 'pass':True,
                'blocking_overlap':False, 'surface_clearance_m':6.-point[2],
                'envelope_radius_m':.6, 'position_world_ned_m':point,
                'support_hit':hit([point[0],point[1],6.])})
        result['preflight'][key] = rows


class SelectionLibrary(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        swarm = MagicMock()
        swarm.busy.return_value = False
        swarm.status.return_value = {'busy':False}
        self.app = App(self.root, swarm=swarm)
        self.app.scenes = MagicMock()
        self.app.scenes.status.return_value = {'status':'ready', 'scene_id':'citysample'}
        self.collector_patch = patch('server.Collector', side_effect=AssertionError('must not collect'))
        self.collector = self.collector_patch.start()
        self.addCleanup(self.collector_patch.stop)

    def start(self, raw=None):
        with patch('server.Path.is_file', return_value=True), patch('selection_plugin.verify_plugin', return_value={}):
            session = self.app.start_selection(raw or {'scene_id':'citysample'}, 'operator')
        self.app.job.join(2)
        self.assertFalse(self.app.job.is_alive())
        return session['id']

    def ready(self):
        ident = self.start()
        result,_ = selection_fixture()
        result['session_id'] = ident
        self.write(result)
        return result

    def write(self, result):
        write_json(self.app.selections.directory(result['session_id'])/'ue-result.json', result)

    def save(self, result):
        self.write(result)
        return self.app.save_selection(result['session_id'], {'revision':result['revision']})

    def test_save_keeps_picker_and_frozen_child_loads_without_collection(self):
        result = self.ready()
        saved = self.save(result)
        child = saved['saved']
        self.assertEqual(saved['session']['status'], 'ready')
        self.assertEqual(self.app.selection_active, result['session_id'])
        self.assertTrue(self.app.busy())
        self.assertNotEqual(child['id'], result['session_id'])
        self.app.scenes.stop.assert_not_called()
        self.collector.assert_not_called()
        self.assertEqual(list((self.root/'staging').iterdir()), [])
        snapshot = self.app.selections.load_snapshot(child['selection_ref'])
        self.assertEqual(snapshot['ue_evidence'], result)
        self.assertEqual(snapshot['source_session_id'], result['session_id'])
        self.assertFalse(child['flight_verified'])
        self.assertFalse(child['request']['safety_confirmed'])
        plan = self.app.compile(dict(child['request'], safety_confirmed=True))
        self.assertEqual(plan['selection_snapshot'], snapshot)
        self.assertEqual(plan['request']['drone_count'], 3)

    def test_same_revision_is_idempotent_even_after_picker_closed(self):
        result = self.ready()
        first = self.save(result)
        second = self.save(result)
        self.assertEqual(first, second)
        self.app.cancel_selection(result['session_id'])
        again = self.app.save_selection(result['session_id'], {'revision':result['revision']})
        self.assertEqual(first['saved'], again['saved'])
        self.assertEqual(again['session']['status'], 'cancelled')
        self.assertEqual(len(self.app.selections.list_saved()), 1)

    def test_atomic_templates_only_reuse_the_frozen_spawn(self):
        result = self.ready()
        ref = self.save(result)['saved']['selection_ref']
        row, = self.app.selections.list_saved()
        req = dict(self.app.selections.saved(ref['id'])['request'], safety_confirmed=True)
        self.assertTrue(self.app.compile(req)['request']['instruction'].isascii())
        with self.assertRaisesRegex(ValueError,'英文'):
            self.app.compile(dict(req, instruction='三角编队，前往手选广告牌可见区域前方，停止。'))
        spec = {'case_id':'reuse', 'scene_id':row['scene_id'], 'spawn_ref':ref,
                'center_world_ned_m':row['spawn_center_world_ned_m'], 'heading_degrees':row['heading_degrees'],
                'formation':'column','drone_count':5}
        for template, params, kind in [('SFAT-M01-default',{'duration_s':1},'type1'),('SFAT-F01-expand',{'spacing_m':4},'type3')]:
            raw = {'atomic_spec':dict(spec,template_id=template,parameters=params),'safety_confirmed':True}
            plan = self.app.compile(raw)
            self.assertEqual(plan['collection_type'],kind)
            self.assertNotIn('selection_ref',plan['request'])
            self.assertEqual(plan['request']['initial_state']['center_world_ned_m'],result['spawn']['center_world_ned_m'])
            self.assertEqual(len(plan['request']['spawn_positions_ned_m']),5)
            for change in ({'center_world_ned_m':row['approach_world_ned_m']},{'heading_degrees':0},
                           {'scene_id':'soulcity'}, {'spawn_ref':{**ref,'sha256':'0'*64}},
                           {'spawn_ref':{**ref,'id':'SEL_'+'0'*16}}):
                with self.assertRaises(ValueError):self.app.compile({**raw,'atomic_spec':{**raw['atomic_spec'],**change}})

    def test_unsaved_stale_revision_rejected(self):
        result = self.ready()
        with self.assertRaises(Conflict):
            self.app.save_selection(result['session_id'], {'revision':2})
        self.assertEqual(self.app.selections.list_saved(), [])
        self.app.scenes.stop.assert_not_called()

    def test_groups_multiple_targets_and_formations_under_shared_spawn(self):
        result = self.ready()
        first = self.save(result)['saved']['id']
        result['revision'] += 1
        result['spawn'].update(formation='v', drone_count=4)
        refresh_slots(result)
        second = self.save(result)['saved']['id']
        result['revision'] += 1
        result['approach']['world_ned_m'][0] += 1
        result['approach']['hit_record'] = hit(result['approach']['world_ned_m'])
        result['preflight']['approach_preview_center_world_ned_m'][0] += 1
        refresh_slots(result)
        third = self.save(result)['saved']['id']
        result['revision'] += 1
        result['spawn']['center_world_ned_m'][0] -= 1
        result['spawn']['support_hit'] = hit([*result['spawn']['center_world_ned_m'][:2], 6.])
        refresh_slots(result)
        fourth = self.save(result)['saved']['id']
        rows = {row['id']:row for row in self.app.selections.list_saved()}
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[first]['spawn_group_id'], rows[second]['spawn_group_id'])
        self.assertEqual(rows[first]['spawn_group_id'], rows[third]['spawn_group_id'])
        self.assertEqual(rows[first]['target_group_id'], rows[second]['target_group_id'])
        self.assertNotEqual(rows[first]['target_group_id'], rows[third]['target_group_id'])
        self.assertNotEqual(rows[first]['spawn_group_id'], rows[fourth]['spawn_group_id'])
        self.assertEqual(rows[second]['drone_count'], 4)
        self.assertEqual(rows[second]['formation'], 'v')
        self.assertTrue(all(row['flight_verified'] is False for row in rows.values()))

    def test_formation_change_requires_fresh_measured_slots(self):
        result = self.ready()
        result['spawn'].update(formation='v', drone_count=4)
        with self.assertRaisesRegex(ValueError, '逐机槽位'):
            self.save(result)
        self.assertEqual(self.app.selections.list_saved(), [])

    def test_saved_children_survive_cancel_and_recovery(self):
        result = self.ready()
        saved = self.save(result)['saved']
        self.app.selections.recover()
        self.assertEqual(self.app.selections.get(result['session_id'])['status'], 'error')
        self.assertEqual(self.app.selections.get(saved['id'])['status'], 'selected')
        self.assertEqual(self.app.selections.saved(saved['id'])['selection_ref'], saved['selection_ref'])
        self.assertEqual(self.app.selections.list_saved()[0]['id'], saved['id'])

    def test_reuse_seeds_saved_evidence_and_requires_recheck_in_ue(self):
        result = self.ready()
        saved = self.save(result)['saved']
        self.app.cancel_selection(result['session_id'])
        for reuse in ('spawn', 'all'):
            session = self.app.selections.create({'scene_id':'citysample',
                'source_selection_ref':saved['selection_ref'], 'reuse':reuse})
            request = json.loads(prepare_ue_request(self.app.selections, session).read_text())
            restored = copy.deepcopy(request['initial_selection'])
            self.assertEqual(restored['landmark'].pop('name_en'), 'selected surface region')
            self.assertEqual(restored, result)
            self.assertEqual(request['reuse'], reuse)
            self.assertEqual(request['session_id'], session['id'])
            self.assertNotEqual(request['session_id'], result['session_id'])
            self.assertEqual(request['heading_degrees'], 85.)
            self.assertEqual(request['height_m'], 3.)
            self.assertEqual(session['status'], 'created')
            self.assertFalse(session['flight_verified'])
        with self.assertRaises(ValueError):
            self.app.selections.create({'scene_id':'citysample','reuse':'spawn'})
        with self.assertRaises(ValueError):
            self.app.selections.create({'scene_id':'citysample','source_selection_ref':saved['selection_ref']})
        with self.assertRaisesRegex(ValueError, '重新检查'):
            self.app.selections.create({'scene_id':'citysample', 'reuse':'all',
                'source_selection_ref':saved['selection_ref'], 'formation':'v'})
        bad = copy.deepcopy(saved['selection_ref'])
        bad['sha256'] = '0'*64
        with self.assertRaises(ValueError):
            self.app.selections.create({'scene_id':'citysample', 'reuse':'spawn','source_selection_ref':bad})

    def test_edit_during_save_is_rejected_before_persistence(self):
        result = self.ready()
        from server import compile_plan
        def changed(*args, **kwargs):
            compiled = compile_plan(*args, **kwargs)
            edited = copy.deepcopy(result)
            edited.update(revision=2, state='editing')
            self.write(edited)
            return compiled
        with patch('server.compile_plan', side_effect=changed), self.assertRaises(Conflict):
            self.save(result)
        self.assertEqual(self.app.selections.list_saved(), [])
        self.assertTrue(self.app.busy())
        self.app.scenes.stop.assert_not_called()

    def test_legacy_commit_is_visible_in_library(self):
        result = self.ready()
        selected = self.app.commit_selection(result['session_id'], {'revision':1})
        rows = self.app.selections.list_saved()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['selection_ref'], selected['selection_ref'])
        self.assertEqual(rows[0]['source_session_id'], result['session_id'])

    def test_picker_parks_all_cameras_without_changing_capture_count(self):
        result = self.ready()
        session = self.app.selections.get(result['session_id'])
        launch = selection_launch_request(session)
        self.assertEqual(launch['drone_count'], 5)
        self.assertEqual(len(launch['spawn_positions_ned_m']), 5)
        self.assertEqual(session['drone_count'], 3)
        saved = self.save(result)['saved']
        self.assertEqual(saved['request']['drone_count'], 3)
        self.assertEqual(len(saved['request']['spawn_positions_ned_m']), 3)

    def test_status_only_consumes_preview_trigger_for_ready_active_picker(self):
        result = self.ready()
        with patch.object(self.app.selection_previews, 'status', return_value={'status':'none'}) as status:
            ready = self.app.selection_status(result['session_id'])
            self.assertEqual(ready['route_preview']['status'], 'none')
            status.assert_called_with(result['session_id'], 1, consume_trigger=True)
            result.update(revision=2, state='editing')
            self.write(result)
            self.app.selection_status(result['session_id'])
            status.assert_called_with(result['session_id'], 2, consume_trigger=False)
            self.app.cancel_selection(result['session_id'])
            self.app.selection_status(result['session_id'])
            status.assert_called_with(result['session_id'], 2, consume_trigger=False)

    def test_cancel_commit_and_window_exit_stop_preview(self):
        for action in ('cancel', 'commit', 'window_exit'):
            with self.subTest(action=action):
                self.app.scenes.status.return_value = {'status':'ready', 'scene_id':'citysample'}
                result = self.ready()
                with patch.object(self.app.selection_previews, 'cancel') as cancel:
                    if action == 'cancel':
                        self.app.cancel_selection(result['session_id'])
                    elif action == 'commit':
                        self.app.commit_selection(result['session_id'], {'revision':1})
                    else:
                        self.app.scenes.status.return_value = {'status':'error'}
                        self.app.selection_status(result['session_id'])
                    cancel.assert_called_once_with()

    def native_save_exit(self, result, nonce='a'*32, revision=None, action='save_exit'):
        from types import SimpleNamespace
        from server import Server
        directory = self.app.selections.directory(result['session_id'])
        write_json(directory/'save-exit-trigger.json', {
            'schema':'manual-selection-save-exit-trigger-v1', 'session_id':result['session_id'],
            'revision':result['revision'] if revision is None else revision, 'nonce':nonce, 'action':action})
        # This is the HTTP server idle hook, NOT a browser request.
        Server.service_actions(SimpleNamespace(app=self.app))
        worker = self.app.selection_save_worker
        self.assertIsNotNone(worker)
        worker.join(5)
        self.assertFalse(worker.is_alive())
        return json.loads((directory/'save-exit-response.json').read_text())

    def test_native_enter_saves_before_exit_without_browser_or_collection(self):
        result = self.ready()
        def stop():
            rows = self.app.selections.list_saved()
            self.assertEqual(len(rows), 1, 'Persist the snapshot BEFORE closing UE')
            self.app.selections.load_snapshot(rows[0]['selection_ref'])
        self.app.scenes.stop.side_effect = stop
        response = self.native_save_exit(result)
        self.assertEqual(response['status'], 'saved')
        self.assertIsNone(self.app.selection_active)
        self.app.scenes.stop.assert_called_once()
        self.collector.assert_not_called()
        self.assertEqual(list((self.root/'staging').iterdir()), [])

    def test_native_save_continue_preserves_window_and_saves_other_formations(self):
        result = self.ready()
        for i, (formation, count) in enumerate((('triangle',3), ('v',4), ('circle',5))):
            result['revision'] += 1
            result['spawn'].update(formation=formation, drone_count=count)
            refresh_slots(result); self.write(result)
            response = self.native_save_exit(result, nonce=f'{i:032x}', action='save_continue')
            self.assertEqual(response['status'], 'saved')
            self.assertEqual(self.app.selection_active, result['session_id'])
            self.app.scenes.stop.assert_not_called()
        rows = self.app.selections.list_saved()
        self.assertEqual({(r['formation'],r['drone_count']) for r in rows}, {('triangle',3),('v',4),('circle',5)})
        summary = json.loads((self.app.selections.directory(result['session_id'])/'saved-configurations.json').read_text())
        self.assertEqual(len(summary['items']), 3)
        response = self.native_save_exit(result, nonce='f'*32)
        self.assertEqual(response['status'], 'saved')
        self.assertEqual(len(self.app.selections.list_saved()), 3)
        self.app.scenes.stop.assert_called_once()
        self.collector.assert_not_called()

    def test_rechecking_same_configuration_deduplicates_after_measured_validation(self):
        result = self.ready()
        original = self.save(result)['saved']
        result['revision'] += 1
        result['measured_at_utc'] = '2026-11-19T12:00:00Z'
        self.assertEqual(self.save(result)['saved']['id'], original['id'])
        self.assertEqual(len(self.app.selections.list_saved()), 1)
        # Rechecking does not bypass validation, even for an existing option.
        result['revision'] += 1
        result['preflight']['spawn_slots'][0]['blocking_overlap'] = True
        with self.assertRaises(ValueError):
            self.save(result)

    def test_failed_combination_preserves_previously_saved_and_can_continue(self):
        result = self.ready()
        self.assertEqual(self.native_save_exit(result, action='save_continue')['status'], 'saved')
        result['revision'] += 1
        result['spawn'].update(formation='v',drone_count=5)
        self.write(result)  # intentionally retain the wrong 3-slot measurements
        response = self.native_save_exit(result, nonce='b'*32, action='save_continue')
        self.assertEqual(response['status'], 'error')
        self.assertEqual(len(self.app.selections.list_saved()), 1)
        self.app.scenes.stop.assert_not_called()
        refresh_slots(result);self.write(result)
        self.assertEqual(self.native_save_exit(result,nonce='c'*32,action='save_continue')['status'], 'saved')
        self.assertEqual(len(self.app.selections.list_saved()), 2)

    def test_native_enter_reuses_already_saved_revision(self):
        result = self.ready()
        saved = self.save(result)['saved']
        response = self.native_save_exit(result)
        self.assertEqual(response['selection_ref'], saved['selection_ref'])
        self.assertEqual(len(self.app.selections.list_saved()), 1)
        self.assertFalse(self.app.consume_selection_save_exit(result['session_id']))

    def test_native_enter_failed_validation_keeps_window_and_allows_retry(self):
        result = self.ready()
        with patch('server.compile_plan', side_effect=ValueError('synthetic invalid configuration')):
            response = self.native_save_exit(result)
        self.assertEqual(response['status'], 'error')
        self.assertIn('synthetic invalid configuration', response['message'])
        self.app.scenes.stop.assert_not_called()
        self.assertEqual(self.app.selection_active, result['session_id'])
        self.assertEqual(self.app.selections.list_saved(), [])
        self.assertFalse(self.app.consume_selection_save_exit(result['session_id']), 'Do not replay a failed nonce')
        self.assertEqual(self.native_save_exit(result, nonce='b'*32)['status'], 'saved')

    def test_native_enter_write_failure_does_not_close(self):
        result = self.ready()
        with patch.object(self.app.selections, 'save_child', side_effect=OSError('synthetic disk error')):
            response = self.native_save_exit(result)
        self.assertEqual(response['status'], 'error')
        self.app.scenes.stop.assert_not_called()
        self.assertTrue(self.app.busy())

    def test_native_enter_close_failure_preserves_saved_configuration(self):
        result = self.ready()
        self.app.scenes.stop.side_effect = OSError('synthetic close failure')
        response = self.native_save_exit(result)
        self.assertEqual(response['status'], 'error')
        self.assertIsNotNone(response['selection_ref'])
        self.assertEqual(len(self.app.selections.list_saved()), 1)
        self.app.scenes.stop.side_effect = None
        self.assertEqual(self.native_save_exit(result, nonce='b'*32)['status'], 'saved')
        self.assertEqual(len(self.app.selections.list_saved()), 1)

    def test_native_enter_stale_revision_and_incomplete_draft_never_close(self):
        result = self.ready()
        self.assertEqual(self.native_save_exit(result, revision=0)['status'], 'error')
        result.update(state='editing', revision=2)
        result.pop('approach')
        self.write(result)
        self.assertEqual(self.native_save_exit(result, nonce='b'*32)['status'], 'error')
        self.app.scenes.stop.assert_not_called()
        self.assertEqual(self.app.selections.list_saved(), [])

    def test_native_enter_invalid_trigger_never_consumed(self):
        result = self.ready()
        path = self.app.selections.directory(result['session_id'])/'save-exit-trigger.json'
        valid = {'schema':'manual-selection-save-exit-trigger-v1','session_id':result['session_id'],
                 'revision':1, 'nonce':'a'*32}
        for field, value in [('session_id','SEL_'+'0'*16),('revision',True),('nonce','bad'),('schema','bad')]:
            write_json(path, dict(valid, **{field:value}))
            self.assertFalse(self.app.consume_selection_save_exit(result['session_id']))
        self.assertIsNone(self.app.selection_save_worker)
        self.app.scenes.stop.assert_not_called()

    def test_incomplete_draft_recovery_preserves_missing_approach_without_certification(self):
        result = self.ready()
        result.update(state='editing', revision=2)
        result.pop('approach')
        self.write(result)
        reference = self.app.selections.checkpoint_draft(result['session_id'])
        session = self.app.selections.create({'scene_id':'citysample','source_draft_ref':reference,'reuse':'all'})
        request = json.loads(prepare_ue_request(self.app.selections, session).read_text())
        draft = request['initial_selection']
        self.assertEqual(draft['spawn'], result['spawn'])
        self.assertEqual(draft['landmark']['hit_record'], result['landmark']['hit_record'])
        self.assertNotIn('approach', draft)
        self.assertNotIn('preflight', draft)
        self.assertEqual(draft['state'], 'editing')
        self.assertEqual(self.app.selections.list_saved(), [])


if __name__ == '__main__':
    unittest.main()
