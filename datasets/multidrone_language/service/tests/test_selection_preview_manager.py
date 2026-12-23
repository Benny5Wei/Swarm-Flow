"""The default preview only reads the active picker, never starts a trial."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from manual_selection import SelectionStore, write_json
from selection_preview import (PREVIEW_SCHEMA, PreviewError, PreviewUnverified, SelectionPreview,
                               check_initial_view as actual_check_initial_view)
from test_manual_selection_contract import selection_fixture


class SelectionPreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = SelectionStore(self.root)
        self.session = self.store.create({'scene_id':'citysample'})
        self.ident = self.session['id']
        self.directory = self.store.directory(self.ident)
        self.result = selection_fixture()[0]
        self.result['session_id'] = self.ident
        self.write_result()
        self.picker_client = object()
        self.factory = object()
        self.app = SimpleNamespace(root=self.root, selections=self.store, selection_active=self.ident, job=None,
                                   scenes=SimpleNamespace(process=SimpleNamespace(poll=lambda: None), client_factory=self.factory))
        self.manager = SelectionPreview(self.app)
        self.addCleanup(self.cleanup_preview)
        self.mocks = {}
        for target, kwargs in {
            'selection_preview.require_collection_population':{},
            'selection_preview.run_collection_trial':{'side_effect':AssertionError('no collector trial allowed')},
            'selection_preview.measure_camera_offsets':{'return_value':{f'Drone{i}':[.46,0.,0.] for i in (1,2,3)}},
            'runtime.managed_client':{'return_value':nullcontext(self.picker_client)},
            'selection_preview.check_initial_view':{'return_value':{'pass':True, 'errors':[], 'vehicles':{}}},
            'selection_preview.preview_route':{'return_value':{'status':'ready', 'message':'static',
                'static_geometry_verified':True, 'route_length_m':7.}},
        }.items():
            ctx = patch(target, **kwargs)
            self.mocks[target.split('.')[-1]] = ctx.start()
            self.addCleanup(ctx.stop)

    def write_result(self):
        write_json(self.directory/'ue-result.json', self.result)

    def cleanup_preview(self):
        self.manager.cancel()
        self.manager.join(4)
        self.assertFalse(self.manager.running())
        self.mocks['run_collection_trial'].assert_not_called()

    def outcome(self):
        self.manager.join(4)
        self.assertFalse(self.manager.running())
        return self.manager.status(self.ident, self.result['revision'])

    def trigger(self, nonce, revision=1):
        write_json(self.directory/'preview-trigger.json', {'schema':'manual-selection-preview-trigger-v1',
                   'session_id':self.ident, 'nonce':nonce, 'revision':revision})

    def test_native_trigger_reads_picker_once_and_does_not_record(self):
        from server import Server
        self.app.lock = threading.RLock()
        self.app.remote = SimpleNamespace(tick=lambda: None)
        self.app.selection_queue = SimpleNamespace(tick=lambda: None)
        self.app.selection_previews = self.manager
        self.app.consume_selection_save_exit = lambda ident: False
        self.trigger('native')
        Server.service_actions(SimpleNamespace(app=self.app))
        report = self.outcome()
        Server.service_actions(SimpleNamespace(app=self.app))
        self.mocks['managed_client'].assert_called_once_with(timeout=2, factory=self.factory)
        self.assertEqual(self.mocks['measure_camera_offsets'].call_args.args[0], self.picker_client)
        self.assertEqual(report['status'], 'ready', report)
        self.assertEqual(report['startup_status'], 'pass')
        self.assertEqual(report['route_status'], 'pass')
        self.assertIs(report['flight_verified'], False)
        self.assertIs(report['video_verified'], False)
        self.assertNotIn('quality_pass', report)
        self.assertEqual(report['route_length_m'], 7.)
        self.assertFalse((self.directory/'selection.json').exists())
        self.assertFalse((self.root/'staging').exists())
        self.assertEqual(self.store.read_result(self.ident), self.result)

    def test_initial_view_blocks_only_static_startup_and_explains_failed_drone(self):
        self.mocks['check_initial_view'].return_value = {'pass':False,'errors':[], 'vehicles':{
            'Drone3':{'pass':False,'visible_ray_count':4,'ray_count':9,'reasons':['insufficient_unoccluded_target_rays']}}}
        self.manager.start(self.ident, {'revision':1})
        report = self.outcome()
        self.assertEqual(report['status'], 'error', report)
        self.assertEqual(report['startup_status'], 'failed')
        self.assertEqual(report['route_status'], 'unverified')
        self.assertIn('Drone3：4/9', report['message'])
        self.mocks['preview_route'].assert_not_called()

    def test_budget_exhaustion_keeps_startup_pass_separate(self):
        self.mocks['preview_route'].side_effect = PreviewUnverified('候选达到预算', reason='candidate_budget_exhausted')
        self.manager.start(self.ident, {'revision':1})
        report = self.outcome()
        self.assertEqual(report['status'], 'unverified', report)
        self.assertEqual(report['startup_status'], 'pass')
        self.assertEqual(report['route_status'], 'unverified')
        self.assertIn('不代表不可达', report['message'])
        self.assertIs(self.mocks['preview_route'].call_args.kwargs['sample_route_visibility'], False)

    def test_selection_changes_during_route_search_do_not_publish_result(self):
        def change(*_, **__):
            self.result['revision'] += 1
            self.write_result()
            return {'static_geometry_verified':True}
        self.mocks['preview_route'].side_effect = change
        self.manager.start(self.ident, {'revision':1})
        self.assertEqual(self.outcome()['status'], 'stale')
        self.assertFalse((self.directory/'preview-history'/'1.json').exists())
        with self.assertRaisesRegex(PreviewError, '选点已改变'):
            self.manager.start(self.ident, {'revision':1})

    def test_full_trial_success_is_not_a_new_preflight(self):
        write_json(self.directory/'route-preview.json', dict(schema=PREVIEW_SCHEMA, session_id=self.ident, revision=1,
            preview_mode='full_collection_trial', status='ready', flight_verified=True, quality_pass=True))
        self.assertEqual(self.manager.status(self.ident, 1)['status'], 'stale')

    def test_geometry_bridge_requires_current_ue_dual_trace_protocol(self):
        from selection_contract import build_snapshot, capture_request, selection_ref
        from planner import compile_plan
        snap = build_snapshot(self.result, self.session)
        req = dict(capture_request(snap), safety_confirmed=True, selection_ref=selection_ref(snap))
        plan = compile_plan(req, _selection_snapshot=snap)
        bridge = SimpleNamespace(query=lambda probes: [dict(channel='Visibility')] * len(probes))
        offsets = {f'Drone{i}':[.46,0.,0.] for i in (1,2,3)}
        with self.assertRaisesRegex(PreviewUnverified, '双模式'):
            actual_check_initial_view(plan, bridge, offsets, {name:90. for name in offsets})

    def test_real_static_view_requires_both_trace_modes_from_every_drone(self):
        from selection_contract import build_snapshot, capture_request, selection_ref
        from planner import compile_plan
        snap = build_snapshot(self.result, self.session)
        req = dict(capture_request(snap), safety_confirmed=True, selection_ref=selection_ref(snap))
        plan = compile_plan(req, _selection_snapshot=snap)
        reg = plan['instruction_resolution']['native_surface_registration']
        samples = plan['terminal_contract']['initial_visibility']['surface_samples']['points_world_ned_m']
        points = [reg['impact_world_ned_m'], *(samples*3)]
        def query(probes, *, break_drone_3=False):
            self.assertEqual(len(probes), len(points))
            self.assertTrue(all(p['purpose'] == 'landmark_view' and p['radius_m'] == 0. for p in probes))
            return [dict(channel='Visibility', traces=[dict(complex=mode,
                blocking_hit=not (break_drone_3 and mode and i>=19),
                start_penetrating=False, component_path=reg['component_path'], hit_item=reg['hit_item'],
                impact_world_ned_m=point) for mode in (False, True)]) for i,point in enumerate(points)]
        offsets = {f'Drone{i}':[.46,0.,0.] for i in (1,2,3)}
        fovs = {name:90. for name in offsets}
        ok = actual_check_initial_view(plan, SimpleNamespace(query=query), offsets, fovs)
        self.assertTrue(ok['pass'], ok)
        fail = actual_check_initial_view(plan, SimpleNamespace(query=lambda probes:query(probes, break_drone_3=True)), offsets, fovs)
        self.assertFalse(fail['pass'])
        self.assertEqual(fail['vehicles']['Drone3']['visible_ray_count'], 0)
        self.assertEqual(fail['vehicles']['Drone2']['visible_ray_count'], 9)

    def test_exact_candidate_match_does_not_transfer_to_changed_plan(self):
        from selection_preview import matching_static_candidate
        from selection_contract import build_snapshot, capture_request, selection_ref
        from planner import compile_plan
        snap = build_snapshot(self.result, self.session)
        req = dict(capture_request(snap), safety_confirmed=True, selection_ref=selection_ref(snap))
        plan = compile_plan(req, _selection_snapshot=snap)
        # Here the temp root is the site of system/console while SelectionStore
        # is isolated directly under it. Copy just the preview to the runtime path.
        self.manager.start(self.ident, {'revision':1})
        row = self.outcome()
        path = self.root/'system/console/selections'/self.ident/'preview-history'/'1.json'
        write_json(path, row)
        self.assertEqual(matching_static_candidate(self.root, plan), 0)
        plan['instruction_resolution']['selected_approach_heading_degrees'] = -30.
        self.assertIsNone(matching_static_candidate(self.root, plan))

    def test_batch_save_and_default_label_keep_only_the_matching_altitude_hint(self):
        from selection_preview import matching_static_candidate
        from selection_contract import build_snapshot, capture_request, selection_ref
        from planner import compile_plan
        self.manager.start(self.ident, {'revision':1})
        row = self.outcome()
        self.assertEqual(row['landmark_name'], 'selected surface region')
        directory = self.root/'system/console/selections'/self.ident/'preview-history'
        write_json(directory/'1.json', dict(row, altitude_candidate_index=7))
        # The source UE was edited and batch save minted a distinct child ID.
        self.result['revision'] = 2
        for name in ('selected surface region', 'white car'):
            self.result['landmark']['name_en'] = name
            child = build_snapshot(self.result, self.session, snapshot_id='SEL_1111111111111111')
            req = dict(capture_request(child), safety_confirmed=True, selection_ref=selection_ref(child))
            plan = compile_plan(req, _selection_snapshot=child)
            self.assertEqual(matching_static_candidate(self.root, plan), 7)
        # A newer failed recheck is never an altitude hint.
        write_json(directory/'3.json', dict(row, revision=3, status='unverified', altitude_candidate_index=9))
        self.assertEqual(matching_static_candidate(self.root, plan), 7)
        original_instruction = plan['request']['instruction']
        plan['request']['instruction'] += ' Hold for 2 seconds.'
        self.assertIsNone(matching_static_candidate(self.root, plan))
        plan['request']['instruction'] = original_instruction
        self.assertEqual(matching_static_candidate(self.root, plan), 7)
        plan['instruction_resolution']['native_surface_registration']['hit_item'] += 1
        self.assertIsNone(matching_static_candidate(self.root, plan))
