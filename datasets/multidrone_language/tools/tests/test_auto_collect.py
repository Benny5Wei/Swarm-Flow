"""Offline regression tests. All HTTP/flight behavior below is in memory."""
import copy
from datetime import datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auto_collect as ac


def quality(passed=True):
    return {'pass': passed, 'mock': True, 'synthetic': True,
            'checks': {k: True for k in (*ac.REQUIRED_CHECKS, 'safe_landing_verified',
                       'obstacle_avoidance_healthy', 'swarm_routes_completed')},
            'error': None if passed else 'injected_qa_failure'}


class MemoryAPI:
    test_mode = True
    port = 54321
    url = 'http://127.0.0.1:54321'

    def __init__(self):
        self.calls = []
        self.rows = []
        self.submissions = 0
        self.stops = []
        self.busy_external = False
        self.stay_active = False
        self.foreign_active_id = False
        self.lost_response = False
        self.reject_status = None
        self.fail_number = None
        self.entry_transform = lambda entry: None
        self.plan_mismatch = False
        self.forbid_calls = False
        self.marker = ac.MOCK_MARKER
        self.release_reads = 0

    @cached_property
    def compile(self):
        # Atomic pilots use their own planner and ship without the old A/F handoff.
        return ac.catalog_module().compile_plan

    def get(self, path):
        if self.forbid_calls:
            raise AssertionError('Completed resume must not call the server')
        self.calls.append(('GET', path))
        if path == '/api/health':
            active = bool(self.rows) and (self.stay_active or self.release_reads > 0)
            if active and self.release_reads:
                self.release_reads -= 1
            return {'ok': True, 'mode': 'real', 'collector_version': 15,
                    'automation_test_mode': self.marker, 'data_root': '/isolated/mock/data',
                    'any_busy': self.busy_external or active, 'collection_busy': active,
                    'active_id': ('UI_'+'f'*16 if self.foreign_active_id else self.rows[-1]['id']) if active else None}
        if path == '/api/scenes':
            return [{'id': name, 'available': True} for name in ('citysample', 'soulcity')]
        if path == '/api/collections':
            return copy.deepcopy(self.rows)
        raise AssertionError(path)

    def post(self, path, body):
        if self.forbid_calls:
            raise AssertionError('No network allowed')
        self.calls.append(('POST', path))
        if path == '/api/plan':
            plan = self.compile(body)
            if self.plan_mismatch:
                plan['injected_mismatch'] = True
            return plan
        if path == '/api/collections':
            self.submissions += 1
            if self.reject_status:
                raise ac.APIError('injected HTTP failure', self.reject_status)
            plan = self.compile(body)
            ident = f'UI_{self.submissions:016x}'
            self.rows.append({'id': ident, 'request': plan['request'],
                              'status': 'collecting' if self.stay_active else 'pending_review',
                              'quality': quality(self.submissions != self.fail_number),
                              'path': '/isolated/mock/data/staging/'+ident})
            self.entry_transform(self.rows[-1])
            if self.lost_response:
                raise ac.APIError('injected lost response AFTER acceptance')
            return {'id': ident, 'status': 'starting', 'plan': plan}
        if path.endswith('/stop'):
            self.stops.append(path.split('/')[-2])
            self.stay_active = False
            self.rows[-1].update(status='pending_review', quality=quality(False))
            return {'status': 'stopping'}
        raise AssertionError('Forbidden operation: '+path)


class Clock:
    def __init__(self):
        self.t = 0.0
    def now(self):
        return self.t
    def sleep(self, seconds):
        self.t += seconds


class AutomationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = ac.prepare_manifest(ac.DEFAULT_IDS.split(','), 'citysample', 'S00')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='auto-collect-unit-')
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)/'batch'
        self.api = MemoryAPI()
        self.clock = Clock()

    def runner(self, manifest=None, **kw):
        return ac.BatchRunner(manifest or self.manifest, self.api, self.output,
                              poll_seconds=.01, episode_timeout=.1, batch_timeout=100,
                              clock=self.clock.now, sleep=self.clock.sleep, **kw)

    def review(self):
        review = ac.make_review_template(self.manifest)
        review.update(confirmed=True, reviewer='unit_test_only', reviewed_at=ac.now(),
                      evidence='Unit fixture only, not a site approval')
        return review

    def test_default_ten_are_five_a_and_five_f(self):
        ac.validate_manifest(self.manifest)
        self.assertEqual([r['semantic_id'][0] for r in self.manifest['items']], ['A', 'F']*5)
        self.assertTrue(all(r['request']['safety_confirmed'] is False for r in self.manifest['items']))

    def test_spawn_profiles_translate_without_changing_pair(self):
        original = ac.prepare_manifest(['A001', 'F001'], 'soulcity', 'S00')
        shifted = ac.prepare_manifest(['A001', 'F001'], 'soulcity', 'S04')
        ac.validate_manifest(shifted)
        self.assertEqual(original['items'][0]['pair_id'], shifted['items'][0]['pair_id'])
        before = original['items'][0]['request']['spawn_positions_ned_m']
        after = shifted['items'][0]['request']['spawn_positions_ned_m']
        delta = tuple(after[0][k]-before[0][k] for k in ('x', 'y', 'z'))
        self.assertNotEqual(delta, (0, 0, 0))
        self.assertEqual(delta[2], 0)
        for a, b in zip(before, after):
            self.assertEqual(tuple(b[k]-a[k] for k in ('x', 'y', 'z')), delta)
        self.assertEqual(shifted['items'][0]['request']['spawn_positions_ned_m'],
                         shifted['items'][1]['request']['spawn_positions_ned_m'])

    def test_manifest_tampering_is_rejected(self):
        for mutate in (lambda m: m['items'][0]['request'].update(instruction='非法指令'),
                       lambda m: m['items'][0].update(compiled_plan_sha256='0'*64),
                       lambda m: m['items'][0]['request']['spawn_positions_ned_m'][0].update(x=123),
                       lambda m: m['items'].append(copy.deepcopy(m['items'][0]))):
            with self.subTest(mutate=mutate):
                value = copy.deepcopy(self.manifest)
                mutate(value)
                with self.assertRaises(ac.BatchError):
                    ac.validate_manifest(value, 20)
        self.assertEqual(self.api.calls, [])

    def test_batch_limit_does_not_silently_truncate(self):
        with self.assertRaises(ac.BatchError):
            ac.validate_manifest(self.manifest, 9)
        with self.assertRaises(ac.BatchError):
            ac.validate_manifest(self.manifest, 401)

    def test_real_requires_execute_before_any_http(self):
        self.api.test_mode = False
        with self.assertRaises(ac.BatchError):
            self.runner(safety_review=self.review())
        self.assertEqual(self.api.calls, [])

    def test_real_requires_batch_specific_review_before_http(self):
        self.api.test_mode = False
        for review in (None, ac.make_review_template(self.manifest),
                       {**self.review(), 'manifest_sha256': '0'*64},
                       {**self.review(), 'case_ids': []}, {**self.review(), 'reviewer': ''},
                       {**self.review(), 'evidence': ''}, {**self.review(), 'reviewed_at': '2026-10-23'},
                       {**self.review(), 'reviewed_at': (datetime.now(timezone.utc)+timedelta(days=1)).isoformat()}):
            with self.subTest(review=review):
                with self.assertRaises(ac.BatchError):
                    self.runner(execute=True, safety_review=review)
        self.assertEqual(self.api.calls, [])

    def test_local_api_rejects_remote_and_unsafe_urls(self):
        for url in ('https://127.0.0.1:8765', 'http://example.com', 'http://0.0.0.0:8765',
                    'http://127.0.0.1:8765/api', 'http://user:pass@127.0.0.1',
                    'http://127.0.0.1:8765?x=1', 'http://127.0.0.1:99999'):
            with self.subTest(url=url):
                with self.assertRaises(ac.BatchError):
                    ac.LocalAPI(url)
        self.assertEqual(ac.LocalAPI('http://localhost:8765/').url, 'http://127.0.0.1:8765')

    def test_no_approve_delete_scene_or_arbitrary_stop_route(self):
        api = ac.LocalAPI('http://127.0.0.1:1')
        for method, route in [('POST', '/api/staged/UI_'+'0'*16+'/approve'),
                              ('DELETE', '/api/staged/UI_'+'0'*16),
                              ('POST', '/api/scenes/start'), ('POST', '/api/collections/other/stop')]:
            with self.assertRaises(ac.BatchError):
                api.request(method, route, {})

    def test_mock_cannot_use_unmarked_real_console(self):
        self.api.marker = None
        result = self.runner().run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(self.api.submissions, 0)
        self.assertFalse(any(method == 'POST' for method, _ in self.api.calls))

    def test_online_plan_mismatch_prevents_all_submissions(self):
        self.api.plan_mismatch = True
        result = self.runner().run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(self.api.submissions, 0)

    def test_busy_service_is_not_preempted(self):
        self.api.busy_external = True
        result = self.runner().run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(self.api.submissions, 0)
        self.assertEqual(self.api.stops, [])

    def test_ten_serial_success_and_completed_resume_no_network(self):
        result = self.runner().run()
        self.assertEqual(result['status'], 'completed_pending_review')
        self.assertEqual(result['mock_auto_qa_passes'], 10)
        self.assertEqual(result['real_auto_qa_passes'], 0)
        self.assertEqual(result['manual_approvals'], 0)
        self.assertEqual(self.api.submissions, 10)
        self.assertEqual(len({r['episode_id'] for r in result['items']}), 10)
        self.api.forbid_calls = True
        self.assertEqual(self.runner(resume=True).run(), result)

    def test_failed_qa_halts_rest_and_no_retry_on_resume(self):
        self.api.fail_number = 2
        result = self.runner().run()
        self.assertEqual(result['status_counts'], {ac.GOOD: 1, 'auto_qa_failed': 1, 'not_started': 8})
        self.assertEqual(self.api.submissions, 2)
        result = self.runner(resume=True).run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(self.api.submissions, 2)
        self.assertEqual(self.api.stops, [])

    def test_lost_post_response_does_not_duplicate_or_auto_claim(self):
        self.api.lost_response = True
        result = self.runner().run()
        self.assertEqual(result['items'][0]['status'], 'submission_unknown')
        self.assertEqual(self.api.submissions, 1)
        result = self.runner(resume=True).run()
        self.assertEqual(self.api.submissions, 1)
        record = ac.load_json(self.output/'state.json')['items'][0]
        self.assertEqual(record['possible_episode_ids'], [self.api.rows[0]['id']])
        self.assertIsNone(record['episode_id'])
        self.assertEqual(self.api.stops, [])

    def test_rejected_submission_is_not_retried(self):
        self.api.reject_status = 409
        result = self.runner().run()
        self.assertEqual(result['items'][0]['status'], 'submission_rejected')
        self.runner(resume=True).run()
        self.assertEqual(self.api.submissions, 1)

    def test_known_episode_resume_polls_without_resubmitting(self):
        initial = self.runner()
        self.output.mkdir()
        initial.prepare_state()
        initial.preflight()
        initial.submit(initial.state['items'][0])
        first_id = initial.state['items'][0]['episode_id']
        resumed = self.runner(resume=True)
        # This case verifies ownership, not timeout. fsync + full preflight can
        # exceed 100 ms on a busy UE host; production wall-clock gates stay intact.
        resumed.episode_timeout = 30
        result = resumed.run()
        self.assertEqual(result['status'], 'completed_pending_review')
        self.assertEqual(self.api.submissions, 10)
        self.assertEqual(result['items'][0]['episode_id'], first_id)

    def test_crash_after_intent_does_not_submit_on_resume(self):
        initial = self.runner()
        self.output.mkdir()
        initial.prepare_state()
        initial.preflight()
        initial.state['items'][0].update(status='submitting', post_attempted=True,
                                         baseline_episode_ids=[], submitted_at=ac.now())
        initial.save()
        result = self.runner(resume=True).run()
        self.assertEqual(result['items'][0]['status'], 'submission_unknown')
        self.assertEqual(self.api.submissions, 0)

    def test_timeout_stops_only_confirmed_own_episode(self):
        self.api.stay_active = True
        result = self.runner().run()
        self.assertEqual(result['items'][0]['status'], 'timeout')
        self.assertEqual(self.api.submissions, 1)
        self.assertEqual(self.api.stops, [result['items'][0]['episode_id']])
        record = ac.load_json(self.output/'state.json')['items'][0]
        self.assertTrue(record['requires_manual_scene_check'])
        self.runner(resume=True).run()
        self.assertEqual(self.api.submissions, 1)
        self.assertEqual(len(self.api.stops), 1)

    def test_timeout_never_stops_foreign_active_id(self):
        self.api.stay_active = self.api.foreign_active_id = True
        result = self.runner().run()
        self.assertEqual(result['items'][0]['status'], 'timeout')
        self.assertEqual(self.api.stops, [])

    def test_waits_for_worker_exit_after_pending_review(self):
        self.api.release_reads = 2
        # Set the race only after submission, otherwise submit correctly sees an idle service.
        result = self.runner().run()
        self.assertEqual(result['status'], 'completed_pending_review')
        self.assertEqual(self.api.submissions, 10)
        self.assertGreaterEqual(self.clock.t, .02)

    def test_modified_resume_request_rejected_before_http(self):
        initial = self.runner()
        self.output.mkdir()
        initial.prepare_state()
        initial.preflight()
        initial.state['items'][0]['request']['instruction'] = '篡改请求'
        initial.save()
        self.api.calls.clear()
        with self.assertRaises(ac.BatchError):
            self.runner(resume=True).run()
        self.assertEqual(self.api.calls, [])

    def test_false_completed_marker_rejected(self):
        initial = self.runner()
        self.output.mkdir()
        initial.prepare_state()
        initial.state['status'] = 'completed_pending_review'
        initial.save()
        with self.assertRaises(ac.BatchError):
            self.runner(resume=True).run()
        self.assertEqual(self.api.calls, [])

    def test_real_quality_rejects_mock_and_malformed_evidence(self):
        req = copy.deepcopy(self.manifest['items'][0]['request'])
        for q in (None, 'garbage', ['pass'], {'pass': True}, quality(),
                  {'pass': True, 'checks': []}, {**quality(), 'mock': False, 'synthetic': False, 'streams': []}):
            with self.subTest(quality=q):
                self.assertFalse(ac.checked_quality({'quality': q}, req)[0])
        q = quality()
        q.pop('mock'); q.pop('synthetic')
        names = ['Drone1', 'Drone2', 'Drone3', 'overview']
        q['streams'] = {n: {'frames': 10} for n in names}
        q['encoded'] = copy.deepcopy(q['streams'])
        self.assertTrue(ac.checked_quality({'quality': q}, req)[0])
        q['encoded']['Drone1']['frames'] = 9
        self.assertFalse(ac.checked_quality({'quality': q}, req)[0])

    def test_continue_keeps_failed_evidence_and_completes_ten_without_approval(self):
        self.api.fail_number = 2
        result = self.runner(qa_failure_policy='continue').run()
        self.assertEqual(result['status'], 'completed_pending_review')
        self.assertEqual(result['status_counts'], {ac.GOOD: 9, 'auto_qa_failed': 1})
        self.assertEqual(result['completed_items'], 10)
        self.assertEqual(result['auto_qa_failed'], 1)
        self.assertFalse(result['all_items_qa_passed'])
        self.assertEqual(result['real_auto_qa_passes'], 0)
        self.assertEqual(result['manual_approvals'], 0)
        self.assertEqual(self.api.submissions, 10)
        saved = ac.load_json(self.output/'episodes'/f"{result['items'][1]['case_id']}.json")
        self.assertFalse(saved['quality']['pass'])
        self.assertEqual(saved['quality']['error'], 'injected_qa_failure')
        self.assertIn('qa_failure_retained_continue', (self.output/'events.jsonl').read_text())
        self.api.forbid_calls = True
        self.assertEqual(self.runner(resume=True, qa_failure_policy='continue').run(), result)

    def test_continue_all_failures_are_completed_attempts_not_passes(self):
        self.api.entry_transform = lambda row: row.update(quality=quality(False))
        result = self.runner(qa_failure_policy='continue').run()
        self.assertEqual(result['status'], 'completed_pending_review')
        self.assertEqual(result['status_counts'], {'auto_qa_failed': 10})
        self.assertEqual(result['completed_items'], 10)
        self.assertEqual(result['mock_auto_qa_passes'], 0)
        self.assertEqual(self.api.submissions, 10)
        self.assertEqual(len(list((self.output/'episodes').glob('*.json'))), 10)
        self.assertEqual(self.api.stops, [])

    def pause_after_failed_first(self):
        self.api.fail_number = 1
        runner = self.runner(qa_failure_policy='continue')
        submit = runner.submit
        def paused(record):
            if self.api.submissions == 1:
                raise KeyboardInterrupt('isolated task boundary pause')
            return submit(record)
        runner.submit = paused
        with self.assertRaises(KeyboardInterrupt):
            runner.run()
        self.assertEqual(self.api.submissions, 1)
        return runner

    def test_continue_resume_skips_both_retained_failures_and_passes(self):
        self.pause_after_failed_first()
        result = self.runner(resume=True, qa_failure_policy='continue').run()
        self.assertEqual(result['status'], 'completed_pending_review')
        self.assertEqual(result['status_counts'], {'auto_qa_failed': 1, ac.GOOD: 9})
        self.assertEqual(self.api.submissions, 10)

    def test_resume_cannot_silently_change_policy(self):
        self.pause_after_failed_first()
        self.api.calls.clear()
        with self.assertRaises(ac.BatchError):
            self.runner(resume=True).run()
        self.assertEqual(self.api.calls, [])

    def test_resume_rechecks_retained_negative_evidence_before_any_http(self):
        runner = self.pause_after_failed_first()
        path = self.output/'episodes'/f"{runner.state['items'][0]['case_id']}.json"
        saved = ac.load_json(path)
        saved['quality']['error'] = 'tampered'
        ac.atomic_json(path, saved)
        self.api.calls.clear()
        with self.assertRaises(ac.BatchError):
            self.runner(resume=True, qa_failure_policy='continue').run()
        self.assertEqual(self.api.calls, [])

    def test_continue_missing_or_malformed_quality_halts_before_next_submission(self):
        bad = [None, {}, {'pass': 'false'}, {**quality(False), 'checks': []},
               {**quality(False), 'error': ['bad']}, {**quality(False), 'pass': True}]
        root = self.output
        for i, report in enumerate(bad):
            with self.subTest(report=report):
                self.output = root/str(i)
                self.api = MemoryAPI()
                self.api.entry_transform = lambda row: row.update(quality=report)
                result = self.runner(qa_failure_policy='continue').run()
                self.assertEqual(result['status'], 'halted')
                self.assertEqual(result['items'][0]['status'], 'invalid_quality_evidence')
                self.assertEqual(self.api.submissions, 1)

    def test_negative_evidence_allows_measured_frame_failures_but_not_invalid_reports(self):
        req = self.manifest['items'][0]['request']
        q = quality(False)
        q.pop('mock'); q.pop('synthetic')
        q.update(collector_version=15, finished_at=ac.now(), streams={}, encoded={})
        q['checks'].update(all_streams=False, encoded_all_frames=False, execution_completed=False)
        entry = {'status': 'pending_review', 'path': '/isolated/negative-only', 'quality': q}
        self.assertTrue(ac.checked_qa_failure(entry, req)[0])
        for mutate in (lambda e: e['quality'].update(mock=True),
                       lambda e: e['quality'].update(synthetic=True),
                       lambda e: e['quality'].pop('streams'),
                       lambda e: e['quality'].pop('finished_at'),
                       lambda e: e['quality'].update(collector_version=0),
                       lambda e: e['quality']['checks'].update(all_streams=True),
                       lambda e: e['quality']['checks'].update(encoded_all_frames=True),
                       lambda e: e['quality']['checks'].update(execution_completed='false'),
                       lambda e: e['quality'].update(streams={'Drone1': {'frames': -1}}),
                       lambda e: e['quality'].update(streams={'foreign': {'frames': 0}}),
                       lambda e: e.update(status='encoding'),
                       lambda e: e.pop('path')):
            value = copy.deepcopy(entry)
            mutate(value)
            self.assertFalse(ac.checked_qa_failure(value, req)[0])

    def test_continue_does_not_retry_unknown_submission_or_swallow_service_errors(self):
        self.api.lost_response = True
        result = self.runner(qa_failure_policy='continue').run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(result['items'][0]['status'], 'submission_unknown')
        result = self.runner(qa_failure_policy='continue', resume=True).run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(self.api.submissions, 1)

    def test_continue_does_not_ignore_busy_or_timeout(self):
        self.api.fail_number = 1
        self.api.entry_transform = lambda row: setattr(self.api, 'busy_external', True)
        result = self.runner(qa_failure_policy='continue').run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(self.api.submissions, 1)
        self.output = self.output/'timeout'
        self.api = MemoryAPI()
        self.api.stay_active = True
        result = self.runner(qa_failure_policy='continue').run()
        self.assertEqual(result['status'], 'halted')
        self.assertEqual(result['items'][0]['status'], 'timeout')
        self.assertEqual(self.api.submissions, 1)
        self.assertEqual(len(self.api.stops), 1)

    def test_policy_and_long_batch_budget_are_bounded(self):
        for value in (True, None, {}, [], 'ignore_all', ''):
            with self.assertRaises(ac.BatchError):
                self.runner(qa_failure_policy=value)
        ac.BatchRunner(self.manifest, self.api, self.output, batch_timeout=604800)
        with self.assertRaises(ac.BatchError):
            ac.BatchRunner(self.manifest, self.api, self.output, batch_timeout=604801)
        self.assertEqual(self.api.calls, [])

    def test_output_lock_prevents_second_writer(self):
        self.output.mkdir()
        with ac.exclusive_lock(self.output/'.lock'):
            with self.assertRaises(ac.BatchError):
                self.runner().run()
        self.assertEqual(self.api.calls, [])

    def test_nonempty_unknown_output_is_not_overwritten(self):
        self.output.mkdir()
        (self.output/'manifest.json').write_text('do not overwrite')
        with self.assertRaises(ac.BatchError):
            self.runner().run()
        self.assertEqual((self.output/'manifest.json').read_text(), 'do not overwrite')
        self.assertEqual(self.api.calls, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
