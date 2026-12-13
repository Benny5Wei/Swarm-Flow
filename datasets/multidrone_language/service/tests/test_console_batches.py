"""Managed runner integration using only an in-memory submission adapter.

QA is explicitly routed through test_mode=True for synthetic temporary fixtures.
No HTTP requests to a collector, UE process, or real aircraft are permitted here.
"""
import copy
import csv
import json
from pathlib import Path
import socket
import sys
import threading
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_console_workspace import ConsoleFixture, ACTOR
from test_service import request, compile_plan
from test_evaluation import definition
from console_portal import atomic
from evaluation import EvaluationConflict
from server import Conflict
import auto_collect as ac


class ManagedBatchTests(ConsoleFixture):
    def setUp(self):
        super().setUp()
        self.manager = self.portal.batches
        reservation = socket.socket()
        reservation.bind(('127.0.0.1', 0))
        self.manager.port = reservation.getsockname()[1]
        self.addCleanup(reservation.close)
        project = self.root/'isolated-fixture.uproject'
        project.write_text('{}')
        scenes = patch('console_portal.SCENES', {'citysample': {'id': 'citysample', 'project': str(project)}})
        scenes.start()
        self.addCleanup(scenes.stop)
        quality_validator = ac.checked_quality
        synthetic_qa = patch.object(ac, 'checked_quality', side_effect=lambda entry, req, test_mode=False:
                                   quality_validator(entry, req, test_mode=True))
        synthetic_qa.start()
        self.addCleanup(synthetic_qa.stop)
        failure_validator = ac.checked_qa_failure
        synthetic_failure = patch.object(ac, 'checked_qa_failure', side_effect=lambda entry, req, test_mode=False:
                                         failure_validator(entry, req, test_mode=True))
        synthetic_failure.start()
        self.addCleanup(synthetic_failure.stop)
        self.submitted = []
        self.pause_after_first = False
        self.fail_first = False

    def review(self, data):
        return {**data['review_template'], 'confirmed': True, 'reviewer': 'isolated-test-only',
                'reviewed_at': ac.now(), 'evidence': 'Temporary fixture only; not a real site approval'}

    def memory_submit(self, raw, **options):
        self.assertIs(options.get('batch_owner'), self.manager.token)
        self.assertEqual(options['provenance']['kind'], 'batch')
        plan = self.app.compile(raw)
        ident, _ = self.app.store.create(plan)
        passed = not (self.fail_first and not self.submitted)
        channels = [p['vehicle_name'] for p in plan['request']['spawn_positions_ned_m']]+['overview']
        quality = {'pass': passed, 'synthetic': True, 'mock': True,
            'error': None if passed else 'injected isolated failure',
            'collector_version':ac.pilot.COLLECTOR,
            'checks':dict.fromkeys(ac.required_checks(plan['request']),True),
            'streams': {n: {'frames': 2} for n in channels}, 'encoded': {n: {'frames': 2} for n in channels}}
        self.app.store.update(ident, status='pending_review', quality=quality)
        self.submitted.append(ident)
        if self.pause_after_first and len(self.submitted) == 1:
            self.manager.pause.set()
        return {'id': ident, 'status': 'pending_review', 'plan': plan}

    def prepared(self):
        specs = ac.load_json(ac.DATASET/'config/pilot_specs.example.json')[:2]
        return self.manager.create({'pilot_specs':specs}, ACTOR)

    def wait(self, ident):
        self.manager.job.join(10)
        self.assertFalse(self.manager.busy())
        self.assertIsNone(self.manager.runtime_error)
        return self.manager.detail(ident)

    def test_prepare_and_compile_never_submit_and_review_binds_order(self):
        with patch.object(self.app, 'submit', side_effect=AssertionError('preparation must not submit')):
            batch = self.prepared()
            self.assertEqual(batch['summary']['status'], 'prepared')
            self.assertFalse(batch['review_template']['confirmed'])
            for change in ({'confirmed': False}, {'case_ids': list(reversed(batch['review_template']['case_ids']))},
                           {'manifest_sha256': '0'*64}):
                review = {**self.review(batch), **change}
                with self.assertRaises(ac.BatchError):
                    self.manager.start(batch['id'], {'safety_review': review}, ACTOR)
            self.assertEqual(self.app.store.list(), [])

    def test_pause_boundary_does_not_record_submission_intent_and_resume_is_explicit(self):
        batch = self.prepared()
        self.pause_after_first = True
        with patch.object(self.app, 'submit', side_effect=self.memory_submit):
            self.manager.start(batch['id'], {'safety_review': self.review(batch)}, ACTOR)
            paused = self.wait(batch['id'])
            self.assertEqual(len(self.submitted), 1)
            self.assertTrue(paused['resumable'])
            self.assertEqual(paused['summary']['items'][1]['status'], 'not_started')
            _, directory, _ = self.manager.record(batch['id'])
            state = json.loads((directory/'state.json').read_text())
            self.assertFalse(state['items'][1].get('post_attempted'))
            with self.assertRaises(ValueError):
                self.manager.start(batch['id'], {'safety_review': self.review(batch)}, ACTOR)
            self.manager.start(batch['id'], {'safety_review': self.review(batch), 'resume': True}, ACTOR)
            final = self.wait(batch['id'])
            self.assertEqual(final['summary']['status'], 'completed_pending_review')
            self.assertEqual(len(self.submitted), 2)
            self.assertEqual({m['status'] for m in self.app.store.list()}, {'pending_review'})
            self.assertFalse(final['resumable'])
            self.assertEqual(final['last_review']['reviewer'], ACTOR['username'])

    def test_failure_halts_and_explicit_derivation_preserves_original(self):
        batch = self.prepared()
        self.fail_first = True
        with patch.object(self.app, 'submit', side_effect=self.memory_submit):
            self.manager.start(batch['id'], {'safety_review': self.review(batch)}, ACTOR)
            failed = self.wait(batch['id'])
            self.assertEqual(failed['summary']['status'], 'halted')
            self.assertEqual(failed['summary']['items'][0]['status'], 'auto_qa_failed')
            self.assertFalse(failed['resumable'])
            self.assertEqual(len(self.submitted), 1)
            with self.assertRaises(EvaluationConflict):
                self.manager.start(batch['id'], {'safety_review': self.review(batch), 'resume': True}, ACTOR)
            for selection, case in [('failed', 'demo_hold'), ('remaining', 'demo_expand')]:
                derived = self.manager.derive(batch['id'], {'selection': selection}, ACTOR)
                self.assertFalse(derived['review_template']['confirmed'])
                self.assertEqual(len(derived['manifest']['items']), 1)
                self.assertEqual(derived['manifest']['items'][0]['case_id'],case)
                self.assertNotEqual(derived['id'], batch['id'])
            self.assertEqual(self.manager.detail(batch['id'])['summary'], failed['summary'])
            self.assertEqual(len(self.submitted), 1)

    def test_continue_policy_retains_failure_and_runs_remaining(self):
        batch = self.prepared()
        self.fail_first = True
        with patch.object(self.app, 'submit', side_effect=self.memory_submit):
            response = self.manager.start(batch['id'], {'safety_review': self.review(batch), 'qa_failure_policy': 'continue'}, ACTOR)
            self.assertEqual(response['qa_failure_policy'], 'continue')
            final = self.wait(batch['id'])
        self.assertEqual(final['summary']['status'], 'completed_pending_review')
        self.assertEqual(final['summary']['auto_qa_failed'], 1)
        self.assertEqual(final['summary']['auto_qa_pass_pending_review'], 1)
        self.assertEqual(final['summary']['completed_items'], 2)
        self.assertEqual(final['summary']['current_saved'], 0)
        self.assertFalse(final['resumable'])
        self.assertEqual(len(self.submitted), 2)
        self.assertEqual({m['status'] for m in self.app.store.list()}, {'pending_review'})
        self.assertEqual(final['last_run_options']['qa_failure_policy'], 'continue')

    def test_continue_pause_resume_skips_failed_item_and_binds_policy(self):
        batch = self.prepared()
        self.fail_first = self.pause_after_first = True
        with patch.object(self.app, 'submit', side_effect=self.memory_submit):
            self.manager.start(batch['id'], {'safety_review': self.review(batch), 'qa_failure_policy': 'continue'}, ACTOR)
            paused = self.wait(batch['id'])
            self.assertTrue(paused['resumable'])
            self.assertEqual(len(self.submitted), 1)
            with self.assertRaises(ValueError):
                self.manager.start(batch['id'], {'safety_review': self.review(batch), 'resume': True}, ACTOR)
            self.manager.start(batch['id'], {'safety_review': self.review(batch), 'resume': True, 'qa_failure_policy': 'continue'}, ACTOR)
            final = self.wait(batch['id'])
        self.assertEqual(len(self.submitted), 2)
        self.assertEqual(final['summary']['status'], 'completed_pending_review')
        self.assertEqual(final['summary']['auto_qa_failed'], 1)

    def test_unknown_policy_and_over_budget_do_not_start(self):
        batch = self.prepared()
        for value in (True, None, {}, [], 'ignore_all'):
            with self.assertRaises(ValueError):
                self.manager.start(batch['id'], {'safety_review': self.review(batch), 'qa_failure_policy': value}, ACTOR)
        with self.assertRaises(ValueError):
            self.manager.start(batch['id'], {'safety_review': self.review(batch), 'batch_timeout_s': 604801}, ACTOR)
        self.assertFalse(self.manager.busy())
        self.assertEqual(self.app.store.list(), [])

    def test_shared_reservation_blocks_other_launch_paths_and_cannot_be_forged(self):
        ready, release = threading.Event(), threading.Event()
        def hold(_runner):
            ready.set()
            release.wait(5)
        batch = self.prepared()
        try:
            with patch.object(ac.BatchRunner, 'run', hold):
                self.manager.start(batch['id'], {'safety_review': self.review(batch)}, ACTOR)
                self.assertTrue(ready.wait(2))
                self.assertEqual(self.app.health()['busy_owner'], 'batch')
                self.assertTrue(self.app.health()['any_busy'])
                with self.assertRaises(Conflict):
                    self.app.submit(request(), batch_owner='client-forged-token')
                with self.assertRaises(Conflict):
                    self.app.start_swarm({})
                frozen = self.app.evaluation.store.freeze(definition())
                with self.assertRaises(Conflict):
                    self.app.start_evaluation({'batch_id': frozen['id'], 'safety_confirmed': True})
                self.assertEqual(self.manager.stop(batch['id'], ACTOR, pause=True)['status'], 'pause_requested')
                self.assertEqual(self.manager.stop(batch['id'], ACTOR)['status'], 'stop_requested')
        finally:
            release.set()
            if self.manager.job:
                self.manager.job.join(5)
        self.assertFalse(self.app.health()['any_busy'])
        self.app.swarm.start.assert_not_called()

    def test_legacy_read_only_and_failed_history_unchanged(self):
        source = self.root/'system/automation/legacy-test'
        manifest = {'schema_version':ac.VERSION,'items':[{'case_id':'historical-F001'}]}
        atomic(source/'manifest.json', manifest)
        original = {'status': 'halted', 'total': 1, 'submitted': 1,
                    'status_counts': {'auto_qa_failed': 1}, 'items': [
                        {'case_id': manifest['items'][0]['case_id'], 'status': 'auto_qa_failed', 'episode_id': None}]}
        atomic(source/'summary.json', original)
        legacy = next(row for row in self.manager.list() if not row['managed'])
        with self.assertRaises(ac.BatchError):
            self.manager.start(legacy['id'], {}, ACTOR)
        with self.assertRaises(EvaluationConflict):
            self.manager.stop(legacy['id'], ACTOR)
        with self.assertRaises(ac.BatchError):
            self.manager.derive(legacy['id'], {'selection': 'failed'}, ACTOR)
        with self.assertRaises(ac.BatchError):
            self.manager.create({'manifest':manifest}, ACTOR)
        with self.assertRaises(ValueError):
            self.manager.create({'semantic_ids':['A001']}, ACTOR)
        self.assertEqual(json.loads((source/'summary.json').read_text()), original)

    def test_list_keeps_external_array_report_read_only(self):
        path = self.root/'system/automation/external/summary.json'
        rows = [{'group':'g01', 'episode_id':'example', 'status':'finished'}]
        atomic(path, rows)
        report = next(row for row in self.manager.list() if row['name']=='external')
        self.assertFalse(report['managed'])
        self.assertEqual(report['summary']['items'][0]['case_id'], 'g01')
        self.assertEqual(json.loads(path.read_text()), rows)


class CatalogCompatibilityTests(unittest.TestCase):
    def test_exact_release_and_all_400_cases_keep_fingerprints(self):
        ac.verify_catalog_sources()
        records = [json.loads(line) for category in ('F', 'A')
                   for line in (ac.CATALOG/f'instructions_{category}.jsonl').read_text().splitlines() if line.strip()]
        self.assertEqual(len(records), 400)
        manifest = ac.prepare_manifest([r['semantic_id'] for r in records], 'citysample', 'primary')
        self.assertEqual(len(manifest['items']), 400)
        with (ac.CATALOG/'case_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
            frozen = {r['case_id']: r['offline_plan_sha256'] for r in csv.DictReader(stream)}
        for item in manifest['items']:
            self.assertEqual(item['compiled_plan_sha256'], frozen[item['case_id']], item['case_id'])
            plan = compile_plan({**item['request'], 'safety_confirmed': True})
            self.assertEqual(ac.digest(plan), item['compiled_plan_sha256'], item['case_id'])

    def test_stale_or_broadened_record_rejected(self):
        snapshot = ac.load_json(ac.CATALOG/'source_snapshot.json')
        original = ac.load_json(ac.CONSOLE_COMPATIBILITY)
        variants = []
        bad = copy.deepcopy(original);bad['changes']['datasets/multidrone_language/service/planner.py'] = {}
        variants.append(bad)
        bad = copy.deepcopy(original);bad['source_snapshot_sha256'] = '0'*64
        variants.append(bad)
        bad = copy.deepcopy(original);next(iter(bad['changes'].values()))['after_sha256'] = '0'*64
        variants.append(bad)
        bad = copy.deepcopy(original);bad['dependencies'].pop(next(iter(bad['dependencies'])))
        variants.append(bad)
        bad = copy.deepcopy(original);bad['dependencies'][next(iter(bad['dependencies']))] = '0'*64
        variants.append(bad)
        for record in variants:
            with patch.object(ac, 'load_json', return_value=record):
                with self.assertRaises(ac.BatchError):
                    ac.console_compatibility(snapshot)
        ac.verify_catalog_sources()  # No real source record was edited by this test.


if __name__ == '__main__':
    unittest.main()
