"""Offline workspace regression. Every mutation uses a TemporaryDirectory.

No real Collector/SceneManager, flight, production sample review, or registered
production strategy is invoked. Small MP4s and policy traces are synthetic fixtures.
"""
import copy
import csv
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit
import zipfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from console_auth import Accounts, LoginRequired
from console_portal import sample_trajectory, csv_bytes, metric_distributions
from evaluation import EvaluationConflict
from runtime import VideoSink, dump
from server import App, Handler, Server, Conflict
from test_service import request, compile_plan
from test_evaluation import definition, FakeAdapter
import auto_collect as ac
import console_exports as exports_module
from release_fixture import write_timelines

ACTOR = {'username': 'isolated-reviewer', 'role': 'admin', 'authenticated': True}
PASSWORD = 'temporary-test-password-2026'


class ConsoleFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='console-unit-only-')
        self.root = Path(self.tmp.name)
        swarm = MagicMock()
        swarm.busy.return_value = False
        swarm.status.return_value = {'busy': False}
        swarm.episodes.return_value = []
        self.app = App(self.root, swarm=swarm)
        self.portal = self.app.portal
        self.collector = patch('server.Collector', side_effect=AssertionError('No Collector in workspace unit tests'))
        self.collector.start()
        self.addCleanup(self.collector.stop)
        self.addCleanup(self.tmp.cleanup)

    def sample(self, passed=False, saved=False, category='F', text=None, stage_only=False):
        raw = request(1, category, text)
        raw['capture'] = {'third_person_native_resolution': '1920×1080'}
        plan = compile_plan(raw)
        ident, directory = self.app.store.create(plan)
        quality = {'pass': bool(passed or saved), 'synthetic': True, 'encoded': {},
                   'checks': {'execution_completed': bool(passed or saved)}}
        for name in ('Drone1', 'overview'):
            if saved:
                sink = VideoSink(directory/'video'/name, 1920, 1080)
                out = io.BytesIO()
                Image.new('RGB', (1920, 1080), color='navy').save(out, 'PNG')
                try:
                    for i in range(2):
                        sink.add(out.getvalue(), 1_000_000_000+i*200_000_000, 1_000_000_000)
                finally:
                    sink.close()
                quality['encoded'][name] = {'frames': 2}
        dump(directory/'config/resolved-execution-plan.json', plan)
        dump(directory/'quality_report.json', quality)
        (directory/'actions.jsonl').write_text('{"fixture":"isolated synthetic only"}\n')
        (directory/'trajectory').mkdir()
        (directory/'trajectory/all_drones.csv').write_text(
            'simulation_elapsed_s,drone_id,x_ned_m,y_ned_m,z_ned_m,phase\n'
            '0,Drone1,0,0,-0.3,0\n0.02,Drone1,0,0,-1.3,1\n')
        self.app.store.update(ident, status='pending_review', quality=quality)
        if saved:
            write_timelines(directory, ['Drone1'])
            if stage_only:
                return ident, directory
            self.portal.decide(ident, {'revision': 0, 'reviewer_decision': 'pass',
                                     'notes': 'synthetic test fixture, not real data'}, ACTOR, True)
            directory, _ = self.app.store.get(ident)
        return ident, directory

    def wait_export(self, ident):
        self.portal.exports.job.join(10)
        self.assertFalse(self.portal.exports.job.is_alive())
        return self.portal.exports.status(ident, ACTOR)


class AccountTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.accounts = Accounts(tmp.name)

    def bootstrap(self):
        self.accounts.put({'username': 'admin-test', 'password': PASSWORD, 'role': 'viewer'}, bootstrap=True)
        return 'swarm_session='+self.accounts.login({'username': 'admin-test', 'password': PASSWORD}, 'peer')

    def test_local_mode_required_mode_and_bootstrap(self):
        self.assertEqual(self.accounts.identity('')['role'], 'admin')
        self.accounts.required = True
        with self.assertRaises(LoginRequired):
            self.accounts.identity('')
        cookie = self.bootstrap()
        self.assertEqual(self.accounts.identity(cookie)['role'], 'admin')
        with self.assertRaises(PermissionError):
            self.accounts.put({'username': 'other', 'password': PASSWORD}, bootstrap=True)
        self.assertEqual(os.stat(self.accounts.path).st_mode & 0o777, 0o600)
        self.assertNotIn(PASSWORD, self.accounts.path.read_text())
        self.assertNotIn('hash', json.dumps(self.accounts.list()))

    def test_last_admin_session_invalidation_and_disabled(self):
        cookie = self.bootstrap()
        for raw in ({'role': 'viewer'}, {'role': 'admin', 'disabled': True}):
            with self.assertRaises(ValueError):
                self.accounts.put({'username': 'admin-test', **raw})
        self.accounts.put({'username': 'second-admin', 'role': 'admin', 'password': PASSWORD})
        self.accounts.put({'username': 'admin-test', 'role': 'viewer'})
        with self.assertRaises(LoginRequired):
            self.accounts.identity(cookie)
        cookie = 'swarm_session='+self.accounts.login({'username': 'admin-test', 'password': PASSWORD}, 'peer')
        self.assertEqual(self.accounts.identity(cookie)['role'], 'viewer')
        self.accounts.put({'username': 'admin-test', 'role': 'viewer', 'disabled': True})
        with self.assertRaises(LoginRequired):
            self.accounts.login({'username': 'admin-test', 'password': PASSWORD}, 'peer')

    def test_expiration_logout_and_role_matrix(self):
        cookie = self.bootstrap()
        key = self.accounts.token_key(cookie)
        self.accounts.sessions[key]['expires'] = 0
        with self.assertRaises(LoginRequired):
            self.accounts.identity(cookie)
        cookie = 'swarm_session='+self.accounts.login({'username': 'admin-test', 'password': PASSWORD}, 'peer')
        self.accounts.logout(cookie)
        with self.assertRaises(LoginRequired):
            self.accounts.identity(cookie)
        for role in Accounts.roles:
            for permission in ('read', 'operate', 'review', 'admin'):
                allowed = (permission == 'read' or role == 'admin' or
                           (role, permission) in [('operator', 'operate'), ('reviewer', 'review')])
                if allowed:
                    Accounts.authorize({'role': role}, permission)
                else:
                    with self.assertRaises(PermissionError):
                        Accounts.authorize({'role': role}, permission)

    def test_invalid_types_and_throttle(self):
        self.bootstrap()
        for password in (False, [], None, 12):
            with self.assertRaises(ValueError):
                self.accounts.put({'username': 'admin-test', 'role': 'admin', 'password': password})
        with self.assertRaises(LoginRequired):
            self.accounts.login([], 'peer')
        with patch('console_auth.hashlib.pbkdf2_hmac', return_value=b'invalid'):
            for _ in range(10):
                with self.assertRaises(LoginRequired):
                    self.accounts.login({'username': 'missing', 'password': 'wrong'}, 'throttle-peer')
        with self.assertRaisesRegex(LoginRequired, '尝试过多'):
            self.accounts.login({'username': 'admin-test', 'password': PASSWORD}, 'throttle-peer')


class DatasetTests(ConsoleFixture):
    def test_workflow_metadata_and_old_request_compatibility(self):
        raw = request(1)
        plan = self.app.compile(raw)
        self.assertIsNone(plan['collection_type'])
        self.assertEqual(self.app.compile(dict(raw, collection_type='type1')), plan)
        self.assertEqual(plan['request'], compile_plan(raw)['request'])
        for bad in ('type2', 'other', None):
            with self.assertRaisesRegex(ValueError, 'collection_type'):
                self.app.compile(dict(raw, collection_type=bad))
        ident, directory = self.app.store.create(plan)
        path = directory/'manifest.json'
        self.assertIsNone(json.loads(path.read_text())['collection_type'])
        self.assertEqual(self.portal.dataset({'collection_type':['type1']})['total'], 0)
        self.assertEqual(self.portal.dataset({'collection_type':['type2']})['total'], 0)
        flat, _, _ = self.portal.export_dataset({'filters':{'collection_type':'unknown'}, 'format':'csv'})
        self.assertEqual(next(csv.DictReader(io.StringIO(flat.decode('utf-8-sig'))))['capture_workflow'], 'preset')
        # Simulate historical read views. Enrichment must not rewrite the archive.
        _, old = self.app.store.get(ident)
        del old['collection_type']
        del old['capture_workflow']
        before = path.read_bytes()
        self.assertEqual(self.portal.dataset({'collection_type':['unknown']})['total'], 1)
        old['provenance'] = {'kind':'batch'}
        self.assertIsNone(self.app.store.list()[0]['collection_type'])
        self.assertEqual(self.app.store.list()[0]['capture_workflow'], 'auto_collect')
        old['request']['selection_ref'] = {'id':'synthetic'}
        self.assertEqual(self.app.store.list()[0]['capture_workflow'], 'ue_picker')
        self.assertEqual(path.read_bytes(), before)

    def test_filter_paging_stats_and_selected_export_ignores_filters(self):
        first, _ = self.sample(passed=True)
        second, _ = self.sample(category='A', text='1架无人机起飞1米，向前飞行2米，然后落地。')
        self.portal.annotate(first, {'revision': 0, 'tags': ['selected'], 'notes': '=UNTRUSTED()'}, ACTOR)
        data = self.portal.dataset({'tag': ['selected'], 'page_size': ['1']})
        self.assertEqual(data['total'], 1)
        self.assertEqual(data['items'][0]['id'], first)
        self.assertEqual(data['stats']['qa_pass'], 1)
        self.assertEqual(data['stats']['qa_fail'], 1)
        body, _, _ = self.portal.export_dataset({'ids': [first], 'filters': {'class': 'A'}})
        self.assertEqual([r['id'] for r in json.loads(body)['samples']], [first])
        body, _, _ = self.portal.export_dataset({'filters': {'class': 'A'}})
        self.assertEqual([r['id'] for r in json.loads(body)['samples']], [second])
        body, _, _ = self.portal.export_dataset({'ids': [first], 'format': 'csv'})
        row = next(csv.DictReader(io.StringIO(body.decode('utf-8-sig'))))
        self.assertEqual(row['notes'], "'=UNTRUSTED()")
        with self.assertRaises(ValueError):
            self.portal.dataset({'page_size': ['101']})
        with self.assertRaises(KeyError):
            self.portal.export_dataset({'ids': ['UI_'+'0'*16]})

    def test_annotation_conflicts_and_authenticated_identity(self):
        ident, _ = self.sample()
        body = {'revision': 0, 'reviewer': 'forged-user', 'tags': ['x', 'x'],
                'markers': [{'time_s': 2, 'note': 'later'}, {'time_s': 0, 'note': 'first'}]}
        result = self.portal.annotate(ident, body, ACTOR)
        self.assertEqual(result['reviewer'], ACTOR['username'])
        self.assertEqual(result['tags'], ['x'])
        self.assertEqual(result['markers'][0]['time_s'], 0)
        with self.assertRaises(EvaluationConflict):
            self.portal.annotate(ident, body, ACTOR)
        for revision in (True, 0, '1'):
            with self.assertRaises(EvaluationConflict):
                self.portal.decide(ident, {'revision': revision}, ACTOR, False)
        with self.assertRaises(ValueError):
            self.portal.annotate(ident, {'revision': 1, 'markers': [{'time_s': float('nan'), 'note': 'bad'}]}, ACTOR)

    def assert_fail_without_reason(self, reason_fields):
        ident, directory = self.sample()
        result = self.portal.decide(
            ident, {'revision': 0, 'reviewer_decision': 'fail', **reason_fields}, ACTOR, False)
        self.assertEqual(result['status'], 'discarded')
        self.assertFalse(directory.exists())
        history = self.portal.reviews({'decision': ['fail'], 'q': [ident]})
        self.assertEqual(history['total'], 1)
        self.assertEqual(history['items'][0]['reason'], '')
        self.assertEqual(history['items'][0]['reviewer'], ACTOR['username'])
        self.assertFalse(history['items'][0]['media_retained'])

    def test_fail_accepts_omitted_reason(self):
        self.assert_fail_without_reason({})

    def test_fail_accepts_empty_reason(self):
        self.assert_fail_without_reason({'reason': ''})

    def test_fail_accepts_whitespace_reason(self):
        self.assert_fail_without_reason({'reason': '   '})

    def test_fail_history_survives_media_removal_with_provided_reason(self):
        ident, directory = self.sample()
        result = self.portal.decide(ident, {'revision': 0, 'reviewer_decision': 'fail',
                                          'reason': 'test-only missing evidence'}, ACTOR, False)
        self.assertEqual(result['status'], 'discarded')
        self.assertFalse(directory.exists())
        history = self.portal.reviews({'decision': ['fail'], 'q': ['missing evidence']})
        self.assertEqual(history['total'], 1)
        self.assertEqual(history['items'][0]['reviewer'], ACTOR['username'])
        self.assertFalse(history['items'][0]['media_retained'])

    def test_pass_preserves_original_gates_and_decision_snapshot(self):
        ident, _ = self.sample()
        with self.assertRaises(Conflict):
            self.portal.decide(ident, {'revision': 0}, ACTOR, True)
        ident, _ = self.sample(saved=True)
        self.portal.annotate(ident, {'revision': 0, 'notes': 'annotation updated AFTER decision'}, ACTOR)
        history = self.portal.reviews({'decision': ['pass']})
        self.assertEqual(history['total'], 1)
        self.assertNotIn('AFTER', history['items'][0]['notes'])
        self.assertTrue(history['items'][0]['media_retained'])
        with self.assertRaises(Conflict):
            self.portal.decide(ident, {'revision': 1}, ACTOR, False)

    def test_template_validation_and_safety_reset(self):
        raw = request()
        template = self.portal.save_template({'name': 'unit-test template', 'request': raw}, ACTOR)
        self.assertFalse(template['request']['safety_confirmed'])
        self.assertTrue(raw['safety_confirmed'])
        templates = self.portal.templates()
        self.assertEqual(templates, [template])
        with self.assertRaises(ValueError):
            self.portal.delete_template('builtin-F', ACTOR)
        self.portal.delete_template(template['id'], ACTOR)
        self.assertEqual(self.portal.templates(), [])
        with self.assertRaises(KeyError):
            self.portal.annotation('../secrets')

    def test_replay_missing_and_active_evidence(self):
        ident, path = self.sample()
        replay = self.portal.replay(ident)
        self.assertEqual(len(replay['trajectory']), 2)
        self.assertIsNone(replay['trajectory_metrics']['min_pair_distance_m'])
        self.assertEqual(replay['trajectory_metrics']['complete_frames'], 2)
        replay['trajectory'].clear()
        self.assertEqual(len(self.portal.replay(ident)['trajectory']), 2)
        self.app.store.update(ident, status='collecting')
        with self.assertRaises(EvaluationConflict):
            self.portal.replay(ident)

    def test_adapter_requires_fixed_trusted_id_and_does_not_fake_capability(self):
        self.assertFalse(self.portal.adapters()['capabilities']['configured'])
        with self.assertRaises(ValueError):
            self.portal.select_adapter({'id': 'test_evaluation:FakeAdapter'}, ACTOR)
        registry = self.root/'trusted-test-only.json'
        dump(registry, {'adapters': [{'id': 'isolated-unit-only', 'factory': 'test_evaluation:FakeAdapter'}]})
        self.portal.registry_path = registry
        with patch('console_portal.load_adapter', return_value=FakeAdapter()) as load:
            self.assertNotIn('factory', self.portal.adapters()['registered'][0])
            self.assertFalse(self.portal.adapters()['capabilities']['configured'])
            self.assertTrue(self.portal.select_adapter({'id': 'isolated-unit-only'}, ACTOR)['capabilities']['configured'])
            load.assert_called_once_with('test_evaluation:FakeAdapter')
        self.assertEqual(self.app.evaluation.store.list(), [])

    def test_evaluation_csv_and_distributions_include_failed_attempts(self):
        self.app.evaluation.adapter = FakeAdapter('learned')
        batch = self.app.evaluation.store.freeze(definition())
        self.app.evaluation.start(batch['id'])
        self.app.evaluation.job.join(5)
        self.assertFalse(self.app.evaluation.busy())
        data, _, _ = self.portal.evaluation_report({'batch_ids': [batch['id']]})
        report = json.loads(data)
        self.assertEqual(len(report['batches'][0]['attempts']), 6)
        self.assertIn('all_terminal', report['denominator'])
        self.assertTrue(report['comparable_protocol_and_cases'])
        data, _, _ = self.portal.evaluation_report({'batch_ids': [batch['id']], 'format': 'csv'})
        rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
        self.assertEqual(len(rows), 6)
        self.assertIn('f_formation_compliant', rows[0])
        self.assertIn('goal_error_m', rows[0])
        self.assertEqual(sum(r['status'] == 'completed' for r in rows), 4)
        self.assertTrue(any(r['error'] for r in rows if r['role'] == 'learned'))


class TrajectoryTests(unittest.TestCase):
    def test_per_drone_sampling_retains_endpoints_edges_and_full_pair_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'tracks.csv'
            for n in (2, 4, 10):
                names = [f'Drone{i+1}' for i in range(n)]
                frames = 25001//n+3
                with path.open('w', newline='') as output:
                    writer = csv.writer(output)
                    writer.writerow(['simulation_elapsed_s', 'drone_id', 'x_ned_m', 'y_ned_m', 'z_ned_m', 'phase'])
                    for i in range(frames):
                        for j, name in enumerate(names):
                            y = .25 if i == 17 and j == 1 else j*3
                            writer.writerow([i/30, name, i/30, y, -3, 'before' if i < 19 else 'after'])
                    writer.writerow(['nan', names[0], 1, 2, 3, 'bad'])
                    writer.writerow([1, 'unexpected', 1, 2, 3, 'bad'])
                result = sample_trajectory(path, names)
                self.assertTrue(result['sampled'])
                self.assertEqual(result['invalid_rows'], 2)
                self.assertEqual(result['trajectory_metrics']['complete_frames'], frames)
                self.assertEqual(result['trajectory_metrics']['min_pair_distance_m'], .25)
                for name in names:
                    points = [r for r in result['trajectory'] if r['drone'] == name]
                    self.assertEqual(points[0]['t'], 0)
                    self.assertEqual(points[-1]['t'], (frames-1)/30)
                    self.assertIn(18/30, [r['t'] for r in points])
                    self.assertIn(19/30, [r['t'] for r in points])
                    self.assertLessEqual(len(points), 24000//n+4)

    def test_missing_values_are_not_zero_and_formula_cells_are_escaped(self):
        attempts = [{'role': 'teacher', 'status': 'completed', 'scores': {'goal_error_m': 2}},
                    {'role': 'teacher', 'status': 'failed', 'scores': {}},
                    {'role': 'teacher', 'status': 'completed', 'scores': {'goal_error_m': 4}},
                    {'role': 'teacher', 'status': 'running', 'scores': {'goal_error_m': 999}},
                    {'role': 'teacher', 'status': 'cancelled', 'scores': {'goal_error_m': float('nan')}}]
        result = metric_distributions(attempts)['teacher']['goal_error_m']
        self.assertEqual((result['observed'], result['missing'], result['p50']), (2, 2, 3))
        self.assertEqual(sum(b['count'] for b in result['histogram']), 2)
        self.assertIsNone(metric_distributions([])['baseline']['min_clearance_m']['mean'])
        data = csv_bytes([{'value': '=FORMULA()'}, {'value': '\t+FORMULA()'}, {'value': -2}], ['value'])
        values = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
        self.assertTrue(values[0]['value'].startswith("'="))
        self.assertTrue(values[1]['value'].startswith("'\t+"))
        self.assertEqual(values[2]['value'], '-2')


class ArchiveTests(ConsoleFixture):
    def test_legacy_zip_projects_without_modifying_the_archive(self):
        import shutil
        ident,_ = self.sample(saved=True)
        other = self.root/'legacy-fixture'
        legacy = other/'runs/2026-11-11'/ident
        shutil.copytree(self.app.store.evidence_directory(ident), legacy)
        manifest = json.loads((legacy/'manifest.json').read_bytes())
        manifest.pop('release_format'); manifest['path'] = str(legacy)
        dump(legacy/'manifest.json',manifest)
        before = {f.relative_to(legacy): hashlib.sha256(f.read_bytes()).hexdigest() for f in legacy.rglob('*') if f.is_file()}
        app = App(other, swarm=self.app.swarm)
        record = app.portal.exports.create({'ids':[ident]}, ACTOR)
        app.portal.exports.job.join(10)
        with zipfile.ZipFile(app.portal.exports.download(record['id'],ACTOR)) as archive:
            self.assertEqual(set(archive.namelist()),{'EXPORT.json','FILES.sha256.json',f'samples/{ident}/episode.json',
                                                      f'samples/{ident}/video/Drone1.mp4',f'samples/{ident}/video/overview.mp4'})
            self.assertNotIn(ACTOR['username'].encode(),archive.read(f'samples/{ident}/episode.json'))
        self.assertEqual(before,{f.relative_to(legacy): hashlib.sha256(f.read_bytes()).hexdigest() for f in legacy.rglob('*') if f.is_file()})

    def test_complete_zip_checksums_acl_and_sources_unchanged(self):
        ident, path = self.sample(saved=True)
        before = {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in path.rglob('*') if p.is_file()}
        record = self.portal.exports.create({'ids': [ident]}, ACTOR)
        result = self.wait_export(record['id'])
        self.assertEqual(result['status'], 'ready', result)
        self.assertEqual(result['completed_files'], result['file_count'])
        with self.assertRaises(PermissionError):
            self.portal.exports.download(record['id'], {'username': 'other', 'role': 'viewer'})
        archive_path = self.portal.exports.download(record['id'], ACTOR)
        with zipfile.ZipFile(archive_path) as archive:
            checksums = json.loads(archive.read('FILES.sha256.json'))
            self.assertEqual(len(checksums), len(before))
            self.assertEqual(set(archive.namelist()), {f'samples/{ident}/{name}' for name in before}|{'EXPORT.json','FILES.sha256.json'})
            self.assertNotIn(ACTOR['username'],archive.read('EXPORT.json').decode())
            self.assertEqual(json.loads(archive.read('EXPORT.json'))['status'], 'ready')
            for row in checksums:
                content = archive.read(row['path'])
                self.assertEqual(hashlib.sha256(content).hexdigest(), row['sha256'])
                self.assertEqual(len(content), row['bytes'])
        after = {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in path.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(os.stat(archive_path).st_mode & 0o777, 0o600)
        self.portal.exports.records[record['id']]['expires_epoch'] = 0
        with self.assertRaises(KeyError):
            self.portal.exports.download(record['id'], ACTOR)

    def test_pending_duplicate_invalid_and_busy_exports_rejected(self):
        ident, _ = self.sample()
        for raw in ({'ids': []}, {'ids': [ident, ident]}, {'ids': [ident]}, {'ids': [ident], 'include_video': 1}):
            with self.assertRaises(ValueError):
                self.portal.exports.create(raw, ACTOR)
        with patch.object(self.app, 'health', return_value={'any_busy': True}):
            with self.assertRaises(EvaluationConflict):
                self.portal.exports.create({'ids': [ident]}, ACTOR)

    def test_no_raw_frames_symlinks_large_archives_or_low_disk(self):
        ident, path = self.sample(saved=True)
        forbidden = path/'frame.PNG'
        forbidden.write_bytes(b'not a permitted raw image')
        with self.assertRaises(ValueError):
            self.portal.exports.create({'ids': [ident]}, ACTOR)
        forbidden.unlink()
        forbidden = path/'link.json'
        forbidden.symlink_to(self.root/'outside.json')
        with self.assertRaises(ValueError):
            self.portal.exports.create({'ids': [ident]}, ACTOR)
        forbidden.unlink()
        with patch.object(exports_module, 'MAX_BYTES', 1):
            with self.assertRaises(ValueError):
                self.portal.exports.create({'ids': [ident]}, ACTOR)
        with patch('console_exports.shutil.disk_usage', return_value=type('Space', (), {'free': 1})()):
            with self.assertRaises(EvaluationConflict):
                self.portal.exports.create({'ids': [ident]}, ACTOR)

    def test_metadata_only_zip_and_worker_failure(self):
        ident, path = self.sample(saved=True)
        record = self.portal.exports.create({'ids': [ident], 'include_video': False}, ACTOR)
        self.assertEqual(self.wait_export(record['id'])['status'], 'ready')
        with zipfile.ZipFile(self.portal.exports.download(record['id'], ACTOR)) as archive:
            self.assertFalse(any(name.endswith('.mp4') for name in archive.namelist()))
        # An expected source hash/mtime mismatch fails closed without altering media.
        fake = 'EXPORT_'+'f'*16
        self.portal.exports.records[fake] = {'id': fake, 'owner': ACTOR['username'], 'status': 'preparing',
            'expires_epoch': time.time()+100, 'completed_bytes': 0, 'completed_files': 0}
        self.portal.exports._work(fake, [(path/'episode.json', 'sample.json', 0, 0)], [], ACTOR)
        self.assertEqual(self.portal.exports.status(fake, ACTOR)['status'], 'failed')
        self.assertFalse((self.portal.exports.root/(fake+'.zip')).exists())
        self.assertTrue((path/'episode.json').is_file())


class HTTPTests(ConsoleFixture):
    def setUp(self):
        super().setUp()
        self.server = Server(('127.0.0.1', 0), Handler)
        self.server.app = self.app
        self.server.allowed_hosts = {f'127.0.0.1:{self.server.server_port}'}
        self.server.secure_cookie = False
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(5)

    def call(self, method, path, body=None, cookie='', headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        connection.request(method, path, body=json.dumps(body) if body is not None else None,
                           headers={'Content-Type': 'application/json', 'Cookie': cookie, **(headers or {})})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def test_required_auth_redirect_and_no_http_bootstrap_bypass(self):
        self.app.accounts.required = True
        for target in ('/', '/workspace/?sample=UI_0123456789abcdef&from=bookmark', '/evaluation/?batch=test'):
            code, headers, _ = self.call('GET', target)
            self.assertEqual(code, 303)
            redirect = urlsplit(headers['Location'])
            self.assertEqual(redirect.path, '/login/')
            self.assertEqual(parse_qs(redirect.query)['next'], [target])
        self.assertEqual(self.call('GET', '/api/console/dataset')[0], 401)
        self.assertEqual(self.call('POST', '/api/auth/users', {'username': 'admin', 'password': PASSWORD})[0], 401)
        status = json.loads(self.call('GET', '/api/auth/status')[2])
        self.assertTrue(status['bootstrap_required'])
        code, headers, _ = self.call('GET', '/login/')
        self.assertEqual(code, 200)
        self.assertEqual(headers['X-Frame-Options'], 'DENY')

    def test_compact_saved_replay_and_artifacts_after_restart(self):
        ident, _ = self.sample(saved=True, stage_only=True)
        code, _, body = self.call('POST',f'/api/staged/{ident}/approve',
                                  {'reviewer_decision':'pass','retain_raw_frames':False})
        self.assertEqual(code,200,body)
        public = Path(json.loads(body)['path'])
        self.server.app = App(self.root, swarm=self.app.swarm)
        code,_,body = self.call('GET',f'/api/console/samples/{ident}/replay')
        self.assertEqual(code,200,body)
        replay = json.loads(body)
        self.assertEqual(replay['source_rows'],4)
        self.assertEqual(set(replay['artifacts']),{'episode.json','video/Drone1.mp4','video/overview.mp4'})
        prefix = f'/api/artifacts/{ident}/'
        self.assertEqual(self.call('GET',prefix+'episode.json')[2], (public/'episode.json').read_bytes())
        code,_,part=self.call('GET',prefix+'video/Drone1.mp4',headers={'Range':'bytes=0-31'})
        self.assertEqual((code,part),(206,(public/'video/Drone1.mp4').read_bytes()[:32]))
        self.assertEqual(self.call('GET',prefix+'review.json')[0],404)

    def test_roles_read_only_validation_and_hidden_source_files(self):
        self.app.accounts.put({'username': 'admin', 'password': PASSWORD}, bootstrap=True)
        ident, _ = self.sample()
        for role in ('viewer', 'reviewer', 'operator'):
            self.app.accounts.put({'username': role, 'password': PASSWORD, 'role': role})
            status, headers, _ = self.call('POST', '/api/auth/login', {'username': role, 'password': PASSWORD})
            self.assertEqual(status, 200)
            self.assertIn('HttpOnly', headers['Set-Cookie'])
            self.assertIn('SameSite=Strict', headers['Set-Cookie'])
            cookie = headers['Set-Cookie'].split(';')[0]
            self.assertEqual(self.call('GET', '/api/console/dataset', cookie=cookie)[0], 200)
            self.assertEqual(self.call('GET', '/api/auth/users', cookie=cookie)[0], 403)
            self.assertEqual(self.call('GET', '/api/console/catalog', cookie=cookie)[0], 200)
            self.assertEqual(self.call('POST', '/api/console/catalog/request', {'semantic_id': 'F001'}, cookie)[0], 400)
            if role != 'operator':
                self.assertEqual(self.call('POST', '/api/collections', request(), cookie)[0], 403)
                self.assertEqual(self.call('POST', '/api/console/batches', {}, cookie)[0], 403)
            if role != 'reviewer':
                self.assertEqual(self.call('POST', f'/api/console/samples/{ident}/annotation', {'revision': 0}, cookie)[0], 403)
            self.assertEqual(self.call('GET', '/api/artifacts/'+ident+'/../../system/console/accounts.json', cookie=cookie)[0], 403)
            self.assertEqual(self.call('GET', '/shared/core.js', cookie=cookie)[0], 200)
        self.assertEqual(self.app.store.get(ident)[1]['status'], 'pending_review')

    def test_rejected_unread_post_closes_connection_without_logging_secret(self):
        secret = 'PASSWORD_MUST_NEVER_APPEAR_IN_REQUEST_LOG'
        raw = (f'POST /api/auth/login HTTP/1.1\r\nHost: 127.0.0.1:{self.server.server_port}\r\n'
               f'Origin: https://untrusted.invalid\r\nContent-Type: application/json\r\n'
               f'Content-Length: {len(secret)}\r\n\r\n{secret}').encode()
        logs = io.StringIO()
        with redirect_stderr(logs), socket.create_connection(('127.0.0.1', self.server.server_port), timeout=5) as conn:
            conn.sendall(raw)
            result = b''
            while True:
                part = conn.recv(65536)
                if not part:
                    break
                result += part
        self.assertIn(b'403', result)
        self.assertIn(b'Connection: close', result)
        self.assertNotIn(secret, logs.getvalue())
        self.assertEqual(result.count(b'HTTP/1.1'), 1)

    def test_new_static_routes_and_reports_have_no_missing_module(self):
        paths = ['/workspace/', '/workspace/app.js', '/workspace/data-tools.js', '/workspace/styles.css',
                 '/shared/spatial.js', '/shared/replay.js', '/shared/quality.js', '/shared/session.js',
                 '/evaluation/tools.js', '/evaluation/distributions.js', '/collection-tools.js',
                 '/visual-capture.js', '/instruction-workflow.js', '/capture-quality.js']
        for path in paths:
            with self.subTest(path=path):
                status, headers, content = self.call('GET', path)
                self.assertEqual(status, 200)
                self.assertTrue(content)
                self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        health = json.loads(self.call('GET', '/api/health')[2])
        self.assertEqual(health['console_version'], 'workspace-v1')
        self.assertFalse(health['any_busy'])


if __name__ == '__main__':
    unittest.main()
