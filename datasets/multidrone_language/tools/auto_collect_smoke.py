#!/usr/bin/env python3
"""Run exactly 10 isolated HTTP orchestration cases; NEVER start UE or produce real videos.

Uses the actual App/Store/Handler and compiler, but replaces Collector and scene availability.
There is deliberately no --server flag: this harness creates its own ephemeral loopback server.
"""
import argparse
from collections import Counter
import copy
from contextlib import ExitStack
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'service'))
import auto_collect as ac
import server as console
import runtime


class HarnessAPI(ac.LocalAPI):
    test_mode = True

    def __init__(self, port, output):
        super().__init__(f'http://127.0.0.1:{port}')
        self.output = output
        self.calls = []

    def request(self, method, path, payload=None):
        start = time.monotonic()
        record = {'time': ac.now(), 'method': method, 'path': path, 'mode': 'mock'}
        if payload is not None:
            record['payload_sha256'] = ac.digest(payload)
        try:
            result = super().request(method, path, payload)
            if path == '/api/health':
                record.update(collection_busy=result['collection_busy'], active_id=result['active_id'])
            if method == 'POST' and path == '/api/collections':
                record['episode_id'] = result['id']
            return result
        except Exception as exc:
            record['error'] = str(exc)
            raise
        finally:
            record['elapsed_s'] = round(time.monotonic()-start, 6)
            self.calls.append(record)
            with (self.output/'http_calls.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(ac.canonical(record)+'\n')


class QuietHandler(console.Handler):
    def log_message(self, *_):
        pass


def run_smoke(output, manifest_path=None, qa_fail_at=()):
    ac.require(all(type(n) is int and 1 <= n <= 10 for n in qa_fail_at), '模拟失败序号必须为1–10')
    qa_fail_at = set(qa_fail_at)
    policy = 'continue' if qa_fail_at else 'halt'
    output = Path(output).resolve()
    ac.require(not output.exists(), '测试输出已存在；请指定新目录，不覆盖历史证据')
    manifest = (ac.load_json(manifest_path) if manifest_path else
                ac.prepare_manifest(ac.DEFAULT_IDS.split(','), 'citysample', 'S00'))
    ac.validate_manifest(manifest)
    ac.require(len(manifest['items']) == 10, '该烟测固定验证 10 条')
    ac.require(Counter(r['semantic_id'][0] for r in manifest['items']) == {'A': 5, 'F': 5}, '需要 A/F 各 5 条')
    output.mkdir(parents=True)
    started = ac.now()
    activity = {'active': 0, 'max_active': 0, 'collector_runs': 0, 'state_transitions': []}
    lock = threading.Lock()

    class MockCollector:
        def __init__(self, scenes, directory, plan, publish, update, cancel):
            self.directory, self.plan, self.update, self.cancel = directory, plan, update, cancel

        def mark(self, status):
            with lock:
                activity['state_transitions'].append({'episode_id': self.directory.name, 'status': status})
            self.update(status=status, message='MOCK ONLY: no flight, no images, no video')

        def run(self):
            with lock:
                activity['active'] += 1
                activity['max_active'] = max(activity['max_active'], activity['active'])
                activity['collector_runs'] += 1
                injected_failure = activity['collector_runs'] in qa_fail_at
            try:
                ac.atomic_json(self.directory/'MOCK_ONLY.json', {
                    'mock': True, 'real_flight': False, 'video_files': 0,
                    'note': 'Synthetic executor used only to test automation; NOT training data.'})
                self.mark('collecting')
                time.sleep(.04)
                self.mark('encoding')
                time.sleep(.04)
                q = {'pass': not self.cancel.is_set() and not injected_failure, 'mock': True, 'synthetic': True,
                     'error': 'mock_cancelled' if self.cancel.is_set() else 'injected_qa_failure' if injected_failure else None,
                     'checks': {k: True for k in (*ac.REQUIRED_CHECKS, 'safe_landing_verified',
                                'obstacle_avoidance_healthy', 'swarm_routes_completed')},
                     'streams': {}, 'encoded': {},
                     'note': 'Checks are injected test signals, not measured flight/video evidence.'}
                ac.atomic_json(self.directory/'quality_report.json', q)
                self.update(status='pending_review', quality=q, message='MOCK ONLY: orchestration test complete')
                with lock:
                    activity['state_transitions'].append({'episode_id': self.directory.name, 'status': 'pending_review'})
                # Deliberately keep the worker busy after publishing terminal state.
                time.sleep(.08)
            finally:
                with lock:
                    activity['active'] -= 1

    stub_project = output/'MOCK_ONLY_not_a_real_scene.uproject'
    stub_project.write_text('{"mock": true, "launch_forbidden": true}\n')
    fake_scenes = {key: {**value, 'project': str(stub_project)} for key, value in console.SCENES.items()}
    report = {'schema_version': ac.VERSION, 'test_type': 'isolated_http_mock', 'started_at': started,
              'manifest_sha256': ac.digest(manifest), 'mode': 'mock',
              'injected_qa_failure_indices': sorted(qa_fail_at), 'qa_failure_policy': policy,
              'real_collection_submissions': 0, 'real_flights': 0, 'real_video_files': 0,
              'scene_availability': 'stubbed_not_verified',
              'limitations': ['No UE launch, AirSim RPC, physics, obstacle/landing validation, or video encoding.',
                              'Synthetic QA checks test branching only; samples must not enter the real dataset.'],
              'source_sha256': {str(p.relative_to(ac.DATASET)): ac.file_sha(p) for p in
                                (Path(ac.__file__), Path(__file__), ac.CATALOG/'source_snapshot.json')}}
    with ExitStack() as stack:
        scene_guard = stack.enter_context(patch.object(console.SceneManager, 'ensure', side_effect=AssertionError('UE launch forbidden')))
        rpc_guard = stack.enter_context(patch.object(runtime.airsim, 'MultirotorClient', side_effect=AssertionError('AirSim RPC forbidden')))
        process_guard = stack.enter_context(patch.object(runtime.subprocess, 'Popen', side_effect=AssertionError('Process launch forbidden')))
        approve_guard = stack.enter_context(patch.object(console.Store, 'approve', side_effect=AssertionError('Approval forbidden')))
        discard_guard = stack.enter_context(patch.object(console.Store, 'discard', side_effect=AssertionError('Discard forbidden')))
        stack.enter_context(patch.object(console, 'Collector', MockCollector))
        stack.enter_context(patch.object(console, 'SCENES', fake_scenes))
        app = console.App(output/'mock_service_data')
        original_health = app.health
        stack.enter_context(patch.object(app, 'health', side_effect=lambda: {
            **original_health(), 'automation_test_mode': ac.MOCK_MARKER}))
        server = console.Server(('127.0.0.1', 0), QuietHandler)
        server.app = app
        port = server.server_address[1]
        server.allowed_hosts = {f'127.0.0.1:{port}'}
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        api = HarnessAPI(port, output)
        try:
            runner = ac.BatchRunner(manifest, api, output/'batch', poll_seconds=.01,
                                    episode_timeout=30, batch_timeout=120, qa_failure_policy=policy)
            summary = runner.run()
            count_before_resume = len(api.calls)
            resumed = ac.BatchRunner(manifest, api, output/'batch', poll_seconds=.01,
                                     episode_timeout=30, batch_timeout=120, resume=True, qa_failure_policy=policy).run()
            entries = {r['id']: r for r in app.store.list()}
            state = ac.load_json(output/'batch/state.json')
            binding_checks = []
            for item, record in zip(manifest['items'], state['items']):
                entry = entries.get(record['episode_id'])
                binding_checks.append(bool(entry and ac.digest(entry['request']) == record['normalized_request_sha256']))
            calls = api.calls
            checks = {
                'ten_mock_cases_complete': summary['status'] == 'completed_pending_review' and summary['completed_items'] == 10,
                'expected_pass_and_failure_counts': summary['mock_auto_qa_passes'] == 10-len(qa_fail_at) and summary['auto_qa_failed'] == len(qa_fail_at),
                'negative_reports_retained': all(entries[r['episode_id']]['quality']['pass'] is False for r in state['items'] if r['status'] == 'auto_qa_failed'),
                'a5_f5': Counter(r['request']['instruction_class'] for r in entries.values()) == {'A': 5, 'F': 5},
                'exactly_ten_submission_posts': sum(r['method'] == 'POST' and r['path'] == '/api/collections' for r in calls) == 10,
                'ten_unique_episode_ids': len(entries) == 10 and len({r['episode_id'] for r in state['items']}) == 10,
                'case_to_request_binding': len(binding_checks) == 10 and all(binding_checks),
                'serial_only_max_concurrent_one': activity['max_active'] == 1,
                'all_samples_pending_review': len(entries) == 10 and all(r['status'] == 'pending_review' for r in entries.values()),
                'completed_resume_no_new_http': len(api.calls) == count_before_resume and resumed == summary,
                'worker_release_race_exercised': any(r['path'] == '/api/health' and r.get('collection_busy') for r in calls),
                'no_scene_start': scene_guard.call_count == 0,
                'no_airsim_rpc': rpc_guard.call_count == 0,
                'no_process_launch': process_guard.call_count == 0,
                'no_approve_or_discard': approve_guard.call_count == 0 and discard_guard.call_count == 0,
                'no_real_video_files': not list(output.rglob('*.mp4')),
                'real_pass_count_zero': summary['real_auto_qa_passes'] == 0,
            }
            report.update(checks=checks, passed=all(checks.values()), summary=summary,
                          mock_cases_passed=summary['mock_auto_qa_passes'], activity=activity,
                          cases=[{'case_id': item['case_id'], 'semantic_id': item['semantic_id'],
                                  'instruction': item['request']['instruction'],
                                  'scene_id': item['scene_id'], 'spawn_profile_id': item['spawn_profile_id'],
                                  'spawn_positions_ned_m': item['request']['spawn_positions_ned_m'],
                                  'phase_count': item['phase_count'], 'episode_id': record['episode_id'],
                                  'status': record['status'], 'mock': True}
                                 for item, record in zip(manifest['items'], state['items'])])
        except BaseException as exc:
            report.update(passed=False, error=f'{type(exc).__name__}: {exc}', activity=activity)
            raise
        finally:
            app.cancel.set()
            if app.job:
                app.job.join(timeout=5)
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            report['finished_at'] = ac.now()
            ac.atomic_json(output/'smoke_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--qa-fail-at', type=int, nargs='*', default=[], help='隔离烟测故意QA失败的1–10序号，不访问真实采集')
    args = parser.parse_args()
    report = run_smoke(args.output, args.manifest, args.qa_fail_at)
    print(ac.canonical({k: report.get(k) for k in ('passed', 'test_type', 'mock_cases_passed',
                         'real_collection_submissions', 'real_flights', 'checks')}))
    print('Report:', args.output/'smoke_report.json')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
