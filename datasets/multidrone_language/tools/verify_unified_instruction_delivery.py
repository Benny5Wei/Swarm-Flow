#!/usr/bin/env python3
"""Read-only unified-entry acceptance; no simulator, model, network or writes.

Checks local evidence consistency, not independent labels or autonomous flight.
The legacy AF frozen catalog is intentionally NOT unfrozen by this delivery.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

from PIL import Image
from verify_visual_semantic_delivery import digest, safe, validate_preview, replay_source_hashes

FLAGS = ('execution_authorized', 'grounding_verified', 'feasibility_verified', 'research_accepted')
EXPECTED_CASES = {
    'F-missing-contract': 'needs_clarification',
    'A-unsupported': 'unsupported',
    'A-not-visible': 'target_not_visible',
    'A-conflicting-formation': 'contract_conflict',
    'fixed-flight-replay': 'decomposed_preview',
}
MODEL_ID = 'Qwen/Qwen2.5-VL-7B-Instruct'
REVISION = '643fa78f70fc5f7c445f6deedf27338629e464ea'
RELEASE_LOCK = '37e3de65bd2edc03e580a10fd159e0cc451805faffd252af9f1e10ae85793fe9'
PROTOCOL = 'qwen-json-staged-rgb-20261030-v4-explicit-contract'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, path):
    return json.loads(safe(root, path).read_text())


def verify_index(root, index, required=()):
    entries = index.get('files_sha256')
    require(isinstance(entries, dict) and bool(entries), 'empty or invalid evidence index')
    require(set(required).issubset(entries), 'required evidence is not indexed')
    for name, expected in entries.items():
        require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), 'invalid SHA256')
        require(digest(safe(root, name)) == expected, 'evidence hash mismatch: ' + name)
    return entries


def canonical_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def nonexecuting(result):
    require(all(result.get(k) is False for k in FLAGS), 'unsafe top-level claim')
    require(result.get('task_success', 'missing') is None, 'unverified task success')
    require(result.get('metric_geometry') is None, 'unverified metric geometry')
    geometry_holder = result.get('task_contract', result)
    require(geometry_holder.get('metric_geometry', 'missing') is None, 'missing geometry guard')
    require('phases' not in result, 'execution phases in semantic response')


def bind_visual_request(raw, result):
    context = raw['visual_context']
    expected = {
        'schema': 'rgb-grounded-instruction-request-v1',
        'instruction': raw['instruction'].strip(),
        'instruction_class': raw['instruction_class'],
        'fleet': [f'Drone{i + 1}' for i in range(raw['drone_count'])],
        **{k: context[k] for k in ('source', 'reference_view', 'formation_contract', 'continuation')},
    }
    require(result['request'] == expected, 'full visual request binding mismatch')
    return expected


def exact_wire_response(wire, download):
    require(wire == download, 'export lost exact wire JSON or nanosecond integers')
    return json.loads(wire)


def verify_record(stage, result, outer_entries):
    nonexecuting(result)
    validate_preview(result)
    ident = result['diagnostic_record_id']
    require(isinstance(ident, str) and re.fullmatch(r'VI_[0-9a-f]{16}', ident), 'bad record id')
    prefix = f'records/{ident}/'
    require(prefix + 'evidence-index.json' in outer_entries, 'record index not in delivery')
    require(read(stage, prefix + 'result.json') == result, 'response differs from record, including exact ns')
    require(read(stage, prefix + 'request.json') == result['request'], 'record request mismatch')
    require(read(stage, prefix + 'input-evidence.json') == result['observation'], 'record observation mismatch')
    index = read(stage, prefix + 'evidence-index.json')
    require(index.get('flight_executed') is False and index.get('research_accepted') is False, 'unsafe record index')
    required = {'result.json', 'request.json', 'input-evidence.json',
                'implementation/run_instruction_model.py', 'implementation/visual_instruction_stages.py',
                'implementation/visual_task_contract.py'}
    required.update(name + '.input.png' for name in result['request']['fleet'])
    entries = verify_index(stage / prefix, index, required)
    for name, expected in entries.items():
        require(outer_entries.get(prefix + name) == expected, 'record not bound to outer index: ' + name)
    observation = result['observation']
    require(observation['source_kind'] in ('live_paused_owned_scene_onboard_rgb', 'historical_lossy_fpv_video_replay'),
            'unsupported observation provenance')
    require(observation['observation_modality'] == 'RGB' and observation['source_read_only'] is True,
            'not read-only RGB input')
    require(observation['geometry_available'] is False, 'geometry claim promoted')
    require(set(observation['frames']) == set(result['request']['fleet']), 'incomplete observation fleet')
    for name in result['request']['fleet']:
        path = safe(stage, prefix + name + '.input.png')
        frame = observation['frames'][name]
        with Image.open(path) as image:
            require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (1920, 1080),
                    'unexpected native RGB size/type')
            require(image.size == (frame['width'], frame['height']), 'frame dimension mismatch')
            require(hashlib.sha256(image.tobytes()).hexdigest() == frame['rgb_sha256'], 'decoded RGB hash mismatch')
        require(frame['camera_name'] == '0' and type(frame['simulation_timestamp_ns']) is int,
                'camera/timestamp mismatch')
        if observation['source_kind'] == 'live_paused_owned_scene_onboard_rgb':
            require(digest(path) == frame['png_sha256'], 'live PNG evidence mismatch')
            settings = read(stage, 'sources/live-airsim-settings.json')
            require(canonical_hash(settings) == observation['airsim_settings_sha256'], 'live settings binding mismatch')
            camera = {'defaults': settings['CameraDefaults'],
                      'onboard': settings['Vehicles'][name].get('Cameras', {}).get('0', {})}
            require(canonical_hash(camera) == frame['camera_configuration_sha256'], 'live camera fingerprint mismatch')
    model = result['model']
    require(model['model_id'] == MODEL_ID and model['revision'] == REVISION, 'model changed')
    require(model['release_lock_sha256'] == RELEASE_LOCK, 'release lock changed')
    require(model['runtime']['protocol_version'] == PROTOCOL, 'prompt protocol changed')
    for field, name in [('worker_sha256', 'run_instruction_model.py'),
                        ('stage_protocol_sha256', 'visual_instruction_stages.py')]:
        require(model[field] == digest(safe(stage, prefix + 'implementation/' + name)), 'model implementation mismatch')


def verify_replay_source(stage, raw, result, outer_entries):
    import av
    episode = raw['visual_context']['episode_id']
    require(episode == 'UI_a2f6a344f7fd406a' and
            result['request']['source'] == {'type': 'fpv_video', 'frame_index': 180}, 'fixed replay changed')
    obs = result['observation']
    hashes = replay_source_hashes(obs, result['request']['fleet'])
    prefix = 'sources/replay/' + episode + '/'
    for relative, expected in hashes.items():
        require(outer_entries.get(prefix + relative) == expected and
                digest(safe(stage, prefix + relative)) == expected, 'replay source binding mismatch')
    manifest = read(stage, prefix + 'manifest.json')
    require(manifest['status'] == 'pending_review', 'replay sample was silently accepted')
    for name, evidence in obs['frames'].items():
        require(evidence['frame_index'] == 180 and evidence['recorded_hash_matches_decoded_rgb'] is None,
                'replay frame changed or lossy decode misrepresented')
        with safe(stage, prefix + f'video/{name}/timestamps.csv').open() as stream:
            row = list(csv.DictReader(stream))[180]
        require(int(row['frame']) == 180 and int(row['simulation_timestamp_ns']) == evidence['simulation_timestamp_ns'],
                'replay timestamp binding mismatch')
        require(row['image_sha256'] == evidence['recorded_source_image_sha256'], 'source capture hash mismatch')
        with av.open(str(safe(stage, prefix + evidence['video_path']))) as container:
            decoded = next((frame for i, frame in enumerate(container.decode(video=0)) if i == 180), None)
        require(decoded is not None and decoded.pts == evidence['pts'] and str(decoded.time_base) == evidence['time_base'],
                'replay decoded PTS mismatch')
        require(hashlib.sha256(decoded.to_image().convert('RGB').tobytes()).hexdigest() == evidence['rgb_sha256'],
                'replay RGB differs from fixed source frame')


def validate_final_state(result):
    require(result['read_only'] is True and result['paused'] is True, 'final state not paused/read-only')
    require(result['flight_submitted_this_stage'] is False and result['flight_readiness_verified'] is False,
            'unexpected flight or readiness claim')
    samples = result['samples']
    require(len(samples) == 2 and samples[0]['vehicles'] == samples[1]['vehicles'] == result['vehicles'],
            'paused states changed or final summary differs')
    require(result['paused_state_unchanged'] is True, 'paused state not stable')
    require((datetime.fromisoformat(samples[1]['recorded_at_utc']) -
             datetime.fromisoformat(samples[0]['recorded_at_utc'])).total_seconds() >= 1, 'sampling interval too short')
    require(samples[1]['health'] == result['health'], 'final health summary differs')
    for sample in samples:
        health = sample['health']
        require(sample['paused'] is True and not health['any_busy'] and health['error'] is None and
                health['mode'] == 'real' and health['scene']['status'] == 'ready', 'service not idle/paused')
    require(samples[0]['health']['scene']['pid'] == samples[1]['health']['scene']['pid'], 'scene changed')
    require(set(result['vehicles']) == {'Drone1', 'Drone2', 'Drone3'}, 'unexpected fleet')
    for vehicle in result['vehicles'].values():
        require(vehicle['api_control'] is False and type(vehicle['timestamp_ns']) is int, 'control/timestamp unsafe')
        speed = vehicle['speed_m_s']
        values = vehicle['linear_velocity_m_s'] + vehicle['local_position_ned_m']
        require(len(values) == 6 and all(math.isfinite(v) for v in values), 'invalid dynamics snapshot')
        require(math.isfinite(speed) and speed >= 0 and
                math.isclose(speed, math.sqrt(sum(v * v for v in vehicle['linear_velocity_m_s']))), 'speed misreported')
    zero = all(vehicle['speed_m_s'] == 0 for vehicle in result['vehicles'].values())
    require(result['zero_velocity_verified'] is zero, 'paused velocity silently rounded/claimed zero')


def verify(stage):
    # Do not resolve() before safe(): doing so would hide a symlink root.
    stage = Path(stage).absolute()
    checks, errors = [], []
    index = read(stage, 'evidence-index.json')
    entries = index['files_sha256']

    def check(name, function):
        try:
            function()
            checks.append({'name': name, 'pass': True})
        except Exception as exc:
            checks.append({'name': name, 'pass': False, 'error': str(exc)})
            errors.append(name + ': ' + str(exc))

    def file(relative):
        require(relative in entries, 'unindexed evidence used: ' + relative)
        return safe(stage, relative)

    def load(relative):
        return json.loads(file(relative).read_text())

    def integrity():
        require(index['schema'] == 'unified-instruction-delivery-index-v1', 'bad delivery schema')
        verify_index(stage, index, ['REPORT.md', 'implementation/tools/verify_unified_instruction_delivery.py',
                                   'implementation/tools/verify_visual_semantic_delivery.py',
                                   'implementation/service/instruction_plan.py',
                                   'implementation/service/tests/test_unified_instruction_delivery.py'])
    check('indexed_local_evidence_integrity', integrity)

    def code():
        html = file('implementation/frontend/index.html').read_text()
        workflow = file('implementation/frontend/instruction-workflow.js').read_text()
        app = file('implementation/frontend/app.js').read_text()
        require('id="instructionMode"' not in html and 'instructionMode' not in workflow, 'manual mode remains')
        require("api('/api/plan'" in app and "'/api/plan'" in workflow, 'not the original unified endpoint')
        require('latest=responseText' in workflow and "semanticRaw').textContent=responseText" in workflow,
                'wire JSON not preserved')
        require('resolve_plan_request' in file('implementation/service/server.py').read_text(), 'server route missing')
    check('frozen_implementation_single_entry', code)

    def regressions():
        for name, count in [('visual-regression-attempt01.log', 164), ('collection-regression-attempt01.log', 98)]:
            log = file(name).read_text()
            require(re.search(r'Ran ' + str(count) + r' tests in ', log) and re.search(r'\nOK\s*$', log),
                    'regression failed: ' + name)
        for name in ['node-attempt01.log', 'legacy-node.log', 'other-node.log']:
            log = file(name).read_text()
            require(('PASS' in log or '# pass' in log) and 'FAIL' not in log, 'frontend regression failed')
        log = file('verifier-selftests.log').read_text()
        require(re.search(r'Ran \d+ tests in ', log) and re.search(r'\nOK\s*$', log), 'checker selftests failed')
        parity = load('legacy-script-parity.json')
        require(parity['pass'] is True and len(parity['cases']) == 40, 'legacy compiler output drift')
    check('targeted_regressions_and_legacy_compiler_parity', regressions)

    def fixture():
        report = load('browser-attempt01/report.json')
        require(report['kind'] == 'isolated_real_browser_synthetic_model' and report['pass'] is True,
                'fixture browser failed or scope mislabeled')
        require(len(report['checks']) == 15 and not report['script_errors'] and report['real_flight'] is False,
                'fixture browser scope changed')
    check('isolated_browser_labeled_not_real_visual_accuracy', fixture)

    def browser():
        prefix = 'production-browser-attempt01/'
        report = load(prefix + 'report.json')
        require(report['pass'] is True and report['synthetic_model'] is False and report['flight_submitted'] is False,
                'production browser failed')
        require(len(report['checks']) == 15 and report['calls'] == ['/api/plan'] * 3, 'browser used other instruction APIs')
        result = exact_wire_response(file(prefix + 'response.json').read_bytes(), file(prefix + 'download.json').read_bytes())
        request = load('live-request.json')['request']
        validate_preview(result, request, {'status': 'decomposed_preview',
                         'intent': {'action': 'bypass', 'target_relation': 'left', 'route_side': 'right'}})
        verify_record(stage, result, entries)
        require(result['diagnostic_record_id'] == report['record_id'], 'browser record mismatch')
        require(result['observation']['source_kind'] == 'live_paused_owned_scene_onboard_rgb', 'not owned native RGB')
    check('real_browser_RGB_semantics_exact_download_and_frozen_record', browser)

    def api_cases():
        report, cases = load('production-api/report.json'), load('production-api/cases.json')
        require(report['pass'] is True and len(cases) == len(report['cases']) == 5, 'production API suite incomplete')
        require(report['scope'] == 'development_regression_not_held_out_accuracy' and
                report['entry'] == '/api/plan' and report['flight_submitted'] is False, 'API scope changed')
        require({case['id']: case['expected_status'] for case in cases} == EXPECTED_CASES, 'case expectation drift')
        rows = {row['id']: row for row in report['cases']}
        require(set(rows) == set(EXPECTED_CASES), 'report cases missing or duplicated')
        for case in cases:
            prefix = 'production-api/' + case['id'] + '/'
            raw, result = load(prefix + 'request.json'), load(prefix + 'response.json')
            row = rows[case['id']]
            require(raw == case['request'] and result['status'] == case['expected_status'] == row['status'] and
                    row['expected_status'] == row['status'] and row['pass'] is True, 'case binding/status mismatch')
            require(row['record_id'] == result.get('diagnostic_record_id'), 'report record binding mismatch')
            nonexecuting(result)
            if case['id'] == 'F-missing-contract':
                require(result['schema'] == 'instruction-plan-clarification-v1' and result['model_invoked'] is False and
                        result['observation_captured'] is False and row['record_id'] is None, 'unneeded model or RGB')
                require(result['request'] == {k: raw[k] for k in ('scene_id', 'instruction_class', 'instruction', 'drone_count')},
                        'clarification request mismatch')
                require('visual_context.formation_contract' in result['required_fields'], 'missing F contract not clarified')
            else:
                bind_visual_request(raw, result)
                verify_record(stage, result, entries)
            if case['id'] == 'fixed-flight-replay':
                verify_replay_source(stage, raw, result, entries)
    check('real_negative_cases_and_fixed_source_replay', api_cases)

    def preserved():
        old = load('prior-delivery-recheck.log')
        require(old['pass'] is True and old['indexed_files'] == 1206, 'previous frozen delivery changed')
        catalog = load('legacy-catalog-state.json')
        require(catalog['before_this_change'] == catalog['current'] and catalog['current']['verified'] is False,
                'legacy catalog state changed')
        require(all(catalog[k] is False for k in ('catalog_mutated', 'compatibility_allowlist_mutated', 'batches_resumed')),
                'old batches/catalog were unfrozen')
        log = file('workspace-regression.log').read_text()
        require('Ran 22 tests' in log and 'FAILED (failures=1)' in log and
                'test_roles_read_only_validation_and_hidden_source_files' in log, 'historical failure not disclosed')
    check('prior_evidence_preserved_and_preexisting_catalog_failure_disclosed', preserved)

    def final_state():
        validate_final_state(load('post-state.json'))
        attempt = load('post-state-assumption-failure.json')
        require(attempt['initial_zero_velocity_assertion_passed'] is False, 'initial zero-velocity failure hidden')
    check('final_service_idle_stable_paused_no_flight_no_readiness_claim', final_state)
    return {'schema': 'unified-instruction-delivery-verification-v1', 'pass': not errors,
            'checks': checks, 'errors': errors, 'indexed_files': len(entries), 'research_accepted': False,
            'visual_autonomous_flight_verified': False, 'flight_readiness_verified': False,
            'legacy_frozen_catalog_compatible': False, 'scope': 'unified_instruction_semantic_entry_only',
            'integrity_scope': 'local_hash_consistency_not_external_signature_or_ground_truth'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.stage)
    except Exception as exc:
        result = {'pass': False, 'errors': [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['pass'] else 1)


if __name__ == '__main__':
    main()
