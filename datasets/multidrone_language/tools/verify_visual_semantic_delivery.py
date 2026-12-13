#!/usr/bin/env python3
"""Read-only integrity and acceptance checks; never runs models or flight.

Hashes prove local bundle consistency, not third-party annotation/signature.
The final live suite is explicitly a development suite, not research acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

FORBIDDEN = {'waypoint', 'waypoints', 'world_position', 'target_world_ned_m',
             'flight_command', 'flight_commands', 'velocity', 'position_target', 'route_targets', 'phases'}


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe(root, relative):
    root = Path(root).absolute()
    rel = Path(relative)
    if root.is_symlink() or rel.is_absolute() or '..' in rel.parts:
        raise ValueError('unsafe evidence path: ' + str(relative))
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError('symlink evidence: ' + str(relative))
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('missing evidence: ' + str(relative))
    return path


def load(root, relative):
    return json.loads(safe(root, relative).read_text())


def validate_preview(result, request=None, expected=None):
    if request is not None and result.get('request') != request:
        raise ValueError('request binding mismatch')
    contract = result['task_contract']
    if contract.get('schema') not in ('rgb-visual-semantic-task-contract-v1', 'rgb-visual-semantic-task-contract-v2'):
        raise ValueError('missing task contract')
    ordered = contract['schema'] == 'rgb-visual-semantic-task-contract-v2'
    instruction_steps = validate_ordered_preview(result) if ordered else []
    for item in (result, contract):
        for key in ('execution_authorized', 'research_accepted'):
            if item.get(key) is not False:
                raise ValueError('unsafe claim: ' + key)
    for key in ('grounding_verified', 'feasibility_verified'):
        if contract.get(key) is not False:
            raise ValueError('unverified evidence promoted: ' + key)
    if contract.get('task_success', 'missing') is not None or contract.get('metric_geometry', 'missing') is not None:
        raise ValueError('unverified success/geometry promoted')
    for key in ('instruction', 'instruction_class', 'fleet', 'reference_view', 'formation_contract', 'continuation'):
        if contract.get(key) != result['request'].get(key):
            raise ValueError('contract mismatch: ' + key)
    steps = contract.get('semantic_steps', [])
    ids = ['confirm_target', 'check_contract', 'establish_feasibility', 'perform_visual_action', 'verify_completion', 'continue']
    if len(instruction_steps) > 1:
        ids = [f"step_{s['index']}_{name}" for s in instruction_steps for name in ids[:-1]] + ['continue']
    if [s.get('id') for s in steps] != ids:
        raise ValueError('incomplete semantic graph')
    for index, step in enumerate(steps):
        if (step.get('state') != 'blocked_pending_evidence' or step.get('control_output') is not False or
                step.get('depends_on') != ([] if index == 0 else [ids[index - 1]])):
            raise ValueError('executable or disconnected semantic graph')
    def walk(value):
        if isinstance(value, dict):
            if FORBIDDEN.intersection(value):
                raise ValueError('executable control fields in semantic contract')
            for key, child in value.items():
                if key in ('execution_authorized', 'grounding_verified', 'feasibility_verified',
                           'research_accepted', 'independently_verified', 'control_output') and child is not False:
                    raise ValueError('nested evidence or execution claim promoted')
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(contract)
    if expected:
        if result.get('status') != expected['status']:
            raise ValueError('unexpected result status')
        intent = (result.get('proposal') or {}).get('intent', {})
        for key, value in expected['intent'].items():
            if intent.get(key) != value or contract.get(key) != value:
                raise ValueError('wrong semantic slot: ' + key)
    return True


def validate_ordered_preview(result):
    """Separate acceptance checker; does not import the semantic graph builder."""
    contract, request = result['task_contract'], result['request']
    steps = (result.get('proposal') or {}).get('steps')
    declared = contract.get('instruction_steps')
    if not isinstance(steps, list) or not 1 <= len(steps) <= 3 or not isinstance(declared, list) or len(declared) != len(steps):
        raise ValueError('ordered proposal/contract step count mismatch')
    if ''.join(s.get('source_text', '') for s in steps) != request['instruction']:
        raise ValueError('ordered clauses lost or reordered instruction text')
    for index, (step, other) in enumerate(zip(steps, declared), start=1):
        if type(step.get('index')) is not int or step['index'] != index or other.get('index') != index:
            raise ValueError('noncontiguous instruction step index')
        if step['source_text'] != other.get('source_text') or step['intent'] != other.get('intent') or step['status'] != other.get('grounding_status'):
            raise ValueError('step proposal/contract mismatch')
        intent = step['intent']
        if not intent.get('target_phrase') or intent['target_phrase'] not in step['source_text']:
            raise ValueError('cross-step target borrowing')
        route = intent['route_phrase']
        if intent['route_side'] != 'unspecified' and (not route or route not in step['source_text'].replace(intent['target_phrase'], '\x00')):
            raise ValueError('step route borrowed target or another clause')
        selected = next((c for c in step['candidates'] if c['id'] == step['selected_candidate_id']), None)
        normalized = None if selected is None else {
            'observation_id': selected['id'], 'vehicle_name': selected['vehicle_name'],
            'bbox_xyxy': selected['bbox_xyxy'], 'description': selected['description'],
            'identity_scope': 'single_observation_only', 'independently_verified': False}
        if other.get('target') != normalized or (step['status'] == 'grounded') != (selected is not None):
            raise ValueError('step target is not its own selected candidate')
        if other['status'] not in ('decomposed_preview', 'needs_clarification', 'target_not_visible', 'unsupported', 'contract_conflict'):
            raise ValueError('unknown step preview status')
    states = [s['status'] for s in declared]
    status = next((s for s in ('unsupported', 'contract_conflict', 'needs_clarification', 'target_not_visible') if s in states), 'decomposed_preview')
    if result['status'] != status or contract['source_preview_status'] != status:
        raise ValueError('later step blocker omitted from overall status')
    if contract['target'] != declared[0]['target']:
        raise ValueError('first-step compatibility target mismatch')
    for key, value in declared[0]['intent'].items():
        if key != 'formation_requirement' and contract.get(key) != value:
            raise ValueError('first-step compatibility intent mismatch')
    graph = result.get('graph')
    if status != 'decomposed_preview':
        if graph is not None:
            raise ValueError('blocked ordered instruction retained a partial graph')
        return declared
    if not isinstance(graph, dict) or len(graph.get('instruction_steps', [])) != len(steps):
        raise ValueError('ordered graph lost target bindings')
    ids = []
    for step, binding in zip(steps, graph['instruction_steps']):
        selected = next(c for c in step['candidates'] if c['id'] == step['selected_candidate_id'])
        if binding['index'] != step['index'] or binding['source_text'] != step['source_text'] or binding['intent'] != step['intent']:
            raise ValueError('ordered graph changed instruction semantics')
        if any(binding['target_binding'].get(k) != v for k, v in selected.items()):
            raise ValueError('ordered graph silently reused another target')
        prefix = f"step_{step['index']}_" if len(steps) > 1 else ''
        ids.extend(prefix + name for name in ('confirm_target', 'check_contract', 'establish_feasibility',
                                              'perform_' + step['intent']['action'], 'verify_completion'))
    ids.append('continue')
    nodes = graph.get('nodes', [])
    if [n.get('id') for n in nodes] != ids or any(
            n.get('depends_on') != ([] if i == 0 else [ids[i-1]]) or n.get('state') != 'blocked_pending_evidence'
            for i, n in enumerate(nodes)):
        raise ValueError('ordered preview graph is incomplete or disconnected')
    return declared


def verify_record(data, ident, expected_result, delivery_entries):
    """Bind displayed RGB and model protocol to the frozen inference record."""
    from PIL import Image
    if not re.fullmatch(r'VI_[0-9a-f]{16}', ident):
        raise ValueError('invalid record ID')
    prefix = 'system/visual_instructions/' + ident + '/'
    result = load(data, prefix + 'result.json')
    if result != expected_result:
        raise ValueError('response differs from stored record')
    index = load(data, prefix + 'evidence-index.json')
    for relative, expected in index['files_sha256'].items():
        path = safe(data, prefix + relative)
        if digest(path) != expected or delivery_entries.get(prefix + relative, {}).get('sha256') != expected:
            raise ValueError('record missing from delivery index or tampered: ' + relative)
    for vehicle in result['request']['fleet']:
        evidence = result['observation']['frames'][vehicle]
        if evidence.get('camera_name') != '0':
            raise ValueError('not onboard camera 0')
        with Image.open(safe(data, prefix + vehicle + '.input.png')) as image:
            if image.format != 'PNG' or image.mode != 'RGB' or image.size != (evidence['width'], evidence['height']):
                raise ValueError('RGB format/size mismatch')
            if hashlib.sha256(image.tobytes()).hexdigest() != evidence['rgb_sha256']:
                raise ValueError('RGB pixels are not the model observation')
    identity = result['model']
    for field, name in [('worker_sha256','run_instruction_model.py'), ('stage_protocol_sha256','visual_instruction_stages.py')]:
        if identity[field] != digest(safe(data, prefix + 'implementation/' + name)):
            raise ValueError('inference implementation fingerprint mismatch')
    safe(data, prefix + 'implementation/visual_task_contract.py')
    return True



def validate_sequence(result, request, indices):
    """The local association diagnostic must not become an identity/control claim."""
    if result.get('sequence_request') != request or request.get('frame_indices') != indices:
        raise ValueError('sequence request or fixed-frame policy mismatch')
    if result.get('processed_frame_indices') != indices:
        raise ValueError('sequence frames were skipped/reselected')
    for key in ('execution_authorized', 'grounding_verified', 'feasibility_verified',
                'target_identity_verified', 'research_accepted', 'online_tracking_verified',
                'geometry_available'):
        if result.get(key) is not False:
            raise ValueError('unverified sequence claim: ' + key)
    if result.get('task_success', 'missing') is not None:
        raise ValueError('sequence cannot establish task success')
    if result.get('status') != 'association_candidate':
        raise ValueError('this delivery must preserve its recorded diagnostic status')
    steps = result.get('steps', [])
    if [step.get('frame_index') for step in steps] != indices[1:]:
        raise ValueError('sequence step/frame mismatch')
    if any(step.get('target_identity_verified') is not False for step in steps):
        raise ValueError('step promoted an association to verified identity')
    validate_preview(result['seed_preview'], request['request'],
                     {'status': 'decomposed_preview', 'intent': {
                         'action': 'bypass', 'target_relation': 'left', 'route_side': 'right'}})
    return True


def verify_sequence_record(data, result, entries):
    from PIL import Image
    ident = result.get('diagnostic_record_id', '')
    if not re.fullmatch(r'VIS_[0-9a-f]{16}', ident):
        raise ValueError('invalid sequence record ID')
    prefix = 'system/visual_instructions/' + ident + '/'
    if load(data, prefix + 'result.json') != result:
        raise ValueError('sequence response differs from frozen record')
    index = load(data, prefix + 'evidence-index.json')
    for relative, expected in index['files_sha256'].items():
        path = safe(data, prefix + relative)
        if digest(path) != expected or entries.get(prefix + relative, {}).get('sha256') != expected:
            raise ValueError('sequence record missing or tampered: ' + relative)
    previous = None
    reference = result['sequence_request']['request']['reference_view']['vehicle_name']
    for position, frame in enumerate(result['processed_frame_indices']):
        folder = prefix + f'frames/{frame:08d}/'
        observation = load(data, folder + 'observation.json')
        if observation['source_kind'] != 'historical_lossy_fpv_video_replay':
            raise ValueError('sequence source was promoted to native RGB')
        for vehicle in result['sequence_request']['request']['fleet']:
            evidence = observation['frames'][vehicle]
            if evidence['frame_index'] != frame or evidence['camera_name'] != '0':
                raise ValueError('sequence camera or frame mismatch')
            with Image.open(safe(data, folder + vehicle + '.png')) as image:
                if (image.format != 'PNG' or image.mode != 'RGB' or
                        image.size != (evidence['width'], evidence['height']) or
                        hashlib.sha256(image.tobytes()).hexdigest() != evidence['rgb_sha256']):
                    raise ValueError('sequence pixels differ from bound RGB')
        current = observation['frames'][reference]['rgb_sha256']
        if position == 0:
            if observation != result['seed_preview']['observation']:
                raise ValueError('seed observation mismatch')
        else:
            step = result['steps'][position - 1]
            if step['previous_rgb_sha256'] != previous or step['rgb_sha256'] != current:
                raise ValueError('broken causal RGB association chain')
        previous = current
    return True



def replay_source_hashes(observation, fleet):
    """Single-frame and sequence evidence have deliberately different schemas."""
    if (observation.get('source_kind') != 'historical_lossy_fpv_video_replay' or
            observation.get('source_read_only') is not True):
        raise ValueError('not a read-only historical RGB observation')
    result = {'manifest.json': observation['manifest_sha256'],
              'config/airsim-settings.json': observation['camera_settings_sha256']}
    for vehicle in fleet:
        frame = observation['frames'][vehicle]
        if frame.get('camera_name') != '0' or frame.get('video_path') != f'video/{vehicle}/video.mp4':
            raise ValueError('unbound replay camera/video path')
        result[f'video/{vehicle}/video.mp4'] = frame['video_sha256']
        result[f'video/{vehicle}/timestamps.csv'] = frame['timestamp_index_sha256']
    if any(not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value) for value in result.values()):
        raise ValueError('invalid source hash')
    return result


def verify(stage, data):
    errors, checks = [], []
    def check(name, callback):
        try:
            callback()
            checks.append({'name': name, 'pass': True})
        except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
            error = str(exc) or 'assertion failed'
            errors.append(name + ': ' + error)
            checks.append({'name': name, 'pass': False, 'error': error})
    index = load(stage, 'evidence-index.json')
    report = load(stage, 'stage-report.json')
    entries = index['files']
    def hashes():
        assert entries and index['schema'] == 'rgb-visual-semantic-delivery-index-v1'
        for relative, info in entries.items():
            path = safe(data, relative)
            if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
                raise ValueError('hash/size mismatch: ' + relative)
        required = {p.relative_to(data).as_posix() for p in stage.rglob('*') if p.is_file()
                    and p not in (stage / 'evidence-index.json', stage / 'verification-result.json')}
        assert required <= set(entries), 'unindexed stage artifacts'
    check('complete_local_evidence_hashes', hashes)
    def boundaries():
        assert report['scope'] == 'rgb_visual_semantic_decomposition_engineering'
        assert report['research_accepted'] is False and report['visual_autonomous_flight_verified'] is False
        assert report['visual_input_modality'] == 'RGB'
    check('claims_do_not_exceed_evidence', boundaries)
    suite = load(stage, report['final_live_run'] + '/case-distribution.json')
    def live():
        assert suite == load(stage, 'case-distribution.json'), 'frozen cases were changed'
        assert suite['research_accepted'] is False and len(suite['cases']) == 9
        rows = load(stage, report['final_live_run'] + '/live-case-results.json')
        assert [r['id'] for r in rows] == [c['id'] for c in suite['cases']]
        for case, row in zip(suite['cases'], rows):
            result = load(stage, report['final_live_run'] + '/live-cases/' + case['id'] + '/response.json')
            validate_preview(result, case['request'], case['expected'])
            assert row['pass'] is True and all(v is True for v in row['checks'].values())
            assert result['observation']['source_kind'] == 'live_paused_owned_scene_onboard_rgb'
            assert result['model']['revision'] == report['model_revision']
            assert result['model']['runtime']['protocol_version'] == report['protocol_version']
            ident = result['diagnostic_record_id']
            assert re.fullmatch(r'VI_[0-9a-f]{16}', ident)
            verify_record(data, ident, result, entries)
    check('nine_frozen_real_rgb_semantic_cases', live)
    def browser():
        folder = report['production_browser_run']
        browser = load(stage, folder + '/report.json')
        result = load(stage, folder + '/response.json')
        assert browser['pass'] is True and browser['synthetic_model'] is False
        assert browser['flight_submitted'] is False and browser['research_accepted'] is False
        assert len(browser['checks']) >= 12
        assert safe(stage, folder + '/download.json').read_bytes() == safe(stage, folder + '/response.json').read_bytes()
        verify_record(data, result['diagnostic_record_id'], result, entries)
        assert not {'/api/collections', '/api/scene/start'}.intersection(browser['calls'])
        validate_preview(result, expected={'status':'decomposed_preview',
                         'intent':{'action':'bypass','target_relation':'left','route_side':'right'}})
    check('real_production_browser_rgb_dom', browser)
    def flight():
        quality = load(stage, 'flight/quality_report.json')
        manifest = load(stage, 'flight/manifest.json')
        assert manifest['id'] == report['flight_episode_id']
        assert manifest['status'] == 'pending_review', 'snapshot must not self-approve'
        assert quality['pass'] is True and all(v is True for v in quality['checks'].values())
        assert quality['checks']['landed_and_disarmed'] is True and quality['checks']['safe_landing_verified'] is True
        assert manifest['request']['capture']['obstacle_avoidance_enabled'] is True
        assert manifest['request']['capture'].get('rgbd') is None
    check('ordinary_simulated_collection_safely_completed_not_visual_flight', flight)
    def replay():
        result = load(stage, 'flight/replay-response.json')
        validate_preview(result, expected={'status':'decomposed_preview',
                         'intent':{'action':'bypass','target_relation':'left','route_side':'right'}})
        assert result['observation']['source_kind'] == 'historical_lossy_fpv_video_replay'
        req = load(stage, 'flight/replay-request.json')
        assert req['episode_id'] == report['flight_episode_id'] and result['request'] == req['request']
        policy = load(stage, 'flight-replay-policy.json')
        assert req['request'] == policy['request'] and req['request']['source']['frame_index'] == 180
        verify_record(data, result['diagnostic_record_id'], result, entries)
    check('fresh_flight_rgb_replay_decomposition', replay)
    def sequence():
        result = load(stage, 'flight/sequence-response.json')
        request = load(stage, 'flight/sequence-request.json')
        policy = load(stage, 'flight-replay-policy.json')
        assert request['episode_id'] == report['flight_episode_id']
        assert request['request'] == policy['request']
        validate_sequence(result, request, policy['sequence_frame_indices'])
        verify_sequence_record(data, result, entries)
    check('fixed_sequence_rgb_association_remains_unverified', sequence)
    def source_read_only():
        before = load(stage, 'flight/replay-source-hashes-before.json')
        after = load(stage, 'flight/replay-source-hashes-after.json')
        request = load(stage, 'flight/replay-request.json')['request']
        required = {'manifest.json', 'config/airsim-settings.json'}
        required.update(f'video/{vehicle}/{name}' for vehicle in request['fleet']
                        for name in ('video.mp4', 'timestamps.csv'))
        assert set(before) == required and before == after
        prefix = 'staging/' + report['flight_episode_id'] + '/'
        for relative, expected in before.items():
            assert digest(safe(data, prefix + relative)) == expected
            assert entries[prefix + relative]['sha256'] == expected
        assert load(data, prefix + 'manifest.json') == load(stage, 'flight/manifest.json')
        observation = load(stage, 'flight/replay-response.json')['observation']
        assert replay_source_hashes(observation, request['fleet']) == before
    check('replay_source_unchanged_and_hash_bound', source_read_only)
    def idle_snapshot():
        health = load(stage, 'health-after.json')
        state = load(stage, 'flight/final-read-only-state.json')
        assert health['any_busy'] is False and health['error'] is None
        assert state['read_only'] is True and state['sim_paused'] is True
        assert set(state['vehicles']) == {'Drone1', 'Drone2', 'Drone3'}
        for vehicle in state['vehicles'].values():
            assert vehicle['api_control_enabled'] is False and vehicle['speed_m_s'] == 0
    check('post_run_idle_paused_control_released_snapshot', idle_snapshot)
    def regression():
        for item in report['unit_test_logs']:
            text = safe(stage, item['path']).read_text()
            assert re.search(r'Ran ' + str(item['tests']) + r' tests? in ', text)
            assert re.search(r'\nOK\s*$', text)
        text = safe(stage, report.get('frontend_test_log', 'frontend-regression.log')).read_text()
        assert 'PASS' in text and 'FAIL' not in text
    check('targeted_regression_reports', regression)
    return {'schema': 'rgb-visual-semantic-delivery-verification-v1', 'pass': not errors,
            'checks': checks, 'errors': errors, 'indexed_files': len(entries),
            'research_accepted': False, 'visual_autonomous_flight_verified': False,
            'integrity_scope': 'local_hash_consistency_not_external_signature_or_ground_truth'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        result = verify(args.stage.resolve(), args.data_root.resolve())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {'pass': False, 'errors': [str(exc)], 'research_accepted': False}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['pass'] else 1)


if __name__ == '__main__':
    main()
