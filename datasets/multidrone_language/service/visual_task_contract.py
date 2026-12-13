"""Non-executable RGB semantic task contracts.

The instruction model proposes an intent and an observation-local target.  This
module turns that proposal into a typed contract for review and downstream
gates.  It deliberately does not produce flight phases, world coordinates,
waypoints, or control output.  A contract can be semantically complete while
remaining blocked on independent visual, geometric, formation, and safety
evidence.
"""
from __future__ import annotations

import copy
import math
import re


SCHEMA = 'rgb-visual-semantic-task-contract-v1'
VERSION = 'rgb-visual-semantic-contract-20261029-v1'
ORDERED_SCHEMA = 'rgb-visual-semantic-task-contract-v2'
ORDERED_VERSION = 'rgb-visual-semantic-contract-20261030-v2-ordered'

_FORBIDDEN_KEYS = {
    'waypoint', 'waypoints', 'world_position', 'target_world_ned_m',
    'flight_command', 'flight_commands', 'control_output', 'velocity',
    'position_target', 'route_targets', 'phases', 'world_position_ned_m', 'depth_m',
}
_FALSE_CLAIMS = {'execution_authorized', 'grounding_verified', 'feasibility_verified',
                 'research_accepted', 'independently_verified', 'target_identity_verified',
                 'online_tracking_verified', 'geometry_available'}


class VisualContractError(ValueError):
    """Raised when a semantic contract is malformed or executable."""


def _text(value, label, limit=500):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise VisualContractError(f'{label} must be non-empty text of at most {limit} characters')
    return value


def _bool(value, label):
    if type(value) is not bool:
        raise VisualContractError(f'{label} must be a boolean')
    return value


def _walk_forbidden(value, path='contract'):
    if isinstance(value, dict):
        for key, child in value.items():
            # The contract records control_output=false as an explicit
            # non-executable invariant; any other control value is forbidden.
            if key in _FORBIDDEN_KEYS and not (key == 'control_output' and child is False):
                raise VisualContractError(f'executable field is forbidden: {path}.{key}')
            if key in _FALSE_CLAIMS and child is not False:
                raise VisualContractError(f'unverified evidence promoted: {path}.{key}')
            if key in ('task_success', 'metric_geometry') and child is not None:
                raise VisualContractError(f'unverified success/geometry: {path}.{key}')
            _walk_forbidden(child, f'{path}.{key}')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_forbidden(child, f'{path}[{index}]')


def _request_shape(request):
    if not isinstance(request, dict):
        raise VisualContractError('preview request is missing')
    required = {'schema', 'instruction', 'instruction_class', 'fleet',
                'reference_view', 'formation_contract', 'continuation', 'source'}
    if set(request) != required:
        raise VisualContractError('preview request has an unexpected shape')
    _text(request['instruction'], 'instruction')
    if request['instruction_class'] not in ('A', 'F'):
        raise VisualContractError('instruction_class must be A or F')
    fleet = request['fleet']
    if not isinstance(fleet, list) or not fleet or fleet != [f'Drone{i + 1}' for i in range(len(fleet))]:
        raise VisualContractError('fleet must be a complete Drone1..DroneN list')


def _target_from_preview(result, proposal):
    target = None
    graph = result.get('graph')
    if isinstance(graph, dict) and isinstance(graph.get('target_binding'), dict):
        target = copy.deepcopy(graph['target_binding'])
    if target is None:
        selected = proposal.get('selected_candidate_id') if isinstance(proposal, dict) else None
        candidates = proposal.get('candidates', []) if isinstance(proposal, dict) else []
        if selected is not None:
            target = next((copy.deepcopy(item) for item in candidates if item.get('id') == selected), None)
    if target is not None:
        target.pop('evidence', None)
        target.pop('world_position', None)
        target.pop('world_position_ned_m', None)
        target.pop('target_world_ned_m', None)
    return target


def _semantic_steps(action, has_formation, target_phrase=None, route_side="unspecified", continuation=None):
    action_name = {
        'bypass': '绕过目标并保持目标连续关联',
        'approach': '接近目标的安全观察区域',
        'observe': '保持目标观察并完成观察持续性',
    }.get(action, '执行视觉任务动作')
    target_label = f'「{target_phrase}」' if target_phrase else '未确认目标'
    route_label = {'left':'从左侧', 'right':'从右侧', 'unspecified':'绕行侧未指定，待可行性判定'}[route_side]
    if action == 'bypass':
        action_name = f'{route_label}绕过{target_label}；持续关联同一目标'
    elif action == 'approach':
        action_name = f'接近{target_label}的安全区域；距离阈值尚待定义与验证'
    elif action == 'observe':
        action_name = f'观察{target_label}；观察持续时长和团队覆盖阈值尚待定义与验证'
    if has_formation:
        action_name = '保持已声明具名编队（不允许变形）；' + action_name
    event = {'bypass':'all_vehicles_passed_target_then_clear',
             'approach':'safe_standoff_and_target_association',
             'observe':'required_visibility_duration_and_team_utility'}.get(action,'action_event_verified')
    steps = [
        {
            'id': 'confirm_target',
            'kind': 'semantic_observation',
            'description': '独立复核视觉目标身份、唯一性和参照相机',
            'requires': ['rgb_target_confirmation'],
            'completion_predicates': ['target_identity_verified'],
            'state': 'blocked_pending_evidence',
            'control_output': False,
        },
        {
            'id': 'check_contract',
            'kind': 'contract_check',
            'description': '核对 A/F 类别、具名角色和完成后行为',
            'requires': ['request_contract_valid'] + (['formation_snapshot_match'] if has_formation else []),
            'completion_predicates': ['semantic_contract_verified'],
            'state': 'blocked_pending_evidence',
            'control_output': False,
        },
        {
            'id': 'establish_feasibility',
            'kind': 'feasibility_check',
            'description': '独立检查局部通道、全机群间距、动力学和碰撞余量',
            'requires': ['local_rgb_geometry_evidence', 'joint_fleet_feasibility',
                         'frozen_safety_thresholds'],
            'completion_predicates': ['joint_feasibility_verified'],
            'state': 'blocked_pending_evidence',
            'control_output': False,
        },
        {
            'id': 'perform_visual_action',
            'kind': 'semantic_action',
            'description': action_name,
            'requires': ['target_identity_verified', 'semantic_contract_verified',
                         'joint_feasibility_verified'],
            'completion_predicates': [event],
            'state': 'blocked_pending_evidence',
            'control_output': False,
        },
        {
            'id': 'verify_completion',
            'kind': 'independent_verification',
            'description': '独立复核目标事件、连续 RGB 证据、全程安全和合同合规',
            'requires': ['timestamped_rgb_evidence', 'trajectory_audit',
                         'collision_and_separation_audit'],
            'completion_predicates': ['task_predicates_verified', 'full_flight_safety_verified'],
            'state': 'blocked_pending_evidence',
            'control_output': False,
        },
        {
            'id': 'continue',
            'kind': 'continuation',
            'description': {'hold_after_clearance':'完成后保持；不自动起飞/落地', 'await_next_instruction':'完成后等待下一条指令；不自动起飞/落地'}.get(continuation,'后续行为未指定，需澄清'),
            'requires': ['task_predicates_verified'],
            'completion_predicates': ['continuation_verified'],
            'state': 'blocked_pending_evidence',
            'control_output': False,
        },
    ]
    for index, step in enumerate(steps[1:], start=1):
        step['depends_on'] = [steps[index - 1]['id']]
    steps[0]['depends_on'] = []
    return steps


def _contract_target(target):
    if target is None:
        return None
    return {'observation_id': target.get('id'), 'vehicle_name': target.get('vehicle_name'),
            'bbox_xyxy': copy.deepcopy(target.get('bbox_xyxy')), 'description': target.get('description'),
            'identity_scope': target.get('identity_scope', 'single_observation_only'),
            'independently_verified': target.get('independently_verified', False)}


def _ordered_semantic_steps(steps, has_formation, continuation):
    if not steps:
        return _semantic_steps(None, has_formation, continuation=continuation)
    if len(steps) == 1:
        intent = steps[0]['intent']
        return _semantic_steps(intent['action'], has_formation, intent['target_phrase'],
                               intent['route_side'], continuation)
    nodes = []
    for step in steps:
        intent = step['intent']
        block = _semantic_steps(intent['action'], has_formation, intent['target_phrase'],
                                intent['route_side'], continuation)
        prefix = f"step_{step['index']}_"
        for node in block[:-1]:
            node['id'] = prefix + node['id']
            node['depends_on'] = [prefix + name for name in node['depends_on']] or (
                [nodes[-1]['id']] if nodes else [])
            node['instruction_step'] = step['index']
            node['description'] = f"第 {step['index']} 步：" + node['description']
            nodes.append(node)
    continuation_node = block[-1]
    continuation_node['depends_on'] = [nodes[-1]['id']]
    return nodes + [continuation_node]


def _blocked_predicates(request, result, proposal):
    blocked = [
        'target_identity_verified',
        'local_rgb_geometry_evidence',
        'joint_fleet_feasibility_verified',
        'full_flight_safety_verified',
        'task_success_independently_verified',
    ]
    if request['reference_view'] is None:
        blocked.insert(0, 'reference_view_explicit')
    if request['instruction_class'] == 'F' and request['formation_contract'] is None:
        blocked.insert(0, 'formation_contract_complete')
    if request['instruction_class'] == 'F' and request['formation_contract'] is not None:
        if result.get('formation_verification', {}).get('snapshot_matches') is not True:
            blocked.insert(0, 'current_formation_snapshot_match')
        blocked.append('formation_compliance_entire_maneuver_verified')
    if request['continuation'] is None:
        blocked.insert(0, 'continuation_explicit')
    if isinstance(proposal, dict) and proposal.get('status') in ('ambiguous', 'not_visible'):
        blocked.insert(0, 'target_unique_and_visible')
    if result.get('status') != 'decomposed_preview':
        blocked.insert(0, f'preview_status_{result.get("status", "unknown")}')
    return blocked


def build_task_contract(result):
    """Build an auditable, explicitly non-executable contract from a preview."""
    if not isinstance(result, dict):
        raise VisualContractError('preview result must be an object')
    _request_shape(result.get('request'))
    request = result['request']
    status = result.get('status')
    if not isinstance(status, str) or not status:
        raise VisualContractError('preview status is missing')
    proposal = result.get('proposal')
    if proposal is not None and not isinstance(proposal, dict):
        raise VisualContractError('proposal must be an object or null')

    intent = proposal.get('intent', {}) if proposal else {}
    action = intent.get('action')
    if action is not None and action not in ('bypass', 'approach', 'observe', 'unsupported'):
        raise VisualContractError('unsupported semantic action')

    target = _contract_target(_target_from_preview(result, proposal))
    if target is not None:
        if not isinstance(target['observation_id'], str) or not isinstance(target['vehicle_name'], str):
            raise VisualContractError('target binding lacks an observation-local identity')
        if target['vehicle_name'] not in request['fleet']:
            raise VisualContractError('target binding is outside the requested fleet')

    target_phrase = intent.get('target_phrase')
    target_category = intent.get('target_category')
    if target_phrase is not None:
        _text(target_phrase, 'contract.target_phrase', 200)
    if target_category is not None:
        _text(target_category, 'contract.target_category', 80)
    target_relation = intent.get('target_relation', 'none')
    route_side = intent.get('route_side', 'unspecified')
    route_frame = intent.get('route_frame', 'unspecified')
    if target_relation not in ('left', 'right', 'none', 'other'):
        raise VisualContractError('invalid target relation')
    if route_side not in ('left', 'right', 'unspecified'):
        raise VisualContractError('invalid route side')

    formation = copy.deepcopy(request['formation_contract'])
    formation_status = ('not_applicable' if request['instruction_class'] == 'A'
                        else 'requires_independent_snapshot' if formation is not None
                        else 'missing')
    if request['instruction_class'] == 'A' and formation is not None:
        raise VisualContractError('A contract cannot contain formation slots')

    continuation = request['continuation']
    contract = {
        'schema': SCHEMA,
        'version': VERSION,
        'source_preview_status': status,
        'contract_status': ('ready_for_independent_gates' if status == 'decomposed_preview'
                            else 'blocked_pending_clarification' if status == 'needs_clarification'
                            else 'blocked_target_not_visible' if status == 'target_not_visible'
                            else 'blocked_contract_or_model'),
        'instruction': request['instruction'],
        'instruction_class': request['instruction_class'],
        'fleet': copy.deepcopy(request['fleet']),
        'reference_view': copy.deepcopy(request['reference_view']),
        'action': action,
        'target_phrase': target_phrase,
        'target_category': target_category,
        'target': target,
        'target_relation': target_relation,
        'relation_frame': intent.get('relation_frame', 'unspecified'),
        'route_side': route_side,
        'route_frame': route_frame,
        'route_phrase': intent.get('route_phrase'),
        'formation_status': formation_status,
        'formation_contract': formation,
        'continuation': continuation,
        'semantic_steps': _semantic_steps(action, formation is not None, target_phrase, route_side, continuation),
        'blocked_predicates': _blocked_predicates(request, result, proposal),
        'failure_conditions': [
            'GROUNDING_WRONG', 'GROUNDING_UNRESOLVED', 'TARGET_LOST',
            'PREFLIGHT_INFEASIBLE', 'COLLISION', 'CLEARANCE', 'SEPARATION',
            'DYNAMICS', 'TIMEOUT', 'CONTINUATION_UNDEFINED',
        ] + (['FORMATION', 'ROLE', 'UNAUTHORIZED_DEFORMATION'] if formation is not None else []),
        'metric_geometry': None,
        'execution_authorized': False,
        'grounding_verified': False,
        'feasibility_verified': False,
        'task_success': None,
        'research_accepted': False,
    }
    if proposal and 'steps' in proposal:
        from visual_instruction import evaluate_step
        steps = []
        for step in proposal['steps']:
            step_status, issues = evaluate_step(request, step)
            steps.append({'index': step['index'], 'source_text': step['source_text'],
                          'status': step_status, 'grounding_status': step['status'],
                          'intent': copy.deepcopy(step['intent']),
                          # Candidate IDs are scoped to THIS step. Never take
                          # graph.target_binding (the first target) for step 2.
                          'target': _contract_target(_target_from_preview({}, step)),
                          'issues': issues,
                          'blocked_predicates': _blocked_predicates(request, {**result, 'status': step_status}, step)})
        contract.update(schema=ORDERED_SCHEMA, version=ORDERED_VERSION, instruction_steps=steps,
                        target=copy.deepcopy(steps[0]['target']),
                        semantic_steps=_ordered_semantic_steps(steps, formation is not None, continuation))
        contract['blocked_predicates'].extend(f"step_{step['index']}:{predicate}"
            for step in steps for predicate in step['blocked_predicates'])
    _walk_forbidden(contract)
    validate_task_contract(contract)
    return contract


def validate_task_contract(contract):
    """Validate the non-executable contract and its safety invariants."""
    if not isinstance(contract, dict) or contract.get('schema') not in (SCHEMA, ORDERED_SCHEMA):
        raise VisualContractError('invalid RGB semantic contract schema')
    required = {
        'schema', 'version', 'source_preview_status', 'contract_status',
        'instruction', 'instruction_class', 'fleet', 'reference_view', 'action',
        'target_phrase', 'target_category', 'target', 'target_relation', 'relation_frame',
        'route_side', 'route_frame',
        'route_phrase', 'formation_status', 'formation_contract', 'continuation',
        'semantic_steps', 'blocked_predicates', 'failure_conditions',
        'metric_geometry', 'execution_authorized', 'grounding_verified',
        'feasibility_verified', 'task_success', 'research_accepted',
    }
    if contract['schema'] == ORDERED_SCHEMA:
        required.add('instruction_steps')
    if set(contract) != required:
        raise VisualContractError('semantic contract fields are incomplete or unexpected')
    _text(contract['instruction'], 'contract.instruction')
    if contract['instruction_class'] not in ('A', 'F'):
        raise VisualContractError('contract.instruction_class must be A or F')
    for key, limit in (('target_phrase', 200), ('target_category', 80)):
        if contract[key] is not None:
            _text(contract[key], f'contract.{key}', limit)
    if contract['route_side'] not in ('left', 'right', 'unspecified'):
        raise VisualContractError('contract.route_side is invalid')
    if contract['target_relation'] not in ('left', 'right', 'none', 'other'):
        raise VisualContractError('contract.target_relation is invalid')
    if contract['route_side'] == 'unspecified' and contract['route_phrase'] is not None:
        raise VisualContractError('unspecified route cannot carry route evidence')
    if contract['route_side'] != 'unspecified' and not isinstance(contract['route_phrase'], str):
        raise VisualContractError('specified route requires a literal route phrase')
    if contract['instruction_class'] == 'A' and contract['formation_contract'] is not None:
        raise VisualContractError('A contract cannot carry formation slots')
    if contract['instruction_class'] == 'F' and contract['formation_status'] == 'missing':
        if contract['formation_contract'] is not None:
            raise VisualContractError('missing formation status conflicts with a formation contract')
    if not isinstance(contract['semantic_steps'], list) or not contract['semantic_steps']:
        raise VisualContractError('semantic steps are required')
    for step in contract['semantic_steps']:
        if not isinstance(step, dict) or step.get('state') != 'blocked_pending_evidence':
            raise VisualContractError('every semantic step must remain blocked')
        if step.get('control_output') is not False:
            raise VisualContractError('semantic steps cannot produce control output')
    for key in ('execution_authorized', 'grounding_verified', 'feasibility_verified', 'research_accepted'):
        _bool(contract[key], f'contract.{key}')
        if contract[key] is not False:
            raise VisualContractError(f'contract.{key} must be false')
    if contract['task_success'] is not None:
        raise VisualContractError('contract.task_success must remain null')
    if contract['metric_geometry'] is not None:
        raise VisualContractError('contract.metric_geometry must remain null')
    if contract['schema'] == ORDERED_SCHEMA:
        _validate_ordered_contract(contract)
    _walk_forbidden(contract)
    return copy.deepcopy(contract)


def _validate_target(target, contract):
    if target is None:
        return
    if not isinstance(target, dict) or set(target) != {
            'observation_id', 'vehicle_name', 'bbox_xyxy', 'description',
            'identity_scope', 'independently_verified'}:
        raise VisualContractError('invalid step target fields')
    if (not isinstance(target['observation_id'], str) or not re.fullmatch(r'c[1-9][0-9]*', target['observation_id']) or
            target['vehicle_name'] not in contract['fleet'] or target['identity_scope'] != 'single_observation_only' or
            target['independently_verified'] is not False):
        raise VisualContractError('step target identity is not an unverified observation-local candidate')
    ref = contract['reference_view']
    if ref and target['vehicle_name'] != ref['vehicle_name']:
        raise VisualContractError('step target changed reference camera')
    _text(target['description'], 'step target description', 300)
    box = target['bbox_xyxy']
    if (not isinstance(box, list) or len(box) != 4 or
            any(type(n) not in (int, float) or not math.isfinite(n) or not 0 <= n <= 1 for n in box) or
            box[0] >= box[2] or box[1] >= box[3]):
        raise VisualContractError('step target bbox is invalid')


def _validate_ordered_contract(contract):
    from visual_instruction import (INTENT_SCHEMA, InstructionError, aggregate_preview_status,
                                    evaluate_step)
    from visual_instruction_stages import validate_language
    if contract['version'] != ORDERED_VERSION:
        raise VisualContractError('unknown ordered contract version')
    steps = contract['instruction_steps']
    if not isinstance(steps, list) or not 1 <= len(steps) <= 3:
        raise VisualContractError('ordered contract requires 1-3 instruction steps')
    parts, languages, statuses = [], [], []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict) or set(step) != {
                'index', 'source_text', 'status', 'grounding_status', 'intent', 'target', 'issues', 'blocked_predicates'}:
            raise VisualContractError('invalid ordered contract step fields')
        if type(step['index']) is not int or step['index'] != index:
            raise VisualContractError('step indices must be contiguous and ordered')
        parts.append(_text(step['source_text'], 'step.source_text'))
        intent = step['intent']
        if not isinstance(intent, dict) or set(intent) != set(INTENT_SCHEMA['properties']):
            raise VisualContractError('step intent has unexpected fields')
        for key, schema in INTENT_SCHEMA['properties'].items():
            if 'enum' in schema and intent[key] not in schema['enum']:
                raise VisualContractError('invalid step intent enum: ' + key)
        _text(intent['target_phrase'], 'step target_phrase', 200)
        _text(intent['target_category'], 'step target_category', 80)
        if intent['target_phrase'] not in step['source_text']:
            raise VisualContractError('step target must belong to its own literal clause')
        route = intent['route_phrase']
        if intent['route_side'] == 'unspecified':
            if route is not None or intent['route_frame'] != 'unspecified':
                raise VisualContractError('unspecified route cannot invent direction evidence')
        elif (intent['action'] != 'bypass' or not isinstance(route, str) or not route or
              route not in step['source_text'].replace(intent['target_phrase'], '\x00') or
              intent['route_frame'] != 'reference_heading'):
            raise VisualContractError('step route evidence must be separate from its target')
        if intent['target_relation'] == 'none' and intent['relation_frame'] != 'unspecified':
            raise VisualContractError('no target relation cannot invent a relation frame')
        if step['grounding_status'] not in ('grounded', 'ambiguous', 'not_visible', 'unsupported'):
            raise VisualContractError('invalid grounding status')
        _validate_target(step['target'], contract)
        if (step['grounding_status'] == 'grounded') != (step['target'] is not None):
            raise VisualContractError('target selection must match per-step grounding status')
        if step['grounding_status'] == 'grounded' and intent['action'] == 'unsupported':
            raise VisualContractError('unsupported step cannot be grounded')
        if step['grounding_status'] == 'unsupported' and intent['action'] != 'unsupported':
            raise VisualContractError('unsupported status requires an unsupported action')
        expected, _ = evaluate_step(contract, {'intent': intent, 'status': step['grounding_status'], 'ambiguities': []})
        if step['status'] != expected:
            raise VisualContractError('per-step preview status conflicts with semantic gates')
        for key in ('issues', 'blocked_predicates'):
            if not isinstance(step[key], list) or any(not isinstance(v, str) or not v.strip() for v in step[key]):
                raise VisualContractError('invalid step diagnostics: ' + key)
        if (expected == 'decomposed_preview') != (not step['issues']):
            raise VisualContractError('step issues do not match its blocked status')
        if not step['blocked_predicates']:
            raise VisualContractError('independent verification must remain blocked for every step')
        statuses.append(expected)
        languages.append({key: intent[key] for key in
                          ('action', 'target_phrase', 'target_category', 'target_relation', 'formation_requirement')}
                         | {'source_text': step['source_text']})
    if ''.join(parts) != contract['instruction']:
        raise VisualContractError('ordered clauses do not exactly cover the instruction')
    try:
        validate_language({'composition': 'single' if len(steps) == 1 else 'sequential', 'steps': languages},
                          contract['instruction'])
    except InstructionError as exc:
        raise VisualContractError(str(exc)) from exc
    if contract['source_preview_status'] != aggregate_preview_status(statuses):
        raise VisualContractError('overall preview status does not include every step')
    expected_status = {'decomposed_preview': 'ready_for_independent_gates',
                       'needs_clarification': 'blocked_pending_clarification',
                       'target_not_visible': 'blocked_target_not_visible'}.get(contract['source_preview_status'], 'blocked_contract_or_model')
    if contract['contract_status'] != expected_status:
        raise VisualContractError('contract status does not reflect ordered preview blockers')
    for key in steps[0]['intent']:
        if key != 'formation_requirement' and contract[key] != steps[0]['intent'][key]:
            raise VisualContractError('root compatibility fields must mirror only the first step')
    if contract['target'] != steps[0]['target']:
        raise VisualContractError('root compatibility target must mirror only the first step')
    expected_nodes = _ordered_semantic_steps(steps, contract['formation_contract'] is not None, contract['continuation'])
    if contract['semantic_steps'] != expected_nodes:
        raise VisualContractError('ordered semantic graph is missing, changed, or disconnected')

