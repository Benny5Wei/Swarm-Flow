"""Independent catalogue-derived terminal semantics, never a planner-chosen safety point.
No RPC, pixels or target detection. Collision planning may alter the path, not its goal.
"""
import math

SCHEMA = 'catalogue-semantic-arrival-v1'


def make_policy(plan, record=None):
    r = plan.get('instruction_resolution', {})
    if not r.get('single_target_contract'):
        return None
    from map_landmark_instruction import load_catalog, LandmarkInstructionError
    if record is None:
        from selection_contract import selected_record
        record = selected_record(plan)
        if record is None:
            matches = [x for x in load_catalog()['landmarks'] if x['landmark_id'] == r['landmark_id']]
            if len(matches) != 1:
                raise LandmarkInstructionError('语义到达检查缺少唯一已登记地标')
            record = matches[0]
    meta = record['teacher_metadata']
    anchor = list(meta['actor_world_ned_m'])
    approach = list(meta['target_world_ned_m'])
    destination = r['destination_phrase_zh']
    if r['task_kind'] == 'bypass_end':
        bounds = meta['measured_bounds']
        oriented = r.get('oriented_formation_offsets_xy_m')
        if not isinstance(oriented, list) or not oriented:
            raise LandmarkInstructionError('绕行语义终点缺少编队实际朝向登记')
        fleet_half_width = max(abs(v[0]) for v in oriented)
        east = math.ceil((bounds['center_world_ned_m'][0] + bounds['extent_m'][0]
                          + fleet_half_width + 2.0 + meta.get('bypass_standoff_extra_m', 0.0))*100)/100
        expected = [east, approach[1]]
        reference = 'registered_bounds_bypass_exit_centroid_xy'
    elif destination.endswith(('附近', '前方')):
        expected = approach[:2]
        reference = 'explicit_registered_approach_centroid_xy'
    else:
        policy = meta.get('centroid_arrival_v2')
        if not isinstance(policy, dict) or policy.get('reference') != 'landmark_anchor_overhead_xy':
            raise LandmarkInstructionError('到达地标必须登记真实坐标的编队中心终点，不能用安全接近点替代')
        expected = anchor[:2]
        reference = 'registered_actor_overhead_centroid_xy'
    return {'schema': SCHEMA, 'landmark_id': record['landmark_id'],
            'actor_name': meta['actor_path'], 'destination_phrase_zh': destination,
            'reference': reference, 'expected_centroid_world_ned_xy_m': expected,
            'registered_actor_world_ned_m': anchor,
            'centroid_xy_tolerance_m': 0.5, 'safety_planner_may_shift_goal': False,
            'complete_fleet_required': True, 'visual_processing_enabled': False}


def validate_plan(plan, policy):
    if policy is None:
        return
    from map_landmark_instruction import LandmarkInstructionError
    r = plan['instruction_resolution']
    goal = policy['expected_centroid_world_ned_xy_m']
    if math.dist(r['goal_world_ned_xy_m'], goal) > 1e-6:
        raise LandmarkInstructionError('规划终点偏离已登记语义终点；安全接近点不能替代到达地标')
    if math.dist(r['actor_world_ned_m'], policy['registered_actor_world_ned_m']) > 1e-6:
        raise LandmarkInstructionError('规划地标位置与独立登记不一致')
    targets = plan['phases'][r['arrival_hover_phase_index']]['targets']
    if len(targets) != plan['request']['drone_count'] or not targets:
        raise LandmarkInstructionError('语义到达必须包含全部飞机')
    center = [sum(p[k] for p in targets.values())/len(targets) for k in (0, 1)]
    if math.dist(center, goal) > 1e-6:
        raise LandmarkInstructionError('全部编队槽位中心未对齐真实语义终点')
    declared = r.get('semantic_arrival')
    if declared is not None and declared != policy:
        raise LandmarkInstructionError('语义到达合同与独立地标登记不一致')


def observe(policy, positions, expected_names):
    if policy is None:
        return {'enabled': False, 'pass': True}
    valid = (bool(expected_names) and set(positions) == set(expected_names) and
             all(isinstance(p, (list, tuple)) and len(p) == 3 and
                 all(type(x) in (int, float) and math.isfinite(x) for x in p)
                 for p in positions.values()))
    center = [sum(p[k] for p in positions.values())/len(positions) for k in (0, 1)] if valid else None
    error = math.dist(center, policy['expected_centroid_world_ned_xy_m']) if valid else None
    distance = math.dist(center, policy['registered_actor_world_ned_m'][:2]) if valid else None
    return {'enabled': True, 'schema': SCHEMA, 'pass': bool(valid and error <= policy['centroid_xy_tolerance_m']),
            'reference': policy['reference'], 'centroid_world_ned_xy_m': center,
            'expected_centroid_world_ned_xy_m': policy['expected_centroid_world_ned_xy_m'],
            'semantic_goal_error_m': error, 'actual_actor_xy_distance_m': distance,
            'registered_landmark_anchor_world_ned_m': policy['registered_actor_world_ned_m'],
            'expected_landmark_standoff_xy_m': math.dist(policy['expected_centroid_world_ned_xy_m'],
                                                        policy['registered_actor_world_ned_m'][:2]),
            'endpoint_is_landmark_anchor_xy': math.dist(policy['expected_centroid_world_ned_xy_m'],
                                                       policy['registered_actor_world_ned_m'][:2]) <= 1e-6,
            'centroid_xy_tolerance_m': policy['centroid_xy_tolerance_m'],
            'complete_fleet': valid, 'safety_point_cannot_substitute_for_arrival': True}
