"""Frozen F/A evaluation harness. No model introspection and no replay-as-flight.

Adapters are installed by the server operator, never by an HTTP request. See
EVALUATION.md for the trust boundary and the closed-loop adapter protocol.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import threading
import uuid
from datetime import datetime, timezone

ROLES = ('teacher', 'learned', 'baseline')
STAGES = ('raw', 'energy', 'safe', 'executed')
VERSION = 'independent-fa-v1'
ID = re.compile(r'[0-9a-f]{24}\Z')


class EvaluationInput(ValueError):
    pass


class EvaluationConflict(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def number(value, label, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise EvaluationInput(f'{label} 必须是有限数字')
    if minimum is not None and value < minimum:
        raise EvaluationInput(f'{label} 不能小于 {minimum}')
    return value


def vector(value, label, size=3):
    if not isinstance(value, list) or len(value) != size:
        raise EvaluationInput(f'{label} 必须含 {size} 个坐标')
    return [number(x, label) for x in value]


def positions(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise EvaluationInput('轨迹／状态必须包含全部且仅包含冻结的无人机')
    return {name: vector(value[name], name) for name in names}


def validate_batch(raw):
    if not isinstance(raw, dict):
        raise EvaluationInput('请输入用例批次 JSON 对象')
    # Refuse unknown fields rather than silently freezing an incomplete protocol.
    if set(raw) != {'name', 'protocol', 'cases'}:
        raise EvaluationInput('批次必须且只能包含 name、protocol、cases')
    if not isinstance(raw['name'], str) or not raw['name'].strip() or len(raw['name']) > 120:
        raise EvaluationInput('批次名称必须为 1–120 字符')
    protocol = raw['protocol']
    if not isinstance(protocol, dict) or set(protocol) != {'observation_spec', 'dt_s', 'horizon_steps', 'pipeline_id'}:
        raise EvaluationInput('protocol 字段不完整或包含未知字段')
    number(protocol['dt_s'], 'dt_s', .01)
    if protocol['dt_s'] > 2:
        raise EvaluationInput('dt_s 不能大于 2 秒')
    horizon = protocol['horizon_steps']
    if type(horizon) is not int or not 1 <= horizon <= 100:
        raise EvaluationInput('horizon_steps 必须为 1–100 的整数')
    if not isinstance(protocol['pipeline_id'], str) or not protocol['pipeline_id']:
        raise EvaluationInput('必须冻结共同执行栈 pipeline_id')
    spec = protocol['observation_spec']
    if not isinstance(spec, dict) or set(spec) != {'rgb', 'depth', 'lidar'}:
        raise EvaluationInput('观测规格只允许 rgb、depth、lidar')
    for sensor in ('rgb', 'depth'):
        if spec[sensor] is not None and (not isinstance(spec[sensor], list) or len(spec[sensor]) != 2 or
                any(type(n) is not int or not 1 <= n <= 4096 for n in spec[sensor])):
            raise EvaluationInput('相机规格必须是 [宽, 高] 或 null')
    if type(spec['lidar']) is not bool or not any(spec.values()):
        raise EvaluationInput('必须启用至少一种机载观测')
    cases = raw['cases']
    if not isinstance(cases, list) or not 2 <= len(cases) <= 200 or {c.get('class') for c in cases if isinstance(c, dict)} != {'F', 'A'}:
        raise EvaluationInput('每批须包含 F 和 A 两类，合计 2–200 个用例')
    seen = set()
    for case in cases:
        required = {'id', 'class', 'instruction', 'scene_id', 'seed', 'vehicles', 'initial_conditions', 'max_steps', 'audit'}
        if not isinstance(case, dict) or set(case) != required:
            raise EvaluationInput('用例字段不完整或包含未知字段')
        if not isinstance(case['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', case['id']) or case['id'] in seen:
            raise EvaluationInput('用例 id 必须唯一且为字母、数字、下划线或短横线')
        seen.add(case['id'])
        if any(not isinstance(case[k], str) or not case[k].strip() for k in ('instruction', 'scene_id')):
            raise EvaluationInput('指令和场景不能为空')
        if type(case['seed']) is not int or not 0 <= case['seed'] < 2**32:
            raise EvaluationInput('seed 必须是 uint32')
        names = case['vehicles']
        if not isinstance(names, list) or not 1 <= len(names) <= 10 or any(not isinstance(n, str) or not re.fullmatch(r'Drone[1-9][0-9]?', n) for n in names) or len(set(names)) != len(names):
            raise EvaluationInput('vehicles 必须包含 1–10 个唯一 Drone 名称')
        if not isinstance(case['initial_conditions'], dict):
            raise EvaluationInput('initial_conditions 必须是场景重置配置对象')
        if type(case['max_steps']) is not int or not 1 <= case['max_steps'] <= 10000:
            raise EvaluationInput('max_steps 必须为 1–10000 的整数')
        audit = case['audit']
        if not isinstance(audit, dict) or set(audit) != {'task_type', 'target_id', 'goal_ned_m', 'goal_radius_m', 'min_separation_m', 'min_clearance_m', 'formation_windows', 'global_map'}:
            raise EvaluationInput('audit 必须提供目标真值、目标位置／半径、安全阈值、队形窗口和审核地图')
        if audit['task_type'] != 'centroid_goal':
            raise EvaluationInput('当前独立评分器只支持显式 task_type=centroid_goal；其他任务需扩展评分器，不能假装完成')
        if not isinstance(audit['target_id'], str) or not audit['target_id']:
            raise EvaluationInput('目标真值 target_id 不能为空')
        vector(audit['goal_ned_m'], 'goal_ned_m')
        for k in ('goal_radius_m', 'min_separation_m', 'min_clearance_m'):
            number(audit[k], k, .001)
        world = audit['global_map']
        if world is not None:
            if not isinstance(world, dict) or set(world) != {'obstacles'} or not isinstance(world['obstacles'], list):
                raise EvaluationInput('global_map 必须是 null 或仅含 obstacles 包围盒列表')
            for obstacle in world['obstacles']:
                if not isinstance(obstacle, dict) or set(obstacle) != {'min_ned_m', 'max_ned_m'}:
                    raise EvaluationInput('地图包围盒必须含 min_ned_m 与 max_ned_m')
                low, high = vector(obstacle['min_ned_m'], 'min_ned_m'), vector(obstacle['max_ned_m'], 'max_ned_m')
                if any(a > b for a, b in zip(low, high)):
                    raise EvaluationInput('地图包围盒最小值不能大于最大值')
        windows = audit['formation_windows']
        if not isinstance(windows, list) or (case['class'] == 'F' and not windows) or (case['class'] == 'A' and windows):
            raise EvaluationInput('F 必须显式定义指令槽位窗口；A 的 formation_windows 必须为空，禁止预设队形')
        previous = -1
        for window in windows:
            if not isinstance(window, dict) or set(window) != {'start_s', 'end_s', 'slots', 'tolerance_m'}:
                raise EvaluationInput('队形窗口必须包含 start_s、end_s、slots、tolerance_m')
            start = number(window['start_s'], 'start_s', 0)
            end = number(window['end_s'], 'end_s', start + protocol['dt_s'])
            if start < previous or end > case['max_steps'] * protocol['dt_s'] + 1e-8:
                raise EvaluationInput('队形窗口不能重叠或超出用例时间预算')
            previous = end
            slots = positions(window['slots'], names)
            if any(abs(sum(p[k] for p in slots.values()) / len(names)) > 1e-6 for k in range(3)):
                raise EvaluationInput('F 槽位是相对质心的 shape，偏移均值必须为零')
            number(window['tolerance_m'], 'tolerance_m', .001)
    # JSON roundtrip also rejects NaN anywhere in private reset/map data.
    return json.loads(canonical(raw))


def public_case(case, protocol):
    # No seed, reset configuration, target truth, map or reference trajectory.
    return copy.deepcopy({k: case[k] for k in ('id', 'class', 'instruction', 'vehicles')} | {'protocol': protocol})


def onboard(observation, names, spec):
    """Rebuild an allowlisted input, including nested state (never pass-through)."""
    result = {'timestamp_s': number(observation['timestamp_s'], 'timestamp_s', 0), 'vehicles': {}}
    if set(observation['vehicles']) != set(names):
        raise EvaluationInput('观测节点与冻结节点不一致')
    for name in names:
        source = observation['vehicles'][name]
        item = {key: vector(source[key], key, 4 if key == 'orientation_xyzw' else 3)
                for key in ('position_ned_m', 'velocity_ned_mps', 'orientation_xyzw')}
        for sensor in ('rgb', 'depth'):
            if spec[sensor] is not None:
                image = source[sensor]
                if not isinstance(image, dict) or [image.get('width'), image.get('height')] != spec[sensor] or not isinstance(image.get('data_base64'), str) or not image['data_base64']:
                    raise EvaluationInput(f'{sensor} 必须为冻结尺寸的机载图像，不能传 URL 或审核视角')
                item[sensor] = {k: image[k] for k in ('width', 'height', 'data_base64')}
        if spec['lidar']:
            item['lidar'] = [vector(p, 'lidar') for p in source['lidar']]
        result['vehicles'][name] = item
    return result


def trajectory(raw, names, protocol):
    if not isinstance(raw, list) or len(raw) != protocol['horizon_steps']:
        raise EvaluationInput('每个阶段必须保留同一完整预测时域')
    result = []
    for i, point in enumerate(raw):
        t = number(point['t_s'], 't_s')
        if abs(t - (i + 1) * protocol['dt_s']) > 1e-6:
            raise EvaluationInput('四阶段对照需要统一时间格点，首点必须为下一控制周期')
        result.append({'t_s': t, 'positions': positions(point['positions'], names)})
    return result


def audit_sample(raw, names, elapsed):
    measured = number(raw['t_s'], '执行证据 t_s', 0)
    if abs(measured - elapsed) > 1e-4:
        raise EvaluationInput('实际仿真时刻与冻结控制周期不一致，不能重标时间戳')
    sample = {'t_s': measured, 'positions': positions(raw['positions'], names)}
    # Missing independent safety evidence is UNKNOWN, not a pass.
    sample['collision'] = raw.get('collision') if type(raw.get('collision')) is bool else None
    clearance = raw.get('obstacle_clearance_m')
    sample['obstacle_clearance_m'] = None if clearance is None else number(clearance, 'obstacle_clearance_m', 0)
    separation = raw.get('min_inter_vehicle_distance_m')
    sample['min_inter_vehicle_distance_m'] = None if separation is None else number(separation, 'min_inter_vehicle_distance_m', 0)
    return sample


def center(points):
    return [sum(p[k] for p in points.values()) / len(points) for k in range(3)]


def score(case, attempt, steps, initial=None):
    """Pure evaluator: only frozen truth, policy decisions and measured execution.

    Never receives a policy object, weights, energy values or planner success flags.
    """
    truth = case['audit']
    samples = ([initial] if initial else []) + [step['executed'] for step in steps if 'executed' in step]
    target = next((s.get('target_id') for s in reversed(steps) if s.get('target_id') is not None), None)
    recognized = None if target is None else target == truth['target_id']
    final = center(samples[-1]['positions']) if samples else None
    goal_error = math.dist(final, truth['goal_ned_m']) if final else None
    completed = attempt['status'] == 'completed' and goal_error is not None and goal_error <= truth['goal_radius_m']
    minimum = min((math.dist(a, b) for sample in samples for i, a in enumerate(sample['positions'].values())
                   for b in list(sample['positions'].values())[i + 1:]), default=None)
    interval_minima = [s['min_inter_vehicle_distance_m'] for s in samples if s['min_inter_vehicle_distance_m'] is not None]
    if interval_minima:
        minimum = min(interval_minima + ([minimum] if minimum is not None else []))
    clearances = [s['obstacle_clearance_m'] for s in samples if s['obstacle_clearance_m'] is not None]
    unsafe = any(s['collision'] is True for s in samples) or (minimum is not None and minimum < truth['min_separation_m']) or any(c < truth['min_clearance_m'] for c in clearances)
    complete_evidence = bool(samples) and len(samples) == len(steps) + 1 and all(s['collision'] is not None and s['obstacle_clearance_m'] is not None and (len(case['vehicles']) == 1 or s['min_inter_vehicle_distance_m'] is not None) for s in samples)
    safe = False if unsafe else (True if complete_evidence and attempt['status'] == 'completed' else None)
    formation = None
    max_shape_error = None
    if case['class'] == 'F':
        errors, covered = [], True
        for window in truth['formation_windows']:
            selected = [s for s in samples if window['start_s'] <= s['t_s'] < window['end_s']]
            covered &= bool(selected) and samples[-1]['t_s'] >= window['end_s'] - 1e-6
            for sample in selected:
                root = center(sample['positions'])
                for name, p in sample['positions'].items():
                    error = math.dist([p[k] - root[k] for k in range(3)], window['slots'][name])
                    errors.append((error, window['tolerance_m']))
        max_shape_error = max((e for e, _ in errors), default=None)
        formation = False if any(e > tol for e, tol in errors) else (True if covered and errors else None)
    differences = {}
    for first, second in (('raw', 'energy'), ('energy', 'safe'), ('safe', 'executed'), ('raw', 'executed')):
        distances = []
        for step in steps:
            if first not in step or second not in step:
                continue
            # First planned point is exactly the executed control interval.
            a = step[first][0]['positions']
            b = step[second]['positions'] if second == 'executed' else step[second][0]['positions']
            distances.extend(math.dist(a[n], b[n]) for n in case['vehicles'])
        differences[f'{first}_to_{second}'] = {'rmse_m': math.sqrt(sum(d*d for d in distances) / len(distances)) if distances else None,
                                               'max_m': max(distances, default=None), 'count': len(distances)}
    success = recognized is True and completed and safe is True and (case['class'] == 'A' or formation is True)
    return {'version': VERSION, 'target_correct': recognized, 'task_completed': completed,
            'f_formation_compliant': formation, 'a_template_required': False if case['class'] == 'A' else None,
            'safe': safe, 'success': success, 'goal_error_m': goal_error, 'max_shape_error_m': max_shape_error,
            'min_separation_m': minimum, 'min_clearance_m': min(clearances, default=None),
            'trajectory_differences': differences, 'evidence_samples': len(samples)}


class EvaluationStore:
    def __init__(self, root):
        self.root = Path(root) / 'evaluation'
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        # Every scheduled attempt survives process interruption, even before reset.
        for path in self.root.glob('*/attempts/*/result.json'):
            data = json.loads(path.read_text())
            if data['status'] in ('queued', 'running'):
                data.update(status='interrupted', error='service_interrupted', finished_at=now())
                data['scores'] = None  # Recomputed from persisted traces by detail().
                write(path, data)

    def batch(self, ident):
        if not ID.fullmatch(ident):
            raise KeyError('找不到冻结批次')
        data = json.loads((self.root / ident / 'batch.json').read_text())
        if digest({'definition': data['definition'], 'scorer_version': data['scorer_version']}) != data['sha256']:
            raise EvaluationConflict('冻结用例校验失败，拒绝测评')
        return data

    def freeze(self, raw):
        definition = validate_batch(raw)
        checksum = digest({'definition': definition, 'scorer_version': VERSION})
        ident = checksum[:24]
        with self.lock:
            path = self.root / ident / 'batch.json'
            if not path.exists():
                write(path, {'id': ident, 'sha256': checksum, 'frozen_at': now(), 'scorer_version': VERSION, 'definition': definition})
            return self.batch(ident)

    def attempts(self, ident):
        self.batch(ident)
        with self.lock:
            rows = [json.loads(p.read_text()) for p in (self.root / ident / 'attempts').glob('*/result.json')]
            return sorted(rows, key=lambda row: (row['created_at'], row['id']))

    def list(self):
        result = []
        for p in sorted(self.root.glob('*/batch.json'), reverse=True):
            batch = self.batch(p.parent.name)
            batch['attempts'] = self.attempts(batch['id'])
            batch['summary'] = self.summary(batch['attempts'])
            result.append(batch)
        return result

    @staticmethod
    def summary(attempts):
        result = {}
        for role in ROLES:
            rows = [a for a in attempts if a['role'] == role]
            terminal = [a for a in rows if a['status'] not in ('queued', 'running')]
            successes = sum((a.get('scores') or {}).get('success') is True for a in terminal)
            result[role] = {'scheduled': len(rows), 'finished': len(terminal), 'successes': successes,
                            'failures': len(terminal) - successes, 'success_rate': successes / len(terminal) if terminal else None}
        return result

    def directory(self, batch_id, attempt_id):
        self.batch(batch_id)
        if not ID.fullmatch(attempt_id):
            raise KeyError('找不到测评尝试')
        return self.root / batch_id / 'attempts' / attempt_id

    def detail(self, batch_id, attempt_id):
        directory = self.directory(batch_id, attempt_id)
        if self.batch(batch_id)['scorer_version'] != VERSION:
            raise EvaluationConflict('评分器版本不一致，需使用冻结时的评分器审核此批次')
        with self.lock:
            result = json.loads((directory / 'result.json').read_text())
            steps = [json.loads(line) for line in (directory / 'trace.jsonl').read_text().splitlines()] if (directory / 'trace.jsonl').exists() else []
            initial = json.loads((directory / 'initial.json').read_text()) if (directory / 'initial.json').exists() else None
        case = next(c for c in self.batch(batch_id)['definition']['cases'] if c['id'] == result['case_id'])
        return {'attempt': result, 'case': case, 'initial': initial, 'steps': steps,
                'scores': score(case, result, steps, initial)}

    def artifact(self, batch_id, attempt_id, parts):
        directory = self.directory(batch_id, attempt_id).resolve()
        path = directory.joinpath(*parts).resolve()
        if not path.is_relative_to(directory) or path.suffix != '.mp4':
            raise PermissionError('只允许读取本次测评的 MP4 回放')
        return path


class EvaluationRunner:
    def __init__(self, store, adapter=None):
        self.store, self.adapter = store, adapter
        self.job = None
        self.cancel = threading.Event()

    def busy(self):
        return self.job is not None and self.job.is_alive()

    def capabilities(self):
        metadata = self.adapter.metadata() if self.adapter else {}
        if not isinstance(metadata, dict):
            raise EvaluationInput('适配器 metadata 必须是对象')
        # Metadata is provenance, not an introspection route for model parameters.
        allowed = {'pipeline_id', 'observation_spec', 'policies'}
        if set(metadata) - allowed:
            raise EvaluationInput('适配器 metadata 仅允许 pipeline_id、observation_spec、policies')
        policies = metadata.get('policies', {})
        configured = (isinstance(metadata.get('pipeline_id'), str) and bool(metadata['pipeline_id']) and
                      isinstance(policies, dict) and set(policies) == set(ROLES) and
                      all(isinstance(policies[r], str) and bool(policies[r]) for r in ROLES))
        return {'configured': configured, 'busy': self.busy(), 'roles': list(ROLES), 'adapter': metadata,
                'reason': '' if configured else '未接入完整的真实环境和 teacher / learned / baseline 策略；不会用录像或假分数代替闭环测评'}

    def start(self, batch_id):
        if self.busy():
            raise EvaluationConflict('已有测评正在运行')
        capabilities = self.capabilities()
        if not capabilities['configured']:
            raise EvaluationConflict(capabilities['reason'])
        batch = self.store.batch(batch_id)
        if batch['scorer_version'] != VERSION:
            raise EvaluationConflict('当前评分器版本与冻结版本不一致，请另建批次')
        protocol = batch['definition']['protocol']
        metadata = copy.deepcopy(capabilities['adapter'])
        if metadata['pipeline_id'] != protocol['pipeline_id']:
            raise EvaluationConflict('当前共同执行栈与冻结 pipeline_id 不一致')
        if metadata.get('observation_spec') != protocol['observation_spec']:
            raise EvaluationConflict('适配器的机载观测规格与冻结协议不一致')
        suite_id = uuid.uuid4().hex[:24]
        jobs = []
        for case in batch['definition']['cases']:
            for role in ROLES:
                ident = uuid.uuid4().hex[:24]
                result = {'id': ident, 'suite_id': suite_id, 'batch_id': batch_id, 'batch_sha256': batch['sha256'],
                          'case_id': case['id'], 'class': case['class'], 'role': role, 'adapter': metadata,
                          'status': 'queued', 'created_at': now(), 'scores': None}
                directory = self.store.directory(batch_id, ident)
                write(directory / 'result.json', result)
                jobs.append((case, result, directory))
        self.cancel = threading.Event()
        self.job = threading.Thread(target=self._run, args=(jobs, protocol), name='evaluation-worker', daemon=True)
        self.job.start()
        return {'suite_id': suite_id, 'scheduled': len(jobs)}

    def _run(self, jobs, protocol):
        for case, result, directory in jobs:
            steps, initial, env = [], None, None
            try:
                if self.cancel.is_set():
                    raise EvaluationConflict('operator_cancelled')
                result.update(status='running', started_at=now())
                write(directory / 'result.json', result)
                # Fresh instances prevent policy/energy/safety state crossing attempts.
                env = self.adapter.environment()
                policy = self.adapter.policy(result['role'])
                pipeline = self.adapter.pipeline()
                context = public_case(case, protocol)
                policy.reset(copy.deepcopy(context))
                pipeline.reset(copy.deepcopy(context))
                receipt = env.reset(copy.deepcopy(case), copy.deepcopy(protocol), directory)
                expected_reset = digest({k: case[k] for k in ('scene_id', 'seed', 'vehicles', 'initial_conditions')})
                if not isinstance(receipt, dict) or receipt.get('scenario_sha256') != expected_reset:
                    raise EvaluationInput('环境未确认应用同一冻结场景、种子和初始条件')
                result['scenario_sha256'] = expected_reset
                write(directory / 'result.json', result)
                initial = audit_sample(env.audit_sample(), case['vehicles'], 0)
                write(directory / 'initial.json', initial)
                previous_stamp = None
                for tick in range(case['max_steps']):
                    if self.cancel.is_set():
                        raise EvaluationConflict('operator_cancelled')
                    observation = onboard(env.observe(), case['vehicles'], protocol['observation_spec'])
                    stamp = observation['timestamp_s']
                    if previous_stamp is not None and abs(stamp - previous_stamp - protocol['dt_s']) > 1e-4:
                        raise EvaluationInput('机载观测时间戳未按冻结控制周期推进')
                    previous_stamp = stamp
                    decision = policy.act(copy.deepcopy(observation))
                    target = decision.get('target_id')
                    if target is not None and not isinstance(target, str):
                        raise EvaluationInput('target_id 必须是策略输出的标识字符串或 null')
                    step = {'t_s': (tick + 1) * protocol['dt_s'], 'target_id': target,
                            'observation_sha256': digest(observation)}
                    try:
                        step['raw'] = trajectory(decision['trajectory'], case['vehicles'], protocol)
                        step['energy'] = trajectory(pipeline.energy(copy.deepcopy(step['raw']), copy.deepcopy(observation)), case['vehicles'], protocol)
                        step['safe'] = trajectory(pipeline.safety(copy.deepcopy(step['energy']), copy.deepcopy(observation)), case['vehicles'], protocol)
                        # Execute only the next control interval; observe again after actual flight.
                        env.execute(copy.deepcopy(step['safe']), protocol['dt_s'])
                        step['executed'] = audit_sample(env.audit_sample(), case['vehicles'], step['t_s'])
                    finally:
                        steps.append(step)
                        with self.store.lock, (directory / 'trace.jsonl').open('a', encoding='utf-8') as handle:
                            handle.write(canonical(step) + '\n')
                            handle.flush()
                            os.fsync(handle.fileno())
                    if step['executed']['collision'] is True:
                        raise EvaluationConflict('collision_detected')
                    terminated = env.terminated()
                    if type(terminated) is not bool:
                        raise EvaluationInput('terminated 必须是实际环境终止标志')
                    if terminated:
                        result['status'] = 'completed'
                        break
                else:
                    result.update(status='timeout', error='max_steps_exhausted')
            except Exception as exc:
                result.update(status='cancelled' if self.cancel.is_set() else 'failed', error=f'{type(exc).__name__}: {exc}')
            finally:
                if env is not None:
                    try:
                        env.close()  # freeze/disarm and finish replay encoding even on failure
                    except Exception as exc:
                        result.update(status='failed', close_error=str(exc))
                        self.cancel.set()  # Unsafe teardown: never reset into the next flight.
                result.update(finished_at=now(), scores=score(case, result, steps, initial))
                result['videos'] = [str(p.relative_to(directory)) for p in sorted(directory.glob('video/**/*.mp4')) if p.resolve().is_relative_to(directory.resolve())]
                with self.store.lock:
                    write(directory / 'result.json', result)


def load_adapter(spec):
    if not spec:
        return None
    module, factory = spec.split(':', 1)
    return getattr(importlib.import_module(module), factory)()
