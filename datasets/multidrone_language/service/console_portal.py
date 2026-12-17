"""Disk-backed console workspace. No flight or approval is triggered by reads/preparation."""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

from collection_workflow import manifest_view
from console_exports import ArchiveExports
from evaluation import EvaluationConflict, EvaluationRunner, load_adapter, validate_batch
from runtime import SCENES, dump, utc
from scene_catalog import available

TOOLS = Path(__file__).resolve().parents[1]/'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import auto_collect as automation

ACTIVE = {'starting', 'collecting', 'encoding', 'stopping'}
BATCH_ID = re.compile(r'(?:BATCH|LEGACY)_[0-9a-f]{16}\Z')
TEMPLATE_ID = re.compile(r'TPL_[0-9a-f]{16}\Z')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return copy.deepcopy(default)


def atomic(path, data):
    automation.atomic_json(path, data)


def finite(value, label, low=0, high=1e9):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{label} 必须是 {low}–{high} 的有限数字')
    return value


def string(value, label, maximum, required=False):
    if not isinstance(value, str) or len(value) > maximum or (required and not value.strip()):
        raise ValueError(f'{label} 必须是{"非空" if required else ""}字符串（最多 {maximum} 字符）')
    return value.strip()


def csv_bytes(rows, columns):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        # Spreadsheet formula injection protection; original JSON remains unchanged.
        safe = {}
        for key, value in row.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@', '\t', '\r')):
                value = "'"+value
            safe[key] = value
        writer.writerow(safe)
    return ('\ufeff'+out.getvalue()).encode('utf-8')


def sample_trajectory(path, names, limit=24000):
    """Bound regular samples per vehicle, never decimate interleaved vehicles together.

    Phase edges and vehicle endpoints are kept in addition to the regular-sample
    budget. Separation is calculated from complete original timestamp groups,
    not from the decimated display; it is not a continuous collision certificate.
    """
    expected = set(names)
    per_vehicle = max(2, limit // max(1, len(expected)))
    tracks, phase_starts = {}, {}
    count = invalid = complete = incomplete = 0
    frame_time, frame, minimum = None, {}, None

    def finish_frame():
        nonlocal complete, incomplete, minimum
        if not frame:
            return
        if set(frame) != expected:
            incomplete += 1
            return
        complete += 1
        points = list(frame.values())
        for i, point in enumerate(points):
            for other in points[i+1:]:
                distance = math.dist(point, other)
                minimum = distance if minimum is None else min(minimum, distance)

    if Path(path).is_file():
        with Path(path).open(newline='', encoding='utf-8') as stream:
            for raw in csv.DictReader(stream):
                try:
                    point = {'t': float(raw['simulation_elapsed_s']), 'drone': raw['drone_id'],
                             'p': [float(raw[k]) for k in ('x_ned_m', 'y_ned_m', 'z_ned_m')],
                             'phase': raw.get('phase', '')}
                    if (point['drone'] not in expected or point['t'] < 0 or
                            not all(math.isfinite(v) for v in [point['t'], *point['p']])):
                        raise ValueError('invalid trajectory row')
                except (TypeError, ValueError, KeyError):
                    invalid += 1
                    continue
                count += 1
                if frame_time != point['t']:
                    finish_frame()
                    frame_time, frame = point['t'], {}
                frame[point['drone']] = point['p']
                track = tracks.setdefault(point['drone'], {'count': 0, 'stride': 1,
                                                          'regular': [], 'anchors': {}, 'last': None})
                index = track['count']
                previous = track['last']
                if previous is None or previous['phase'] != point['phase']:
                    track['anchors'][index] = point
                    if previous is not None:
                        track['anchors'][index-1] = previous
                    phase_starts[point['phase']] = min(point['t'], phase_starts.get(point['phase'], point['t']))
                if index % track['stride'] == 0:
                    track['regular'].append((index, point))
                if len(track['regular']) > per_vehicle:
                    track['stride'] *= 2
                    track['regular'] = [(i, p) for i, p in track['regular'] if i % track['stride'] == 0]
                track['count'] += 1
                track['last'] = point
        finish_frame()
    rows = []
    for name in sorted(tracks):
        track = tracks[name]
        kept = dict(track['regular'])
        kept.update(track['anchors'])
        kept[track['count']-1] = track['last']
        rows.extend(kept[i] for i in sorted(kept))
    rows.sort(key=lambda r: (r['t'], r['drone']))
    return {'trajectory': rows, 'source_rows': count, 'invalid_rows': invalid,
            'sampled': len(rows) < count,
            'phases': [{'time_s': t, 'name': name} for name, t in sorted(phase_starts.items(), key=lambda x: x[1])],
            'duration_s': max((r['t'] for r in rows), default=0),
            'sampling': {'regular_budget': limit, 'per_vehicle_budget': per_vehicle,
                         'extra_retained': 'phase edges and first/last sample of each vehicle'},
            'trajectory_metrics': {'min_pair_distance_m': minimum, 'complete_frames': complete,
                                   'incomplete_frames': incomplete,
                                   'basis': 'complete original CSV timestamp groups; discrete samples, not continuous clearance'}}


def metric_distributions(attempts):
    """Descriptive only: missing evidence is counted, never replaced by zero."""
    result = {}
    for role in ('teacher', 'learned', 'baseline'):
        terminal = [a for a in attempts if a['role'] == role and a['status'] not in ('queued', 'running')]
        metrics = {}
        for key in ('goal_error_m', 'max_shape_error_m', 'min_separation_m', 'min_clearance_m'):
            values = sorted(v for a in terminal for v in [(a.get('scores') or {}).get(key)]
                            if type(v) in (int, float) and math.isfinite(v))
            item = {'observed': len(values), 'missing': len(terminal)-len(values),
                    'min': None, 'p50': None, 'p90': None, 'max': None, 'mean': None, 'histogram': []}
            if values:
                def quantile(q):
                    x = (len(values)-1)*q
                    lo, hi = math.floor(x), math.ceil(x)
                    return values[lo]+(values[hi]-values[lo])*(x-lo)
                item.update(min=values[0], p50=quantile(.5), p90=quantile(.9), max=values[-1],
                            mean=math.fsum(values)/len(values))
                bins = min(10, len(values)) if values[0] != values[-1] else 1
                width = (values[-1]-values[0])/bins
                histogram = [{'lower': values[0]+i*width, 'upper': values[0]+(i+1)*width, 'count': 0}
                             for i in range(bins)]
                for value in values:
                    index = min(bins-1, int((value-values[0])/width)) if width else 0
                    histogram[index]['count'] += 1
                item['histogram'] = histogram
            metrics[key] = item
        result[role] = metrics
    return result


class BatchManager:
    """Managed batches reserve the same App lock as all other launch paths."""
    def __init__(self, app):
        self.app = app
        self.root = app.root/'system/console/batches'
        self.root.mkdir(parents=True, exist_ok=True)
        self.job = None
        self.active = None
        self.token = object()  # Never accepted from HTTP.
        self.cancel = threading.Event()
        self.pause = threading.Event()
        self.runtime_error = None
        self.lock = threading.RLock()
        self.port = 8765

    def busy(self):
        return self.job is not None and self.job.is_alive()

    def sources(self):
        result = {}
        for path in self.root.glob('BATCH_*.json'):
            if BATCH_ID.fullmatch(path.stem) and not path.is_symlink():
                result[path.stem] = ('managed', path)
        for path in (self.app.root/'system/automation').glob('*/summary.json'):
            if path.is_symlink() or not path.resolve().is_relative_to((self.app.root/'system/automation').resolve()):
                continue
            key = 'LEGACY_'+hashlib.sha256(str(path.relative_to(self.app.root)).encode()).hexdigest()[:16]
            result[key] = ('legacy', path)
        return result

    def record(self, ident):
        if not BATCH_ID.fullmatch(ident):
            raise KeyError('找不到批次')
        source = self.sources().get(ident)
        if not source:
            raise KeyError('找不到批次')
        kind, path = source
        if kind == 'managed':
            data = read_json(path)
            directory = self.root/ident
            return data, directory, path
        directory = path.parent
        return {'id': ident, 'name': directory.name, 'managed': False,
                'manifest': read_json(directory/'manifest.json'),
                'created_at': read_json(directory/'state.json', {}).get('created_at')}, directory, None

    def detail(self, ident):
        data, directory, _ = self.record(ident)
        summary = read_json(directory/'summary.json')
        manifest = data.get('manifest')
        if isinstance(summary, list) and not data.get('managed', True):
            if not all(isinstance(row, dict) for row in summary):
                raise ValueError('历史摘要不是逐条记录')
            items = [dict(row, case_id=row.get('case_id') or row.get('group') or str(i+1))
                     for i, row in enumerate(summary)]
            summary = {'status':'historical', 'total':len(items), 'items':items,
                       'submitted':sum(bool(row.get('episode_id')) for row in items)}
        if summary is None:
            items = (manifest or {}).get('items', [])
            summary = {'status': 'prepared', 'total': len(items), 'submitted': 0,
                       'auto_qa_pass_pending_review': 0, 'stop_reason': None,
                       'status_counts': {'not_started': len(items)},
                       'items': [{'case_id': i['case_id'], 'status': 'not_started', 'episode_id': None} for i in items]}
        summary = copy.deepcopy(summary)
        entries = {m['id']: m for m in self.app.store.list()}
        for item in summary.get('items', []):
            item['current_episode_status'] = entries.get(item.get('episode_id'), {}).get('status')
        summary['current_saved'] = sum(i.get('current_episode_status') == 'saved' for i in summary.get('items', []))
        summary['remaining'] = summary.get('status_counts', {}).get('not_started', 0)
        state = read_json(directory/'state.json', {})
        current = (manifest or {}).get('schema_version') == automation.pilot.VERSION
        managed = data.get('managed', True) and current
        policy = state.get('qa_failure_policy', data.get('qa_failure_policy', 'halt'))
        summary['qa_failure_policy'] = policy
        allowed_states = {'not_started', 'submitted', 'collecting', automation.GOOD}
        if policy == 'continue':
            allowed_states.add('auto_qa_failed')
        resumable = bool(managed and state and all(i.get('status') in allowed_states for i in state.get('items', []))
                         and summary['status'] != 'completed_pending_review'
                         and all(i.get('status') != 'auto_qa_failed' or automation.checked_qa_failure(
                             i, i.get('request', {}))[0] for i in state.get('items', [])))
        types = sorted({i['collection_type'] for i in (manifest or {}).get('items',[]) if i.get('collection_type')})
        return {**data, 'capture_workflow':'auto_collect','collection_types':types,'managed': managed, 'summary': summary, 'running': self.busy() and self.active == ident,
                'pause_requested': self.pause.is_set() and self.active == ident,
                'stop_requested': self.cancel.is_set() and self.active == ident,
                'resumable': resumable, 'output_directory': str(directory),
                'runtime_error': self.runtime_error if self.active == ident else None,
                'review_template': automation.make_review_template(manifest) if manifest else None,
                'events': self.app.portal.tail(directory/'events.jsonl', 24000)}

    def list(self):
        result = []
        for ident in self.sources():
            try:
                data = self.detail(ident)
                data.pop('manifest', None)
                data.pop('review_template', None)
                data.pop('events', None)
                result.append(data)
            except (ValueError, OSError, KeyError) as exc:
                result.append({'id': ident, 'name': ident, 'managed': False, 'summary': {'status': 'unreadable', 'stop_reason': str(exc)}})
        return sorted(result, key=lambda x: x.get('created_at') or '', reverse=True)

    def create(self, raw, actor, *, site_plan=None, ident=None):
        if not isinstance(raw, dict):
            raise ValueError('批次请求必须是对象')
        name = string(raw.get('name', '未命名批次'), '批次名称', 120, True)
        if set(raw)-{'name','manifest','pilot_specs'} or ('manifest' in raw) == ('pilot_specs' in raw):
            raise ValueError('自动采集仅接受 pilot_specs 或 manifest，二选一；Type 02 原子任务需经点位组入口')
        if raw.get('manifest') is not None:
            automation.require_current(raw['manifest'])
            manifest = automation.validate_manifest(raw['manifest'], 400, self.app.selections.load_atomic_source)
        elif 'pilot_specs' in raw:
            manifest = automation.prepare_pilot(raw['pilot_specs'], self.app.selections.load_atomic_source)
        else:
            raise ValueError('缺少原子任务清单')
        if any('site_ref' in x['request']['atomic_spec'] for x in manifest['items']) and not site_plan:
            raise ValueError('点位组任务必须通过独立点位入口冻结和执行')
        if ident is None:
            ident = 'BATCH_'+uuid.uuid4().hex[:16]
        elif not re.fullmatch(r'BATCH_[0-9a-f]{16}', ident):
            raise ValueError('批次 ID 无效')
        target = self.root/(ident+'.json')
        if target.exists() or target.is_symlink():
            if target.is_symlink():
                raise EvaluationConflict('批次 ID 已被符号链接占用')
            existing = read_json(target)
            if not isinstance(existing, dict):
                raise EvaluationConflict('批次 ID 已存在，但记录格式无效')
            existing_manifest = copy.deepcopy(existing.get('manifest'))
            candidate_manifest = copy.deepcopy(manifest)
            if isinstance(existing_manifest, dict):
                existing_manifest.pop('site_consent', None)
                if existing_manifest.get('schema_version') == automation.pilot.VERSION:
                    existing_manifest.pop('batch_id', None)
                    existing_manifest.pop('created_at', None)
            if isinstance(candidate_manifest, dict) and candidate_manifest.get('schema_version') == automation.pilot.VERSION:
                candidate_manifest.pop('batch_id', None)
                candidate_manifest.pop('created_at', None)
            if (not isinstance(existing, dict) or existing.get('id') != ident
                    or existing.get('site_plan') != site_plan
                    or automation.digest(existing_manifest) != automation.digest(candidate_manifest)):
                raise EvaluationConflict('批次 ID 已存在，清单或点位计划不匹配')
            return self.detail(ident)
        data = {'id': ident, 'name': name, 'managed': True, 'created_at': utc(),
                'created_by': actor['username'], 'manifest': manifest}
        if site_plan is not None:
            if (site_plan['specs'] != [r['request']['atomic_spec'] for r in manifest['items']] or
                    (site_plan['limit'] is not None and len(manifest['items']) > site_plan['limit'])):
                raise ValueError('批次条目与已确认的点位计划不匹配')
            manifest['site_consent'] = automation.site_consent_fields(site_plan)
            data['site_plan'] = site_plan
        atomic(target, data)
        self.app.portal.audit(actor, 'batch.prepare', ident, {'case_count': len(manifest['items'])})
        return self.detail(ident)

    def derive(self, ident, raw, actor):
        source = self.detail(ident)
        automation.require_current(source.get('manifest'))
        mode = raw.get('selection', 'remaining')
        if mode not in {'remaining', 'failed'}:
            raise ValueError('selection 只允许 remaining 或 failed')
        chosen = {i['case_id'] for i in source['summary'].get('items', []) if
                  (i['status'] == 'not_started' if mode == 'remaining' else i['status'] in {'auto_qa_failed', 'timeout', 'interrupted', 'submission_rejected'})}
        manifest = copy.deepcopy(source.get('manifest'))
        if not manifest:
            raise ValueError('历史批次缺少可验证清单，不能派生')
        manifest['items'] = [i for i in manifest['items'] if i['case_id'] in chosen]
        if not manifest['items']:
            raise ValueError('没有符合条件的条目')
        manifest['batch_id'] = 'AUTO_'+uuid.uuid4().hex[:16]
        manifest['created_at'] = automation.now()
        result = self.create({'name': raw.get('name', source['name']+' · '+mode), 'manifest': manifest}, actor)
        data, _, path = self.record(result['id'])
        data['derived_from'] = {'id': ident, 'selection': mode, 'at': utc()}
        atomic(path, data)
        return self.detail(result['id'])

    def start(self, ident, raw, actor, *, site_consent=False):
        with self.app.lock:
            if self.busy() or self.app.busy() or self.app.swarm.busy() or self.app.evaluation.busy():
                raise EvaluationConflict('已有批次、场景、采集或测评任务；不会抢占')
            data, directory, path = self.record(ident)
            automation.require_current(data.get('manifest'))
            if path is None:
                raise ValueError('外部 CLI 批次仅供查看；请派生未开始条目并重新审核')
            live = 'simulation_authorization' in raw
            if bool(data.get('site_plan')) != site_consent:
                raise ValueError('仅允许通过点位入口明确确认这份清单')
            if site_consent:
                if live or 'safety_review' in raw:
                    raise ValueError('点位授权不能与其他审核混用')
                frozen = data['manifest']
                frozen_plans = {r['case_id']:r['compiled_plan_sha256'] for r in frozen['items']}
                review = {'mode':automation.SITE_GATE,'confirmed':True,'actor':actor['username'],
                          'site_ref':data['site_plan']['site_ref'],'limit':len(frozen['items']),
                          'manifest_sha256':automation.digest(frozen),'id':ident,
                          **automation.site_consent_fields(data['site_plan'])}
                automation.validate_site_grant(review,frozen)
            elif live:
                if 'safety_review' in raw:
                    raise ValueError('仿真授权和人工审核不能混用')
                review = copy.deepcopy(raw['simulation_authorization'])
                deadline = automation.validate_live_authorization(review,data['manifest'])
                if (review['batch_id'] != ident or automation.digest(data['manifest']) != review['manifest_sha256']
                        or (directory/'state.json').exists()):
                    raise ValueError('仅允许首次执行原始已登记批次')
            else:
                review = copy.deepcopy(raw.get('safety_review'))
                if not isinstance(review, dict):
                    raise ValueError('必须提交逐项人工安全审核或明确的仿真预检授权')
                if actor.get('authenticated'):
                    review['reviewer'] = actor['username']
                automation.validate_review(review, data['manifest'])
            resume = (directory/'state.json').exists()
            if resume and not self.detail(ident)['resumable']:
                raise EvaluationConflict('含失败／中断条目，不能静默重试；请显式派生未开始或失败条目后重新审核')
            if resume and raw.get('resume') is not True:
                raise ValueError('已有执行记录，必须显式确认 resume=true')
            policy = raw.get('qa_failure_policy', 'halt')
            if not isinstance(policy, str) or policy not in automation.QA_FAILURE_POLICIES:
                raise ValueError('qa_failure_policy 必须为 halt 或 continue')
            if resume and read_json(directory/'state.json', {}).get('qa_failure_policy', 'halt') != policy:
                raise ValueError('续跑不能改变质检失败策略；请派生未开始条目')
            timeout = finite(raw.get('episode_timeout_s', 10800), '单条预算秒', 60, 86400)
            budget = finite(raw.get('batch_timeout_s', 86400), '整批预算秒', 60, automation.MAX_BATCH_TIMEOUT)
            if live:
                budget = min(budget,(deadline-datetime.now(timezone.utc)).total_seconds())
            self.cancel = threading.Event()
            self.pause = threading.Event()
            self.runtime_error = None
            manager = self

            class InternalAPI:
                test_mode = False
                site_authorization = review if site_consent else None
                live_route_gate = automation.PILOT_UE_GATE if live else None
                port = manager.port
                url = f'http://127.0.0.1:{port}'

                def get(self, path):
                    if path == '/api/health':
                        return manager.app.health(batch_owner=manager.token)
                    if path == '/api/collections':
                        return manager.app.store.list()
                    if path == '/api/scenes':
                        return [{**s, 'available': available(s)} for s in SCENES.values()]
                    raise ValueError('批次内部接口不允许此路径')

                def post(self, path, body):
                    if path in {'/api/collections', '/api/plan'} and manager.cancel.is_set():
                        raise KeyboardInterrupt('用户停止批次；未开始条目保持不变')
                    if path == '/api/plan':
                        return manager.app.compile(body)
                    if path == '/api/collections':
                        if live and datetime.now(timezone.utc) >= deadline:
                            raise KeyboardInterrupt('仿真批次已到截止时间')
                        provenance={'kind':'batch', 'id':ident,'actor':actor['username']}
                        if site_consent:
                            provenance.update(kind='site_auto',live_route_gate=automation.SITE_GATE,site_ref=review['site_ref'],
                                              compiled_plan_sha256=frozen_plans[body['atomic_spec']['case_id']])
                        if live:
                            provenance['live_route_gate'] = automation.PILOT_UE_GATE
                        result = manager.app.submit(body, batch_owner=manager.token,
                                                    provenance=provenance)
                        return result
                    match = re.fullmatch(r'/api/collections/(UI_[0-9a-f]{16})/stop', path)
                    if match:
                        return manager.app.stop(match[1])
                    raise ValueError('批次内部接口不允许此路径')

            def sleep(seconds):
                if manager.cancel.wait(seconds):
                    raise KeyboardInterrupt('用户停止批次；当前任务需要人工检查')

            # Pause before recording a submission intent, so remaining tasks remain resumable.
            class ManagedRunner(automation.BatchRunner):
                def submit(self, record):
                    if manager.pause.is_set() or manager.cancel.is_set():
                        raise KeyboardInterrupt(automation.PAUSE_AT_BOUNDARY if manager.pause.is_set() else '用户停止批次')
                    return super().submit(record)

            # Verify every original item and compiled plan against the loaded live-gate build.
            # Only the code fingerprint changes; the on-disk manifest stays immutable.
            execution_manifest = ({**data['manifest'],'source_sha256':automation.pilot_sources()} if live else data['manifest'])
            runner = ManagedRunner(execution_manifest, InternalAPI(), directory, max_items=400,
                                   execute=True, safety_review=review, resume=resume, sleep=sleep, load_snapshot=self.app.selections.load_atomic_source,
                                   episode_timeout=timeout, batch_timeout=budget, qa_failure_policy=policy)
            self.active = ident
            data['last_simulation_authorization' if live or site_consent else 'last_review'] = review
            data['last_operator'] = actor['username']
            data['qa_failure_policy'] = policy
            data['last_run_options'] = {'qa_failure_policy': policy, 'episode_timeout_s': timeout, 'batch_timeout_s': budget}
            atomic(path, data)
            def work():
                try:
                    runner.run()
                except KeyboardInterrupt:
                    pass
                except Exception as exc:
                    self.runtime_error = f'{type(exc).__name__}: {exc}'
                finally:
                    self.app.portal.audit(actor, 'batch.finished', ident, {'error': self.runtime_error})
            self.job = threading.Thread(target=work, name='console-batch', daemon=True)
            self.job.start()
            self.app.portal.audit(actor, 'batch.resume' if resume else 'batch.start', ident, data['last_run_options'])
            return {'id': ident, 'status': 'starting', 'resume': resume, 'qa_failure_policy': policy}

    def stop(self, ident, actor, pause=False):
        with self.app.lock:
            if not self.busy() or self.active != ident:
                raise EvaluationConflict('这不是由工作台运行的活动批次')
            (self.pause if pause else self.cancel).set()
            self.app.portal.audit(actor, 'batch.pause' if pause else 'batch.stop', ident)
            return {'id': ident, 'status': 'pause_requested' if pause else 'stop_requested',
                    'message': '当前样本完成后暂停；可以续跑未开始条目' if pause else '停止后封装不完整样本，禁止作为成功样本审批'}


class Portal:
    def __init__(self, app, adapter_registry=None):
        self.app = app
        self.root = app.root/'system/console'
        self.lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry_path = Path(adapter_registry) if adapter_registry else None
        self.selected_adapter = 'startup' if app.evaluation.adapter else None
        self.replay_cache = {}
        self.batches = BatchManager(app)
        self.exports = ArchiveExports(app)

    def audit(self, actor, action, target='', detail=None):
        row = {'time': utc(), 'actor': actor['username'], 'role': actor['role'], 'action': action,
               'target': target, 'detail': detail or {}}
        with self.lock, (self.root/'audit.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            f.flush()

    @staticmethod
    def tail(path, limit=64000):
        try:
            with Path(path).open('rb') as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size-limit))
                text = f.read(limit).decode('utf-8', errors='replace')
                return ('[仅显示日志尾部]\n'+text.split('\n', 1)[-1]) if size > limit else text
        except FileNotFoundError:
            return ''

    def annotation(self, ident):
        self.app.store.get(ident)
        return read_json(self.root/'annotations'/(ident+'.json'), {'revision': 0, 'tags': [], 'notes': '', 'markers': [], 'reviewer': '', 'reason': ''})

    def review_metadata(self, raw, actor):
        if not isinstance(raw, dict):
            raise ValueError('复核备注必须为对象')
        reviewer = actor['username'] if actor.get('authenticated') else string(raw.get('reviewer', actor['username']), '复核人', 80, True)
        return {'reviewer': reviewer, 'actor': actor['username'], 'notes': string(raw.get('notes', ''), '备注', 6000),
                'reason': string(raw.get('reason', ''), '原因', 1000)}

    def annotate(self, ident, raw, actor):
        with self.lock:
            old = self.annotation(ident)
            if type(raw.get('revision')) is not int or raw['revision'] != old['revision']:
                raise EvaluationConflict('备注已被更新；请重新加载，避免覆盖另一位复核人的编辑')
            metadata = self.review_metadata(raw, actor)
            tags, markers = raw.get('tags', []), raw.get('markers', [])
            if not isinstance(tags, list) or len(tags)>20:
                raise ValueError('最多 20 个标签')
            tags = list(dict.fromkeys(string(t, '标签', 40, True) for t in tags))
            if not isinstance(markers, list) or len(markers)>100:
                raise ValueError('最多 100 个时间标记')
            clean = []
            for marker in markers:
                if not isinstance(marker, dict):
                    raise ValueError('非法时间标记')
                clean.append({'time_s': finite(marker.get('time_s'), '仿真秒', 0, 86400),
                              'note': string(marker.get('note'), '标记说明', 500, True)})
            data = {**metadata, 'tags': tags, 'markers': sorted(clean, key=lambda m: m['time_s']),
                    'revision': old['revision']+1, 'updated_at': utc()}
            atomic(self.root/'annotations'/(ident+'.json'), data)
            self.audit(actor, 'sample.annotate', ident, {'revision': data['revision']})
            return data

    def decide(self, ident, raw, actor, approve):
        # Serialize the annotation revision check with the review commit. The
        # original Store video/QA/artifact gates still own the final decision.
        with self.lock:
            annotation = self.annotation(ident)
            if 'revision' in raw and (type(raw['revision']) is not int or raw['revision'] != annotation['revision']):
                raise EvaluationConflict('批注版本已变化；请重新加载并重新确认后再审批')
            metadata = {**annotation, **self.review_metadata(raw, actor)}
            result = (self.app.store.approve if approve else self.app.store.discard)(ident, review=metadata)
            self.audit(actor, 'sample.approve' if approve else 'sample.discard', ident)
            return result

    def reviews(self, query):
        """Read-only human decisions, including records whose media was discarded."""
        get = lambda key, default='': query.get(key, [default])[0]
        page, size = int(get('page', '1')), int(get('page_size', '20'))
        if not 1 <= page <= 1000000 or not 1 <= size <= 100:
            raise ValueError('分页参数越界')
        records = []
        for path in (self.root/'reviews').glob('UI_*.json'):
            if not path.is_symlink() and re.fullmatch(r'UI_[0-9a-f]{16}', path.stem):
                row = read_json(path)
                records.append({**row, 'id': path.stem, 'media_retained': False})
        for manifest in self.app.store.list():
            if manifest['status'] == 'saved':
                directory = self.app.store.evidence_directory(manifest['id'])
                review = read_json(directory/'review.json')
                if review:
                    records.append({**review, 'id': manifest['id'], 'quality': manifest.get('quality'),
                                    'instruction': manifest['request'], 'media_retained': True})
        term, decision = get('q').strip().casefold(), get('decision')
        records = [r for r in records if (not decision or r.get('decision') == decision) and
                   (not term or term in ' '.join(str(r.get(k, '')) for k in
                                                 ('id', 'reviewer', 'actor', 'notes', 'reason', 'tags')).casefold())]
        records.sort(key=lambda r: r.get('reviewed_at') or r.get('discarded_at') or '', reverse=True)
        return {'items': records[(page-1)*size:page*size], 'total': len(records), 'page': page, 'page_size': size}

    def dataset(self, query):
        rows = self.app.store.list()
        total = len(rows)
        stats = {'total': total, 'pending_review': 0, 'saved': 0, 'qa_pass': 0, 'qa_fail': 0, 'active': 0, 'by_scene': {}, 'by_class': {}}
        for m in rows:
            if m['status'] in {'pending_review', 'saved'}:
                stats[m['status']] += 1
            if m['status'] in ACTIVE:
                stats['active'] += 1
            else:
                stats['qa_pass' if (m.get('quality') or {}).get('pass') is True else 'qa_fail'] += 1
            for key, field in [('by_scene', 'scene_id'), ('by_class', 'instruction_class')]:
                value = m['request'][field]
                stats[key][value] = stats[key].get(value, 0)+1
            m['annotation'] = self.annotation(m['id'])
        get = lambda key, default='': query.get(key, [default])[0]
        term, tag = get('q').strip().casefold(), get('tag').strip()
        status, scene, category, quality = get('status'), get('scene'), get('class'), get('quality')
        filtered = []
        for m in rows:
            req, ann = m['request'], m['annotation']
            if status and m['status'] != status or scene and req['scene_id'] != scene or category and req['instruction_class'] != category:
                continue
            if get('collection_type') and (m.get('collection_type') or 'unknown') != get('collection_type'):
                continue
            if tag and tag not in ann['tags']:
                continue
            qa = (m.get('quality') or {}).get('pass')
            if quality == 'pass' and qa is not True or quality == 'fail' and (m['status'] in ACTIVE or qa is True):
                continue
            if term and term not in ' '.join([m['id'], req['instruction'], ann['notes'], *ann['tags']]).casefold():
                continue
            if get('after') and m['created_at'][:10] < get('after') or get('before') and m['created_at'][:10] > get('before'):
                continue
            filtered.append(m)
        page, size = int(get('page', '1')), int(get('page_size', '20'))
        if not 1 <= page <= 1000000 or not 1 <= size <= 100:
            raise ValueError('分页参数越界')
        if get('sort') == 'oldest':
            filtered.reverse()
        return {'items': filtered[(page-1)*size:page*size], 'total': len(filtered), 'page': page, 'page_size': size,
                'stats': stats, 'tags': sorted({t for m in rows for t in m['annotation']['tags']})}

    def export_dataset(self, raw):
        ids = raw.get('ids')
        if ids is not None and (not isinstance(ids, list) or len(ids)>10000 or not all(isinstance(i, str) for i in ids)):
            raise ValueError('非法样本 ID 列表')
        query = raw.get('filters', {})
        if not isinstance(query, dict) or not all(isinstance(v, str) for v in query.values()):
            raise ValueError('filters 必须是字符串映射')
        filters = {} if ids is not None else {k: [v] for k,v in query.items()}
        rows, page = [], 1
        while True:
            result = self.dataset({**filters, 'page': [str(page)], 'page_size': ['100']})
            rows.extend(result['items'])
            if page*100 >= result['total']:
                break
            page += 1
        if ids is not None:
            selected = set(ids)
            if not selected <= {m['id'] for m in self.app.store.list()}:
                raise KeyError('导出包含不存在的样本')
            rows = [m for m in rows if m['id'] in selected]
        if raw.get('format') == 'csv':
            flat = [{'id': m['id'], **{k:m.get(k) for k in ('collection_type','capture_workflow','task_id')}, 'status': m['status'], 'created_at': m['created_at'], **m['request'],
                     'quality_pass': (m.get('quality') or {}).get('pass'), **m['annotation']} for m in rows]
            return csv_bytes(flat, ['id','collection_type','capture_workflow','task_id','status','created_at','scene_id','instruction_class','drone_count','instruction','quality_pass','tags','reviewer','notes','reason','markers']), 'text/csv; charset=utf-8', 'dataset.csv'
        if raw.get('format', 'json') != 'json':
            raise ValueError('只支持 JSON 或 CSV 元数据导出')
        return json.dumps({'exported_at': utc(), 'scope': 'metadata_only_no_raw_frames', 'samples': rows}, ensure_ascii=False, indent=2).encode(), 'application/json', 'dataset.json'

    def replay(self, ident):
        artifacts_dir, manifest = self.app.store.get(ident)
        directory = self.app.store.evidence_directory(ident)
        if manifest['status'] in ACTIVE:
            raise EvaluationConflict('任务仍在写入；完成封装后再加载同步回放')
        trajectory = directory/'trajectory/all_drones.csv'
        key = (ident, trajectory.stat().st_mtime_ns if trajectory.exists() else 0, manifest['status'])
        with self.lock:
            if key in self.replay_cache:
                return copy.deepcopy(self.replay_cache[key])
        names = [p['vehicle_name'] for p in manifest['request']['spawn_positions_ned_m']]
        sampled = sample_trajectory(trajectory, names)
        def evidence(name):
            p = directory/name
            if not p.resolve().is_relative_to(directory.resolve()):
                raise PermissionError('证据路径越界')
            return read_json(p)
        obstacle = evidence('config/swarm-obstacle-map.json') or {}
        points = obstacle.get('points', [])
        obstacle = {k: v for k,v in obstacle.items() if k != 'points'}
        obstacle.update(points=points[::max(1, math.ceil(len(points)/10000))], source_points=len(points))
        result = {'id': ident, 'manifest': copy.deepcopy(manifest_view(manifest)), **sampled,
                  'coordinate_frame': 'world-local NED metres',
                  'plan': evidence('config/resolved-execution-plan.json') or evidence('config/execution-plan.json'),
                  'obstacle_map': obstacle,
                  'evidence': {name: evidence(name) for name in ['config/ground-calibration-report.json','config/landing-adjustments.json','quality_report.json']},
                  'artifacts': sorted(str(p.relative_to(artifacts_dir)) for p in artifacts_dir.rglob('*') if p.is_file() and p.suffix in {'.json','.csv','.jsonl','.mp4'} and p.resolve().is_relative_to(artifacts_dir.resolve()))}
        with self.lock:
            if len(self.replay_cache)>=4:
                self.replay_cache.pop(next(iter(self.replay_cache)))
            self.replay_cache[key] = result
        return copy.deepcopy(result)

    def templates(self):
        return read_json(self.root/'templates.json', [])

    def save_template(self, raw, actor):
        name = string(raw.get('name'), '配置名称', 100, True)
        req = copy.deepcopy(raw.get('request'))
        if not isinstance(req, dict):
            raise ValueError('配置缺少 request')
        req['safety_confirmed'] = True  # Pure compiler validation, never a site approval.
        req = self.app.compile(req)['request']
        req['safety_confirmed'] = False
        data = {'id':'TPL_'+uuid.uuid4().hex[:16], 'name':name, 'request':req, 'created_at':utc(), 'created_by':actor['username']}
        with self.lock:
            rows = read_json(self.root/'templates.json', [])
            if len(rows)>=200:
                raise ValueError('最多保存 200 个配置；请先删除不用的配置')
            rows.append(data)
            atomic(self.root/'templates.json', rows)
            self.audit(actor, 'template.save', data['id'])
        return data

    def delete_template(self, ident, actor):
        if not TEMPLATE_ID.fullmatch(ident):
            raise ValueError('内置模板不可删除')
        with self.lock:
            rows = read_json(self.root/'templates.json', [])
            if not any(r['id'] == ident for r in rows):
                raise KeyError('配置不存在')
            atomic(self.root/'templates.json', [r for r in rows if r['id'] != ident])
            self.audit(actor, 'template.delete', ident)
        return {'deleted': ident}

    def catalog(self):
        return automation.pilot.catalog()

    def catalog_request(self, raw):
        raise ValueError('旧目录已停用，请从 type1/type3 自动采集表单准备任务')

    def diagnostics(self, actor):
        health = self.app.health()
        ident = health.get('active_id')
        current = None
        if ident:
            try:
                directory, manifest = self.app.store.get(ident)
                current = {'manifest': copy.deepcopy(manifest), 'execution_plan': read_json(directory/'config/execution-plan.json')}
            except KeyError:
                pass
        logs = {'console_audit': self.tail(self.root/'audit.jsonl')}
        # Never expose arbitrary user-supplied paths or credentials.
        if actor['role'] in {'admin','operator'}:
            candidates = {'scene': health.get('scene', {}).get('log'), 'expert': (health.get('swarm_expert', {}).get('job') or {}).get('log_path')}
            for name, path in candidates.items():
                if path and Path(path).resolve().is_relative_to(self.app.root.resolve()):
                    logs[name] = self.tail(path)
        return {'health': health, 'current_task': current, 'logs': logs, 'generated_at': utc(),
                'batch': {'active_id': self.batches.active, 'busy': self.batches.busy()},
                'capabilities': self.adapters()}

    def registry(self):
        if not self.registry_path:
            return []
        data = read_json(self.registry_path)
        if not isinstance(data, dict) or set(data) != {'adapters'} or not isinstance(data['adapters'], list):
            raise ValueError('本地评测注册表格式错误')
        ids = set()
        for row in data['adapters']:
            if not isinstance(row, dict) or set(row)-{'id','label','factory','description'}:
                raise ValueError('注册表含非法字段')
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', row.get('id','')) or row['id'] in ids:
                raise ValueError('注册表 ID 非法或重复')
            if not re.fullmatch(r'[a-zA-Z_][\w.]*:[a-zA-Z_]\w*', row.get('factory','')):
                raise ValueError('注册表 factory 非法')
            ids.add(row['id'])
        return data['adapters']

    def adapters(self):
        try:
            registered = [{k:v for k,v in r.items() if k != 'factory'} for r in self.registry()]
            caps = self.app.evaluation.capabilities()
            error = None
        except Exception as exc:
            registered, caps, error = [], {'configured':False, 'busy':self.app.evaluation.busy()}, str(exc)
        return {'registered':registered, 'selected':self.selected_adapter, 'capabilities':caps, 'error':error,
                'configuration': '仅管理员可选服务启动时指定的本地注册表 ID；HTTP 不接收 Python 路径、代码或模型文件。',
                'missing_dependency': None if caps.get('configured') else '需要真实环境适配器及 teacher / learned / baseline 策略和权重；此工作台不会生成假能力'}

    def select_adapter(self, raw, actor):
        with self.app.lock:
            if self.app.health()['any_busy']:
                raise EvaluationConflict('存在活动任务；不可切换评测适配器')
            ident = raw.get('id')
            row = next((r for r in self.registry() if r['id'] == ident), None)
            if row is None:
                raise ValueError('仅允许选择管理员在本地注册的 ID')
            adapter = load_adapter(row['factory'])
            candidate = EvaluationRunner(self.app.evaluation.store, adapter)
            if not candidate.capabilities()['configured']:
                raise ValueError(candidate.capabilities()['reason'])
            self.app.evaluation.adapter = adapter
            self.selected_adapter = ident
            self.audit(actor, 'evaluation.adapter', ident)
            return self.adapters()

    def evaluation_report(self, raw):
        ids = raw.get('batch_ids', [])
        if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or not all(isinstance(i, str) for i in ids):
            raise ValueError('请选择 1–100 个冻结批次')
        batches = []
        rows = []
        for ident in dict.fromkeys(ids):
            batch = self.app.evaluation.store.batch(ident)
            attempts = self.app.evaluation.store.attempts(ident)
            batch['attempts'] = attempts
            batch['summary'] = self.app.evaluation.store.summary(attempts)
            batch['by_class'] = {c:self.app.evaluation.store.summary([a for a in attempts if a['class'] == c]) for c in ('F','A')}
            batch['distributions'] = {c: metric_distributions([a for a in attempts if c == 'all' or a['class'] == c])
                                      for c in ('all', 'F', 'A')}
            batches.append(batch)
            for a in attempts:
                rows.append({'batch_id':ident, 'batch_name':batch['definition']['name'], 'sha256':batch['sha256'],
                             'attempt_id':a['id'], 'suite_id':a['suite_id'], 'case_id':a['case_id'], 'class':a['class'],
                             'role':a['role'], 'status':a['status'], 'error':a.get('error'), 'scorer_version':batch['scorer_version'], **(a.get('scores') or {})})
        compatible = len({json.dumps({'protocol':b['definition']['protocol'], 'cases':b['definition']['cases'], 'scorer_version':b['scorer_version']}, sort_keys=True) for b in batches}) == 1
        report = {'exported_at':utc(), 'denominator':'all_terminal_attempts_including_failure_timeout_cancellation_interruption',
                  'comparable_protocol_and_cases':compatible, 'batches':batches,
                  'note':'不同用例／协议仅并列展示，不构成受控策略优劣结论；未结束尝试单列，证据不足计入失败。'}
        if raw.get('format') == 'csv':
            return csv_bytes(rows, ['batch_id','batch_name','sha256','attempt_id','suite_id','case_id','class','role','status','scorer_version','success','error','target_correct','task_completed','f_formation_compliant','a_template_required','safe','goal_error_m','max_shape_error_m','min_separation_m','min_clearance_m']), 'text/csv; charset=utf-8', 'evaluation-report.csv'
        if raw.get('format', 'json') != 'json':
            raise ValueError('只支持 JSON 或 CSV')
        return json.dumps(report, ensure_ascii=False, indent=2).encode(), 'application/json', 'evaluation-report.json'
