#!/usr/bin/env python3
"""Bounded, serial collection client. Prepare/inspect are offline; run needs explicit consent.

No UE launcher, flight-controller commands, automatic approvals, deletions, or POST retries.
"""
import argparse
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import http.client
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
from urllib.parse import urlsplit
import uuid

sys.dont_write_bytecode = True
DATASET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATASET/'service'))
import atomic_pilot as pilot
from site_landmark_audit import site_e_task, consistent_landmark_report, uses_no_preflight
from site_collection import (SITE_GATE, SITE_COLLECTOR, TYPE2_SUPPLEMENT, TYPE2_RECOVERY, TYPE2_SUPPLEMENT_MAX, MOTION_SUPPLEMENT,
                             REMAINING, E03_HEIGHT, E03_TEMPLATES, E03_PER_SIDE, E03_LIMIT, e03_preview_hash, check_ref)
from site_motion import GAP_TEMPLATES, task_of as motion_task, consistent_report as consistent_motion_report
import site_m06_clearance as m06_clearance
CATALOG = DATASET/'handoffs/AF_200_spawn_20261023'
VERSION = 'serial-collection-v1'
PAUSE_AT_BOUNDARY = '批次已在任务边界暂停'
# The original handoff remains immutable. This one reviewed console release is
# compatible only at the exact source hashes listed in a fixed local record.
# Planner/runtime/site/semantic inputs are never eligible for an exception.
CONSOLE_COMPATIBILITY = DATASET/'tools/console_compatibility_20261024.json'
CONSOLE_BASE_SNAPSHOT_SHA256 = '4a97ee3411429bd9ab0a3f803728182e30d38da66a3f3db12e731f1cdc9b0b08'
CONSOLE_COMPATIBLE_SOURCES = {
    'datasets/multidrone_language/service/server.py': '626a82c64d443138e7e870c58f7741245cbf47a2679e5d2ef0bcb96bed3c7191',
    'datasets/multidrone_language/frontend/app.js': '078ac80a2bc8170f9c8f16a511236d171a2997df451b6791c570dc9483940892',
    'datasets/multidrone_language/frontend/README.md': '4ad6a5c1b2e8f38564426f1a32221cb481d2555c41ff89646efb6456d12c499b',
}
CONSOLE_RELEASE_DEPENDENCIES = tuple('datasets/multidrone_language/'+name for name in (
    'tools/auto_collect.py',
    'service/console_portal.py', 'service/console_auth.py', 'service/console_exports.py',
    'service/evaluation.py',
    'frontend/index.html', 'frontend/styles.css', 'frontend/collection-tools.js',
    'frontend/shared/core.js', 'frontend/shared/session.js', 'frontend/shared/base.css',
    'frontend/shared/preferences.js', 'frontend/shared/preferences.css',
    'frontend/shared/spatial.js', 'frontend/shared/replay.js', 'frontend/shared/quality.js',
    'frontend/workspace/index.html', 'frontend/workspace/app.js', 'frontend/workspace/styles.css',
    'frontend/workspace/data-tools.js',
    'frontend/login/index.html', 'frontend/login/app.js',
    'frontend/evaluation/index.html', 'frontend/evaluation/app.js', 'frontend/evaluation/styles.css',
    'frontend/evaluation/tools.js', 'frontend/evaluation/distributions.js',
))
DEFAULT_IDS = 'A001,F001,A011,F011,A021,F021,A031,F031,A041,F041'
ACTIVE = {'starting', 'collecting', 'encoding', 'stopping'}
TERMINAL = {'pending_review', 'saved'}
GOOD = 'auto_qa_pass_pending_review'
QA_FAILURE_POLICIES = ('halt', 'continue')
MAX_BATCH_TIMEOUT = 604800  # Seven days; long manifests still have a finite wall-clock budget.
ITEM_STATES = {'not_started', 'submitting', 'submission_unknown', 'submission_rejected',
               'submitted', 'collecting', 'interrupted', 'timeout', 'auto_qa_failed',
               'invalid_quality_evidence', GOOD}
MOCK_MARKER = 'isolated_mock_no_ue'
ID_RE = re.compile(r'UI_[0-9a-f]{16}\Z')
REQUIRED_CHECKS = ('execution_completed', 'all_streams', 'landed_and_disarmed',
                   'native_fps_at_least_30', 'max_gap_within_30fps',
                   'encoded_all_frames', 'no_raw_frame_files')


class BatchError(RuntimeError):
    pass


class APIError(BatchError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def require(ok, message):
    if not ok:
        raise BatchError(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BatchError(f'另一个批次进程持有锁：{path}') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def catalog_module():
    spec = importlib.util.spec_from_file_location('af_catalog', CATALOG/'build_handoff.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def console_compatibility(snapshot):
    """No caller-supplied override path, wildcard hashes or mutable allowlist."""
    if not CONSOLE_COMPATIBILITY.is_file():
        return {}
    record = load_json(CONSOLE_COMPATIBILITY)
    require(isinstance(record, dict) and record.get('version') == 'console-workspace-20261024-v1', '控制台兼容记录版本错误')
    require(record.get('scope') == 'console_only_no_site_approval', '控制台兼容记录用途不正确')
    require(record.get('source_snapshot_sha256') == CONSOLE_BASE_SNAPSHOT_SHA256 == file_sha(CATALOG/'source_snapshot.json'),
            '控制台兼容记录对应的原始冻结快照不匹配')
    changes = record.get('changes')
    require(isinstance(changes, dict) and set(changes) == set(CONSOLE_COMPATIBLE_SOURCES),
            '兼容记录只允许固定的 server/app/README 三个文件；不可扩展到规划器、运行时或场地')
    original = {row['path']: row['sha256'] for row in snapshot['files']}
    accepted = {}
    for name, baseline in CONSOLE_COMPATIBLE_SOURCES.items():
        row = changes[name]
        require(isinstance(row, dict) and set(row) == {'before_sha256', 'after_sha256', 'reason'}, '兼容变更字段错误')
        require(row['before_sha256'] == baseline == original.get(name), f'兼容记录原始哈希错误：{name}')
        require(isinstance(row['reason'], str) and bool(row['reason'].strip()), '兼容变更必须说明原因')
        require(isinstance(row['after_sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', row['after_sha256']), '兼容记录哈希格式错误')
        require(file_sha(DATASET.parents[1]/name) == row['after_sha256'], f'控制台版本变化，兼容记录已过期：{name}')
        accepted[name] = row['after_sha256']
    dependencies = record.get('dependencies')
    require(isinstance(dependencies, dict) and set(dependencies) == set(CONSOLE_RELEASE_DEPENDENCIES),
            '控制台兼容记录必须覆盖全部固定加载模块，不接受额外文件或省略依赖')
    for name, expected in dependencies.items():
        require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), '依赖哈希格式错误')
        require(file_sha(DATASET.parents[1]/name) == expected, f'控制台依赖变化，兼容记录已过期：{name}')
    return accepted


def verify_catalog_sources():
    # Fail closed on edited catalog content or changed compiler/runtime assumptions.
    hashes = load_json(CATALOG/'generated_artifacts_sha256.json')['files']
    for name, expected in hashes.items():
        require(Path(name).name == name, '非法目录文件名')
        require(file_sha(CATALOG/name) == expected, f'目录内容变化：{name}；先审查并重新验证')
    snapshot = load_json(CATALOG/'source_snapshot.json')
    compatible = console_compatibility(snapshot)
    for row in snapshot['files']:
        source = (DATASET.parents[1]/row['path']).resolve()
        require(source.is_relative_to(DATASET.parents[1]), '非法源码快照路径')
        actual = file_sha(source)
        require(actual == row['sha256'] or actual == compatible.get(row['path']),
                f'源码变化：{row["path"]}；先审查交接兼容性')


def prepare_manifest(ids, scene, spawn):
    verify_catalog_sources()
    h = catalog_module()
    records = {}
    for mode in ('A', 'F'):
        for line in (CATALOG/f'instructions_{mode}.jsonl').read_text().splitlines():
            row = json.loads(line)
            records[row['semantic_id']] = row
    require(1 <= len(ids) <= 400 and len(set(ids)) == len(ids), '需指定 1–400 个不重复语义 ID')
    config = load_json(CATALOG/'spawn_profiles.json')
    items = []
    for sid in ids:
        require(sid in records, f'不存在的语义：{sid}')
        r = records[sid]
        profile = r['primary_spawn_profile_id'] if spawn == 'primary' else spawn
        req = h.request_for(r, config, scene, profile, confirm=False)
        checked = copy.deepcopy(req)
        checked['safety_confirmed'] = True  # Pure compiler invocation; no HTTP.
        plan = h.compile_plan(checked)
        items.append({'case_id':f'{sid}__{scene}__{profile}', 'semantic_id':sid,
                      'pair_id':r['pair_id'], 'semantic_sha256':r['semantic_sha256'],
                      'scene_id':scene, 'spawn_profile_id':profile,
                      'base_scene_family_id':f'{scene}__default_site_unverified_v1',
                      'split':'unassigned', 'request':req,
                      'compiled_plan_sha256':digest(plan), 'phase_count':len(plan['phases'])})
    return {'schema_version':VERSION, 'created_at':now(),
            'batch_id':'AUTO_'+uuid.uuid4().hex[:16],
            'catalog_version':h.VERSION, 'catalog_source_snapshot_sha256':file_sha(CATALOG/'source_snapshot.json'),
            'scope':'AirSim simulation only; all results require manual review',
            'items':items}



def prepare_translated_manifest(ids, scene, delta):
    """User-permitted bounded horizontal spawn translation, never a safety certificate.

    Keep original semantic/pair/family identities; create distinct case IDs so
    failed original cases are not overwritten or silently retried.
    """
    require(isinstance(delta, (list, tuple)) and len(delta) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in delta),
            '出生位移必须为三个有限数值')
    delta = [float(x) for x in delta]
    require(delta[2] == 0 and 0 < math.hypot(*delta[:2]) <= 30,
            '仅允许30米以内非零水平位移；禁止垂直抖动')
    manifest = prepare_manifest(ids, scene, 'S00')
    compiler = catalog_module().compile_plan
    profile = 'T'+digest(delta)[:12]
    for item in manifest['items']:
        item['spawn_translation_ned_m'] = delta.copy()
        item['spawn_base_profile_id'] = 'S00'
        item['spawn_profile_id'] = profile
        item['case_id'] = f"{item['semantic_id']}__{scene}__{profile}"
        for point in item['request']['spawn_positions_ned_m']:
            for key, amount in zip(('x','y','z'), delta):
                point[key] += amount
        checked = copy.deepcopy(item['request'])
        checked['safety_confirmed'] = True
        plan = compiler(checked)
        item['compiled_plan_sha256'] = digest(plan)
        item['phase_count'] = len(plan['phases'])
    return manifest


def pilot_item(spec, load_snapshot=None):
    plan = pilot.bind({'atomic_spec':spec, 'safety_confirmed':True}, load_snapshot)
    return {'case_id':spec['case_id'], 'semantic_id':spec['template_id'], 'pair_id':None,
            'semantic_sha256':plan['atomic_contract']['template_sha256'], 'scene_id':spec['scene_id'],
            'spawn_profile_id':spec['formation'], 'base_scene_family_id':spec['scene_id'], 'split':'unassigned',
            'task_id':plan['task_id'], 'collection_type':plan['collection_type'],
            'request':{'atomic_spec':spec, 'safety_confirmed':False}, 'compiled_plan_sha256':digest(plan),
            'phase_count':len(plan['phases'])}


def pilot_sources():
    sources = [Path(__file__), pilot.TABLE, *sorted((DATASET/'service').glob('*.py'))]
    return digest({str(p.relative_to(DATASET.parents[1])):file_sha(p) for p in sources})


def prepare_pilot(specs, load_snapshot=None):
    require(isinstance(specs,list) and 1 <= len(specs) <= 400, 'pilot 需要 1–400 条有序 TaskSpec')
    manifest = {'schema_version':pilot.VERSION,'batch_id':'AUTO_'+uuid.uuid4().hex[:16],
                'created_at':now(),'source_sha256':pilot_sources(),'items':[pilot_item(s, load_snapshot) for s in specs]}
    return validate_manifest(manifest,400,load_snapshot)


def require_current(manifest):
    require(isinstance(manifest,dict) and manifest.get('schema_version') == pilot.VERSION,
            '历史清单仅供查阅；请使用当前原子任务清单（type2 需点位组）')


def validate_manifest(manifest, max_items=10, load_snapshot=None):
    require(isinstance(manifest, dict) and manifest.get('schema_version') in (VERSION,pilot.VERSION), '未知批次版本')
    require(type(max_items) is int and 1 <= max_items <= 400, 'max_items 必须在 1–400')
    rows = manifest.get('items')
    require(isinstance(rows, list) and 1 <= len(rows) <= max_items <= 400,
            f'批次数量必须在 1–{max_items}；不会静默截断')
    require(isinstance(manifest.get('batch_id'), str) and
            re.fullmatch(r'AUTO_[0-9a-f]{16}', manifest['batch_id']), '非法 batch_id')
    require(all(isinstance(r, dict) and all(isinstance(r.get(k), str) for k in
                ('case_id', 'semantic_id', 'scene_id', 'spawn_profile_id')) for r in rows), '非法批次条目')
    if manifest['schema_version'] == pilot.VERSION:
        require(manifest.get('source_sha256') == pilot_sources(), 'pilot 源码或语义模板已更改；请重新生成并审核')
        require(len({r['case_id'] for r in rows}) == len(rows), 'case_id 重复')
        for r in rows:
            require(r == pilot_item(r['request']['atomic_spec'],load_snapshot), 'pilot 条目或计划指纹与模板不一致')
        return manifest
    verify_catalog_sources()
    require(manifest.get('catalog_source_snapshot_sha256') == file_sha(CATALOG/'source_snapshot.json'), '源码快照不匹配')
    require(len({r['case_id'] for r in rows}) == len(rows), 'case_id 重复')
    # Rebuild canonical semantics + declared bounded translation; edited coordinates/hashes still fail.
    for r in rows:
        if 'spawn_translation_ned_m' in r:
            regenerated = prepare_translated_manifest([r['semantic_id']], r['scene_id'], r['spawn_translation_ned_m'])['items'][0]
        else:
            regenerated = prepare_manifest([r['semantic_id']], r['scene_id'], r['spawn_profile_id'])['items'][0]
        require(r == regenerated, f'条目被修改或与目录不符：{r.get("case_id")}')
    return manifest


def make_review_template(manifest):
    return {'manifest_sha256':digest(manifest), 'confirmed':False,
            'reviewer':'', 'reviewed_at':'', 'evidence':'',
            'case_ids':[r['case_id'] for r in manifest['items']],
            'note':'仅在逐项勘察出生点、全路线和落地点后人工填写；模板不是安全证据。'}


PILOT_UE_GATE = 'pilot_ue_live_route_gate_v1'
# One-time run grants: stop time, frozen source revision and full ordered manifest hash.
_MORNING = ('2026-11-22T11:00:00+08:00', '6370ea1110f145c5c45559fc9ab89d8aa549b708eadbe7f6e0cdf9915145a80f')
LIVE_GRANTS = {
    'BATCH_83cfe077541d4341': (*_MORNING, '137cb4ed5947b72e0590024c278b178e3af4b0207627af37dd27037b663087c8'),
    'BATCH_3fa655d2f8bf4c01': (*_MORNING, '09cfdcdc4bb6085b0f47db6da523a43ffd7bf2cd1a088dd181e9ef4d59e3706c'),
    'BATCH_4fdbfc38202743a7': ('2026-11-22T18:00:00+08:00',
                               '2e52cf784635d7b2774e607b7aac02dbd13a0388079d6631fdf6d916ed92d990',
                               '0dafde9f1c87f4dce19b366b47a67578fc8fab1b7f7f4310503cbbf21f806019')}


def site_consent_fields(record):
    return {k:record[k] for k in ('preview_sha256','scope','parent_batch_id','parent_manifest_sha256',
                                   'completed_batch_id','completed_manifest_sha256','retry_sources_sha256') if k in record}


def validate_site_grant(auth, manifest):
    require(auth.get('mode')==SITE_GATE and auth.get('confirmed') is True and
            auth.get('manifest_sha256')==digest(manifest), '点位授权与冻结清单不匹配')
    ref = check_ref(auth.get('site_ref'))
    require(isinstance(auth.get('preview_sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', auth['preview_sha256']) and
            manifest.get('site_consent') == site_consent_fields(auth), '点位授权范围或预览与冻结清单不匹配')
    allowed={'type1':{'M01','M02','M03','M04','M05','M06'},'type2':{'E01','E02','E03'},'type3':{'F01','F02'}}
    if 'scope' in auth or 'parent_batch_id' in auth:
        parent = auth.get('parent_batch_id')
        scope=auth.get('scope')
        require(isinstance(parent,str) and re.fullmatch(r'BATCH_[0-9a-f]{16}',parent) and parent!=auth.get('id'), '无效的补采原批次')
        if scope==TYPE2_SUPPLEMENT:
            require(len(manifest['items']) <= TYPE2_SUPPLEMENT_MAX and all(r['collection_type']=='type2' for r in manifest['items']),
                    f'Type 02 专项仅允许最多 {TYPE2_SUPPLEMENT_MAX} 条 Type 02 任务')
        elif scope==TYPE2_RECOVERY:
            original=auth.get('parent_manifest_sha256'); sources=auth.get('retry_sources_sha256'); items=manifest['items']
            require(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in (original,sources))
                    and 0<len(items)<=TYPE2_SUPPLEMENT_MAX and all(i['collection_type']=='type2' for i in items)
                    and auth['preview_sha256']==digest([scope,parent,original,sources,items]),
                    '重采授权与原清单、来源证据、执行顺序或编译结果不一致')
        elif scope==REMAINING:
            original=auth.get('parent_manifest_sha256')
            require(isinstance(original,str) and re.fullmatch(r'[0-9a-f]{64}',original) and
                    auth['preview_sha256']==digest([REMAINING,parent,original,manifest['items']]),
                    '剩余项与确认的原清单、顺序或编译结果不一致')
        elif scope==E03_HEIGHT:
            items=manifest['items']; done=auth.get('completed_batch_id'); original=auth.get('parent_manifest_sha256'); end=auth.get('completed_manifest_sha256')
            templates=[r['request']['atomic_spec']['template_id'] for r in items]
            require(isinstance(done,str) and re.fullmatch(r'BATCH_[0-9a-f]{16}',done) and done!=auth.get('id') and
                    all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in (original,end)) and
                    len(items)==len({r['case_id'] for r in items})==E03_LIMIT and all(templates.count(t)==E03_PER_SIDE for t in E03_TEMPLATES) and
                    all(r['task_id']=='E03' and r['collection_type']=='type2' and r['phase_count']==2 and
                        r['request']['atomic_spec']['case_id']==r['case_id'] for r in items) and
                    auth['preview_sha256']==e03_preview_hash(parent,original,done,end,items),
                    'E03 补采必须绑定已完成组、原点位清单与左右各三条已核对的路线')
        else:
            require(scope==MOTION_SUPPLEMENT and all(r['request']['atomic_spec']['template_id'] in GAP_TEMPLATES for r in manifest['items']), '动作专项只允许 M03、M06 和 F01 扩距')
    require(manifest['schema_version']==pilot.VERSION and type(auth.get('limit')) is int and
            auth['limit'] == len(manifest['items']) and auth['limit'] > 0 and all(
                r['scene_id']=='citysample' and r.get('task_id') in allowed.get(r['collection_type'],set()) and
                r['request']['atomic_spec']['template_id'].startswith('SFAT-'+r['task_id']+'-') and
                r['request']['atomic_spec'].get('site_ref')==ref for r in manifest['items']),
            '点位预检只允许同一组中受支持的有限原子任务')


def collector_pin(request):
    return SITE_COLLECTOR if request.get('atomic_spec',{}).get('site_ref') else pilot.COLLECTOR if 'atomic_spec' in request else 15


def validate_live_authorization(auth, manifest):
    require(isinstance(auth, dict) and auth.get('mode') == PILOT_UE_GATE and
            isinstance(auth.get('batch_id'), str) and auth['batch_id'] in LIVE_GRANTS,
            '仿真执行授权未绑定本批清单')
    stop, source, frozen_sha = LIVE_GRANTS[auth['batch_id']]
    require(auth.get('stop_at') == stop and auth.get('authorized') is True and
            auth.get('manifest_sha256') == frozen_sha == digest({**manifest, 'source_sha256':source}),
            '仿真执行授权未绑定本批清单')
    require(manifest.get('schema_version') == pilot.VERSION and all(
        x['collection_type'] in ('type1','type3') and x['scene_id']=='citysample' and
        x['request']['atomic_spec'].get('spawn_ref') for x in manifest['items']),
        '实时仿真预检仅支持已绑定出生点的 CitySample 原子任务')
    deadline = datetime.fromisoformat(auth['stop_at'])
    require(deadline.tzinfo is not None and 0 < (deadline-datetime.now(timezone.utc)).total_seconds() <= 86400,
            '截止时间无效或已到期')
    return deadline


def validate_review(review, manifest):
    require(isinstance(review, dict) and review.get('confirmed') is True, '缺少场地审核或已授权仿真自动预检')
    require(review.get('manifest_sha256') == digest(manifest), '安全审核不属于这个批次')
    require(review.get('case_ids') == [r['case_id'] for r in manifest['items']], '安全审核未覆盖完整有序批次')
    for key in ('reviewer', 'reviewed_at', 'evidence'):
        require(isinstance(review.get(key), str) and bool(review[key].strip()), f'安全审核缺少 {key}')
    try:
        stamp = datetime.fromisoformat(review['reviewed_at'].replace('Z', '+00:00'))
        require(stamp.tzinfo is not None and stamp <= datetime.now(timezone.utc), '审核日期需含时区且不能在未来')
    except ValueError as exc:
        raise BatchError('审核日期必须为含时区的 ISO-8601') from exc


    if review.get('mode') is not None:
        require(manifest['schema_version'] != pilot.VERSION, 'pilot 清单仅接受逐项人工场地审核')
        from simulation_preflight import validate_simulation_review
        validate_simulation_review(review, manifest)


class LocalAPI:
    """Direct loopback HTTP only. No proxies, redirects, POST retries or remote endpoints."""
    test_mode = False

    def __init__(self, url='http://127.0.0.1:8765', timeout=15):
        parsed = urlsplit(url)
        require(parsed.scheme == 'http' and parsed.hostname in ('127.0.0.1', 'localhost'), '仅允许本机 HTTP 控制台')
        require(not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
                and parsed.path in ('', '/'), '服务 URL 不得包含认证、路径或查询')
        try:
            port = parsed.port or 80
        except ValueError as exc:
            raise BatchError('服务端口错误') from exc
        require(1 <= port <= 65535 and math.isfinite(timeout) and 0 < timeout <= 60, '端口/HTTP 超时越界')
        self.host, self.port, self.timeout = '127.0.0.1', port, timeout
        self.url = f'http://127.0.0.1:{port}'

    def request(self, method, path, payload=None):
        allowed = ((method == 'GET' and path in ('/api/health', '/api/scenes', '/api/collections'))
                   or (method == 'POST' and path in ('/api/plan', '/api/collections'))
                   or (method == 'POST' and re.fullmatch(r'/api/collections/UI_[0-9a-f]{16}/stop', path)))
        require(allowed, f'禁止自动化接口：{method} {path}')
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            data = canonical(payload).encode() if payload is not None else None
            conn.request(method, path, body=data, headers={'Content-Type':'application/json'})
            response = conn.getresponse()
            body = response.read(16*1024*1024+1)
            require(len(body) <= 16*1024*1024, 'API 响应过大')
            if not 200 <= response.status < 300:
                raise APIError(f'HTTP {response.status}: {body[:1000].decode(errors="replace")}', response.status)
            try:
                return json.loads(body)
            except (ValueError, UnicodeDecodeError) as exc:
                raise APIError('API 返回非 JSON；提交是否成功可能未知') from exc
        except (OSError, http.client.HTTPException) as exc:
            raise APIError(f'{method} {path}: {type(exc).__name__}: {exc}') from exc
        finally:
            conn.close()

    def get(self, path):
        return self.request('GET', path)

    def post(self, path, body):
        return self.request('POST', path, body)


def required_checks(request, *, skip_preflight=False):
    if 'atomic_spec' in request:
        landmark = ['site_landmark_task_verified'] if site_e_task(request) else []
        if landmark and not skip_preflight:
            landmark += ['site_landmark_identity_verified','site_landmark_initial_view_verified']
        return landmark + (['site_precontrol_corridor_verified'] if request['atomic_spec'].get('site_ref') and not skip_preflight else []) + ['execution_completed','all_streams','encoded_all_frames','no_raw_frame_files',
                'encoded_native_dimensions','on_demand_rendering_verified','rgb_5hz_schedule_complete',
                'rgb_5hz_timestamps_valid','rgb_streams_synchronized','airborne_initialization_verified',
                'atomic_window_complete','pilot_task_semantics_verified','obstacle_avoidance_healthy'] + (
                ['landed_and_disarmed','safe_landing_verified'] if motion_task(request)=='M06' else ['airborne_hold_terminal_verified'])
    return list(REQUIRED_CHECKS) + (['safe_landing_verified','obstacle_avoidance_healthy','swarm_routes_completed']
                                   if request['capture']['obstacle_avoidance_enabled'] else [])


def checked_quality(entry, request, test_mode=False, *, archived_collector=None):
    q = entry.get('quality') if isinstance(entry, dict) else None
    if not isinstance(q, dict):
        return False, '自动质检未通过/缺失'
    if q.get('pass') is not True or q.get('error'):
        return False, q.get('error') or '自动质检未通过/缺失'
    if not test_mode and (q.get('synthetic') or q.get('mock')):
        return False, '真实执行拒绝模拟质量报告'
    checks = q.get('checks')
    if not isinstance(checks, dict):
        return False, '缺少质检检查明细'
    skip_preflight = uses_no_preflight(q,request)
    names = required_checks(request,skip_preflight=skip_preflight)
    if not skip_preflight and request.get('atomic_spec',{}).get('site_ref') and (q.get('site_precontrol_status')!='passed' or q.get('site_geometry_rejection') is not None):
        return False, '缺少本条暂停仿真、控制器接管前的通道通过证据'
    if not consistent_landmark_report(q,request):
        return False, '缺少与本案一致的地标任务证据'
    if not consistent_motion_report(q,request):return False,'缺少本案的有符号旋转或逐机垂直接地证据'
    expected_version = collector_pin(request) if archived_collector is None else archived_collector
    if 'atomic_spec' in request and (q.get('collector_version') != expected_version or any(v is not True for v in checks.values())):
        return False, 'pilot 报告版本或检查项不一致'
    missing = [name for name in names if checks.get(name) is not True]
    if missing:
        return False, '缺少通过项：'+','.join(missing)
    if not test_mode:
        expected = {p['vehicle_name'] for p in request['spawn_positions_ned_m']} | {'overview'}
        if (not isinstance(q.get('streams'), dict) or not isinstance(q.get('encoded'), dict)
                or set(q['streams']) != expected or set(q['encoded']) != expected):
            return False, '通道证据缺失'
        for name in expected:
            source, encoded = q['streams'][name], q['encoded'][name]
            if (not isinstance(source, dict) or not isinstance(encoded, dict)
                    or type(source.get('frames')) is not int or source['frames'] < 2
                    or type(encoded.get('frames')) is not int or source['frames'] != encoded['frames']):
                return False, f'{name} 帧数证据不完整'
    return True, None


def checked_qa_failure(entry, request, test_mode=False, *, archived_collector=None):
    """A retained, terminal negative report, NOT a relaxed QA pass gate.

    Missing videos/frames can themselves be QA failures. Missing or contradictory
    report structure, synthetic real-mode evidence, and unknown ownership cannot
    authorize another submission. The caller separately verifies ownership/idle.
    """
    if not isinstance(entry, dict) or entry.get('server_status', entry.get('status')) not in TERMINAL:
        return False, '失败样本尚未进入已封装终态'
    q = entry.get('quality')
    if not isinstance(q, dict) or q.get('pass') is not False:
        return False, '缺少明确的负向质检报告'
    if not test_mode and (q.get('synthetic') or q.get('mock')):
        return False, '真实执行拒绝模拟质量报告'
    checks = q.get('checks')
    skip_preflight = uses_no_preflight(q,request)
    names = required_checks(request,skip_preflight=skip_preflight)
    if not isinstance(checks, dict) or any(type(checks.get(n)) is not bool for n in names):
        return False, '失败报告检查明细缺失或格式错误'
    error = q.get('error')
    if error is not None and (not isinstance(error, str) or not error.strip()):
        return False, '失败报告错误原因格式不正确'
    if not error and all(checks[n] for n in names):
        return False, '负向报告没有失败检查项或错误原因'
    if not isinstance(entry.get('path', entry.get('episode_directory')), str) or not entry.get('path', entry.get('episode_directory')):
        return False, '失败样本缺少归档目录'
    if not consistent_landmark_report(q,request):
        return False, '负向地标报告与本案或检查明细不一致'
    if not consistent_motion_report(q,request):return False,'负向点位动作报告与本案不一致'
    site = bool(request.get('atomic_spec',{}).get('site_ref'))
    rejection=q.get('site_geometry_rejection')
    if rejection is not None and not isinstance(rejection,dict):return False,'几何拒绝报告格式错误'
    rejection=rejection or {}
    clearance = (rejection.get('stage')==m06_clearance.STAGE or rejection.get('reason')==m06_clearance.REASON or
                 rejection.get('schema')==m06_clearance.SCHEMA or (error or '').startswith('FixedSlotClearanceError:'))
    if clearance:
        valid,reason=m06_clearance.validate_receipt(entry,request)
        if not valid:return False,reason
    if site and not error:
        if not checks['execution_completed']:
            return False, '点位任务没有完整执行，暂停整批'
        if not skip_preflight and (not checks['site_precontrol_corridor_verified'] or
                q.get('site_precontrol_status')!='passed' or q.get('site_geometry_rejection') is not None):
            return False, '点位任务缺少一致的接管前测量，暂停整批'
    if site_e_task(request) and not error:
        evidence_checks=set(names)-{'site_landmark_task_verified','pilot_task_semantics_verified','airborne_hold_terminal_verified'}
        if not all(checks[n] for n in evidence_checks):
            return False, '地标任务的初始视野、传感器、时钟或完整采集证据异常，暂停整批'
    if motion_task(request) and not error and not all(checks[k] for k in set(names)-{'pilot_task_semantics_verified'}):
        return False, '点位动作的采集证据或终态异常，暂停整批'
    if site and error and not clearance:
        if skip_preflight:
            return False, '点位任务运行异常，暂停整批：'+error
        handoff = (rejection.get('stage'),rejection.get('reason'),q.get('site_precontrol_status'),checks['site_precontrol_corridor_verified'])
        valid = {('precontrol','swept_volume_blocked','geometry_blocked',False),
                 ('initialization','support_blocked','passed',True),('initialization','low_clearance','passed',True)}
        if motion_task(request)=='M06': valid.add(('precontrol','low_clearance','geometry_blocked',False))
        if site_e_task(request): valid.add(('initialization','goal_below_measured_support_clearance','passed',True))
        blocked=handoff in valid and rejection.get('vehicle') in {p['vehicle_name'] for p in request['spawn_positions_ned_m']}
        invisible=(site_e_task(request) and handoff==('initial_visibility','target_not_in_initial_views','passed',True)
                   and rejection.get('vehicle')=='fleet' and q['site_type2']['views_conclusive'] and not q['site_type2']['visible_members'])
        if (not error.startswith('MeasuredGeometryRejection:') or not (blocked or invisible) or checks['execution_completed']):
            return False, '点位任务异常（非已核验的几何阻挡）；暂停整批：'+error
    if not test_mode:
        expected_version = collector_pin(request) if archived_collector is None else archived_collector
        if q.get('collector_version') != expected_version:
            return False, '失败报告采集器版本不一致'
        try:
            if datetime.fromisoformat(q['finished_at']).tzinfo is None:
                return False, '失败报告完成时间缺少时区'
        except (KeyError, ValueError, TypeError):
            return False, '失败报告完成时间缺失或格式错误'
        expected = {p['vehicle_name'] for p in request['spawn_positions_ned_m']} | {'overview'}
        for key in ('streams', 'encoded'):
            channels = q.get(key)
            if not isinstance(channels, dict) or not set(channels) <= expected:
                return False, '失败报告通道结构错误'
            for value in channels.values():
                if not isinstance(value, dict) or type(value.get('frames')) is not int or value['frames'] < 0:
                    return False, '失败报告帧数证据格式错误'
        if checks['all_streams'] and set(q['streams']) != expected:
            return False, 'all_streams 与通道证据矛盾'
        if checks['encoded_all_frames'] and (set(q['streams']) != expected or set(q['encoded']) != expected
                or any(q['streams'][n]['frames'] != q['encoded'][n]['frames'] for n in expected)):
            return False, 'encoded_all_frames 与编码证据矛盾'
    return True, None


class BatchRunner:
    def __init__(self, manifest, api, output, *, max_items=10, poll_seconds=2,
                 episode_timeout=10800, batch_timeout=21600, execute=False, safety_review=None,
                 resume=False, qa_failure_policy='halt', clock=time.monotonic, sleep=time.sleep, load_snapshot=None):
        require_current(manifest)
        self.load_snapshot = load_snapshot
        validate_manifest(manifest, max_items, load_snapshot)
        for label, value, low, high in [('poll_seconds', poll_seconds, .01, 60),
                                       ('episode_timeout', episode_timeout, .01, 86400),
                                       ('batch_timeout', batch_timeout, .01, MAX_BATCH_TIMEOUT)]:
            require(isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high, f'{label} 越界')
        require(isinstance(qa_failure_policy, str) and qa_failure_policy in QA_FAILURE_POLICIES, '非法质检失败策略')
        self.qa_failure_policy = qa_failure_policy
        self.test_mode = api.test_mode is True
        if not self.test_mode:
            require(execute is True, '真实采集必须显式 --execute；没有提交任何任务')
            if any('site_ref' in r['request'].get('atomic_spec',{}) for r in manifest['items']):
                require(isinstance(safety_review,dict) and getattr(api,'site_authorization',None) is safety_review,
                        '点位仿真授权必须来自本机受控工作台')
                validate_site_grant(safety_review,manifest)
            elif isinstance(safety_review,dict) and safety_review.get('mode') == PILOT_UE_GATE:
                require(getattr(api,'live_route_gate',None)==PILOT_UE_GATE, '仿真预检只能通过工作台受控执行')
                validate_live_authorization(safety_review, manifest)
            else:
                validate_review(safety_review, manifest)
        self.manifest, self.api, self.output = manifest, api, Path(output).resolve()
        self.poll_seconds, self.episode_timeout, self.batch_timeout = poll_seconds, episode_timeout, batch_timeout
        self.resume, self.clock, self.sleep = resume, clock, sleep
        self.review = safety_review if not self.test_mode else {'mode':'test_harness_only_not_a_site_approval'}
        self.state = None
        self.batch_deadline = None

    def event(self, kind, **fields):
        row = {'time':now(), 'kind':kind, 'mode':'mock' if self.test_mode else 'real', **fields}
        with (self.output/'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(canonical(row)+'\n')
            stream.flush()
            os.fsync(stream.fileno())

    def save(self):
        self.state['updated_at'] = now()
        atomic_json(self.output/'state.json', self.state)
        self.write_summary()

    def write_summary(self):
        counts = {}
        for r in self.state['items']:
            counts[r['status']] = counts.get(r['status'], 0)+1
        successful = counts.get(GOOD, 0)
        failed = counts.get('auto_qa_failed', 0)
        summary = {'schema_version':VERSION, 'batch_id':self.manifest['batch_id'],
                   'mode':'mock' if self.test_mode else 'real',
                   'status':self.state['status'], 'total':len(self.state['items']),
                   'submitted':sum(r.get('episode_id') is not None for r in self.state['items']),
                   'auto_qa_pass_pending_review':successful,
                   'auto_qa_failed':failed, 'completed_items':successful+failed,
                   'qa_failure_policy':self.state.get('qa_failure_policy', 'halt'),
                   'all_items_qa_passed':successful == len(self.state['items']),
                   'real_auto_qa_passes':0 if self.test_mode else successful,
                   'mock_auto_qa_passes':successful if self.test_mode else 0,
                   'real_collection_submissions':0 if self.test_mode else sum(bool(r.get('post_attempted')) for r in self.state['items']),
                   'manual_approvals':0, 'status_counts':counts,
                   'stop_reason':self.state.get('stop_reason'),
                   'items':[{'case_id':r['case_id'], 'episode_id':r.get('episode_id'),
                             'status':r['status'], 'error':r.get('error'),
                             'episode_directory':r.get('episode_directory')} for r in self.state['items']]}
        if any('site_ref' in r['request'].get('atomic_spec',{}) for r in self.manifest['items']):
            evidence=[(r,r['quality']) for r in self.state['items'] if isinstance(r.get('quality'),dict)]
            rejections=[(r,q['site_geometry_rejection']) for r,q in evidence if isinstance(q.get('site_geometry_rejection'),dict)]
            summary['m06_clearance_skipped'] = sum(self.qa_failure_policy=='continue' and r['status']=='auto_qa_failed' and
                p.get('schema')==m06_clearance.SCHEMA for r,p in rejections)
            summary['initial_view_rejections'] = sum(p.get('stage')=='initial_visibility' for _,p in rejections)
            summary['initialization_geometry_blocked'] = sum(p.get('stage')=='initialization' for _,p in rejections)
            summary['precontrol_geometry_blocked'] = sum(q.get('site_precontrol_status')=='geometry_blocked' for _,q in evidence)
        atomic_json(self.output/'summary.json', summary)
        return summary

    def health(self, *, for_owned_stop=False):
        health = self.api.get('/api/health')
        require(isinstance(health, dict) and health.get('ok') is True and health.get('mode') == 'real', '不是支持的采集控制台')
        expected = collector_pin(self.manifest['items'][0]['request']) if self.manifest['schema_version'] == pilot.VERSION else 15
        require(health.get('collector_version') == expected, '采集器版本与本目录不一致')
        if self.manifest['items'][0]['request'].get('atomic_spec',{}).get('site_ref'):
            from site_collection import SCHEMA as site_schema
            require(health.get('site_auto_schema')==site_schema and (for_owned_stop or health.get('selection_backend_restart_required') is False),
                    '当前服务未加载本点位组源码或需要重启，禁止派发')
        if self.test_mode:
            require(health.get('automation_test_mode') == MOCK_MARKER, '模拟测试拒绝连接未隔离的真实控制台')
        else:
            require(not health.get('automation_test_mode'), '真实运行拒绝模拟测试服务')
        require(isinstance(health.get('data_root'), str) and health['data_root'], '控制台未提供数据根目录')
        if self.state.get('server_data_root'):
            require(health['data_root'] == self.state['server_data_root'], '服务数据目录变化，拒绝自动继续')
        else:
            self.state['server_data_root'] = health['data_root']
        return health

    def collections(self):
        rows = self.api.get('/api/collections')
        require(isinstance(rows, list) and all(isinstance(r, dict) and isinstance(r.get('id'), str) and ID_RE.fullmatch(r['id']) for r in rows), '非法采集列表')
        require(len({r['id'] for r in rows}) == len(rows), '服务返回重复 episode ID')
        return rows

    def stop_owned(self, record, reason):
        ident = record.get('episode_id')
        if not ident or record.get('stop_requested'):
            return
        # Persist before POST: a lost stop response is not silently retried.
        try:
            rows = self.collections()
            row = next((r for r in rows if r['id'] == ident), None)
            require(row is not None and digest(row.get('request')) == record['normalized_request_sha256'], '不能证明任务归属，未发停止请求')
            # A stale build may not dispatch, but may still freeze its verified active episode.
            health = self.health(for_owned_stop=True)
            if row.get('status') in TERMINAL or not health.get('collection_busy') or health.get('active_id') != ident:
                self.event('stop_not_needed_or_not_owned', episode_id=ident, reason=reason)
                return
            record['stop_requested'] = True
            record['requires_manual_scene_check'] = True
            self.save()
            result = self.api.post(f'/api/collections/{ident}/stop', {})
            record['stop_response'] = result
            record['requires_manual_scene_check'] = True  # Server freezes, not guaranteed landing.
            self.event('stop_requested', episode_id=ident, reason=reason)
        except Exception as exc:
            record['stop_error'] = str(exc)
            record['requires_manual_scene_check'] = True
            self.event('stop_unconfirmed', episode_id=ident, error=str(exc))
        self.save()

    def prepare_state(self):
        state_path = self.output/'state.json'
        if state_path.exists():
            require(self.resume, '输出已存在；使用 --resume，禁止覆盖已有批次')
            self.state = load_json(state_path)
            require(isinstance(self.state, dict), '非法续跑状态文件')
            require(self.state.get('manifest_sha256') == digest(self.manifest), '续跑批次内容已变化')
            require(self.state.get('server_url') == self.api.url, '续跑服务地址已变化')
            require(self.state.get('mode') == ('mock' if self.test_mode else 'real'), '不能将模拟批次续跑成真实批次')
            require(self.state.get('qa_failure_policy', 'halt') == self.qa_failure_policy,
                    '续跑不能改变质检失败策略；请派生未开始条目并显式选择新策略')
            self.validate_resume_state()
        else:
            require(not self.resume, '找不到可续跑 state.json')
            require(not any(p.name != '.lock' for p in self.output.iterdir()), '输出目录非空且无有效 state.json；请使用新目录')
            self.state = {'schema_version':VERSION, 'batch_id':self.manifest['batch_id'],
                          'manifest_sha256':digest(self.manifest), 'server_url':self.api.url,
                          'mode':'mock' if self.test_mode else 'real', 'created_at':now(),
                          'status':'prepared', 'safety_review':self.review,
                          'qa_failure_policy':self.qa_failure_policy,
                          'items':[{'case_id':r['case_id'], 'semantic_id':r['semantic_id'],
                                    'pair_id':r['pair_id'], 'scene_id':r['scene_id'],
                                    'spawn_profile_id':r['spawn_profile_id'], 'semantic_sha256':r['semantic_sha256'],
                                    'base_scene_family_id':r['base_scene_family_id'], 'split':'unassigned',
                                    'status':'not_started', 'episode_id':None,
                                    'attempt_id':uuid.uuid4().hex} for r in self.manifest['items']]}
            atomic_json(self.output/'manifest.json', self.manifest)
            self.save()

    def validate_resume_state(self):
        state = self.state
        require(state.get('schema_version') == VERSION and state.get('batch_id') == self.manifest['batch_id'], '续跑状态版本/批次不匹配')
        rows = state.get('items')
        require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), '续跑条目格式错误')
        require([r.get('case_id') for r in rows] == [r['case_id'] for r in self.manifest['items']], '续跑记录不完整')
        require(state.get('status') in {'prepared', 'running', 'halted', 'interrupted', 'completed_pending_review'}, '未知批次状态')
        require(state.get('qa_failure_policy', 'halt') in QA_FAILURE_POLICIES, '未知持久化质检失败策略')
        ids = []
        for item, record in zip(self.manifest['items'], rows):
            for key in ('semantic_id', 'pair_id', 'scene_id', 'spawn_profile_id', 'semantic_sha256', 'base_scene_family_id', 'split'):
                require(record.get(key) == item[key], f'续跑绑定字段变化：{key}')
            require(record.get('status') in ITEM_STATES, '未知续跑条目状态')
            require(isinstance(record.get('attempt_id'), str) and re.fullmatch(r'[0-9a-f]{32}', record['attempt_id']), '非法 attempt_id')
            if record.get('request') is not None or record['status'] != 'not_started':
                raw = copy.deepcopy(item['request'])
                raw['safety_confirmed'] = True
                expected = pilot.bind(raw, self.load_snapshot)['request']
                require(record.get('request') == expected and record.get('normalized_request_sha256') == digest(expected), '续跑请求或校验哈希变化')
            ident = record.get('episode_id')
            if record['status'] in {'not_started', 'submitting', 'submission_unknown', 'submission_rejected'}:
                require(ident is None, '未确认条目不能绑定 episode ID')
            else:
                require(isinstance(ident, str) and ID_RE.fullmatch(ident), '已提交条目缺少有效 episode ID')
                ids.append(ident)
            if record['status'] == 'not_started':
                require(not record.get('post_attempted'), '未开始条目已有提交意图；禁止重复提交')
            else:
                require(record.get('post_attempted') is True, '已执行条目缺少提交意图')
                try:
                    stamp = datetime.fromisoformat(record['submitted_at'])
                    require(stamp.tzinfo is not None, '提交时间缺少时区')
                except (KeyError, TypeError, ValueError) as exc:
                    raise BatchError('非法提交时间') from exc
            if record['status'] == GOOD:
                require(record.get('server_status') in TERMINAL and checked_quality(record, record['request'], self.test_mode)[0], '已完成条目缺少通过证据')
            if record['status'] == 'auto_qa_failed' and self.qa_failure_policy == 'continue':
                require(checked_qa_failure(record, record['request'], self.test_mode)[0], '失败条目缺少可续跑的终态证据')
                saved = load_json(self.output/'episodes'/f'{record["case_id"]}.json')
                require(saved.get('id') == ident and digest(saved.get('request')) == record['normalized_request_sha256']
                        and saved.get('quality') == record.get('quality')
                        and checked_qa_failure(dict(saved,submitted_at=record['submitted_at']), record['request'], self.test_mode)[0], '失败条目与保留的样本证据不一致')
        require(len(ids) == len(set(ids)), '多个 case 绑定相同 episode ID')
        if state['status'] == 'completed_pending_review':
            completed = {GOOD, 'auto_qa_failed'} if self.qa_failure_policy == 'continue' else {GOOD}
            require(all(r['status'] in completed for r in rows), '批次完成标记与条目不一致')

    def preflight(self):
        health = self.health()
        if self.review.get('mode') == 'user_authorized_simulation_preflight_v1':
            measured = self.review['preflight']
            require(self.api.url == measured['service_url']
                    and health.get('scene', {}).get('status') == 'ready'
                    and health['scene'].get('pid') == measured['scene_pid'],
                    '自动预检后 UE 实例改变；请重新进行未解锁预检')
        scenes = self.api.get('/api/scenes')
        available = {s['id'] for s in scenes if s.get('available') is True and not s.get('frozen')}
        require(all(r['scene_id'] in available for r in self.manifest['items']), '批次场景已冻结或工程不可用')
        # Preflight every plan, before the first flight. /api/plan does not launch UE.
        for item, record in zip(self.manifest['items'], self.state['items']):
            request = copy.deepcopy(item['request'])
            request['safety_confirmed'] = True
            plan = self.api.post('/api/plan', request)
            require(digest(plan) == item['compiled_plan_sha256'], f'线上/离线计划不同：{item["case_id"]}')
            normalized = plan['request']
            if record.get('normalized_request_sha256'):
                require(record['normalized_request_sha256'] == digest(normalized), '续跑时请求语义变化')
            record['normalized_request_sha256'] = digest(normalized)
            record['request'] = normalized
            atomic_json(self.output/'requests'/f'{item["case_id"]}.json', normalized)
        self.save()
        return health

    def submit(self, record):
        health = self.health()
        require(health.get('any_busy') is False, '控制台有其他任务；不抢占、不停止他人任务')
        rows = self.collections()
        require(not any(r.get('status') in ACTIVE for r in rows), '存在活动样本；拒绝提交')
        record.update(status='submitting', baseline_episode_ids=[r['id'] for r in rows],
                      submitted_at=now(), post_attempted=True)
        self.save()  # Durable intent before the only submission POST.
        self.event('submission_intent', case_id=record['case_id'], request_sha256=record['normalized_request_sha256'])
        try:
            response = self.api.post('/api/collections', record['request'])
            ident = response.get('id') if isinstance(response, dict) else None
            require(isinstance(ident, str) and ID_RE.fullmatch(ident), '提交响应缺少有效 episode ID')
            require(ident not in record['baseline_episode_ids'], '提交返回旧 episode ID')
            require(digest(response.get('plan', {}).get('request')) == record['normalized_request_sha256'], '提交响应计划不匹配')
        except BaseException as exc:
            # 4xx rejects are known failures. Transport/5xx/invalid replies are ambiguous.
            record['status'] = 'submission_rejected' if isinstance(exc, APIError) and exc.status and 400 <= exc.status < 500 else 'submission_unknown'
            record['error'] = str(exc)
            self.save()
            raise
        record.update(status='submitted', episode_id=ident)
        self.save()
        self.event('submitted', case_id=record['case_id'], episode_id=ident)

    def poll(self, record):
        start = self.clock()
        # Wall-clock submitted_at ensures restarts do not reset the per-episode budget.
        elapsed = max(0, (datetime.now(timezone.utc)-datetime.fromisoformat(record['submitted_at'])).total_seconds())
        deadline = min(self.batch_deadline, start+max(0, self.episode_timeout-elapsed))
        last_state = None
        while True:
            if self.clock() >= deadline:
                record['status'], record['error'] = 'timeout', '等待任务结束超时；不会自动重采'
                self.stop_owned(record, 'poll_timeout')
                raise BatchError(record['error'])
            rows = self.collections()
            entry = next((r for r in rows if r['id'] == record['episode_id']), None)
            require(entry is not None, '已提交 episode 从服务列表消失；停止批次')
            require(digest(entry.get('request')) == record['normalized_request_sha256'], 'episode 请求不匹配；禁止误认他人任务')
            status = entry.get('status')
            require(status in ACTIVE | TERMINAL, f'未知任务状态：{status}')
            if status != last_state:
                self.event('episode_status', case_id=record['case_id'], episode_id=record['episode_id'], status=status)
                record['server_status'] = status
                self.save()
                last_state = status
            if status in TERMINAL:
                # Pending-review is set just before the worker thread exits. Wait for ownership to release.
                health = self.health()
                if health.get('collection_busy') and health.get('active_id') == record['episode_id']:
                    self.sleep(self.poll_seconds)
                    continue
                require(health.get('any_busy') is False, '当前样本已结束，但其他任务仍占用控制台')
                passed, error = checked_quality(entry, record['request'], self.test_mode)
                failure_valid, evidence_error = checked_qa_failure(dict(entry,submitted_at=record['submitted_at']), record['request'], self.test_mode) if not passed else (False, None)
                if failure_valid and ((entry['quality'].get('site_geometry_rejection') or {}).get('schema')==m06_clearance.SCHEMA and
                        ((health.get('scene') or {}).get('status')!='stopped' or health.get('collection_busy') is not False or
                         health.get('active_id') not in (None,record['episode_id']))):
                    failure_valid, evidence_error = False, 'M06 退出回执与当前服务的场景或样本归属不符，停止批次'
                status = GOOD if passed else 'auto_qa_failed' if failure_valid else 'invalid_quality_evidence'
                record.update(status=status, error=error if passed or failure_valid else evidence_error,
                              finished_at=now(), episode_directory=entry.get('path'), quality=entry.get('quality'))
                atomic_json(self.output/'episodes'/f'{record["case_id"]}.json', entry)
                self.save()
                self.event('episode_finished', case_id=record['case_id'], episode_id=record['episode_id'], auto_qa_pass=passed)
                require(passed or failure_valid, f'{record["case_id"]} 质检证据异常，不能自动继续：{evidence_error}')
                require(passed or self.qa_failure_policy == 'continue', f'{record["case_id"]} 自动质检失败：{error}')
                if not passed:
                    self.event('qa_failure_retained_continue', case_id=record['case_id'], episode_id=record['episode_id'], error=error)
                return
            self.sleep(self.poll_seconds)

    def reconcile_unknown(self, record):
        # Suggestions only. Without server idempotency a single match is not proof of ownership.
        rows = self.collections()
        record['possible_episode_ids'] = [r['id'] for r in rows
            if r['id'] not in record.get('baseline_episode_ids', [])
            and digest(r.get('request')) == record.get('normalized_request_sha256')]
        record['status'] = 'submission_unknown'
        record['error'] = '提交结果不确定；只列候选 ID，不自动认领或重试 POST，需人工核对'
        self.save()
        raise BatchError(record['error'])

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        lock = Path(tempfile.gettempdir())/f'multidrone-auto-{os.getuid()}-{self.api.port}.lock'
        with exclusive_lock(self.output/'.lock'), exclusive_lock(lock):
            self.prepare_state()
            if self.state['status'] == 'completed_pending_review':
                return self.write_summary()
            started = datetime.fromisoformat(self.state['created_at'])
            elapsed = max(0, (datetime.now(timezone.utc)-started).total_seconds())
            self.batch_deadline = self.clock()+max(0, self.batch_timeout-elapsed)
            record = None
            try:
                self.preflight()
                self.state['status'], self.state['stop_reason'] = 'running', None
                self.save()
                for record in self.state['items']:
                    if record['status'] == GOOD or (record['status'] == 'auto_qa_failed' and self.qa_failure_policy == 'continue'):
                        continue
                    require(self.clock() < self.batch_deadline, '整批墙钟预算已用尽')
                    if record['status'] in ('submitting', 'submission_unknown'):
                        self.reconcile_unknown(record)
                    require(record['status'] in ('not_started', 'submitted', 'collecting'),
                            f'条目已失败/中断，不自动重采：{record["case_id"]} {record["status"]}')
                    if record['status'] == 'not_started':
                        self.submit(record)
                    self.poll(record)
                self.state['status'] = 'completed_pending_review'
                self.save()
            except BaseException as exc:
                self.state['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'halted'
                self.state['stop_reason'] = str(exc) or type(exc).__name__
                if record is not None and record.get('episode_id') and record['status'] not in (GOOD, 'auto_qa_failed', 'invalid_quality_evidence', 'timeout'):
                    record['status'], record['error'] = 'interrupted', self.state['stop_reason']
                    self.stop_owned(record, self.state['stop_reason'])
                self.save()
                self.event('batch_halted', reason=self.state['stop_reason'])
                if isinstance(exc, (SystemExit, KeyboardInterrupt)):
                    raise
            return self.write_summary()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    atomic = sub.add_parser('prepare', aliases=['prepare-pilot'], help='离线绑定 type1/type3 原子任务，不访问仿真服务')
    atomic.add_argument('--specs', type=Path, required=True)
    atomic.add_argument('--output', type=Path, required=True)
    inspect = sub.add_parser('inspect', help='离线验证清单，不访问 HTTP')
    inspect.add_argument('--manifest', type=Path, required=True)
    inspect.add_argument('--max-items', type=int, default=10)
    run = sub.add_parser('run', help='显式授权、逐条真实仿真采集；不自动审批')
    run.add_argument('--manifest', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--server', default='http://127.0.0.1:8765')
    run.add_argument('--execute', action='store_true')
    run.add_argument('--safety-review', type=Path, required=True)
    run.add_argument('--resume', action='store_true')
    run.add_argument('--qa-failure-policy', choices=QA_FAILURE_POLICIES, default='halt',
                     help='halt: 质检失败停批（兼容默认）；continue: 保留终态失败样本并继续，不审批/重试')
    run.add_argument('--max-items', type=int, default=10)
    run.add_argument('--poll-seconds', type=float, default=2)
    run.add_argument('--episode-timeout', type=float, default=10800)
    run.add_argument('--batch-timeout', type=float, default=21600)
    args = parser.parse_args()
    try:
        if args.command in ('prepare','prepare-pilot'):
            require(not args.output.exists(), '输出目录已存在，拒绝覆盖')
            manifest = prepare_pilot(load_json(args.specs))
            args.output.mkdir(parents=True, exist_ok=False)
            atomic_json(args.output/'manifest.json', manifest)
            atomic_json(args.output/'safety_review.json', make_review_template(manifest))
            print(json.dumps({'prepared':len(manifest['items']), 'path':str(args.output), 'safety_confirmed':False}, ensure_ascii=False))
            return 0
        manifest = load_json(args.manifest)
        if args.command == 'inspect':
            validate_manifest(manifest, args.max_items)
            print(json.dumps({'offline_validated':len(manifest['items']), 'manifest_sha256':digest(manifest),
                              'real_collection_submissions':0}, ensure_ascii=False))
            return 0
        def interrupted(*_):
            raise KeyboardInterrupt('收到停止信号；已知本批任务将请求冻结，未知提交不重试')
        signal.signal(signal.SIGTERM, interrupted)
        runner = BatchRunner(manifest, LocalAPI(args.server), args.output,
                             max_items=args.max_items, poll_seconds=args.poll_seconds,
                             episode_timeout=args.episode_timeout, batch_timeout=args.batch_timeout,
                             execute=args.execute, safety_review=load_json(args.safety_review), resume=args.resume,
                             qa_failure_policy=args.qa_failure_policy)
        summary = runner.run()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary['status'] == 'completed_pending_review' else 1
    except (BatchError, ValueError, KeyError, TypeError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('中断：请核查 state.json 与仿真场景；停止不等于自动落地。', file=sys.stderr)
        return 130


if __name__ == '__main__':
    sys.exit(main())
