"""Owned, persistent UE selection sessions. Selection is never flight evidence."""
from __future__ import annotations

import copy
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from scene_catalog import SCENES, require_site_scene


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


class SelectionStore:
    def __init__(self, root):
        self.root = Path(root) / 'system/console/selections'
        self.lock = threading.RLock()

    def recover(self):
        """Called by the service after its dataset lock, never attach to old UE."""
        with self.lock:
            for path in self.root.glob('SEL_*/session.json'):
                try:
                    value=json.loads(path.read_text())
                    if value.get('status') in ('created','loading','selecting','ready','cancelling'):
                        self.update(value['id'],status='error',message='服务已重启，未保存选点已失效，请重新进入环境')
                except (ValueError, KeyError, OSError):
                    continue

    def directory(self, ident):
        if not isinstance(ident, str) or not re.fullmatch(r'SEL_[0-9a-f]{16}', ident):
            raise ValueError('无效选点会话 ID')
        return self.root / ident

    def landmark_name_path(self, ident, revision):
        return self.directory(ident)/f'landmark-name-{revision}.json'

    def create(self, raw, actor='local'):
        if not isinstance(raw, dict):
            raise ValueError('选点请求必须为 JSON 对象')
        scene = require_site_scene(raw.get('scene_id'))
        if scene.get('binding_error'):
            raise ValueError(scene['binding_error'])
        raw = copy.deepcopy(raw)
        site_options = None
        if raw.get('mode') == 'site_auto':
            from site_collection import options
            if set(raw)-{'scene_id','mode','size_regime','limit'}:
                raise ValueError('点位模式不接受机数、编队、到达点或旧快照')
            site_options = options(raw.get('size_regime','standard'), raw.get('limit'))
        elif 'mode' in raw:
            raise ValueError('未知选点模式')
        elif scene['id'] != 'citysample':
            raise ValueError('该场景请使用点位组模式 site_auto，旧版三锚点配置仅支持 City Sample')
        source = raw.get('source_selection_ref')
        draft_ref = raw.get('source_draft_ref')
        if source is not None and draft_ref is not None:
            raise ValueError('不能同时复用已保存配置与未验证草稿')
        if draft_ref is not None:
            draft = self.load_draft(draft_ref)
            if raw.get('reuse', 'all') != 'all':
                raise ValueError('草稿恢复仅支持 all，恢复后必须重新检查')
            raw['drone_count'] = draft['spawn']['drone_count']
            raw['formation'] = draft['spawn']['formation']
        if source is not None:
            if raw.get('reuse') not in ('spawn', 'all'):
                raise ValueError('复用选点须指定 spawn 或 all')
            saved = self.load_snapshot(source)
            initial = saved['request']['initial_state']
            for field, expected in (('drone_count', saved['request']['drone_count']),
                                    ('formation', initial['formation'])):
                if field in raw and raw[field] != expected:
                    raise ValueError('复用配置的编队和机数请进入 UE 后修改并重新检查')
                raw[field] = expected
        elif 'reuse' in raw and draft_ref is None:
            raise ValueError('复用选点需要已保存的 source_selection_ref')
        count, formation = raw.get('drone_count', 3), raw.get('formation', 'triangle')
        if type(count) is not int or not 3 <= count <= 5:
            raise ValueError('场景内选点支持 3–5 架')
        if formation not in ('triangle', 'v', 'circle') or formation == 'triangle' and count != 3:
            raise ValueError('请选择三机三角、V 形或圆形编队')
        ident = 'SEL_' + uuid.uuid4().hex[:16]
        value = {'schema': 'manual-selection-session-v1', 'id': ident, 'scene_id': scene['id'],
                 'status': 'created', 'created_at': now(), 'actor': actor, 'revision': 0,
                 'drone_count': count, 'formation': formation, 'message': '选点会话已创建',
                 'flight_verified': False}
        if site_options is not None:
            value.update(mode='site_auto', site_options=site_options, map_asset=scene['map'])
            del value["drone_count"],value["formation"]
        if source is not None:
            value.update(source_selection_ref=source, reuse=raw['reuse'])
        if draft_ref is not None:
            value.update(source_draft_ref=draft_ref, reuse='all')
        with self.lock:
            self.directory(ident).mkdir(parents=True, exist_ok=False)
            write_json(self.directory(ident) / 'session.json', value)
        return copy.deepcopy(value)

    def get(self, ident):
        with self.lock:
            return json.loads((self.directory(ident) / 'session.json').read_text())

    def update(self, ident, **values):
        with self.lock:
            value = self.get(ident)
            if {'id', 'schema', 'scene_id', 'created_at', 'actor'} & values.keys():
                raise ValueError('不能修改选点会话身份')
            value.update(values, updated_at=now())
            write_json(self.directory(ident) / 'session.json', value)
            return value

    def read_result(self, ident):
        path = self.directory(ident) / 'ue-result.json'
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('选点结果超过允许大小')
        result = json.loads(path.read_text())
        if (not isinstance(result, dict) or result.get('schema') != 'manual-selection-ue-result-v1'
                or result.get('session_id') != ident or type(result.get('revision')) is not int
                or result['revision'] < 0 or result.get('state') not in ('editing', 'ready', 'cancelled')):
            raise ValueError('UE 选点结果身份、版本或状态无效')
        # Older native pickers omit the level. Only use the live game world's
        # package name from the companion plugin in this same selection session.
        measured = path.with_name('map.txt')
        if result.get('mode') == 'site_auto' and measured.is_file():
            level = measured.read_text(encoding='utf-8-sig').strip()
            if not level.startswith('/Game/') or result.get('map_asset', level) != level:
                raise ValueError('UE 选点关卡标识不一致')
            result['map_asset'] = level
        return result

    def checkpoint_draft(self, ident):
        """Preserve editing inputs for a rebuild; never certify/save a selection."""
        from selection_contract import digest
        with self.lock:
            value = self.read_result(ident)
            if (value['state'] not in ('editing', 'ready') or not all(
                    isinstance(value.get(k), dict) for k in ('coordinate_frame', 'spawn'))
                    or any(value.get(k) is not None and not isinstance(value[k], dict)
                           for k in ('landmark', 'approach'))):
                raise ValueError('当前选点没有可恢复的出生点草稿')
            reference = {'id': ident, 'revision': value['revision'], 'sha256': digest(value)}
            # Revision+hash filename makes previous checkpoints immutable.
            path = self.directory(ident)/f'draft-{reference["revision"]}-{reference["sha256"]}.json'
            if not path.exists():
                write_json(path, value)
            return reference

    def load_draft(self, reference):
        from selection_contract import digest, normalize_ref
        reference = normalize_ref(reference)
        path = self.directory(reference['id'])/f'draft-{reference["revision"]}-{reference["sha256"]}.json'
        value = json.loads(path.read_text())
        if (digest(value) != reference['sha256'] or value.get('session_id') != reference['id']
                or value.get('revision') != reference['revision'] or value.get('scene_id') != 'citysample'
                or value.get('schema') != 'manual-selection-ue-result-v1'
                or value.get('state') not in ('editing', 'ready')):
            raise ValueError('选点草稿身份或校验码不匹配')
        # Old failure evidence stays on disk; it is not a current certificate.
        value.pop('preflight', None)
        value.update(state='editing', flight_verified=False)
        return value

    def save_snapshot(self, snapshot):
        from selection_contract import validate_snapshot, selection_ref
        snapshot = validate_snapshot(snapshot)
        ident = snapshot['id']
        with self.lock:
            path = self.directory(ident) / 'selection.json'
            if path.exists():
                raise ValueError('已保存的选点配置不能覆盖；请创建新会话')
            write_json(path, snapshot)
            request = copy.deepcopy(snapshot['request'])
            request['selection_ref'] = selection_ref(snapshot)
            return self.update(ident, status='selected', revision=snapshot['revision'],
                               selection_ref=selection_ref(snapshot), request=request,
                               message='配置已保存到选点库；可继续选点，或稍后载入采集表单', flight_verified=False,
                               saved_at=now())

    def save_child(self, snapshot, source_session):
        """Persist a new frozen option while its source picker remains editable."""
        from selection_contract import validate_snapshot
        snapshot = validate_snapshot(snapshot)
        ident = snapshot['id']
        if snapshot.get('source_session_id') != source_session['id'] or ident == source_session['id']:
            raise ValueError('多组配置需要独立快照身份及原选点会话来源')
        with self.lock:
            directory = self.directory(ident)
            directory.mkdir(parents=True, exist_ok=False)
            write_json(directory/'session.json', {
                'schema':'manual-selection-session-v1', 'id':ident,
                'scene_id':source_session['scene_id'], 'created_at':now(),
                'actor':source_session.get('actor','local'), 'status':'created',
                'revision':0, 'source_session_id':source_session['id'],
                'source_revision':snapshot['revision'],
                'drone_count':snapshot['request']['drone_count'],
                'formation':snapshot['request']['initial_state']['formation'],
                'flight_verified':False})
            return self.save_snapshot(snapshot)

    def list_saved(self):
        """Group frozen choices by exact shared spawn and selected destination."""
        from selection_contract import capture_request
        from english_landmark_instruction import landmark_name
        with self.lock:
            rows = []
            for path in self.root.glob('SEL_*/session.json'):
                session = json.loads(path.read_text())
                if session.get('status') != 'selected':
                    continue
                snapshot = self.load_snapshot(session['selection_ref'])
                request, record = capture_request(snapshot), snapshot['landmark_record']
                initial, meta = request['initial_state'], record['teacher_metadata']
                registration = meta['native_surface_registration']
                rows.append({
                    'id':session['id'], 'selection_ref':copy.deepcopy(session['selection_ref']),
                    'created_at':session['created_at'], 'saved_at':session.get('saved_at',session['created_at']),
                    'scene_id':request['scene_id'], 'spawn_center_world_ned_m':initial['center_world_ned_m'],
                    'heading_degrees':initial['heading_degrees'], 'landmark_name':landmark_name(record),
                    'landmark_id':record['landmark_id'], 'approach_world_ned_m':meta['target_world_ned_m'],
                    'approach_heading_degrees':meta.get('selected_approach_heading_degrees'),
                    'formation':initial['formation'], 'drone_count':request['drone_count'],
                    'instruction':request['instruction'], 'flight_verified':False,
                    'source_session_id':snapshot.get('source_session_id',session['id']),
                    'source_revision':snapshot.get('source_revision',snapshot['revision']),
                    '_target_key':(registration['component_path'], registration['hit_item'],
                                   tuple(registration['impact_world_ned_m']), tuple(meta['target_world_ned_m'][:2]),
                                   meta.get('selected_approach_heading_degrees'))})
            spawn_groups, target_groups = {}, {}
            for row in sorted(rows, key=lambda item:(item['created_at'],item['id'])):
                spawn_key = (row['scene_id'], tuple(row['spawn_center_world_ned_m']),row['heading_degrees'])
                row['spawn_group_id'] = spawn_groups.setdefault(spawn_key, 'spawn_'+row['id'])
                target_key = (spawn_key,row.pop('_target_key'))
                row['target_group_id'] = target_groups.setdefault(target_key, 'target_'+row['id'])
            return sorted(rows, key=lambda item:(item['created_at'],item['id']), reverse=True)

    def load_atomic_source(self, ref):
        if isinstance(ref,dict) and str(ref.get('id','')).startswith('SITE_'):
            from site_collection import SiteStore
            return SiteStore(self.root.parents[2]).load(ref)
        return self.load_snapshot(ref)

    def load_snapshot(self, reference):
        from selection_contract import validate_snapshot, selection_ref
        if (not isinstance(reference, dict) or set(reference) != {'id', 'revision', 'sha256'}
                or type(reference.get('revision')) is not int):
            raise ValueError('选点引用需要 id、revision 和 sha256')
        snapshot = validate_snapshot(json.loads((self.directory(reference['id'])/'selection.json').read_text()))
        if selection_ref(snapshot) != reference or self.get(reference['id'])['status'] != 'selected':
            raise ValueError('选点配置版本或校验码不匹配，请重新载入')
        return snapshot

    def saved(self, ident):
        value = self.get(ident)
        if value['status'] != 'selected':
            raise ValueError('选点尚未保存')
        from selection_contract import capture_request
        snapshot = self.load_snapshot(value['selection_ref'])
        request = capture_request(snapshot)
        request['selection_ref'] = copy.deepcopy(value['selection_ref'])
        return {'request': request, 'selection_ref': value['selection_ref'],
                'original_instruction': snapshot['request']['instruction']}


def selection_launch_request(session):
    """Temporary parked vehicles provide AirSim coordinates, never selected slots."""
    scene = require_site_scene(session['scene_id'])
    # Keep the five calibrated City Sample mounts. Other maps need only one
    # unarmed reference pawn; their surveyed pad may be a narrow rooftop.
    count = 5 if scene['id'] == 'citysample' else 1
    x, y, z = scene.get('preview_spawn') or scene['default_spawn']
    return {'scene_id': scene['id'], 'drone_count': count,
            'initial_state': {'mode': 'ground_legacy'},
            'spawn_positions_ned_m': [{'vehicle_name': f'Drone{i+1}', 'x': x,
                                      'y': y+3*(i-(count-1)/2), 'z': z} for i in range(count)],
            'capture': {'third_person_native_resolution': '1920×1080',
                        'obstacle_avoidance_enabled': True}}


def prepare_ue_request(store, session):
    from english_landmark_instruction import landmark_name, SELECTED_SURFACE
    directory = store.directory(session['id'])
    request = {'schema': 'manual-selection-ue-request-v1', 'session_id': session['id'],
               'scene_id': session['scene_id'], 'output_path': str((directory/'ue-result.json').resolve()),
               'ready_path': str((directory/'backend-ready.json').resolve()),
               'height_m': 3., 'heading_degrees': 90.}
    if session.get('mode') == 'site_auto':
        request.update(mode='site_auto',site_options=session['site_options'])
        scene = SCENES[session['scene_id']]
        if scene['id'] != 'citysample':
            x, y, z = scene.get('preview_spawn') or scene['default_spawn']
            request.update(observer_ned_m=[x, y, z - 4.], heading_degrees=scene.get('default_yaw_degrees', 0.))
    else:
        request.update(formation=session['formation'],drone_count=session['drone_count'])
    if session.get('source_selection_ref') is not None:
        snapshot = store.load_snapshot(session['source_selection_ref'])
        request['initial_selection'] = copy.deepcopy(snapshot['ue_evidence'])
        request['initial_selection']['landmark']['name_en'] = landmark_name(snapshot['landmark_record'])
        request['reuse'] = session['reuse']
        spawn = snapshot['ue_evidence']['spawn']
        request['heading_degrees'] = spawn['heading_degrees']
        request['height_m'] = spawn['support_hit']['impact_world_ned_m'][2]-spawn['center_world_ned_m'][2]
    elif session.get('source_draft_ref') is not None:
        draft = store.load_draft(session['source_draft_ref'])
        request.update(initial_selection=draft, reuse='all')
        if isinstance(draft.get('landmark'), dict):
            draft['landmark'].setdefault('name_en', SELECTED_SURFACE)
        spawn = draft['spawn']
        request['heading_degrees'] = spawn['heading_degrees']
        request['height_m'] = spawn['support_hit']['impact_world_ned_m'][2]-spawn['center_world_ned_m'][2]
    path = directory/'ue-request.json'
    write_json(path, request)
    return path
