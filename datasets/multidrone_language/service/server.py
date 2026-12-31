#!/usr/bin/env python3
"""Local-only real UE collection console. Start this, not a static http.server."""
import argparse
import copy
import hashlib
import fcntl
from contextlib import contextmanager
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote, parse_qs, quote

from planner import compile_plan, InputError
from runtime import DATA, SCENES, SceneManager, Collector, COLLECTOR_VERSION, dump, utc, preview_jpeg
from swarm_expert import SwarmExpertManager, SwarmInputError, SwarmConflict
from evaluation import EvaluationStore, EvaluationRunner, EvaluationConflict, load_adapter, validate_batch
from console_auth import Accounts, LoginRequired
from collection_workflow import request_workflow, manifest_view
import episode_release as release
import episode_index
from console_portal import Portal, automation
from manual_selection import SelectionStore, selection_launch_request, prepare_ue_request
from selection_preview import SelectionPreview
from selection_queue import SelectionQueue
from site_campaigns import SiteCampaigns
from bench_dashboard import BenchDashboard
from modelscope_sync import RemoteSync
from field_preview import capture_preview
from scene_catalog import PREVIEW_SCENES, installed, preview_request, require_site_scene, scene_entry
from site_collection import TYPE2_RECOVERY, SITE_GATE, SiteStore, site_ref, TYPE2_SUPPLEMENT, MOTION_SUPPLEMENT, REMAINING, E03_HEIGHT
from selection_plugin import backend_source_hashes
from english_landmark_instruction import LANGUAGE_SCHEMA, SELECTED_SURFACE, normalize_landmark_name

LOADED_SELECTION_SOURCE_HASHES = backend_source_hashes()

ACTIVE = {'starting','collecting','encoding','stopping'}
ID_RE = re.compile(r'UI_[0-9a-f]{16}\Z')

class Conflict(Exception):
    pass

@contextmanager
def dataset_lock(root):
    """Lock before reading manifests: a second service must not 'recover' live jobs."""
    path = Path(root)/'system/console/service.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Conflict('该数据目录已有运行中的服务，拒绝重复启动和修改任务状态') from exc
        try:
            handle.seek(0);handle.truncate();handle.write(str(os.getpid())+'\n');handle.flush()
            yield
        finally:
            fcntl.flock(handle,fcntl.LOCK_UN)

class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.staging = self.root/'staging'
        self.staging.mkdir(parents=True,exist_ok=True)
        self.lock = threading.RLock()
        self.entries = {}
        self.approved = self.root/'system/console/approval-evidence'
        for path in self.approved.glob('*/UI_*/manifest.json'):
            try:
                self._load_approval(path)
            except (Conflict, KeyError, OSError, ValueError, TypeError) as exc:
                logging.warning('无法恢复此归档，保留原件：%s: %s', path, exc)
        for path in list(self.staging.glob('UI_*/manifest.json')) + list((self.root/'runs').glob('*/UI_*/manifest.json')):
            try:
                m = json.loads(path.read_text())
                if not ID_RE.fullmatch(m['id']) or (m['id'] in self.entries and self.entries[m['id']][1].get('release_format')):
                    continue
                if m['status'] in ACTIVE:
                    interrupted = {'pass':False,'error':'service_interrupted','previous_status':m['status'],'recovered_at':utc(),
                                   'note':'服务或机器中断；视频可能未封装，禁止作为成功样本保存。原始文件保留供检查。'}
                    m.update(status='pending_review',message='上次服务中断，样本不完整',quality=interrupted)
                    dump(path.parent/'quality_report.json',interrupted)
                    dump(path,m)
                # A crash can occur after the Pass move but before manifest update.
                # The persisted review is the commit record; never infer approval
                # merely from an automatic QA pass.
                review_path=path.parent/'review.json'
                if path.parent.parent.parent == self.root/'runs' and m['status']=='pending_review' and review_path.is_file():
                    review=json.loads(review_path.read_text())
                    if review.get('decision')=='pass' and (m.get('quality') or {}).get('pass'):
                        m.update(status='saved',path=str(path.parent),reviewed_at=review['reviewed_at'],message='已恢复人工 Pass 归档记录')
                        dump(path,m)
                self.entries[m['id']] = (path.parent,m)
            except (ValueError,KeyError):
                pass
        if (self.root/'runs').is_dir():
            self._refresh_index()  # Recover a committed Pass interrupted before the derived index update.

    def _refresh_index(self):
        try:
            episode_index.refresh(self.root, wait=False)
            return True
        except Exception:
            # This is post-commit, best-effort work. Never roll back or ask for a second Pass.
            logging.exception('样本归档不受影响，数据集索引待修复：请运行 tools/rebuild_episode_index.py')
            return False

    @staticmethod
    def _saved_view(manifest, dest, review):
        return dict(manifest, status='saved', path=str(dest), reviewed_at=review['reviewed_at'],
                    release_format=release.FORMAT, message='人工 Pass，已保存 episode.json 和视频')

    def _load_approval(self, path):
        evidence = path.parent
        dest = self.root/'runs'/evidence.parent.name/evidence.name
        record = evidence/'review.json'
        if not ID_RE.fullmatch(evidence.name) or any(p.is_symlink() for p in
                (record, path, evidence, evidence.parent, dest.parent, dest, dest/'episode.json')):
            raise Conflict('非法归档路径')
        manifest = json.loads(path.read_text())
        review = json.loads(record.read_text())
        if manifest.get('id') != evidence.name or review.get('decision') != 'pass' or not (manifest.get('quality') or {}).get('pass'):
            raise Conflict('内部复核证据不一致')
        if not dest.exists():
            if manifest.get('status') == 'saved':
                # A committed archive was subsequently removed outside the service.
                # Do not resurrect it as an unreviewed sample or destroy its evidence.
                return
            # Evidence was moved but publication was never committed. Do not infer Pass.
            staged = self.staging/evidence.name
            if staged.exists() or staged.is_symlink():
                raise Conflict('恢复待复核样本时发现同名目录')
            evidence.rename(staged)
            release.sync_directory(self.staging)
            release.sync_directory(evidence.parent)
            return
        if not (dest/'episode.json').is_file():
            raise Conflict('发布目录缺少 episode.json')
        self.entries[evidence.name] = (dest, self._saved_view(manifest, dest, review))

    def evidence_directory(self, ident):
        directory, manifest = self.get(ident)
        if manifest.get('release_format') == release.FORMAT:
            return self.approved/directory.parent.name/ident
        return directory

    def get(self, ident):
        if not ID_RE.fullmatch(ident) or ident not in self.entries:
            raise KeyError('找不到该样本')
        return self.entries[ident]

    def create(self, plan):
        ident='UI_'+uuid.uuid4().hex[:16]
        directory=self.staging/ident
        directory.mkdir(exist_ok=False)
        m={'id':ident, **{k:plan.get(k) for k in ('collection_type','capture_workflow','task_id')},'status':'starting','created_at':utc(),'request':plan['request'],'message':'等待场景加载', 'quality':None, 'path':str(directory)}
        dump(directory/'instruction.json',plan['request'])
        dump(directory/'config/execution-plan.json',plan)
        if plan.get('selection_snapshot'):
            dump(directory/'config/manual-selection.json', plan['selection_snapshot'])
        if plan['request'].get('atomic_spec',{}).get('site_ref'):
            dump(directory/'config/site-group.json',SiteStore(self.root).load(plan['request']['atomic_spec']['site_ref']))
        dump(directory/'manifest.json',m)
        self.entries[ident]=(directory,m)
        return ident,directory

    def update(self, ident, **values):
        with self.lock:
            path,m=self.get(ident)
            if m['status']=='saved':
                raise Conflict('不能修改正式归档')
            m.update(values)
            dump(path/'manifest.json',m)

    def list(self):
        with self.lock:
            return [copy.deepcopy(manifest_view(m)) for p,m in sorted(self.entries.values(),key=lambda v:v[1]['created_at'],reverse=True)]

    def approve(self, ident, review=None):
        with self.lock:
            directory,m=self.get(ident)
            if m['status']!='pending_review':
                raise Conflict('只有暂存复核样本可保存；已保存样本不能重复审批')
            if not (m.get('quality') or {}).get('pass'):
                raise Conflict('自动质检未通过或样本中断，不可保存为成功训练数据')
            if directory.is_symlink() or directory.resolve().parent != self.staging.resolve():
                raise Conflict('只能发布 Staging 中的直属样本目录')
            dest=self.root/'runs'/datetime.now().strftime('%Y-%m-%d')/ident
            evidence=self.approved/dest.parent.name/ident
            dest.parent.mkdir(parents=True,exist_ok=True)
            evidence.parent.mkdir(parents=True,exist_ok=True)
            if any(p.exists() or p.is_symlink() for p in (dest,evidence)):
                raise Conflict('目标样本已存在，拒绝覆盖')
            decision={**(review or {}),'decision':'pass','reviewed_at':utc(),'retain_raw_frames':False}
            with tempfile.TemporaryDirectory(dir=evidence.parent, prefix='.publish-') as tmp:
                package=Path(tmp)/'sample'
                package.mkdir()
                try:
                    release.write_release(directory, m, package)
                except (ValueError, TypeError, OSError, KeyError, IndexError) as exc:
                    raise Conflict(f'发布验证失败，仍待复核：{exc}') from exc
                dump(directory/'review.json',decision)
                directory.rename(evidence)
                try:
                    release.sync_directory(directory.parent)
                    release.sync_directory(evidence.parent)
                    package.rename(dest)  # The complete release becomes visible in one operation.
                except OSError:
                    evidence.rename(directory)
                    raise
                saved=self._saved_view(m, dest, decision)
                self.entries[ident]=(dest,saved)
                release.sync_directory(dest.parent)
                dump(evidence/'manifest.json', saved)
            indexed = self._refresh_index()
            return dict(copy.deepcopy(saved), index_status='ready' if indexed else 'repair_required')

    def discard(self, ident, review=None):
        with self.lock:
            directory,m=self.get(ident)
            if m['status']!='pending_review':
                raise Conflict('只能丢弃待复核样本，不能删除运行中或已保存数据')
            if directory.is_symlink() or directory.resolve().parent != self.staging.resolve():
                raise Conflict('拒绝删除 staging 之外的数据')
            audit=self.root/'system/console/reviews'/f'{ident}.json'
            dump(audit,{**(review or {}),'id':ident,'decision':'fail','discarded_at':utc(),'instruction':m['request'],'quality':m.get('quality')})
            shutil.rmtree(directory)
            del self.entries[ident]
            return {'id':ident,'status':'discarded'}

class App:
    def __init__(self, root=DATA, swarm=None, evaluation_adapter=None, require_auth=False, adapter_registry=None):
        self.root=Path(root)
        self.store=Store(root)
        self.evaluation=EvaluationRunner(EvaluationStore(root), evaluation_adapter)
        self.scenes=SceneManager(root)
        self.swarm=swarm if swarm is not None else SwarmExpertManager(self.root)
        self.lock=threading.RLock()
        self.job=None
        self.cancel=threading.Event()
        self.latest={}
        self.active_id=None
        self.scene_error=None
        self.field_preview=None
        self.accounts=Accounts(root, required=require_auth)
        self.portal=Portal(self, adapter_registry)
        self.task_provenance=None
        self.selections=SelectionStore(root)
        self.selections.recover()
        self.selection_active=None
        self.selection_previews=SelectionPreview(self)
        self.selection_save_worker=None
        self.selection_queue=SelectionQueue(self)
        self.site_campaigns=SiteCampaigns(self)
        self.bench_dashboard=BenchDashboard(self.root)
        self.remote=RemoteSync(self.root)

    def busy(self):
        return (self.selection_active is not None or self.selection_previews.running()
                or self.job is not None and self.job.is_alive())

    def compile(self, raw):
        snapshot = None
        if not isinstance(raw, dict):
            raise InputError('请求必须为 JSON 对象')
        if raw.get('instruction_class') == 'A':
            raise InputError('历史 A 类任务只读，不再接受新采集计划')
        if 'atomic_spec' in raw:
            from atomic_pilot import bind
            return bind(raw, self.selections.load_atomic_source)
        kind = request_workflow(raw)
        if raw.get('collection_type', kind) != kind:
            raise InputError('collection_type 与配置不一致：type1 不使用选点，type2 需要已保存的 selection_ref')
        # Keep workflow metadata outside canonical requests, fingerprints and frozen snapshots.
        raw = {k:v for k,v in raw.items() if k != 'collection_type'}
        if 'selection_ref' in raw:
            from english_landmark_instruction import ARRIVAL
            if not isinstance(raw.get('instruction'),str) or not ARRIVAL.fullmatch(raw['instruction'].strip()) or not raw['instruction'].isascii():
                raise InputError('type2 采集指令必须使用英文；请从选点库重新载入英文指令')
            snapshot = self.selections.load_snapshot(raw['selection_ref'])
        plan = compile_plan(raw, _selection_snapshot=snapshot) if snapshot else compile_plan(raw)
        return {**plan, 'collection_type': 'type2' if snapshot else None, 'task_id':None,
                'capture_workflow':'ue_picker' if snapshot else 'preset'}

    def site_backend_current(self):
        try:
            return backend_source_hashes()==LOADED_SELECTION_SOURCE_HASHES
        except OSError:
            return False  # Still expose ownership and stop controls if a file disappears mid-run.

    def start_selection(self, raw, actor='local'):
        with self.lock:
            if not isinstance(raw, dict):
                raise InputError('选点请求必须为 JSON 对象')
            if backend_source_hashes() != LOADED_SELECTION_SOURCE_HASHES:
                raise Conflict('选点后端代码已更新但尚未重启；请先重启采集服务，禁止新UE插件搭配旧名称校验规则')
            if self.busy() or self.swarm.busy() or self.evaluation.busy() or self.portal.batches.busy():
                raise Conflict('已有场景、选点、采集或测评占用控制台')
            if raw.get('mode')=='site_auto' and self.selection_queue.operator is not None:
                raise Conflict('请先暂停旧选点队列，再开始点位组')
            # The picker requires its compiled module; never silently launch an unusable window.
            scene = require_site_scene(raw.get('scene_id'))
            if self.field_preview and self.field_preview[1] is self.scenes.process:
                raise Conflict('已有场景正在运行，请先关闭该场景')
            if not installed(scene):
                raise Conflict(scene.get('binding_error') or f"请先安装 {scene['name']} 的 AirSim 工程和地图")
            project = Path(scene['project'])
            plugin = project.parent/'Plugins/ManualSceneSelection'
            if not (plugin/'Binaries/Linux/libUnrealEditor-ManualSceneSelection.so').is_file():
                raise Conflict('UE 选点模块尚未构建，请先运行 build_manual_scene_selection.sh')
            from selection_plugin import verify_plugin
            try:
                verify_plugin(plugin)
            except ValueError as exc:
                raise Conflict(str(exc)) from exc
            session = self.selections.create(raw, actor)
            ident = session['id']
            self.selection_active=ident
            self.active_id=None
            self.cancel=threading.Event()
            self.scene_error=None
            self.latest={}
            request_path=prepare_ue_request(self.selections, session)
            self.selections.update(ident,status='loading',message='正在打开 UE 选点窗口')
            def work():
                try:
                    self.scenes.ensure(selection_launch_request(session), self.cancel,
                                       selection_request=request_path)
                    dump(self.selections.directory(ident)/'backend-ready.json', {'session_id':ident,'ready':True})
                    if scene['id'] != 'citysample':
                        # City Sample has a junction preflight. Elsewhere a successful
                        # AirSim ping alone cannot detect a fallback to the Blocks level.
                        deadline = time.monotonic() + 30
                        while not self.cancel.is_set():
                            try:
                                result = self.selections.read_result(ident)
                                if os.environ.get('SWARM_FLOW_PICKER_PLUGIN') and not result.get('map_asset'):
                                    raise FileNotFoundError('等待运行时关卡标识')
                            except FileNotFoundError:
                                if time.monotonic() >= deadline:
                                    raise RuntimeError('UE 选点插件未回传关卡，请检查插件和桌面环境')
                                self.cancel.wait(.2)
                                continue
                            if (result.get('scene_id') != scene['id'] or result.get('mode') != 'site_auto'
                                    or result.get('map_asset') != session['map_asset']):
                                raise RuntimeError('UE 实际加载的关卡不是所选场景，已停止选点')
                            break
                    with self.lock:
                        if self.selection_active == ident and not self.cancel.is_set():
                            message = ('P 记录质心与朝向，点击静态地标后可设置英文名，按 Enter 保存本组'
                                       if session.get('mode')=='site_auto' else '请在 UE 窗口选择出生点、地标和接近点')
                            self.selections.update(ident,status='selecting',message=message)
                except Exception as exc:
                    # A failed ready-file write can leave a live owned window.
                    # Close it before releasing the selection reservation.
                    self.selection_previews.cancel()
                    self.scenes.stop()
                    with self.lock:
                        if self.selection_active == ident:
                            self.scene_error=str(exc)
                            self.selections.update(ident,status='error',message=str(exc))
                            self.selection_active=None
            self.job=threading.Thread(target=work,name='manual-selection-loader',daemon=True)
            self.job.start()
            return self.selections.get(ident)

    def selection_status(self, ident):
        with self.lock:
            def include_route(value, *, consume_trigger=False):
                return dict(value, route_preview=self.selection_previews.status(
                    ident, value.get('revision',0), consume_trigger=consume_trigger))
            value=self.selections.get(ident)
            if ident != self.selection_active or value['status'] == 'loading':
                return include_route(value)
            if self.scenes.status()['status'] == 'error':
                self.selection_previews.cancel()
                self.selection_active=None
                return include_route(self.selections.update(ident,status='error',message='UE 选点窗口已退出，请重新进入环境'))
            try:
                result=self.selections.read_result(ident)
            except FileNotFoundError:
                return include_route(value)
            except (ValueError, TypeError) as exc:
                return include_route(self.selections.update(ident,status='selecting',message=str(exc)))
            if result['state'] == 'cancelled':
                return include_route(self.cancel_selection(ident))
            status='ready' if result['state'] == 'ready' else 'selecting'
            message=result.get('message') or ('选点已完成，可以保存配置' if status == 'ready' else '正在 UE 场景中选点')
            if value.get('mode')=='site_auto':
                target=result.get('landmark') or {}; hit=target.get('hit_record') or {}
                preview=None
                if result.get('mode')=='site_auto' and hit.get('actor_name'):
                    name=target.get('name_en', SELECTED_SURFACE)
                    preview={'landmark_name':name, 'landmark_actor':hit['actor_name'],
                             'name_applied_from_revision':result.get('name_applied_from_revision')}
                    try:
                        preview['landmark_name']=normalize_landmark_name(name)
                    except ValueError as exc:
                        preview['landmark_name_error']=str(exc)  # UE editing, not a savable label.
                return self.selections.update(ident,status=status,revision=result['revision'],message=message,preview=preview)
            # Only report actual engine fields. The preview is not a committed configuration.
            preview={k:result.get(k) for k in ('spawn','landmark','approach','preflight')}
            spawn=result.get('spawn') or {}
            preview.update({k:spawn.get(k) for k in ('drone_count','formation','center_world_ned_m','heading_degrees')})
            from english_landmark_instruction import landmark_name
            preview['landmark_name']=(result.get('landmark') or {}).get('name_en', SELECTED_SURFACE)
            preview['approach_heading_degrees']=(result.get('approach') or {}).get('heading_degrees')
            preview['approach_world_ned_m']=(result.get('approach') or {}).get('world_ned_m')
            if status == 'ready':
                # Confirmation must show the identity and name that will be saved,
                # including the existing-anchor reuse rule.
                from selection_contract import build_snapshot
                try:
                    snapshot=build_snapshot(result,value,catalog_root=DATA)
                    record=snapshot['landmark_record']
                    preview['landmark_name']=landmark_name(record)
                    preview['instruction']=snapshot['request']['instruction']
                    preview['landmark_origin']=('复用已登记地标' if record['selection_origin']=='existing_registered_surface'
                                                else '新测量的局部表面区域')
                except (ValueError, OSError) as exc:
                    status='selecting'
                    message=f'保存前校验未通过：{exc}'
            value=self.selections.update(ident,status=status,revision=result['revision'],preview=preview,
                message=message)
            return include_route(value,consume_trigger=status=='ready')

    def set_site_landmark_name(self, ident, raw):
        """Propose a label for one native editing revision; never write UE evidence or save/start."""
        if set(raw) != {'revision','name_en'} or type(raw['revision']) is not int or raw['revision'] < 0:
            raise InputError('必须提交当前选点版本 revision 和英文地标名称 name_en')
        name=normalize_landmark_name(raw['name_en'])
        with self.lock:
            if ident != self.selection_active or not self.site_backend_current():
                raise Conflict('当前未在此版本的点位会话中选点')
            session=self.selections.get(ident)
            if (session.get('mode')!='site_auto' or session['status'] not in ('selecting','ready') or
                    self.selection_save_worker and self.selection_save_worker.is_alive()):
                raise Conflict('只能在按点位选地标时设置名称，不能修改已保存配置')
            try:
                result=self.selections.read_result(ident)
            except FileNotFoundError:
                raise Conflict('请先在 UE 中点击一个静态地标') from None
            revision=result['revision']; hit=(result.get('landmark') or {}).get('hit_record')
            if (result.get('mode')!='site_auto' or result['state']!='editing' or revision!=raw['revision'] or not hit):
                raise Conflict('尚未选中地标、选点版本已改变或正在保存，请刷新并核对')
            from selection_contract import trace
            hit=trace(hit,'所选地标')
            edit={'schema':'site-landmark-name-v1','session_id':ident,'revision':revision,'name_en':name,
                  'component_path':hit['component_path'],'hit_item':hit['hit_item']}
            path=self.selections.landmark_name_path(ident,revision)
            if not path.exists():
                dump(path, edit)
            elif json.loads(path.read_text()) != edit:
                raise Conflict('当前版本已有名称等待 UE 回显；请刷新后再修改')
            return {'status':'queued','session_id':ident,'revision':revision,'name_en':name}

    def preview_selection(self, ident, raw):
        with self.lock:
            if self.selections.get(ident).get('mode')=='site_auto':
                raise InputError('点位模式在每个任务执行前重新检查，不使用旧编队预览')
            self.selection_previews.start(ident,raw)
            return self.selection_status(ident)

    def cancel_selection(self, ident):
        with self.lock:
            value=self.selections.get(ident)
            if ident != self.selection_active:
                if value['status'] == 'cancelled':
                    return value
                raise Conflict('该选点会话不在运行中')
            self.selection_previews.cancel()
            self.cancel.set()
            job=self.job
            self.selections.update(ident,status='cancelling',message='正在关闭选点窗口')
        # Do not race SceneManager.stop against its loader.
        if job and job.is_alive():
            job.join(timeout=35)
            if job.is_alive():
                raise Conflict('场景加载正在取消，请稍后再试')
        with self.lock:
            # The loader may already have failed and released its reservation.
            # A newer operation must never be stopped by this cancellation.
            if self.selection_active == ident:
                self.scenes.stop()
                self.selection_active=None
            return self.selections.update(ident,status='cancelled',message='选点已取消')

    def commit_selection(self, ident, raw):
        from selection_contract import build_snapshot
        if not isinstance(raw, dict) or type(raw.get('revision')) is not int:
            raise InputError('保存选点需要当前 revision')
        with self.lock:
            if ident != self.selection_active or self.job and self.job.is_alive():
                raise Conflict('该会话尚未就绪或已结束')
            result=self.selections.read_result(ident)
            if result['state'] != 'ready' or result['revision'] != raw['revision']:
                raise Conflict('选点已改变或未确认，请刷新后保存')
            session=self.selections.get(ident)
            snapshot=build_snapshot(result, session, catalog_root=DATA)
            # Compile before closing the picker so invalid geometry can still be edited.
            from selection_contract import selection_ref
            request=copy.deepcopy(snapshot['request'])
            request.update(safety_confirmed=True,selection_ref=selection_ref(snapshot))
            compile_plan(request, _selection_snapshot=snapshot)
            self.selection_previews.cancel()
            self.scenes.stop()
            try:
                final_result=self.selections.read_result(ident)
                if final_result != result:
                    raise Conflict('关闭前选点发生变化，未保存过期配置')
                return self.selections.save_snapshot(snapshot)
            except Exception as exc:
                self.selections.update(ident,status='error',message=f'选点未保存，请重新进入环境：{exc}')
                raise
            finally:
                self.selection_active=None

    def save_selection(self, ident, raw):
        """Freeze one option and leave the picker open for another target/team."""
        from selection_contract import build_snapshot, selection_ref, configuration_key
        if not isinstance(raw, dict) or type(raw.get('revision')) is not int:
            raise InputError('保存选点需要当前 revision')
        with self.lock:
            session = self.selections.get(ident)
            revision = raw['revision']
            previous = session.get('saved_configurations', {}).get(str(revision))
            if previous is not None:
                self.selections.load_snapshot(previous)
                return {'session':session, 'saved':self.selections.get(previous['id'])}
            if ident != self.selection_active or self.job and self.job.is_alive():
                raise Conflict('该会话尚未就绪或已结束')
            result = self.selections.read_result(ident)
            if result['state'] != 'ready' or result['revision'] != revision:
                raise Conflict('选点已改变或未确认，请刷新后保存')
            child_id = 'SEL_'+uuid.uuid4().hex[:16]
            snapshot = build_snapshot(result, session, catalog_root=DATA, snapshot_id=child_id)
            request = copy.deepcopy(snapshot['request'])
            request.update(safety_confirmed=True, selection_ref=selection_ref(snapshot))
            compile_plan(request, _selection_snapshot=snapshot)
            if self.selections.read_result(ident) != result:
                raise Conflict('保存时选点发生变化，请刷新后重试')
            key = configuration_key(result)
            saved_keys = dict(session.get('saved_configuration_keys', {}))
            existing = saved_keys.get(key)
            if existing:
                self.selections.load_snapshot(existing)
                saved = self.selections.get(existing['id'])
            else:
                saved = self.selections.save_child(snapshot, session)
            saved_keys[key] = saved['selection_ref']
            configurations = dict(session.get('saved_configurations', {}))
            configurations[str(revision)] = saved['selection_ref']
            from english_landmark_instruction import landmark_name
            summaries = dict(session.get('saved_configuration_summaries', {}))
            summaries[saved['id']] = {'selection_ref':saved['selection_ref'],
                'landmark_name':landmark_name(snapshot['landmark_record']),
                'formation':request['initial_state']['formation'], 'drone_count':request['drone_count']}
            session = self.selections.update(ident, status='ready', revision=revision,
                saved_configurations=configurations, saved_configuration_keys=saved_keys,
                saved_configuration_summaries=summaries,
                last_saved_selection_ref=saved['selection_ref'],
                message='此配置已加入选点库；可保留出生点继续选地标，或切换编队后再次检查并保存')
            dump(self.selections.directory(ident)/'saved-configurations.json',
                 {'session_id':ident, 'items':list(summaries.values())})
            return {'session':session, 'saved':saved}

    def consume_selection_save_exit(self, ident):
        """Consume native save/continue or Enter even without an open browser.

        Freeze through the normal save path BEFORE closing the picker. A failed
        validation/write leaves it open; retries reuse the same saved revision.
        """
        with self.lock:
            if (ident != self.selection_active or self.job and self.job.is_alive()
                    or self.selection_save_worker and self.selection_save_worker.is_alive()):
                return False
            directory = self.selections.directory(ident)
            site_mode = self.selections.get(ident).get('mode')=='site_auto'
            actions = ('site_save','site_start') if site_mode else ('save_continue','save_exit')
            trigger_path = directory/'save-exit-trigger.json'
            response_path = directory/'save-exit-response.json'
            try:
                if trigger_path.stat().st_size > 4096:
                    return False
                trigger = json.loads(trigger_path.read_text())
                if (not isinstance(trigger, dict)
                        or trigger.get('schema') != 'manual-selection-save-exit-trigger-v1'
                        or trigger.get('session_id') != ident
                        or type(trigger.get('revision')) is not int or trigger['revision'] < 0
                        or not isinstance(trigger.get('nonce'), str)
                        or not re.fullmatch(r'[0-9a-fA-F]{32}', trigger['nonce'])
                        or trigger.get('action', 'save_exit') not in actions):
                    return False
                if response_path.exists():
                    response = json.loads(response_path.read_text())
                    if (response.get('nonce') == trigger['nonce']
                            and response.get('session_id') == ident
                            and response.get('status') in ('saved', 'error')):
                        return False
            except (OSError, ValueError, AttributeError):
                return False

            response = {'schema':'manual-selection-save-exit-response-v1',
                        'session_id':ident, 'revision':trigger['revision'], 'nonce':trigger['nonce'],
                        'action':trigger.get('action', 'save_exit')}
            def work():
                saved = None
                try:
                    with self.lock:
                        if ident != self.selection_active:
                            raise Conflict('当前选点会话已改变，未执行保存退出')
                        result = self.selections.read_result(ident)
                        if result['state'] != 'ready' or result['revision'] != trigger['revision']:
                            raise Conflict('选点已改变或尚未通过检查，请重新按 Enter')
                        if site_mode:
                            self.finish_site_selection(ident,result,response,response_path)
                            return
                        saved = self.save_selection(ident, {'revision':trigger['revision']})['saved']
                        if self.selections.read_result(ident) != result:
                            raise Conflict('已保存所请求版本，但选点随后改变；窗口保持打开，请检查新配置')
                        if response['action'] == 'save_exit':
                            self.selection_previews.cancel()
                            self.scenes.stop()
                            self.selections.update(ident, status='cancelled', message='所有已保存配置已保留，选点已结束；未启动采集')
                            self.selection_active=None
                        dump(response_path, dict(response, status='saved',
                             selection_ref=saved['selection_ref'],
                             message='当前配置已保存，选点已结束' if response['action']=='save_exit' else '当前配置已保存，可以继续选点'))
                except Exception as exc:
                    message = ('配置已保存，但未完成退出：' if saved else '保存失败，选点窗口保留：') + str(exc)
                    dump(response_path, dict(response, status='error', message=message,
                         selection_ref=saved['selection_ref'] if saved else None))
            self.selection_save_worker=threading.Thread(target=work,name='manual-selection-save-exit',daemon=True)
            self.selection_save_worker.start()
            return True

    def finish_site_selection(self, ident, result, response, response_path):
        # Called only by the active native picker trigger, under self.lock.
        session = self.selections.get(ident)
        # An HTTP edit can arrive while UE is measuring its save preflight.
        # An applied edit bumps revision. Never freeze/start its superseded label.
        if self.selections.landmark_name_path(ident,result['revision']).exists():
            raise Conflict('本次保存前收到改名请求，未保存或开跑；请核对 UE 回显后再保存')
        start = response['action']=='site_start'
        if start:
            if not SCENES[session['scene_id']]['site_batch_supported']:
                raise Conflict('该场景仅支持保存点位组，请按 Enter 保存')
            if self.accounts.enabled:
                user = next((u for u in self.accounts.list() if u['username']==session['actor'] and not u['disabled']),None)
                if not user:
                    raise PermissionError('选点操作者已失效')
                actor = dict(user,authenticated=True)
            else:
                actor = self.accounts.identity('')
            self.accounts.authorize(actor,'operate')
        ref = site_ref(self.site_campaigns.sites.save(result,session))
        if self.selections.read_result(ident)!=result:
            raise Conflict('选点已改变，未授权开始；请重新核对')
        self.scenes.stop()
        self.selection_active = None
        message = '点位组已保存；未启动采集'
        self.selections.update(ident,status='site_saved',site_ref=ref,message=message)
        batch_id = None
        if start:
            try:
                if self.selections.read_result(ident)!=result:
                    raise Conflict('关闭选点窗口期间点位发生变化')
                preview = self.site_campaigns.view(ref['id'])['plan']['preview_sha256']
                run = self.site_campaigns.start(ref['id'],dict(safety_confirmed=True,site_ref=ref,preview_sha256=preview),actor)
                batch_id = run['id']; message = '点位组已保存，已启动仿真批次 '+batch_id
            except Exception as exc:
                message = '点位已保存，但未能确认启动；请查看点位组/批次状态：'+str(exc)
            self.selections.update(ident,site_batch_id=batch_id,message=message)
        dump(response_path,dict(response,status='saved',site_ref=ref,batch_id=batch_id,message=message))

    def health(self, batch_owner=None):
        with self.lock:
            collection_busy=self.busy()
            swarm_status=self.swarm.status()
            batch_busy=self.portal.batches.busy() and batch_owner is not self.portal.batches.token
            owner='batch' if self.portal.batches.busy() else 'evaluation' if self.evaluation.busy() else 'expert' if swarm_status['busy'] else 'selection' if (self.selection_active or self.selection_previews.running()) else ('collection' if self.active_id else 'scene') if collection_busy else None
            return {'ok':True,'mode':'real','collector_version':COLLECTOR_VERSION,'release_format':release.FORMAT,'data_root':str(self.root.resolve()),'scene':self.scenes.status(),
                    'field_preview_id':self.field_preview[0] if self.field_preview and self.field_preview[1] is self.scenes.process else None,
                    'busy':collection_busy,'collection_busy':collection_busy,'any_busy':collection_busy or swarm_status['busy'] or self.evaluation.busy() or batch_busy,
                    'busy_owner':owner,'batch_busy':batch_busy,'batch_id':self.portal.batches.active if self.portal.batches.busy() else None,'task_provenance':self.task_provenance,'console_version':'workspace-v1',
                    'active_id':self.active_id,'selection_id':self.selection_active,'error':self.scene_error,'free_disk_gb':round(shutil.disk_usage(self.root).free/1e9,1),
                    'selection_language_schema':LANGUAGE_SCHEMA,'site_auto_schema':'swarmflow-site-v1',
                    'selection_queue':self.selection_queue.view(),
                    'browser_picker':bool(os.environ.get('SWARM_FLOW_PICKER_PLUGIN')),
                    'selection_backend_restart_required':not self.site_backend_current(),
                    'remote':self.remote.view(),
                    'raw_frames_saved':False,'swarm_expert':swarm_status}

    def start_swarm(self, raw):
        with self.lock:
            if self.portal.batches.busy():
                raise Conflict('批量采集已保留控制台；请先暂停批次')
            if self.evaluation.busy():
                raise Conflict('冻结测评正在运行，不能同时启动采集')
            if self.busy():
                raise Conflict('场景或采集作业正在运行，不能同时启动隔离编队避障')
            try:
                return self.swarm.start(raw)
            except SwarmInputError as exc:
                raise InputError(str(exc)) from exc
            except SwarmConflict as exc:
                raise Conflict(str(exc)) from exc

    def stop_swarm(self):
        try:
            return self.swarm.stop()
        except SwarmConflict as exc:
            raise Conflict(str(exc)) from exc

    def submit(self, raw, scene_only=False, batch_owner=None, provenance=None):
        preview = (scene_only and isinstance(raw, dict) and 'preview_scene' in raw
                   and set(raw) <= {'preview_scene', 'user_requested_scene'})
        if preview:
            raw = preview_request(raw['preview_scene'], user_requested_scene=raw.get('user_requested_scene'))
            scene = SCENES[raw['scene_id']]
            if not installed(scene):
                raise Conflict(f'请先安装 {scene["name"]} 的 AirSim 工程和地图')
        # A paused preview has no instruction, flight consent or executable phases.
        plan={'request':raw} if preview else self.compile(raw)
        ref = plan['request'].get('atomic_spec',{}).get('site_ref')
        if ref and (scene_only or batch_owner is not self.portal.batches.token or
                    (provenance or {}).get('live_route_gate')!=SITE_GATE or provenance.get('site_ref')!=ref):
            raise InputError('点位任务只能由已授权的本机批次逐项实时预检并提交')
        if ref and not self.site_backend_current():
            raise Conflict('采集服务源码已变化，未提交点位任务；请核查并重启服务')
        if ref and automation.digest(plan)!=provenance.get('compiled_plan_sha256'):
            raise Conflict('本次编译动作与该条已冻结计划不同，未提交点位任务')
        if (provenance or {}).get('live_route_gate'):
            if batch_owner is not self.portal.batches.token or 'atomic_contract' not in plan:
                raise InputError('实时路线预检仅限工作台原子批次')
            plan['live_route_gate'] = provenance['live_route_gate']
        request = plan['request']
        if not scene_only and request.get('scene_id') == 'citysample' and request.get('selection_ref'):
            snapshot = self.selections.load_snapshot(request['selection_ref'])
            from selection_contract import require_collection_population
            try:
                require_collection_population(snapshot)
            except ValueError as exc:
                raise InputError(str(exc)) from exc
        with self.lock:
            if self.portal.batches.busy() and batch_owner is not self.portal.batches.token:
                raise Conflict('批量采集已保留控制台；请先暂停批次')
            if self.evaluation.busy():
                raise Conflict('冻结测评正在运行，不能同时启动采集')
            if self.busy():
                raise Conflict('已有场景启动/采集作业，请等待或停止当前任务')
            if self.swarm.busy():
                raise Conflict('隔离编队避障采集正在运行，请等待或安全停止后再启动普通采集')
            if shutil.disk_usage(self.root).free < 10*1024**3:
                raise Conflict('剩余空间不足 10 GiB，拒绝启动')
            if preview and self.scenes.process is not None and self.scenes.process.poll() is None:
                raise Conflict('已有场景正在运行，请先关闭该场景')
            self.field_preview=None
            self.cancel=threading.Event()
            self.latest={}
            self.scene_error=None
            ident,directory=(None,None) if scene_only else self.store.create(plan)
            self.active_id=ident
            self.task_provenance=provenance or {'kind':'external_api'}
            if ident:
                self.store.update(ident,provenance=self.task_provenance)
            def work():
                try:
                    if scene_only:
                        self.scenes.ensure(plan['request'],self.cancel)
                        if preview:
                            folder=Path(self.scenes.status()['settings']).parent
                            images,_=capture_preview(self.scenes,plan['request'],folder,self.cancel)
                            frames={k:preview_jpeg(v) for k,v in images.items()}
                            with self.lock:
                                if self.cancel.is_set():
                                    raise RuntimeError('已取消场景预览')
                                self.field_preview=(uuid.uuid4().hex,self.scenes.process,frames)
                    else:
                        self.latest={}
                        Collector(self.scenes,directory,plan,self.publish,lambda **kw:self.store.update(ident,**kw),self.cancel).run()
                except Exception as exc:
                    if preview:
                        self.scenes.stop()
                    self.scene_error=f'{type(exc).__name__}: {exc}'
                    traceback.print_exc()
                    if ident:
                        self.store.update(ident,status='pending_review',quality={'pass':False,'error':self.scene_error},message=self.scene_error)
                    else:
                        with self.scenes.lock:
                            self.scenes.state.update(status='error',message=self.scene_error)
            self.job=threading.Thread(target=work,name='collection-worker',daemon=True)
            self.job.start()
            return {'id':ident,'status':'starting','plan':plan}

    def start_evaluation(self, raw):
        if not isinstance(raw, dict) or raw.get('safety_confirmed') is not True or not isinstance(raw.get('batch_id'), str):
            raise InputError('必须指定冻结 batch_id 并明确 safety_confirmed=true')
        with self.lock:
            if self.busy() or self.swarm.busy() or self.portal.batches.busy():
                raise Conflict('采集、批次或场景作业正在运行，不能同时启动测评')
            if shutil.disk_usage(self.root).free < 10*1024**3:
                raise Conflict('剩余空间不足 10 GiB，拒绝启动测评')
            return self.evaluation.start(raw['batch_id'])

    def publish(self,name,data,metrics):
        with self.lock:
            metrics = dict(metrics)
            metrics.setdefault('captured_monotonic_s',time.monotonic())
            # A new capture may have identical pixels while hovering. Identify frames, not images.
            etag = '"'+str(metrics.get('frames',0))+'-'+hashlib.sha256(data).hexdigest()+'"'
            self.latest[name]=(data,metrics,etag)

    def stop_scene_load(self, preview_id=None):
        with self.lock:
            if preview_id is not None:
                if (not self.field_preview or preview_id!=self.field_preview[0]
                        or self.scenes.process is not self.field_preview[1] or self.health()['any_busy']):
                    raise Conflict('场景已切换或正在执行任务，无法结束此预览')
                self.scenes.stop()
                self.field_preview=None
                return {'status':'stopped','message':'场景已关闭'}
            if self.selection_active is not None:
                raise Conflict('请使用选点会话的取消按钮')
            if not self.busy() or self.active_id is not None:
                raise Conflict('没有独立的场景加载任务；采集任务请使用对应停止按钮')
            self.cancel.set()
            return {'status':'stopping','message':'正在取消场景加载'}

    def stop(self,ident):
        with self.lock:
            if ident!=self.active_id or not self.busy():
                raise Conflict('该样本不在采集中')
            self.cancel.set()
            if any(i['phase']=='submitted' and i['episode']==ident for i in self.selection_queue.items):
                self.selection_queue.operator=None
                self.selection_queue.note='操作者已停止采集，已暂停派发'
            self.store.update(ident,message='请求停止，正在冻结仿真并封装视频')
            return {'id':ident,'status':'stopping'}

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    server_version='SwarmCapture/1.0'

    @property
    def app(self):
        return self.server.app

    def log_message(self, fmt,*args):
        if not any(path in str(args) for path in ('/api/live/', '/api/health', '/api/bench/overview')):
            super().log_message(fmt,*args)

    def send_bytes(self,body,content_type='application/json',status=200,headers=None):
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Referrer-Policy','same-origin')
        if self.close_connection:
            self.send_header('Connection','close')
        for k,v in (headers or {}).items():
            self.send_header(k,v)
        self.end_headers()
        if self.command!='HEAD':
            self.wfile.write(body)

    def json(self,obj,status=200,headers=None):
        self.send_bytes(json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),status=status,headers=headers)

    def body(self, limit=65536):
        self.close_connection=True
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[]))>1:
            raise InputError('不支持分块或重复长度的请求体')
        if not self.headers.get('Content-Type','').startswith('application/json'):
            raise InputError('必须使用 application/json')
        size=int(self.headers.get('Content-Length','0'))
        if size<0 or size>limit:
            raise InputError('请求体过大')
        value=json.loads(self.rfile.read(size) or '{}')
        if not isinstance(value,dict):
            raise InputError('请求体必须是 JSON 对象')
        return value

    def safe_origin(self):
        host=self.headers.get('Host','')
        # Local server only; reject DNS-rebinding and cross-site mutations.
        if host not in self.server.allowed_hosts:
            raise PermissionError('不允许的 Host')
        origin=self.headers.get('Origin')
        if origin and origin not in {f'http://{host}',f'https://{host}'}:
            raise PermissionError('不允许跨站请求；请使用服务自带的前端')

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self.dispatch('GET')
    def do_POST(self):
        self.dispatch('POST')
    def do_DELETE(self):
        self.dispatch('DELETE')

    def dispatch(self,method):
        if method!='GET' or self.headers.get('Content-Length') or self.headers.get('Transfer-Encoding'):
            self.close_connection=True
        try:
            self.safe_origin()
            path=unquote(urlsplit(self.path).path)
            parts=path.strip('/').split('/')
            query=parse_qs(urlsplit(self.path).query,keep_blank_values=True)
            accounts=self.app.accounts
            cookie=self.headers.get('Cookie','')
            if method=='GET' and path=='/api/auth/status':
                try: actor=accounts.identity(cookie)
                except LoginRequired: actor=None
                return self.json({'enabled':accounts.enabled,'bootstrap_required':accounts.required and not accounts.users,'identity':actor})
            if method=='POST' and path=='/api/auth/login':
                token=accounts.login(self.body(),self.client_address[0])
                secure='; Secure' if getattr(self.server,'secure_cookie',False) else ''
                return self.json({'ok':True},headers={'Set-Cookie':f'swarm_session={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=28800{secure}'})
            if method=='POST' and path=='/api/auth/logout':
                self.body();accounts.logout(cookie)
                return self.json({'ok':True},headers={'Set-Cookie':'swarm_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0'})
            public_static={'/login','/login/','/login/app.js','/shared/base.css','/shared/core.js','/shared/session.js','/shared/preferences.js','/shared/preferences.css'}
            if path not in public_static:
                try:
                    actor=accounts.identity(cookie)
                except LoginRequired:
                    if method=='GET' and path in ('/','/index.html','/workspace','/workspace/','/evaluation','/evaluation/'):
                        next_path=path+('?' + urlsplit(self.path).query if urlsplit(self.path).query else '')
                        return self.send_bytes(b'',status=303,headers={'Location':'/login/?next='+quote(next_path,safe='')})
                    raise
                permission='read'
                if method!='GET':
                    permission='operate'
                    if path in ('/api/plan','/api/console/export','/api/evaluation/report','/api/evaluation/validate','/api/console/catalog/request','/api/console/exports'):
                        permission='read'
                    elif path.startswith('/api/staged/') or re.fullmatch(r'/api/console/samples/UI_[0-9a-f]{16}/annotation',path):
                        permission='review'
                    elif path in ('/api/auth/users','/api/evaluation/adapter'):
                        permission='admin'
                if path=='/api/auth/users':permission='admin'
                accounts.authorize(actor,permission)
            if method=='GET' and path=='/api/auth/users':
                return self.json(accounts.list())
            if method=='POST' and path=='/api/auth/users':
                result=accounts.put(self.body(),bootstrap=not bool(accounts.users))
                self.app.portal.audit(actor,'account.update',result['username'],{'role':result['role'],'disabled':result['disabled']})
                return self.json(result)
            if method=='GET' and path=='/api/bench/overview':
                return self.json(self.app.bench_dashboard.view())
            if method=='GET' and len(parts)==5 and parts[:3]==['api','bench','preview']:
                return self.file(self.app.bench_dashboard.preview(parts[3],parts[4]))
            if path=='/api/console/exports' and method=='POST':
                return self.json(self.app.portal.exports.create(self.body(),actor),202)
            if len(parts)>=4 and parts[:3]==['api','console','exports'] and method=='GET':
                if len(parts)==4:
                    return self.json(self.app.portal.exports.status(parts[3],actor))
                if len(parts)==5 and parts[4]=='download':
                    return self.file(self.app.portal.exports.download(parts[3],actor),
                                     headers={'Content-Disposition':f'attachment; filename="{parts[3]}.zip"'})
            if method=='GET' and path=='/api/console/reviews':
                return self.json(self.app.portal.reviews(query))
            if method=='GET' and path=='/api/console/dataset':
                return self.json(self.app.portal.dataset(query))
            if method=='POST' and path=='/api/console/export':
                body,kind,name=self.app.portal.export_dataset(self.body(limit=1048576))
                return self.send_bytes(body,kind,headers={'Content-Disposition':f'attachment; filename="{name}"'})
            if len(parts)==5 and parts[:3]==['api','console','samples']:
                if parts[4]=='annotation':
                    if method=='GET':return self.json(self.app.portal.annotation(parts[3]))
                    if method=='POST':return self.json(self.app.portal.annotate(parts[3],self.body(),actor))
                if parts[4]=='replay' and method=='GET':
                    return self.json(self.app.portal.replay(parts[3]))
            if path=='/api/console/templates':
                if method=='GET':return self.json(self.app.portal.templates())
                if method=='POST':return self.json(self.app.portal.save_template(self.body(),actor),201)
            if len(parts)==4 and parts[:3]==['api','console','templates'] and method=='DELETE':
                return self.json(self.app.portal.delete_template(parts[3],actor))
            if path=='/api/console/catalog' and method=='GET':
                return self.json(self.app.portal.catalog())
            if path=='/api/console/catalog/request' and method=='POST':
                return self.json(self.app.portal.catalog_request(self.body()))
            if path=='/api/console/diagnostics' and method=='GET':
                return self.json(self.app.portal.diagnostics(actor))
            if path=='/api/console/batches':
                if method=='GET':return self.json(self.app.portal.batches.list())
                if method=='POST':return self.json(self.app.portal.batches.create(self.body(limit=2097152),actor),201)
            if len(parts)>=4 and parts[:3]==['api','console','batches']:
                ident=parts[3]
                if len(parts)==4 and method=='GET':return self.json(self.app.portal.batches.detail(ident))
                supplements={'type2-supplement':TYPE2_SUPPLEMENT,'motion-supplement':MOTION_SUPPLEMENT,'remaining':REMAINING,
                             'e03-supplement':E03_HEIGHT,'type2-recovery':TYPE2_RECOVERY}
                if len(parts)==5 and parts[4] in supplements:
                    scope=supplements[parts[4]]
                    if method=='GET':
                        if query and (set(query)!={'limit'} or len(query['limit'])!=1):
                            raise ValueError('补采预览只接受一个 limit')
                        return self.json(self.app.site_campaigns.supplement(ident,scope,int(query['limit'][0]) if query else None))
                    if method=='POST':
                        if query:raise ValueError('请在确认请求体中填写补采上限')
                        return self.json(self.app.site_campaigns.start_supplement(ident,scope,self.body(),actor),202)
                if len(parts)==5 and method=='POST':
                    body=self.body(limit=2097152)
                    if parts[4]=='start':return self.json(self.app.portal.batches.start(ident,body,actor),202)
                    if parts[4] in ('stop','pause'):return self.json(self.app.portal.batches.stop(ident,actor,pause=parts[4]=='pause'),202)
                    if parts[4]=='derive':return self.json(self.app.portal.batches.derive(ident,body,actor),201)
            if method=='GET' and path=='/api/evaluation/adapters':
                return self.json(self.app.portal.adapters())
            if method=='POST' and path=='/api/evaluation/adapter':
                return self.json(self.app.portal.select_adapter(self.body(),actor))
            if method=='POST' and path=='/api/evaluation/validate':
                return self.json({'valid':True,'definition':validate_batch(self.body(limit=1048576))})
            if method=='POST' and path=='/api/evaluation/report':
                body,kind,name=self.app.portal.evaluation_report(self.body())
                return self.send_bytes(body,kind,headers={'Content-Disposition':f'attachment; filename="{name}"'})
            static={
                '/':'index.html','/index.html':'index.html',
                '/workspace':'index.html','/workspace/':'index.html',
                '/evaluation':'index.html','/evaluation/':'index.html',
                '/bench/dashboard.js':'bench/dashboard.js','/bench/picker.js':'bench/picker.js','/bench/styles.css':'bench/styles.css',
                '/bench/i18n.js':'bench/i18n.js',
                '/bench/fonts/FuturaRenner-Regular.woff2':'bench/fonts/FuturaRenner-Regular.woff2',
                '/bench/fonts/FuturaRenner-LICENSE.txt':'bench/fonts/FuturaRenner-LICENSE.txt',
                '/workspace/app.js':'workspace/app.js','/workspace/data-tools.js':'workspace/data-tools.js', '/workspace/styles.css':'workspace/styles.css',
                '/workspace/pilot-editor.js':'workspace/pilot-editor.js',
                '/login':'login/index.html','/login/':'login/index.html','/login/app.js':'login/app.js',
                '/shared/base.css':'shared/base.css','/shared/core.js':'shared/core.js',
                '/shared/preferences.js':'shared/preferences.js','/shared/preferences.css':'shared/preferences.css',
                '/shared/session.js':'shared/session.js','/shared/spatial.js':'shared/spatial.js',
                '/shared/replay.js':'shared/replay.js','/shared/quality.js':'shared/quality.js','/collection-tools.js':'collection-tools.js',
                '/visual-capture.js':'visual-capture.js','/instruction-workflow.js':'instruction-workflow.js',
                '/site-collection.js':'site-collection.js','/selection.js':'selection.js','/capture-quality.js':'capture-quality.js',
                '/evaluation/tools.js':'evaluation/tools.js','/evaluation/distributions.js':'evaluation/distributions.js'}
            static['/bench/scenes.js']='bench/scenes.js'
            static['/bench/three_scenes.jpg']='bench/three_scenes.jpg'
            static['/bench/zoo_field_views.jpg']='bench/zoo_field_views.jpg'
            for key in PREVIEW_SCENES:
                static[f'/bench/{key}.jpg']=f'bench/{key}.jpg'
            if method=='GET' and path in static:
                return self.file(DATA/'frontend'/static[path])
            if method=='GET' and path=='/api/evaluation/capabilities':
                return self.json(self.app.evaluation.capabilities())
            if method=='GET' and path=='/api/evaluation/batches':
                return self.json(self.app.evaluation.store.list())
            if method=='POST' and path=='/api/evaluation/batches':
                result=self.app.evaluation.store.freeze(self.body(limit=1048576))
                self.app.portal.audit(actor,'evaluation.freeze',result['id'])
                return self.json(result,201)
            if method=='POST' and path=='/api/evaluation/start':
                result=self.app.start_evaluation(self.body())
                self.app.portal.audit(actor,'evaluation.start',result.get('suite_id',''),{'batch_id':result.get('batch_id')})
                return self.json(result,202)
            if method=='POST' and path=='/api/evaluation/stop':
                self.body()
                self.app.evaluation.cancel.set()
                self.app.portal.audit(actor,'evaluation.stop')
                return self.json({'status':'stopping'},202)
            if len(parts)==5 and parts[:3]==['api','evaluation','attempts'] and method=='GET':
                return self.json(self.app.evaluation.store.detail(parts[3],parts[4]))
            if len(parts)>=6 and parts[:3]==['api','evaluation','artifacts'] and method=='GET':
                return self.file(self.app.evaluation.store.artifact(parts[3],parts[4],parts[5:]))
            if method=='GET' and path in ('/evaluation/app.js','/evaluation/styles.css'):
                return self.file(DATA/'frontend'/'evaluation'/parts[-1])
            if method=='GET' and path=='/api/health':
                return self.json(self.app.health())
            if method=='GET' and path=='/api/sites':
                return self.json({'items':self.app.site_campaigns.list()})
            if len(parts)==3 and parts[:2]==['api','sites'] and method=='GET':
                result=self.app.site_campaigns.view(parts[2])
                result['remote_jobs']=self.app.remote.list_for_site(parts[2])
                return self.json(result)
            if len(parts)==4 and parts[:2]==['api','sites'] and parts[3]=='start' and method=='POST':
                return self.json(self.app.site_campaigns.start(parts[2],self.body(),actor),202)
            if len(parts)==4 and parts[:2]==['api','sites'] and parts[3]=='remote' and method=='POST':
                body=self.body()
                if set(body)-{'site_ref'}:
                    raise ValueError('服务器渲染请求只接受 site_ref')
                ref=body.get('site_ref')
                site=self.app.site_campaigns.sites.load(ref)
                if site['id']!=parts[2]:
                    raise ValueError('点位组版本不匹配')
                view=self.app.site_campaigns.view(parts[2])
                plan=view['plan']
                if plan is None:
                    raise Conflict('该场景尚未接入点位组服务器渲染')
                lock_path=Path(__file__).resolve().parents[3]/'scenes.lock.json'
                scene_lock={}
                if lock_path.is_file():
                    scene_lock=json.loads(lock_path.read_text(encoding='utf-8'))
                result=self.app.remote.enqueue(site,plan,actor['username'],scene_lock=scene_lock)
                self.app.portal.audit(actor,'remote.enqueue',result['job_id'],{'site_ref':ref,'case_count':len(plan['specs'])})
                return self.json(result,202)
            if method=='GET' and path=='/api/remote/jobs':
                self.app.remote.tick()
                return self.json(self.app.remote.view())
            if len(parts)==4 and parts[:3]==['api','remote','jobs'] and method=='GET':
                return self.json(self.app.remote.view_one(parts[3]))
            if (len(parts) == 4 and parts[:2] == ['api', 'selection-sessions']
                    and (method, parts[3]) in {('GET', 'frame'), ('POST', 'input')}
                    and os.environ.get('SWARM_FLOW_PICKER_PLUGIN')):
                from picker_display import interact, wait_for_input
                event = self.body(1024) if method == 'POST' else None
                with self.app.lock:
                    if self.app.selection_active != parts[2] or not self.app.scenes.process:
                        raise Conflict('当前选点会话已结束')
                    if self.app.selections.get(parts[2])['status'] not in ('selecting', 'ready'):
                        raise Conflict('请等待 UE 选点就绪')
                    directory = self.app.selections.directory(parts[2])
                    if event is not None:
                        interact(directory, event)
                if event is None:
                    return self.send_bytes(interact(directory, None), 'image/jpeg')
                wait_for_input(directory)
                return self.json({'ok': True})
            if method=='POST' and path=='/api/selection-sessions':
                result=self.app.start_selection(self.body(), actor['username'])
                self.app.portal.audit(actor,'selection.start',result['id'])
                return self.json(result,202)
            if len(parts)==3 and parts[:2]==['api','selection-sessions'] and method=='GET':
                return self.json(self.app.selection_status(parts[2]))
            if len(parts)==4 and parts[:2]==['api','selection-sessions'] and method=='POST':
                body=self.body()
                if parts[3]=='commit':
                    result=self.app.commit_selection(parts[2],body)
                elif parts[3]=='save':
                    result=self.app.save_selection(parts[2],body)
                elif parts[3]=='preview':
                    result=self.app.preview_selection(parts[2],body)
                elif parts[3]=='landmark-name':
                    result=self.app.set_site_landmark_name(parts[2],body)
                elif parts[3]=='cancel':
                    result=self.app.cancel_selection(parts[2])
                else:
                    raise KeyError('未知选点操作')
                self.app.portal.audit(actor,'selection.'+parts[3],parts[2])
                return self.json(result,202 if parts[3]=='landmark-name' else 200)
            if method=='GET' and path=='/api/selections':
                return self.json({'items':self.app.selections.list_saved()})
            if method=='POST' and len(parts)==3 and parts[:2]==['api','selection-queue']:
                body=self.body()
                with self.app.lock:
                    queue=self.app.selection_queue.edit(parts[2],body,actor['username'])
                self.app.portal.audit(actor,'selection_queue.'+parts[2],body.get('id',''),
                                     {'selection_ref':body.get('selection_ref')})
                return self.json(queue)
            if len(parts)==3 and parts[:2]==['api','selections'] and method=='GET':
                result=self.app.selections.saved(parts[2])
                if 'revision' in query or 'sha256' in query:
                    reference={'id':parts[2], 'revision':int(query.get('revision',['0'])[0]),
                               'sha256':query.get('sha256',[''])[0]}
                    self.app.selections.load_snapshot(reference)
                return self.json(result)
            if method=='GET' and len(parts)==4 and parts[:2]==['api','field-preview']:
                with self.app.lock:
                    preview=self.app.field_preview
                    if not preview or preview[0]!=parts[2] or preview[1] is not self.app.scenes.process:
                        raise KeyError('预览已结束')
                    frame=preview[2][parts[3]]
                return self.send_bytes(frame,'image/jpeg')
            if method=='GET' and path=='/api/scenes':
                return self.json([scene_entry(s) for s in SCENES.values()])
            if method=='GET' and path=='/api/collections':
                return self.json(self.app.store.list())
            if method=='GET' and path=='/api/swarm-expert':
                return self.json(self.app.swarm.status())
            if method=='GET' and path=='/api/swarm-expert/episodes':
                return self.json(self.app.swarm.episodes())
            if method=='POST' and path=='/api/swarm-expert/start':
                result=self.app.start_swarm(self.body())
                self.app.portal.audit(actor,'expert.start',result.get('id',''))
                return self.json(result,202)
            if method=='POST' and path=='/api/swarm-expert/stop':
                self.body()
                result=self.app.stop_swarm()
                self.app.portal.audit(actor,'expert.stop')
                return self.json(result,202)
            if method=='POST' and path=='/api/scene/stop':
                body=self.body()
                result=self.app.stop_scene_load(body.get('preview_id'))
                self.app.portal.audit(actor,'scene.stop')
                return self.json(result,202)
            if method=='POST' and path=='/api/plan':
                return self.json(self.app.compile(self.body()))
            if method=='POST' and path in ('/api/collections','/api/scene/start'):
                result=self.app.submit(self.body(),scene_only=path.endswith('/start'),provenance={'kind':'console' if self.headers.get('Origin') else 'external_api','actor':actor['username']})
                self.app.portal.audit(actor,'scene.start' if path.endswith('/start') else 'collection.start',result.get('id') or '')
                return self.json(result,202)
            if len(parts)==4 and parts[:2]==['api','collections'] and parts[3]=='stop' and method=='POST':
                self.body()
                result=self.app.stop(parts[2])
                self.app.portal.audit(actor,'collection.stop',parts[2])
                return self.json(result,202)
            if len(parts)==4 and parts[:2]==['api','staged'] and parts[3]=='approve' and method=='POST':
                b=self.body()
                if b.get('reviewer_decision')!='pass' or b.get('retain_raw_frames') is not False:
                    raise InputError('审批必须明确 pass 且 retain_raw_frames=false')
                return self.json(self.app.portal.decide(parts[2],b,actor,approve=True))
            if len(parts)==3 and parts[:2]==['api','staged'] and method=='DELETE':
                b=self.body() if self.headers.get('Content-Length') else {}
                return self.json(self.app.portal.decide(parts[2],b,actor,approve=False))
            if len(parts)==4 and parts[:2]==['api','live'] and method=='GET':
                ident,name=parts[2:]
                if ident!=self.app.active_id:
                    raise KeyError('非当前采集任务')
                with self.app.lock:
                    data,metrics,etag=self.app.latest[name]
                headers = {'ETag':etag,'X-Native-Width':str(metrics['width']),'X-Native-Height':str(metrics['height']),
                           'X-Simulation-FPS':str(metrics['source_simulation_fps']),
                           'X-Wall-Capture-FPS':str(metrics.get('wall_capture_fps',0)),
                           'X-Frame-Sequence':str(metrics.get('frames',0)),
                           'X-Frame-Age-MS':str(max(0,time.monotonic()-metrics['captured_monotonic_s'])*1000)}
                if self.headers.get('If-None-Match')==etag:
                    return self.send_bytes(b'',status=304,headers=headers)
                return self.send_bytes(data,metrics.get('preview_content_type','image/png'),headers=headers)
            if len(parts)>=4 and parts[:2]==['api','swarm-expert'] and parts[2]=='artifacts' and method=='GET':
                return self.file(self.app.swarm.artifact(parts[3],parts[4:]))
            if len(parts)>=4 and parts[:2]==['api','artifacts'] and method=='GET':
                with self.app.store.lock:
                    directory,manifest=self.app.store.get(parts[2])
                    if manifest['status'] in ACTIVE:
                        raise Conflict('视频仍在封装，完成后可回放')
                    target=(directory/Path(*parts[3:])).resolve()
                    if not target.is_relative_to(directory.resolve()) or target.is_symlink():
                        raise PermissionError('路径越界')
                    if target.suffix not in ('.mp4','.json','.csv','.jsonl'):
                        raise PermissionError('不允许访问此类文件')
                return self.file(target)
            if method=='GET' and path in ('/app.js','/styles.css','/colab-uavs-logo.png'):
                return self.file(DATA/'frontend'/path.lstrip('/'))
            raise KeyError('未知接口')
        except (BrokenPipeError,ConnectionResetError):
            pass
        except LoginRequired as e:
            self.close_connection=True
            self.json({'error':str(e),'login_required':True},401)
        except PermissionError as e:
            self.close_connection=True
            self.json({'error':str(e)},403)
        except (InputError,ValueError,TypeError,automation.BatchError) as e:
            self.close_connection=True
            self.json({'error':str(e)},400)
        except (Conflict,EvaluationConflict) as e:
            self.close_connection=True
            self.json({'error':str(e)},409)
        except (KeyError,FileNotFoundError) as e:
            self.close_connection=True
            self.json({'error':str(e)},404)
        except Exception as e:
            self.close_connection=True
            traceback.print_exc()
            self.json({'error':str(e)},500)

    def file(self,path,headers=None):
        if not path.is_file():
            raise FileNotFoundError('文件不存在')
        size=path.stat().st_size
        start,end=0,size-1
        status=200
        value=self.headers.get('Range')
        if value:
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',value)
            if not match or not any(match.groups()):
                return self.send_bytes(b'',status=416,headers={'Content-Range':f'bytes */{size}'})
            a,b=match.groups()
            if not a:
                start=max(0,size-int(b))
            else:
                start=int(a)
                end=min(size-1,int(b)) if b else size-1
            if start>end or start>=size:
                return self.send_bytes(b'',status=416,headers={'Content-Range':f'bytes */{size}'})
            # Bound each range response so paused HTML videos cannot occupy
            # every per-origin browser connection and starve control/health APIs.
            end=min(end,start+2*1024*1024-1)
            status=206
        self.send_response(status)
        self.send_header('Content-Type',mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Content-Length',str(max(0,end-start+1)))
        self.send_header('Accept-Ranges','bytes')
        for key,value in (headers or {}).items():
            self.send_header(key,value)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','private, no-cache')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Referrer-Policy','same-origin')
        if status==206:
            self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        if self.command=='HEAD':
            return
        with path.open('rb') as f:
            f.seek(start)
            remaining=end-start+1
            while remaining>0:
                chunk=f.read(min(remaining,1024*1024))
                if not chunk: break
                self.wfile.write(chunk)
                remaining-=len(chunk)

class Server(ThreadingHTTPServer):
    daemon_threads=True
    request_queue_size=64

    def service_actions(self):
        # Native UE buttons must keep working when the browser is disconnected.
        # serve_forever invokes this every poll interval; worker launch stays
        # serialized with HTTP actions under the existing application lock.
        app = self.app
        # Uploads and status reads run in daemon threads and are independent of
        # whether a browser currently has an active selection session.
        app.remote.tick()
        with app.lock:
            try:
                app.selection_queue.tick()
            except OSError as exc:
                app.selection_queue.operator=None
                app.selection_queue.note=f'队列读写失败，已暂停：{exc}'
            ident = app.selection_active
            if ident is None or app.job and app.job.is_alive():
                return
            if app.consume_selection_save_exit(ident):
                return
            try:
                result = app.selections.read_result(ident)
                if result.get('mode')!='site_auto' and result['state'] == 'ready':
                    app.selection_previews.status(ident,result['revision'],consume_trigger=True)
            except (OSError,ValueError,KeyError):
                pass


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--data-root',type=Path,default=DATA,help='Isolate integration tests from formal dataset')
    parser.add_argument('--evaluation-adapter', help='Trusted local adapter factory module:callable; never supplied over HTTP')
    parser.add_argument('--evaluation-registry',type=Path,help='Trusted local JSON registry; HTTP selects registered IDs only')
    parser.add_argument('--require-auth',action='store_true',help='Require accounts before serving data')
    parser.add_argument('--bootstrap-admin',help='Create the first admin interactively; no passwords on command line')
    parser.add_argument('--secure-cookie',action='store_true',help='Use only behind a trusted HTTPS reverse proxy')
    args=parser.parse_args()
    with dataset_lock(args.data_root):
        if args.bootstrap_admin:
            import getpass
            password=getpass.getpass('New admin password (12+ characters): ')
            if password!=getpass.getpass('Confirm password: '):raise ValueError('密码不一致')
            Accounts(args.data_root).put({'username':args.bootstrap_admin,'password':password},bootstrap=True)
        serve(args)

def serve(args):
    app=App(args.data_root, evaluation_adapter=load_adapter(getattr(args,'evaluation_adapter',None)),require_auth=getattr(args,'require_auth',False),adapter_registry=getattr(args,'evaluation_registry',None))
    server=Server(('127.0.0.1',args.port),Handler)
    server.app=app
    app.portal.batches.port=server.server_port
    server.secure_cookie=getattr(args,'secure_cookie',False)
    server.allowed_hosts={f'127.0.0.1:{args.port}',f'localhost:{args.port}'}
    print(f'REAL collection console: http://127.0.0.1:{args.port}  RPC={41461}  DATA={args.data_root}',flush=True)
    def shutdown(*_):
        app.cancel.set()
        app.selection_previews.cancel()
        app.evaluation.cancel.set()
        app.portal.batches.cancel.set()
        app.portal.exports.cancel.set()
        threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,shutdown)
    signal.signal(signal.SIGINT,shutdown)
    try:
        server.serve_forever()
    finally:
        app.cancel.set()
        app.selection_previews.cancel()
        app.evaluation.cancel.set()
        app.portal.batches.cancel.set()
        app.portal.exports.cancel.set()
        if app.portal.exports.job:
            app.portal.exports.job.join(timeout=90)
        if app.portal.batches.job:
            app.portal.batches.job.join(timeout=90)
        if app.job:
            app.job.join(timeout=90)
        if app.evaluation.job:
            app.evaluation.job.join(timeout=90)
        app.selection_previews.join(timeout=90)
        app.swarm.shutdown()
        app.scenes.stop()
        server.server_close()

if __name__=='__main__':
    main()
