"""Site planning and operator consent on the existing single-owner batch runner."""
from collections import Counter
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
import socket
from english_landmark_instruction import SELECTED_SURFACE
from evaluation import EvaluationConflict
from scene_catalog import SCENES
from site_collection import (RULES, SITE_GATE, TYPE2_SUPPLEMENT, TYPE2_RECOVERY, TYPE2_SUPPLEMENT_MAX, MOTION_SUPPLEMENT, REMAINING, SiteStore,
                             E03_HEIGHT, E03_TEMPLATES, E03_PER_SIDE, E03_LIMIT, e03_preview_hash,
                             coverage_axes, coverage_counts, site_plan, site_ref, supplement_options)

SCOPES = {TYPE2_SUPPLEMENT: ('Type 02 补采',TYPE2_SUPPLEMENT_MAX,'type2_parent'),
          TYPE2_RECOVERY: ('Type 02 失败与预检缺项重采',TYPE2_SUPPLEMENT_MAX,None),
          MOTION_SUPPLEMENT: ('缺项动作补采',None,'motion_parent'),
          REMAINING: ('原清单未提交项',None,None), E03_HEIGHT: ('E03 高度补采',E03_LIMIT,None)}


def archived_pre_descent_refusal(q, case, names):
    """Identify the archived failure, not a QA pass or a retrospective safe-end receipt."""
    from site_m06_clearance import CLEARANCE_M, fresh
    try:
        motion=q['site_motion']; avoid=q['obstacle_avoidance']; land=avoid['safe_landing']; rgb=q['rgb_sampling']
        d=land['candidate_diagnostics'][-1]; n=d['vehicle_name']; center=d['candidates'][40]; reading=center['minimum_observed_envelope_clearance_m']
        stamp=rgb['end_timestamp_ns']; grid=d['evidence']; lidar=d['observed_evidence']; checks=q['checks']
        return (q['pass'] is False and not q.get('mock') and not q.get('synthetic') and q['site_geometry_rejection'] is None and
                q['site_precontrol_status']=='passed' and checks['airborne_initialization_verified'] is True and checks['site_precontrol_corridor_verified'] is True and
                motion['case_id']==case and motion['task_id']=='M06' and motion['samples']==0 and motion['errors']==[] and
                motion['touchdown_verified'] is False and q['final_landing']=={} and checks['execution_completed'] is False and
                rgb['captured_samples']==0 and rgb['control_samples']==1 and stamp==rgb['origin_timestamp_ns'] and
                q['error']==f'AvoidanceError: {n} 原槽位下方无已核准垂直通道，不改降其他位置' and
                avoid['sensor_failures']==0 and not avoid.get('collision_detected') and land['sensor_failures']==0 and
                land['policy']=='physics_swept_fixed_vertical_slots_v1' and land['stage']=='not_started' and
                n in names and land['observed_clearance_m']==CLEARANCE_M and center['physics_label']=='landing_grid_v1:flat' and
                center['rejected_by']==['observed_approach_or_descent_envelope_blocked'] and type(reading) in (int,float) and 0<=reading<CLEARANCE_M and
                fresh(grid['timestamp_ns'],grid['age_s'],stamp,.15) and set(lidar)==names and
                all(v['motion_compensated'] is True and fresh(v['lidar_timestamp_ns'],v['lidar_age_s'],stamp,.5) for v in lidar.values()) and
                any(v['obstacle_points']>0 for v in lidar.values()))
    except (KeyError,TypeError,ValueError,IndexError,OverflowError):
        return False


def retired_legacy_scene(root, where, entry):
    """Separate operator start: bind the retired UE to this archived attempt. Never write a QA receipt."""
    def load(path):return json.loads(path.read_text())
    try:
        config=where/'config'; q=entry['quality']; start=q['rgb_sampling']['end_timestamp_ns']
        initial=load(config/'airborne-initialization-report.json'); window=load(config/'atomic-window.json')
        names={v['vehicle_name'] for v in entry['request']['spawn_positions_ned_m']}; fleet=initial['observations'][-1]['vehicles']
        if not (load(where/'quality_report.json')==q and initial['episode_id']==entry['id'] and initial['pass'] is True and
                initial['atomic_start_timestamp_ns']==initial['initial_state_verified_timestamp_ns']==window['atomic_start_timestamp_ns']==start and
                initial['execution_error']==q['error'] and set(fleet)==names and all(v['stable'] is True for v in fleet.values()) and
                window['completed'] is False and window['atomic_end_timestamp_ns'] is None and (where/'actions.jsonl').stat().st_size==0 and
                [e['name'] for e in load(where/'events.json')]==['airborne_initial_state_verified','atomic_start','phase_started','error']):
            return False
        capture=load(config/'capture-streaming-report.json'); evidence=Path(capture['evidence']).resolve(); folder=evidence.parent
        if not (folder.parent==(root/'system/console/runtime').resolve() and evidence.name=='capture-streaming-response.json' and
                Path(capture['request']).resolve()==folder/'capture-streaming-request.json' and re.fullmatch(r'[0-9a-f]{32}',capture['nonce']) and
                capture['nonce']==load(evidence)['nonce']==load(folder/'capture-streaming-request.json')['nonce']):return False
        pids=set(); exit_time=None
        with (folder/'ue.log').open(errors='replace') as log:
            for line in log:
                if m:=re.search(r"LogInit:  - this process' id \(pid\) is (\d+),",line):pids.add(int(m[1]))
                if m:=re.match(r'\[([\d.:-]+)\].*LogWorld: BeginTearingDown for /Game/Map/Big_City_LVL\s*$',line):
                    exit_time=datetime.strptime(m[1],'%Y.%m.%d-%H.%M.%S:%f').replace(tzinfo=timezone.utc)
        if len(pids)!=1 or min(pids)<=1 or not exit_time or exit_time<datetime.fromisoformat(q['finished_at']):return False
        pid=pids.pop()
        for probe in (os.kill,os.killpg):
            try:probe(pid,0)  # Signal 0 only checks existence; do not stop a scene for this request.
            except ProcessLookupError:continue
            return False
        return True
    except (KeyError,TypeError,ValueError,IndexError,OSError,OverflowError):
        return False


class SiteCampaigns:
    def __init__(self, app):
        self.app = app
        self.sites = SiteStore(app.root)

    def history(self, site, *, scope=None, omit_attempts_from=None):
        from auto_collect import GOOD
        batches = self.app.portal.batches
        seen, counts, own = set(), coverage_counts(), None
        if scope is not None and scope not in SCOPES: raise ValueError('未知补采类型')
        children = {}  # Independent, immutable child per scope; never replace either manifest.
        # A reset retires site snapshots, not the historical batch reports. Missing
        # snapshots alone must not disable deduplication; a restored live site wins.
        live = self.sites.root
        retired = {p.stem for p in (live.parent/'retired').glob('*/sites/SITE_*.json')
                   if p.is_file() and not (live/p.name).exists()}
        for path in sorted(batches.root.glob('BATCH_*.json')):
            batch = json.loads(path.read_text())
            p = batch.get('site_plan')
            if not p or p['size_regime'] != site['options']['size_regime'] or p['site_ref']['id'] in retired:
                continue
            if p['site_ref'] == site_ref(site):
                kind = p.get('scope')
                if kind in SCOPES:
                    if kind in children:
                        raise ValueError(f'同一原批次存在多个{SCOPES[kind][0]}清单，禁止派发')
                    children[kind] = (batch['id'],p.get('parent_batch_id'))
                elif own is not None or 'scope' in p or 'parent_batch_id' in p:
                    raise ValueError('同一点位存在多个清单，禁止自动派发')
                else:
                    own = batch['id']
            state = batches.root/batch['id']/'state.json'
            if not state.is_file():
                continue
            saved = json.loads(state.read_text())
            if saved['mode']!='real':
                continue
            tasks = {r['case_id']:r for r in batch['manifest']['items']}
            for r in saved['items']:
                if r.get('post_attempted') and batch['id']!=omit_attempts_from:
                    seen.add(r['case_id'])
                if r['status']!=GOOD or not r.get('episode_id') or not r.get('post_attempted'):
                    continue
                try:
                    directory, episode = self.app.store.get(r['episode_id'])
                except KeyError:  # An operator may discard a pending sample after the run.
                    continue
                item = tasks[r['case_id']]; spec = item['request']['atomic_spec']
                quality = episode.get('quality') or {}
                if (directory.is_dir() and episode['status'] in ('pending_review','saved') and
                        quality.get('pass') is True and not quality.get('mock') and not quality.get('synthetic') and
                        episode['request'].get('atomic_spec')==spec):
                    for k,key in coverage_axes(item['task_id'],spec).items():
                        counts[k][key]+=1
        if children and (not own or any(parent!=own for _,parent in children.values())):
            raise ValueError('补采与原点位批次不一致，禁止派发')
        if scope is not None:
            own = children[scope][0] if scope in children else None
        return seen, counts, own

    def list(self):
        # Scanning reads no UE results, triggers, or flight endpoints.
        recent = sorted(self.sites.root.glob('SITE_*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        return [{'site_ref':site_ref(s),'scene_id':s['scene_id'],
                 'site_batch_supported':SCENES[s['scene_id']]['site_batch_supported'],
                 'center_world_ned_m':s['center_world_ned_m'],
                 'heading_degrees':s['heading_degrees'],'target':s['target']['hit_record']['actor_name'],
                 'landmark_name':s['target'].get('name_en', SELECTED_SURFACE),
                 'options':s['options']} for s in (self.sites.read(p.stem) for p in recent)]

    def overlap_reason(self, batch_id, seen):
        data, directory, _ = self.app.portal.batches.record(batch_id)
        state_file = directory/'state.json'
        attempted = {r['case_id'] for r in json.loads(state_file.read_text())['items'] if r.get('post_attempted')} if state_file.exists() else set()
        other = seen - attempted
        if any(s['case_id'] in other for s in data['manifest']['items']):
            return '冻结清单中尚未开始的项已在其他点位提交；为避免重复，不能续跑整组'
        return None

    def _frozen_view(self, own, seen):
        batch = self.app.portal.batches.detail(own)
        blocked = self.overlap_reason(own,seen)
        return {'plan':batch['site_plan'],'batch_id':own,'summary':batch['summary'],
                'running':batch['running'],'resumable':batch['resumable'] and not blocked,
                'resume_block_reason':blocked,'runtime_error':batch.get('runtime_error')}

    def view(self, ident):
        with self.app.lock:
            site = self.sites.read(ident)
            if not SCENES[site['scene_id']]['site_batch_supported']:
                return {'scene_id':site['scene_id'], 'site':site, 'plan':None, 'batch_id':None, 'summary':None}
            seen,counts,own = self.history(site)
            if own:
                return self._frozen_view(own,seen)
            return {'plan':site_plan(site, **site['options'],seen=seen,coverage=counts), 'batch_id':None,'summary':None}

    def _remaining_plan(self, parent, source, manifest, rows, original_hash, seen, *, paused=False):
        from auto_collect import GOOD, ID_RE, TERMINAL, checked_quality, checked_qa_failure, digest, pilot_item
        items=manifest['items']; todo=[]; refused=False
        for row,item in zip(rows,items):
            if row['status']=='not_started':
                if (row.get('post_attempted') not in (None,False) or row.get('episode_id') is not None or row.get('submitted_at') or
                        row.get('requires_manual_scene_check') or row.get('server_status') or row['case_id'] in seen):
                    raise EvaluationConflict('未开始项已有提交、归属不明或与其他批次重叠')
                todo.append(item);continue
            if (todo or refused or row.get('post_attempted') is not True or not ID_RE.fullmatch(row.get('episode_id') or '') or
                    row.get('server_status') not in TERMINAL or row.get('stop_requested') or row.get('requires_manual_scene_check')):
                raise EvaluationConflict('原批次存在非终态、未知提交或未解决的停止请求')
            where,current=self.app.store.get(row['episode_id']); saved=json.loads((self.app.portal.batches.root/parent/'episodes'/(item['case_id']+'.json')).read_text())
            prov=current.get('provenance',{}); req=current['request']; q=current.get('quality')
            if (current['status'] not in TERMINAL or current['id']!=row['episode_id'] or saved.get('id')!=current['id'] or
                    saved.get('status') not in TERMINAL or saved.get('provenance')!=prov or not where.is_dir() or not isinstance(q,dict) or
                    prov.get('id')!=parent or prov.get('live_route_gate')!=SITE_GATE or prov.get('site_ref')!=source['site_ref'] or
                    prov.get('compiled_plan_sha256')!=item['compiled_plan_sha256'] or row.get('quality')!=q or saved.get('quality')!=q or
                    req!=row.get('request') or req!=saved.get('request') or digest(req)!=row.get('normalized_request_sha256') or
                    req.get('atomic_spec')!=item['request']['atomic_spec']):
                raise EvaluationConflict('原样本、质检归档或点位归属不一致')
            archived = None
            if paused and source['rule_version']=='site-atomic-pilot-v4' and q.get('collector_version')==73:
                archived = 73
            if row['status']==GOOD and checked_quality(current,req,archived_collector=archived)[0]:continue
            if row['status']=='auto_qa_failed' and checked_qa_failure(
                    dict(current,submitted_at=row.get('submitted_at')),req,archived_collector=archived)[0]:continue
            if (not paused and row['status']=='invalid_quality_evidence' and item['task_id']=='M06' and
                    archived_pre_descent_refusal(q,item['case_id'],{r['vehicle_name'] for r in req['spawn_positions_ned_m']}) and
                    retired_legacy_scene(self.app.root,where,current)):
                refused=True;continue
            raise EvaluationConflict('原任务没有可核对的终态，禁止派发剩余项')
        if not todo or not (paused or refused):
            raise EvaluationConflict('无可单独提交的剩余项')
        compiled=[]
        for old in todo:
            item=pilot_item(old['request']['atomic_spec'],self.sites.load)
            changes={k for k in old.keys() | item.keys() if old.get(k)!=item.get(k)}
            if changes and not (paused and old['collection_type']=='type2' and changes <= {'compiled_plan_sha256','phase_count'}):
                raise EvaluationConflict('新版编译与原冻结任务不同')
            compiled.append(item)
        kinds=Counter(i['collection_type'] for i in compiled); skills=dict(Counter(i['task_id'] for i in compiled))
        return dict(source,scope=REMAINING,parent_batch_id=parent,parent_manifest_sha256=original_hash,limit=None,
                    rule_version=RULES if paused else source['rule_version'],
                    preview_sha256=digest([REMAINING,parent,original_hash,compiled]),specs=[i['request']['atomic_spec'] for i in compiled],
                    type_counts={k:kinds[k] for k in ('type1','type2','type3')},eligible=skills,theoretical=skills,
                    skipped=[],unavailable_counts={},budget_deferred=0,coverage_basis='frozen_parent_never_attempted_only')

    def _e03_plan(self, parent, limit):
        """Only the previously height-rejected cases from a completed site's new budgeted preview."""
        from auto_collect import GOOD, ID_RE, TERMINAL, digest, pilot_item, site_consent_fields, validate_site_grant
        supplement_options(parent,E03_LIMIT if limit is None else limit,E03_HEIGHT)
        batches=self.app.portal.batches

        def frozen(ident):
            data,directory,path=batches.record(ident); source=data.get('site_plan'); sp=directory/'state.json'; mp=directory/'manifest.json'
            if not (path and data.get('managed') and source and data['id']==ident and sp.is_file() and mp.is_file()):
                raise EvaluationConflict('缺少受管点位批次或冻结归档')
            state=json.loads(sp.read_text()); manifest=data['manifest']; rows=state['items']; grant=state.get('safety_review') or {}
            if not (state['mode']=='real' and manifest==json.loads(mp.read_text()) and state['batch_id']==manifest['batch_id'] and
                    state['manifest_sha256']==digest(manifest) and grant==data.get('last_simulation_authorization') and grant.get('id')==ident and
                    grant.get('site_ref')==source['site_ref'] and site_consent_fields(source)==manifest.get('site_consent') and
                    source['specs']==[r['request']['atomic_spec'] for r in manifest['items']] and
                    [r['case_id'] for r in rows]==[i['case_id'] for i in manifest['items']]):
                raise EvaluationConflict('原批次的点位、授权或归档不一致')
            validate_site_grant(grant,manifest)
            return source,state

        source,original=frozen(parent)
        if 'scope' in source:raise ValueError('E03 补采必须引用原始点位批次')
        completed=parent; end=original
        if original['status']=='halted':
            # Only the already authorized, verified full tail can account for a stopped parent.
            previous,completed,_=self._supplement_plan(parent,None,REMAINING)
            if not completed:raise EvaluationConflict('原组的剩余项尚未执行完毕')
            completed_plan,end=frozen(completed)
            if completed_plan!=previous:raise EvaluationConflict('已完成组不匹配原清单余项')
        rows=end['items']
        if not (end['status']=='completed_pending_review' and rows and not end.get('stop_reason') and
                len({r.get('episode_id') for r in rows})==len(rows) and all(r.get('post_attempted') is True and
                    ID_RE.fullmatch(r.get('episode_id') or '') and r.get('server_status') in TERMINAL and
                    r['status'] in (GOOD,'auto_qa_failed') and not r.get('stop_requested') and not r.get('requires_manual_scene_check') for r in rows)):
            raise EvaluationConflict('需已完成且提交结果明确的原组，不能在运行或中断后插入 E03')
        site=self.sites.load(source['site_ref']); seen,_,child=self.history(site,scope=E03_HEIGHT)
        from site_landmark import body_bounds
        bounds,_=body_bounds(site['target'])
        if bounds['min_world_ned_m'][2]<=site['center_world_ned_m'][2]<=bounds['max_world_ned_m'][2]:
            raise EvaluationConflict('原点位不需要 E03 高度调整')
        old_reason='E03 需全队从目标前方起步，且飞行高度位于目标实例的垂直范围内'
        skipped={r['case_id']:r['spec'] for r in source['skipped'] if r['task_id']=='E03' and r['reason']==old_reason}
        candidates=site_plan(site,**site['options']); chosen=[]; counts=Counter()
        for spec in candidates['specs']:
            t=spec['template_id']
            if t in E03_TEMPLATES and skipped.get(spec['case_id'])==spec and counts[t]<E03_PER_SIDE:
                chosen.append(spec);counts[t]+=1
        chosen_ids={s['case_id'] for s in chosen}
        if len(chosen)!=E03_LIMIT or len(chosen_ids)!=E03_LIMIT or not chosen_ids.isdisjoint(r['case_id'] for r in original['items']):
            raise EvaluationConflict('原预算预览内没有可确认的左右各三条高度补采组合')
        if not child and any(s['case_id'] in seen for s in chosen):
            raise EvaluationConflict('已有候选存在提交记录，不重发也不静默替换')
        items=[pilot_item(s,self.sites.load) for s in chosen]; psha=original['manifest_sha256']; esha=end['manifest_sha256']
        plan=dict(candidates,scope=E03_HEIGHT,parent_batch_id=parent,parent_manifest_sha256=psha,completed_batch_id=completed,
                  completed_manifest_sha256=esha,limit=E03_LIMIT,specs=chosen,preview_sha256=e03_preview_hash(parent,psha,completed,esha,items),
                  type_counts={'type1':0,'type2':E03_LIMIT,'type3':0},eligible={'E03':E03_LIMIT},theoretical={'E03':E03_LIMIT},
                  skipped=[],unavailable_counts={},budget_deferred=0,coverage_basis='original_height_rejections_in_new_budgeted_preview')
        if child and batches.record(child)[0]['site_plan']!=plan:raise EvaluationConflict('E03 冻结清单与本次证据不符')
        return plan,child,seen

    def _recovery_plan(self, data, directory, state, site, other_attempts, limit):
        """One explicitly approved rerun per original failure, or never-submitted original preflight skip."""
        from auto_collect import GOOD, ID_RE, checked_qa_failure, digest, pilot_item, validate_site_grant
        parent=data['id']; source=data['site_plan']; manifest=data['manifest']; rows=state['items']
        grant=state['safety_review']; original=state['manifest_sha256']
        if (state.get('stop_reason') or grant!=data.get('last_simulation_authorization') or
                json.loads((directory/'manifest.json').read_text())!=manifest or
                source['preview_sha256']!=grant.get('preview_sha256') or source['specs']!=[i['request']['atomic_spec'] for i in manifest['items']] or
                len({r['episode_id'] for r in rows})!=len(rows) or any(not ID_RE.fullmatch(r['episode_id']) or
                  r.get('server_status') not in ('pending_review','saved') or r.get('stop_requested') or
                  r.get('requires_manual_scene_check') for r in rows)):
            raise EvaluationConflict('原组未安全结束或冻结记录不一致，禁止重发')
        validate_site_grant(grant,manifest)
        fresh=site_plan(site,size_regime=site['options']['size_regime'])
        usable={s['case_id']:s for s in fresh['specs']}
        rejected={r['case_id']:r['reason'] for r in fresh['skipped']}
        chosen=[]; links=[]; blocked=[]; used=set()
        def consider(spec, detail):
            case=spec['case_id']
            if case in used: raise EvaluationConflict('重复的重采来源')
            used.add(case)
            if case in other_attempts: why='其他批次已有提交，不重复'
            elif usable.get(case)!=spec: why=rejected.get(case,'当前点位计划无法验证原组合')
            else:
                chosen.append(spec);links.append(dict(case_id=case,**detail));return
            blocked.append(dict(case_id=case,task_id=spec['template_id'].split('-')[1],spec=spec,reason=why))
        for item in source['skipped']:
            if item['task_id'] in ('E01','E02','E03'):
                if item['case_id']!=item['spec']['case_id'] or item['case_id'] in {r['case_id'] for r in rows}:
                    raise EvaluationConflict('原预检清单与实际提交重叠或不一致')
                if item['reason']=='同初态同任务已提交或结果未确认': continue
                consider(item['spec'],dict(kind='preflight_skip',original_reason=item['reason']))
        for item,r in zip(manifest['items'],rows):
            if item['collection_type']!='type2' or r['status']==GOOD: continue
            spec=item['request']['atomic_spec']; ep=r['episode_id']
            try: path,m=self.app.store.get(ep)
            except KeyError:
                blocked.append(dict(case_id=r['case_id'],task_id=item['task_id'],spec=spec,reason='原证据已不在复核库，不恢复已丢弃项'));continue
            if m['status'] in ('saved','reviewed_only'):
                blocked.append(dict(case_id=r['case_id'],task_id=item['task_id'],spec=spec,reason='已有人工决定，不重采'));continue
            if (m['status']!='pending_review' or m['request']!=r['request'] or m['request']['atomic_spec']!=spec
                    or m['quality']!=r['quality'] or json.loads((path/'quality_report.json').read_text())!=m['quality']
                    or not checked_qa_failure(r,r['request'])[0]):
                raise EvaluationConflict('原失败样本缺少一致的终态证据：'+ep)
            consider(spec,dict(kind='failed_episode',episode_id=ep,quality_sha256=digest(m['quality']),
                               original_reason=m['quality'].get('error') or '自动 QA 未通过'))
        budget=limit if limit is not None else TYPE2_SUPPLEMENT_MAX
        supplement_options(parent,budget,TYPE2_RECOVERY)
        if len(chosen)>budget:raise EvaluationConflict('重采数超过本次授权上限，不静默截断')
        items=[pilot_item(s,self.sites.load) for s in chosen]; h=digest(links)
        return dict(fresh,scope=TYPE2_RECOVERY,parent_batch_id=parent,parent_manifest_sha256=original,limit=budget,
                    retry_sources=links,retry_sources_sha256=h,specs=chosen,skipped=blocked,unavailable_counts={},
                    eligible=dict(Counter(i['task_id'] for i in items)),budget_deferred=0,
                    type_counts={'type1':0,'type2':len(items),'type3':0},
                    coverage_basis='original_retained_failures_and_newly_valid_preflight_skips',
                    preview_sha256=digest([TYPE2_RECOVERY,parent,original,h,items]))

    def _supplement_plan(self, parent, limit, scope):
        if scope==E03_HEIGHT:return self._e03_plan(parent,limit)
        from auto_collect import GOOD, PAUSE_AT_BOUNDARY, digest, validate_site_grant
        batches = self.app.portal.batches
        data, directory, path = batches.record(parent)
        source = data.get('site_plan')
        if not path or not data.get('managed') or not source or 'scope' in source or data['id']!=parent:
            raise ValueError('补采必须引用原受管点位批次，不能从补采批次再派生')
        state_path = directory/'state.json'
        state = json.loads(state_path.read_text()) if state_path.is_file() else {}
        grant = state.get('safety_review') or {}
        manifest = data['manifest']
        rows = state.get('items',[])
        remaining=scope==REMAINING
        paused=remaining and state.get('status')=='interrupted' and state.get('stop_reason')==PAUSE_AT_BOUNDARY
        if (state.get('mode')!='real' or not (paused or state.get('status')==('halted' if remaining else 'completed_pending_review')) or
                state.get('batch_id')!=manifest['batch_id'] or state.get('manifest_sha256')!=digest(manifest) or
                grant.get('mode')!=SITE_GATE or grant.get('confirmed') is not True or grant.get('id')!=parent or
                grant.get('site_ref')!=source['site_ref'] or grant.get('manifest_sha256')!=state.get('manifest_sha256') or
                not rows or [r['case_id'] for r in rows]!=[r['case_id'] for r in manifest['items']] or
                not remaining and not all(r.get('post_attempted') is True and r.get('episode_id') and
                        r['status'] in (GOOD,'auto_qa_failed') for r in rows)):
            raise EvaluationConflict('原批次状态、点位授权或提交归属不满足本专项条件')
        if remaining:
            supplement_options(parent,limit,scope)
            if (source['specs']!=[i['request']['atomic_spec'] for i in manifest['items']] or
                    grant.get('preview_sha256')!=source['preview_sha256'] or state.get('qa_failure_policy')!='continue' or
                    len(set(i['case_id'] for i in rows))!=len(rows)):
                raise EvaluationConflict('原点位清单与批次归属不符')
            if paused:
                frozen=directory/'manifest.json'
                if not frozen.is_file() or manifest!=json.loads(frozen.read_text()) or grant!=data.get('last_simulation_authorization'):
                    raise EvaluationConflict('原暂停批次的清单或运行授权不一致')
                validate_site_grant(grant,manifest)
        site = self.sites.load(source['site_ref'])
        seen,counts,child = self.history(site,scope=scope,omit_attempts_from=parent if scope==TYPE2_RECOVERY else None)
        label,default_limit,parent_key = SCOPES[scope]
        if child:
            plan = batches.record(child)[0]['site_plan']
            if remaining and self._remaining_plan(parent,source,manifest,rows,state['manifest_sha256'],set(),paused=paused)!=plan:
                raise EvaluationConflict('原清单或未开始项已变化，不能按旧预览派发')
            if limit is not None and supplement_options(parent,limit,scope)['limit']!=plan['limit']:
                raise EvaluationConflict(f'该原批次的{label}已冻结，不能更换预算或再建一批')
        elif scope==TYPE2_RECOVERY:
            plan=self._recovery_plan(data, directory, state, site, seen, limit)
        elif remaining:
            plan=self._remaining_plan(parent,source,manifest,rows,state['manifest_sha256'],seen,paused=paused)
        else:
            plan = site_plan(site,size_regime=site['options']['size_regime'],**{parent_key:parent},
                             limit=default_limit if limit is None else limit,seen=seen,coverage=counts)
        return plan,child,seen

    def type2_supplement(self, parent, limit=None):
        return self.supplement(parent,TYPE2_SUPPLEMENT,limit)

    def supplement(self, parent, scope, limit=None):
        with self.app.lock:
            plan,child,seen = self._supplement_plan(parent,limit,scope)
            return self._frozen_view(child,seen) if child else {'plan':plan,'batch_id':None,'summary':None}

    def start_type2_supplement(self, parent, body, actor):
        return self.start_supplement(parent,TYPE2_SUPPLEMENT,body,actor)

    def start_supplement(self, parent, scope, body, actor):
        with self.app.lock:
            if (not isinstance(body,dict) or body.get('safety_confirmed') is not True or
                    'limit' not in body or type(body.get('resume',False)) is not bool or
                    set(body)-{'safety_confirmed','site_ref','limit','preview_sha256','resume'}):
                raise ValueError('必须确认原点位、补采上限和本次补采预览')
            supplement_options(parent,body['limit'],scope)
            plan,child,seen = self._supplement_plan(parent,body['limit'],scope)
            if (body['limit'] != plan['limit'] or body.get('site_ref') != plan['site_ref'] or
                    body.get('preview_sha256') != plan['preview_sha256']):
                raise EvaluationConflict('原点位或补采清单不匹配，请刷新再确认；未派发')
            if child and body.get('resume') is not True:
                batch = self.app.portal.batches.detail(child)  # A receipt, never an implicit retry.
                return {'id':child,'status':batch['summary']['status'],'running':batch['running'],'already_exists':True}
            if not child and body.get('resume') is True:
                raise ValueError('尚无补采批次可续跑')
            self._require_available()
            if scope in (REMAINING,E03_HEIGHT):
                scenes=self.app.scenes
                if (self.app.active_id is not None or scenes.status()['status']!='stopped' or scenes.process is not None or
                        scenes.signature is not None or any(i['phase'] in ('queued','dispatching','submitted') for i in self.app.selection_queue.items)):
                    raise EvaluationConflict('剩余项需要独立的空闲仿真环境，旧场景或队列仍在使用')
                with socket.socket() as sock:
                    sock.settimeout(1)
                    if sock.connect_ex(('127.0.0.1',scenes.port))!=errno.ECONNREFUSED:
                        raise EvaluationConflict('旧仿真 RPC 端口未确认释放，未派发')
            return self._launch(SCOPES[scope][0]+' · '+parent,body,actor,plan,child,seen)

    def _require_available(self):
        app = self.app
        if not app.site_backend_current():
            raise EvaluationConflict('采集服务源码已变化，请先重启；未执行点位组')
        if (app.selection_queue.operator is not None or app.portal.batches.busy() or app.busy() or
                app.swarm.busy() or app.evaluation.busy()):
            raise EvaluationConflict('已有队列或作业，不抢占')

    def _launch(self, name, body, actor, plan, own, seen):
        batches = self.app.portal.batches
        if not own:
            if not plan['specs']:
                raise ValueError('没有尚未提交的可用组合；未启动采集')
            own = batches.create({'name':name,'pilot_specs':plan['specs']},actor,site_plan=plan)['id']
        blocked = self.overlap_reason(own,seen)
        if blocked:
            raise EvaluationConflict(blocked)
        return batches.start(own, {'resume':body.get('resume') is True,'qa_failure_policy':'continue',
            'episode_timeout_s':1200,'batch_timeout_s':14400},actor,site_consent=True)

    def start(self, ident, body, actor):
        with self.app.lock:
            if not isinstance(body,dict) or set(body)-{'safety_confirmed','site_ref','resume','preview_sha256'} or body.get('safety_confirmed') is not True:
                raise ValueError('必须明确确认在本地点位执行有限的 UE 仿真清单')
            site = self.sites.load(body.get('site_ref'))
            if ident!=site['id']:
                raise ValueError('点位版本不匹配')
            self._require_available()
            batches = self.app.portal.batches
            seen,counts,own = self.history(site)
            plan = (batches.record(own)[0]['site_plan'] if own else
                    site_plan(site,**site['options'],seen=seen,coverage=counts))
            if body.get('preview_sha256')!=plan['preview_sha256']:
                raise EvaluationConflict('清单未确认或已变化，请刷新并重新确认；未派发任务')
            return self._launch('点位自动采集 '+ident,body,actor,plan,own,seen)
