"""Offline: native mailbox, per-group scheduling and existing BatchRunner in a temporary dataset."""
import copy
import json
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

from test_console_workspace import ConsoleFixture, ACTOR
from test_manual_selection_contract import selection_fixture
from test_scene_population_parity import inventory
from manual_selection import prepare_ue_request, write_json
from site_collection import (site_plan, site_ref, NOT_OPEN, SCHEMA, SITE_GATE, SITE_COLLECTOR)
from capture_streaming import atomic_region, assess
from console_portal import automation as ac
from planner import InputError
from evaluation import EvaluationConflict


def picker(session):
    e,_=selection_fixture();e.update(mode='site_auto',session_id=session['id']);del e['approach']
    del e['spawn']['formation'],e['spawn']['drone_count'];e['coordinate_frame']['world_origin_location_ue']=[0,0,0]
    e['spawn']['support_hit']['impact_normal_world_ned']=[0.,0.,-1.]
    pop=inventory(); frame=e['coordinate_frame']; pop['center_ue_cm']=[o+c*d*frame['world_to_meters'] for o,c,d in zip(frame['origin_ue_cm'],e['spawn']['center_world_ned_m'],(1,1,-1))]
    e['preflight']={'schema':'site-anchor-check-v1','flight_verified':False,'pass':True,'streaming_complete':True,
        'scene_population':pop, 'identity_checks':{key:{'pass':True,'original':copy.deepcopy(hit),'observed':copy.deepcopy(hit)}
        for key,hit in [('spawn',e['spawn']['support_hit']),('landmark',e['landmark']['hit_record'])]}}
    return e


class SiteTests(ConsoleFixture):
    def setUp(self):
        super().setUp()
        self.store=self.app.selections;self.campaign=self.app.site_campaigns
        self.session=self.store.create({'scene_id':'citysample','mode':'site_auto','limit':8})
        self.e=picker(self.session); self.site=self.campaign.sites.save(self.e,self.session)
        self.ref=site_ref(self.site)

    def plan(self,**opts):return site_plan(self.site,**opts)

    def test_mixed_budget_prioritizes_half_type2(self):
        for limit in (7, 8):
            with self.subTest(limit=limit):
                counts=self.plan(limit=limit)['type_counts']
                self.assertEqual(counts['type2'],(limit+1)//2)
                self.assertEqual(counts['type1']+counts['type3'],limit//2)

    def test_landmark_name_is_frozen_and_displayed_but_is_not_physical_identity(self):
        from type2_fixtures import add_body
        self.session['site_options']['limit']=11  # Give all eleven skills a turn, including E03.
        old_path=self.campaign.sites.root/(self.ref['id']+'.json'); original=old_path.read_bytes()
        self.assertNotIn('name_en',self.site['target'])  # Historical fixture predates the optional field.
        self.assertEqual(self.campaign.list()[0]['landmark_name'],'selected surface region')
        e=copy.deepcopy(self.e);add_body(e['landmark']); keys=[]
        for label in ("Blue Mailbox (A-2)","O'Brien's mailbox"):
            e['revision']+=1;e['landmark']['name_en']=' '+label+' '
            saved=self.campaign.sites.save(e,self.session);ref=site_ref(saved)
            self.assertEqual(self.campaign.sites.load(ref)['target']['name_en'],label)
            self.assertEqual(e['landmark']['name_en'],' '+label+' ')  # Do not rewrite native evidence.
            summary=next(s for s in self.campaign.list() if s['site_ref']==ref)
            self.assertEqual((summary['landmark_name'],summary['target']),(label,e['landmark']['hit_record']['actor_name']))
            plan=self.campaign.view(ref['id'])['plan']; specs=plan['specs']
            self.assertEqual(plan['site_inputs']['target']['name_en'],label)
            tasks=set()
            for spec in specs:
                if spec['template_id'].startswith('SFAT-E'):
                    compiled=self.app.compile({'atomic_spec':spec,'safety_confirmed':True})
                    tasks.add(compiled['task_id']);self.assertIn('the '+label,compiled['request']['instruction'])
            self.assertEqual(tasks,{'E01','E02','E03'});keys.append([s['case_id'] for s in specs])
        self.assertEqual(keys[0],keys[1]);self.assertEqual(old_path.read_bytes(),original)
        self.assertFalse(list(self.portal.batches.root.glob('BATCH_*.json')))

    def test_freeze_rejects_invalid_explicit_names_before_creating_a_site(self):
        e=copy.deepcopy(self.e);e['revision']+=1
        for bad in ('', None, '12', '中文', 'red; stop', '\nmailbox', 'a'*61):
            e['landmark']['name_en']=bad
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'地标名称'):
                self.campaign.sites.save(e,self.session)
        self.assertEqual([s['site_ref'] for s in self.campaign.list()],[self.ref])

    def test_invalid_native_draft_is_visible_as_invalid_and_can_be_corrected(self):
        ident=self.session['id'];self.store.update(ident,status='selecting');self.app.selection_active=ident
        self.e['state']='editing';self.e['revision']+=1;self.e['landmark']['name_en']='\tmailbox!'
        write_json(self.store.directory(ident)/'ue-result.json',self.e)
        with patch.object(self.app.scenes,'status',return_value={'status':'ready'}):
            preview=self.app.selection_status(ident)['preview']
        self.assertEqual(preview['landmark_name'],'\tmailbox!');self.assertIn('地标名称',preview['landmark_name_error'])
        self.assertEqual(self.app.set_site_landmark_name(ident,{'revision':self.e['revision'],'name_en':'mailbox'})['status'],'queued')

    def test_picker_not_count_bound_and_snapshot_immutable(self):
        req=json.loads(prepare_ue_request(self.store,self.session).read_text())
        self.assertFalse(set(req)&{'drone_count','formation','approach'});self.assertEqual(req['mode'],'site_auto')
        self.assertEqual(self.store.load_atomic_source(self.ref),self.site)
        for attr,value in [('drone_count',3),('formation','v'),('size_regime','both')]+[('limit',v) for v in (True,0,-1,2.5,21.0,'21','')]:
            with self.assertRaises(ValueError):self.store.create({'scene_id':'citysample','mode':'site_auto',attr:value})
        for e in [dict(self.e,approach={}), dict(self.e,mode='legacy'),dict(self.e,state='editing'),dict(self.e,preflight={})]:
            with self.assertRaises(ValueError):self.campaign.sites.save(e,self.session)
        altered=copy.deepcopy(self.e);altered['spawn']['heading_degrees']+=5
        with self.assertRaises(ValueError):self.campaign.sites.save(altered,self.session)
        with self.assertRaises(ValueError):self.store.load_atomic_source(dict(self.ref,sha256='0'*64))

    def test_enumeration_reproducible_balanced_and_size_isolated(self):
        for regime,total in [('standard',218),('scale_test',306)]:
            p=self.plan(size_regime=regime);self.assertEqual(p,self.plan(size_regime=regime))
            self.assertEqual(sum(p['theoretical'].values()),total);self.assertEqual(p['not_open'],NOT_OPEN)
            n = len(p['specs'])
            self.assertIsNone(p['limit']);self.assertGreater(n,20);self.assertEqual(n,sum(p['eligible'].values()))
            self.assertEqual(len({s['case_id'] for s in p['specs']}),n);self.assertEqual(p['budget_deferred'],0)
            self.assertEqual(total, sum(p['unavailable_counts'].values())+len(p['skipped'])+n)
            self.assertEqual({s['drone_count'] for s in p['specs']},set(range(3,7) if regime=='standard' else range(7,11)))
            for s in p['specs']:
                self.assertEqual(s['site_ref'],self.ref);self.assertNotIn(s['template_id'][5:8],NOT_OPEN)
            if regime=='standard':
                self.assertEqual({s['template_id'][5:8] for s in p['specs']},set(p['eligible']))
                self.assertEqual([s['template_id'].startswith('SFAT-E') for s in p['specs'][:6]],[True,False]*3)
            else:self.assertTrue(any('12m' in r['reason'] for r in p['skipped']))

    def test_optional_limit_applies_after_dedup_and_never_creates_more_work(self):
        candidates = self.plan()['specs']
        seen = {s['case_id'] for s in candidates[:7]}
        full = self.plan(seen=seen)
        self.assertEqual(len(full['specs']), len(candidates)-len(seen))
        self.assertTrue(seen.isdisjoint(s['case_id'] for s in full['specs']))
        for limit in (1,20,21,40,1000):
            bounded = self.plan(seen=seen,limit=limit)
            self.assertEqual(bounded['specs'], full['specs'][:limit])
            self.assertEqual(bounded['budget_deferred'], max(0,len(full['specs'])-limit))
            self.assertNotEqual(bounded['preview_sha256'], full['preview_sha256'])
        seen.update(s['case_id'] for s in full['specs'])
        with patch.object(self.campaign,'history',return_value=(seen,{},None)):
            empty = self.campaign.view(self.ref['id'])['plan']
            self.assertEqual((empty['specs'],empty['budget_deferred']),([],0))
            with self.assertRaisesRegex(ValueError,'没有尚未提交'):
                self.campaign.start(self.ref['id'],dict(safety_confirmed=True,site_ref=self.ref,preview_sha256=empty['preview_sha256']),ACTOR)
        self.assertFalse(list(self.portal.batches.root.glob('BATCH_*.json')))

    def test_no_target_multiplication_or_silent_adjustment(self):
        p=self.plan();keys={s['case_id'] for s in p['specs']}; e=copy.deepcopy(self.e)
        e['revision']+=1;e['landmark']['name_en']='Another landmark';e['landmark']['hit_record']['hit_item']=8
        for h in e['landmark']['surface_samples']:h['hit_item']=8
        e['preflight']['identity_checks']['landmark'].update(original=e['landmark']['hit_record'],observed=e['landmark']['hit_record'])
        other=self.campaign.sites.save(e,self.session);self.assertNotEqual(site_ref(other),self.ref)
        changed=site_plan(other)['specs']
        for a,b in zip(p['specs'],changed):
            self.assertEqual(a['template_id'],b['template_id'])
            self.assertEqual(a['case_id']!=b['case_id'],a['template_id'].startswith('SFAT-E'))
        self.assertFalse(keys&{s['case_id'] for s in site_plan(other,seen=keys)['specs']})
        s=p['specs'][0];raw={'atomic_spec':s,'safety_confirmed':True}
        with self.assertRaises(InputError):self.app.submit(raw)
        for edit in [{'heading_degrees':42},{'center_world_ned_m':[0,0,0]},{'spawn_ref':self.ref}]:
            with self.assertRaises(ValueError):self.app.compile(dict(raw,atomic_spec={**s,**edit}))
        area=atomic_region(self.root,self.app.compile(raw)['request']);self.assertEqual(area['site_ref'],self.ref);self.assertGreaterEqual(area['radius_m'],100.)
        r={**area,'schema':'stream','nonce':'n'};resp=dict(r,complete_frames=5,updated_at_unix_s=4,streaming_complete=True)
        self.assertTrue(assess(r,resp,4));self.assertFalse(assess(r,dict(resp,coordinate_frame={}),4))

    def test_site_authorization_cannot_enter_public_legacy_path(self):
        specs=self.plan(limit=2)['specs'];batches=self.portal.batches
        with self.assertRaises(ValueError):batches.create({'pilot_specs':specs},ACTOR)
        with self.assertRaises(ValueError):self.campaign.start(self.ref['id'],{'site_ref':self.ref},ACTOR)
        self.app.selection_queue.operator='other'
        with self.assertRaises(EvaluationConflict):self.campaign.start(self.ref['id'],{'site_ref':self.ref,'safety_confirmed':True},ACTOR)
        plan=self.plan(limit=2)
        m=batches.create({'pilot_specs':specs},ACTOR,site_plan=plan)['manifest']
        grant=dict(mode=SITE_GATE,confirmed=True,manifest_sha256=ac.digest(m),limit=2,site_ref=self.ref,preview_sha256=plan['preview_sha256'])
        ac.validate_site_grant(grant,m)
        for edit in (dict(limit=1),dict(limit=3),dict(limit=None),dict(preview_sha256='0'*64)):
            with self.assertRaises(ac.BatchError):ac.validate_site_grant(dict(grant,**edit),m)
        with self.assertRaises(ac.BatchError):ac.BatchRunner(m,ac.LocalAPI(),self.root/'unused',execute=True,safety_review=grant,load_snapshot=self.store.load_atomic_source)

    def test_remote_batch_preparation_reuses_stable_id_without_overwriting(self):
        batches=self.portal.batches; ident='BATCH_'+'f'*16; plan=self.plan(limit=2)
        raw={'name':'server recovery fixture','pilot_specs':plan['specs']}
        first=batches.create(raw,ACTOR,site_plan=plan,ident=ident)
        frozen=batches.record(ident)[0]['manifest']
        second=batches.create(raw,ACTOR,site_plan=plan,ident=ident)
        self.assertEqual((first['id'],second['id']),(ident,ident))
        self.assertEqual(batches.record(ident)[0]['manifest'],frozen)
        self.assertEqual(len(list(batches.root.glob('BATCH_*.json'))),1)
        changed_plan=self.plan(limit=3)
        with self.assertRaises(EvaluationConflict):
            batches.create({'name':'server recovery fixture','pilot_specs':changed_plan['specs']},
                           ACTOR,site_plan=changed_plan,ident=ident)

    def test_identity_original_and_population_scope_checked_and_retained(self):
        self.assertEqual(self.site['identity_checks'],self.e['preflight']['identity_checks'])
        for branch in ('landmark','spawn','region'):
            value=copy.deepcopy(self.e); value['revision']+=1
            if branch=='region':value['preflight']['scene_population']['radius_ue_cm']-=25
            else:value['preflight']['identity_checks'][branch]['original']['hit_item']+=1
            with self.subTest(branch=branch),self.assertRaises(ValueError):self.campaign.sites.save(value,self.session)
        value=copy.deepcopy(self.e);value['revision']+=1; support=value['preflight']['identity_checks']['spawn']
        support['observed']['hit_item']+=1; support.update(support_remeasured=True,reason='fastgeo_support_remeasured')
        saved=self.campaign.sites.save(value,self.session);self.assertEqual(saved['identity_checks']['spawn'],support)
        self.assertEqual(saved['support_hit']['hit_item'],support['original']['hit_item'])

    def test_frozen_v1_manifest_and_mf_case_ids_are_not_upgraded_in_place(self):
        from site_collection import origin_key
        from selection_contract import digest
        specs=[s for s in self.plan()['specs'] if not s['template_id'].startswith('SFAT-E')][:2]
        for s in specs:
            key=[origin_key(self.site),'site-atomic-pilot-v1',s['drone_count'],s['formation'],s['template_id'],s['parameters']]
            self.assertEqual(s['case_id'],'SG_'+digest(key)[:24])
        old=dict(self.plan(limit=2),rule_version='site-atomic-pilot-v1',specs=specs);old.pop('type_counts');old.pop('type2_limit')
        b=self.portal.batches.create({'pilot_specs':specs},ACTOR,site_plan=old)
        with patch('site_campaigns.site_plan',side_effect=AssertionError('Frozen list must not be recalculated')):
            actual=self.campaign.view(self.ref['id']);self.assertEqual(actual['batch_id'],b['id']);self.assertEqual(actual['plan'],old)

    def test_history_keeps_post_intent_but_counts_only_retained_nonmock_coverage(self):
        plan=self.plan(limit=3);specs=plan['specs']; manager=self.portal.batches
        bid=manager.create({'pilot_specs':specs},ACTOR,site_plan=plan)['id']; _,directory,_=manager.record(bid)
        rows=[]
        for i,spec in enumerate(specs):
            row={'case_id':spec['case_id'],'post_attempted':True,'status':'submission_unknown'}
            if i<2:
                ident,_=self.app.store.create(self.app.compile(dict(atomic_spec=spec,safety_confirmed=True)))
                self.app.store.update(ident,status='pending_review',quality={'pass':True,'mock':bool(i)})
                row.update(episode_id=ident,status=ac.GOOD)
            rows.append(row)
        # Real-shaped records in a temporary fixture only; never start a runner.
        write_json(directory/'state.json',{'mode':'real','items':rows})
        seen,counts,own=self.campaign.history(self.site)
        self.assertEqual(own,bid);self.assertEqual(seen,{s['case_id'] for s in specs});self.assertEqual(counts['task'],{specs[0]['template_id'][5:8]:1})
        self.assertEqual(counts['size'],{'3':1});self.assertEqual(counts['formation'],{specs[0]['formation']:1})
        next_spec=self.plan(limit=1,coverage=counts)['specs'][0];self.assertNotEqual(next_spec['drone_count'],3)
        self.app.store.discard(rows[0]['episode_id']);seen2,c2,_=self.campaign.history(self.site)
        self.assertEqual(seen,seen2);self.assertFalse(any(c2.values()))
        write_json(directory/'state.json',{'mode':'mock','items':rows});self.assertFalse(self.campaign.history(self.site)[0])

    def test_retired_sites_leave_batch_history_but_not_planning_weights(self):
        plan = self.plan(limit=1)
        spec, = plan['specs']
        manager = self.portal.batches
        bid = manager.create({'pilot_specs': [spec]}, ACTOR, site_plan=plan)['id']
        _, directory, _ = manager.record(bid)
        ident, _ = self.app.store.create(self.app.compile(dict(atomic_spec=spec, safety_confirmed=True)))
        self.app.store.update(ident, status='pending_review', quality={'pass': True})
        write_json(directory/'state.json', dict(mode='real', items=[dict(
            case_id=spec['case_id'], post_attempted=True, episode_id=ident, status=ac.GOOD)]))

        # A new selection at exactly the old coordinates would normally be deduplicated.
        other = self.campaign.sites.save(dict(self.e, revision=self.e['revision']+1), self.session)
        live = self.campaign.sites.root/(self.ref['id']+'.json')
        retired = live.parent.parent/'retired'/'test-reset'/'sites'/live.name
        retired.parent.mkdir(parents=True)
        missing = self.root/live.name
        live.rename(missing)
        seen, counts, _ = self.campaign.history(other)
        self.assertEqual(seen, {spec['case_id']})  # Missing alone is not a reset.
        self.assertTrue(counts['task'])
        missing.rename(retired)
        seen, counts, own = self.campaign.history(other)
        self.assertFalse(seen or any(counts.values()) or own)
        self.assertIn(spec['case_id'], {s['case_id'] for s in self.campaign.view(other['id'])['plan']['specs']})
        self.assertEqual(manager.record(bid)[0]['site_plan']['site_ref'], self.ref)
        retired.rename(live)
        self.assertEqual(self.campaign.history(other)[0], {spec['case_id']})

    def test_preview_consent_and_per_submission_backend_version(self):
        plan=self.plan(limit=8); body=dict(safety_confirmed=True,site_ref=self.ref,preview_sha256='0'*64)
        with self.assertRaisesRegex(EvaluationConflict,'刷新'):self.campaign.start(self.ref['id'],body,ACTOR)
        self.assertFalse(list(self.portal.batches.root.glob('BATCH_*.json')))
        runner=object.__new__(ac.BatchRunner);runner.manifest=ac.prepare_pilot(plan['specs'],self.store.load_atomic_source)
        runner.test_mode=False;runner.state={}
        runner.api=Mock(); health={'ok':True,'mode':'real','data_root':str(self.root),'collector_version':SITE_COLLECTOR,
                                  'site_auto_schema':SCHEMA,'selection_backend_restart_required':False}
        runner.api.get.return_value=health;self.assertEqual(runner.health(),health)
        for difference in ({'selection_backend_restart_required':True},{'selection_backend_restart_required':None},
                           {'site_auto_schema':None},{'collector_version':SITE_COLLECTOR-1}):
            runner.api.get.return_value=dict(health,**difference)
            with self.subTest(difference=difference),self.assertRaises(ac.BatchError):runner.health()

    def test_changed_action_cannot_reach_collector_even_if_request_is_identical(self):
        import atomic_pilot
        from server import Conflict
        plan=self.plan(limit=1); raw=dict(atomic_spec=plan['specs'][0],safety_confirmed=True)
        original=self.app.compile(raw); changed=copy.deepcopy(original);changed['phases'][0]['hold_s']+=1
        provenance=dict(site_ref=self.ref,live_route_gate=SITE_GATE,compiled_plan_sha256=ac.digest(original))
        with patch.object(self.app,'compile',return_value=changed),self.assertRaisesRegex(Conflict,'冻结计划'):
            self.app.submit(raw,batch_owner=self.portal.batches.token,provenance=provenance)
        self.assertFalse(self.app.store.list())
        table=self.root/'temp-template-table.jsonl';rows=[json.loads(s) for s in atomic_pilot.TABLE.read_text().splitlines()]
        rows[0]['test_fixture_change']=True;table.write_text('\n'.join(json.dumps(r) for r in rows))
        with patch.object(atomic_pilot,'TABLE',table):
            self.assertFalse(self.app.site_backend_current());new=self.plan(limit=1)
            self.assertEqual(plan['specs'],new['specs']);self.assertNotEqual(plan['preview_sha256'],new['preview_sha256'])

    def test_stale_dispatch_gate_does_not_block_stop_for_owned_active_episode(self):
        runner=object.__new__(ac.BatchRunner);runner.manifest=ac.prepare_pilot(self.plan(limit=1)['specs'],self.store.load_atomic_source)
        runner.state={'server_data_root':str(self.root)};runner.test_mode=False;runner.api=Mock();runner.event=Mock();runner.save=Mock()
        ident='UI_'+'4'*16; req=runner.manifest['items'][0]['request'];row=dict(id=ident,request=req,status='collecting')
        health=dict(ok=True,mode='real',site_auto_schema=SCHEMA,collector_version=SITE_COLLECTOR,data_root=str(self.root),
                    active_id=ident,collection_busy=True,selection_backend_restart_required=True)
        runner.api.get.side_effect=lambda path: [row] if path=='/api/collections' else health
        original=dict(episode_id=ident,normalized_request_sha256=ac.digest(req));rec=original.copy()
        runner.stop_owned(rec,'timeout');runner.api.post.assert_called_once_with('/api/collections/'+ident+'/stop',{})
        self.assertTrue(rec['requires_manual_scene_check']);runner.api.post.reset_mock();health['active_id']='UI_'+'a'*16
        runner.stop_owned(original.copy(),'timeout');runner.api.post.assert_not_called()

    def test_paused_overlap_disables_resume_before_operator_confirms(self):
        manager=self.portal.batches;p=self.plan(limit=8)
        own=manager.create({'pilot_specs':p['specs']},ACTOR,site_plan=p)['id'];_,directory,_=manager.record(own)
        state=[{'case_id':s['case_id'],'post_attempted':False,'status':'not_started'} for s in p['specs']]
        write_json(directory/'state.json',dict(mode='real',items=state));self.assertTrue(self.campaign.view(self.ref['id'])['resumable'])
        e=copy.deepcopy(self.e);e['revision']+=1;other=self.campaign.sites.save(e,self.session);q=site_plan(other,limit=1)
        bid=manager.create({'pilot_specs':q['specs']},ACTOR,site_plan=q)['id'];_,folder,_=manager.record(bid)
        write_json(folder/'state.json',dict(mode='real',items=[{'case_id':q['specs'][0]['case_id'],'post_attempted':True,'status':'submission_unknown'}]))
        detail=self.campaign.view(self.ref['id']);self.assertFalse(detail['resumable']);self.assertIn('其他点位',detail['resume_block_reason'])
        with self.assertRaisesRegex(EvaluationConflict,'其他点位'):
            self.campaign.start(self.ref['id'],dict(safety_confirmed=True,site_ref=self.ref,resume=True,preview_sha256=p['preview_sha256']),ACTOR)

    def test_f01_rejects_wrong_way_and_reversal_even_if_terminal_slots_match(self):
        from atomic_pilot import PilotAudit
        spec=next(s for s in self.plan()['specs'] if s['template_id']=='SFAT-F01-contract')
        plan=self.app.compile(dict(atomic_spec=spec,safety_confirmed=True)); names=plan['atomic_contract']['slot_order']
        goals=plan['phases'][-1]['targets']; speeds=dict.fromkeys(names,0.)
        for path, passed in [([0,.5,1],True),([0,-2,1],False),([0,1,0,1],False)]:
            audit=PilotAudit(plan)
            for tick,t in enumerate(path+[1]*12):
                pts={n:[x+t*(y-x) for x,y in zip(a,goals[n])] for n,a in zip(names,audit.first)}
                audit.observe(tick*50_000_000,pts,speeds)
            self.assertEqual(audit.report()['pass'],passed,path)

    def native_action(self,action,nonce='a'*32,revision=None):
        ident=self.session['id'];d=self.store.directory(ident)
        self.store.update(ident,status='selecting');self.app.selection_active=ident;write_json(d/'ue-result.json',self.e)
        write_json(d/'save-exit-trigger.json',dict(schema='manual-selection-save-exit-trigger-v1',session_id=ident,
            nonce=nonce,action=action,revision=self.e['revision'] if revision is None else revision))
        self.assertTrue(self.app.consume_selection_save_exit(ident));self.app.selection_save_worker.join(12)
        self.assertFalse(self.app.selection_save_worker.is_alive());return json.loads((d/'save-exit-response.json').read_text())

    def test_native_save_only_and_stale_trigger(self):
        with patch.object(self.campaign,'start',side_effect=AssertionError('save is not consent')):
            bad=self.native_action('site_start',revision=77);self.assertEqual(bad['status'],'error');self.assertEqual(self.app.selection_active,self.session['id'])
            rep=self.native_action('site_save',nonce='b'*32);self.assertEqual(rep['status'],'saved');self.assertIsNone(rep['batch_id']);self.assertEqual(rep['site_ref'],self.ref)
            self.assertIsNone(self.app.selection_active);self.assertFalse(self.app.consume_selection_save_exit(self.session['id']))
            self.assertFalse(list(self.portal.batches.root.glob('BATCH_*.json')))

    def test_soulcity_native_site_checks_its_own_map_without_a_city_population(self):
        from site_collection import verify_imported_site
        self.session = self.store.create({'scene_id':'soulcity','mode':'site_auto'})
        self.e = picker(self.session)
        self.e.update(scene_id='soulcity', map_asset='/Game/SoulCity/Maps/LV_Soul_Slum')
        with self.assertRaisesRegex(ValueError, '人车'):
            self.campaign.sites.save(self.e, self.session)
        del self.e['preflight']['scene_population']
        for change in ({'scene_id':'citysample'}, {'map_asset':'/Game/Map/Big_City_LVL'}, {'map_asset':None}):
            with self.assertRaises(ValueError):
                self.campaign.sites.save(dict(self.e, **change), self.session)
        with patch.object(self.campaign, 'start') as start:
            self.assertEqual(self.native_action('site_start')['status'], 'error')
            receipt = self.native_action('site_save', nonce='b'*32)
            start.assert_not_called()
        saved = self.campaign.sites.load(receipt['site_ref'])
        verify_imported_site(saved)
        self.assertEqual(saved['scene_id'], 'soulcity')
        self.assertEqual(saved['map_asset'], self.e['map_asset'])
        self.assertIsNone(saved['scene_population'])
        self.assertFalse(saved['flight_verified'])
        self.assertIsNone(self.campaign.view(saved['id'])['plan'])
        self.assertEqual({s['scene_id'] for s in self.campaign.list()}, {'citysample', 'soulcity'})
        with self.assertRaisesRegex(ValueError,'自动批次'):
            site_plan(saved)

    def test_save_cannot_beat_a_name_request_queued_during_native_preflight(self):
        self.e['revision']+=1;rev=self.e['revision'];ident=self.session['id']
        self.store.update(ident,status='selecting');self.app.selection_active=ident
        write_json(self.store.directory(ident)/'ue-result.json',dict(self.e,state='editing'))
        self.app.set_site_landmark_name(ident,{'revision':rev,'name_en':'plaza clock'})
        with patch.object(self.campaign,'start',side_effect=AssertionError('edit is not start consent')):
            rejected=self.native_action('site_start');self.assertEqual(rejected['status'],'error');self.assertIn('改名',rejected['message'])
            self.assertEqual(self.app.selection_active,ident);self.assertEqual([s['site_ref'] for s in self.campaign.list()],[self.ref])
            self.e['revision']+=1;self.e['landmark']['name_en']='plaza clock'
            saved=self.native_action('site_save',nonce='d'*32);self.assertEqual(saved['status'],'saved');self.assertIsNone(saved['batch_id'])
            self.assertEqual(self.campaign.sites.load(saved['site_ref'])['target']['name_en'],'plaza clock')

    def test_native_start_runs_original_serial_runner_in_isolated_test_mode(self):
        # Make the existing runner require its MOCK marker. No UDP/TCP/scene load, real samples or real stores.
        from type2_fixtures import add_body, replay
        from motion_fixtures import replay_motion
        from site_landmark import NO_PREFLIGHT_POLICY
        self.session['site_options']['limit']=21
        self.store.update(self.session['id'],site_options=self.session['site_options'])
        add_body(self.e['landmark']);self.e['revision']+=1
        self.site=self.campaign.sites.save(self.e,self.session);self.ref=site_ref(self.site)
        init=ac.BatchRunner.__init__; app=self.app; compiled=[]
        def fixture_init(runner,manifest,api,*args,**kw):
            self.assertIs(api.site_authorization,kw['safety_review']);api.test_mode=True
            get=api.get
            api.get=lambda path:dict(get(path),automation_test_mode=ac.MOCK_MARKER) if path=='/api/health' else get(path)
            kw['sleep']=lambda t:time.sleep(.002);return init(runner,manifest,api,*args,**kw)
        class FixtureCollector:
            def __init__(self,manager,directory,plan,publish,update,cancel):self.plan=plan;self.update=update
            def run(self):
                compiled.append(self.plan);first=len(compiled)==1
                req=self.plan['request'];is_e=self.plan['collection_type']=='type2'
                checks=dict.fromkeys(ac.required_checks(req,skip_preflight=is_e),True)
                extra={}; status='passed'
                if is_e:
                    audit=replay(self.plan,stop=not first)
                    checks['site_landmark_task_verified']=checks['pilot_task_semantics_verified']=audit['pass']
                    extra={'site_type2':{'task_id':self.plan['task_id'],'case_id':req['atomic_spec']['case_id'],
                           'trajectory':audit,'preflight_policy':NO_PREFLIGHT_POLICY}}
                    status='skipped'
                if self.plan['task_id'] in ('M03','M06'):
                    audit,landing=replay_motion(self.plan); extra=dict(site_motion=audit.report(landing),final_landing=landing)
                    assert extra['site_motion']['pass'],extra
                self.update(status='pending_review',quality={'pass':not first,'checks':checks,'mock':True,**extra,
                    'error':None,'site_geometry_rejection':None,'site_precontrol_status':status,
                    'collector_version':SITE_COLLECTOR})
        with patch.object(ac.BatchRunner,'__init__',fixture_init), patch('server.Collector',FixtureCollector),patch.object(app.scenes,'ensure',side_effect=AssertionError('No UE')):
            receipt=self.native_action('site_start');self.assertTrue(receipt.get('batch_id'),receipt)
            manager=self.portal.batches;manager.job.join(30);self.assertFalse(manager.busy());self.assertIsNone(manager.runtime_error)
            detail=self.campaign.view(self.ref['id']);summary=detail['summary'];self.assertEqual(summary['mode'],'mock')
            self.assertEqual((summary['submitted'],summary['precontrol_geometry_blocked'],summary['auto_qa_pass_pending_review']),(21,0,20),summary['stop_reason'])
            self.assertEqual(len({p['task_id'] for p in compiled}),11)
            self.assertEqual({p['task_id'] for p in compiled if p['collection_type']=='type2' and p['capture_workflow']=='auto_collect'},{'E01','E02','E03'})
            self.assertEqual(summary['current_saved'],0);self.assertEqual(summary['real_collection_submissions'],0)
            self.assertEqual([p['request']['atomic_spec']['case_id'] for p in compiled],[s['case_id'] for s in detail['plan']['specs']]); self.assertTrue(all(p['live_route_gate']==SITE_GATE for p in compiled))
            self.assertTrue(all((Path(entry['path'])/'config/site-group.json').is_file() for entry in app.store.list()))
            with self.assertRaises(ValueError):manager.start(detail['batch_id'],{},ACTOR)
            with self.assertRaises(EvaluationConflict):self.campaign.start(self.ref['id'],dict(safety_confirmed=True,site_ref=self.ref,resume=True,preview_sha256=detail['plan']['preview_sha256']),ACTOR)

    def test_unknown_or_infrastructure_failure_cannot_continue(self):
        spec=next(s for s in self.plan()['specs'] if s['template_id'].startswith('SFAT-M01-'))
        req=self.app.compile(dict(atomic_spec=spec,safety_confirmed=True))['request']
        q={'pass':False,'error':'timed out','collector_version':SITE_COLLECTOR,'finished_at':ac.now(),
           'checks':dict.fromkeys(ac.required_checks(req),False),'streams':{},'encoded':{}}
        entry=dict(status='pending_review',path='/isolated/dummy',quality=q)
        self.assertFalse(ac.checked_qa_failure(entry,req)[0]); q['site_precontrol_status']='geometry_blocked';self.assertFalse(ac.checked_qa_failure(entry,req)[0])
        q.update(error='MeasuredGeometryRejection: fixture',site_geometry_rejection=dict(stage='precontrol',reason='swept_volume_blocked',vehicle='Drone1'))
        self.assertTrue(ac.checked_qa_failure(entry,req)[0])
        q['collector_version']=72;self.assertFalse(ac.checked_qa_failure(entry,req)[0])
        self.assertFalse(ac.checked_quality(entry,req)[0])


if __name__=='__main__':unittest.main()
