"""Type 02 supplement contract, using only temporary stores. No UE / RPC / collection."""
import copy
import json
from unittest.mock import patch

from console_portal import automation as ac
from evaluation import EvaluationConflict
from manual_selection import write_json
from site_collection import SITE_GATE, TYPE2_SUPPLEMENT, MOTION_SUPPLEMENT, options, site_plan, site_ref
from site_motion import GAP_TEMPLATES
from test_console_workspace import ACTOR, ConsoleFixture
from test_site_collection import picker
from type2_fixtures import add_body


class SupplementTests(ConsoleFixture):
    def setUp(self):
        super().setUp()
        self.c = self.app.site_campaigns
        self.m = self.portal.batches
        self.session = self.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':1})
        self.e = picker(self.session)
        self.site = self.c.sites.save(self.e,self.session)
        self.ref = site_ref(self.site)
        primary = site_plan(self.site,limit=1)
        data = self.m.create({'pilot_specs':primary['specs']},ACTOR,site_plan=primary)
        self.parent = data['id']; manifest = data['manifest']
        _,directory,self.parent_path = self.m.record(self.parent)
        self.state_path = directory/'state.json'
        # Historical-state fixture in the isolated temporary store, not an executed episode.
        self.state = dict(mode='real',status='completed_pending_review',manifest_sha256=ac.digest(manifest),
            batch_id=manifest['batch_id'],safety_review=dict(mode=SITE_GATE,confirmed=True,id=self.parent,
            site_ref=self.ref,manifest_sha256=ac.digest(manifest)), items=[dict(case_id=r['case_id'],
            post_attempted=True,status='auto_qa_failed',episode_id='UI_'+'a'*16) for r in manifest['items']])
        write_json(self.state_path,self.state)

    def test_scoped_cap_and_legacy_boundaries(self):
        preview = self.c.type2_supplement(self.parent,40)
        self.assertIsNone(preview['batch_id']);plan = preview['plan']
        # A mixed parent may already have submitted an E01. Ordinary supplement must exclude it.
        attempted={r['case_id'] for r in self.state['items']}
        full=site_plan(self.site,type2_parent=self.parent,limit=40)
        expected=[s for s in full['specs'] if s['case_id'] not in attempted]
        self.assertEqual({s['case_id'] for s in plan['specs']},{s['case_id'] for s in expected})
        self.assertEqual(plan['type_counts'],{'type1':0,'type2':len(expected),'type3':0})
        self.assertEqual(sum(r['task_id']=='E03' and '边界' in r['reason'] for r in plan['skipped']),24)
        self.assertEqual(plan['site_ref'],self.ref)
        for limit in (0,41,False,40.0,'40'):
            with self.subTest(limit=limit), self.assertRaises(ValueError):self.c.type2_supplement(self.parent,limit)
        self.assertIsNone(options()['limit']);self.assertEqual(len(site_plan(self.site,limit=21)['specs']),21)
        with_body=copy.deepcopy(self.e);add_body(with_body['landmark']);with_body['revision']+=1
        site2=self.c.sites.save(with_body,self.session)
        capped=site_plan(site2,type2_parent=self.parent,limit=40)
        self.assertEqual(len(capped['specs']),40);self.assertEqual(capped['budget_deferred'],6)
        self.assertEqual(len({s['case_id'] for s in capped['specs']}),40)
        self.assertNotEqual(plan['preview_sha256'],site_plan(self.site,type2_parent=self.parent,limit=39)['preview_sha256'])
        self.assertNotEqual(plan['preview_sha256'],site_plan(self.site,type2_parent='BATCH_'+'0'*16,limit=40)['preview_sha256'])

    def test_attempts_including_unknown_are_excluded_before_applying_budget(self):
        e=copy.deepcopy(self.e);e['revision']+=1;other=self.c.sites.save(e,self.session)
        other_plan=site_plan(other);other_batch=self.m.create({'pilot_specs':other_plan['specs']},ACTOR,site_plan=other_plan)
        attempted=next(s['case_id'] for s in other_plan['specs'] if s['template_id'].startswith('SFAT-E01'))
        _,directory,_=self.m.record(other_batch['id'])
        write_json(directory/'state.json',dict(mode='real',items=[dict(case_id=attempted,status='submission_unknown',post_attempted=True)]))
        p=self.c.type2_supplement(self.parent)['plan'];self.assertEqual(p['eligible'],{'E01':9,'E02':12})
        self.assertNotIn(attempted,[s['case_id'] for s in p['specs']]);self.assertEqual(p['limit'],40)

    def test_reject_unfinished_or_unverified_parent(self):
        for override in ({'mode':'mock'},{'status':'running'},{'status':'halted'},{'items':[]},
                         {'manifest_sha256':'f'*64},{'items':[dict(self.state['items'][0],status='submission_unknown')]},
                         {'safety_review':dict(self.state['safety_review'],id='BATCH_'+'0'*16)}):
            write_json(self.state_path,dict(self.state,**override))
            with self.subTest(override=override), self.assertRaises(EvaluationConflict):self.c.type2_supplement(self.parent)
        self.assertEqual(len(list(self.m.root.glob('BATCH_*.json'))),1)

    def test_explicit_idempotent_start_uses_same_runner_leaves_parent_untouched(self):
        site_path=self.c.sites.root/(self.site['id']+'.json');immutable=[site_path,self.parent_path,self.state_path]
        before=[p.read_bytes() for p in immutable]
        plan=self.c.type2_supplement(self.parent)['plan']
        body=dict(limit=40,site_ref=self.ref,preview_sha256=plan['preview_sha256'],safety_confirmed=True)
        for edit,exc in (({'limit':41},ValueError),({'limit':False},ValueError),({'limit':None},ValueError),({'safety_confirmed':False},ValueError),
                         ({'site_ref':None},EvaluationConflict),({'preview_sha256':'f'*64},EvaluationConflict),
                         ({'resume':True},ValueError)):
            with self.subTest(edit=edit), self.assertRaises(exc):self.c.start_type2_supplement(self.parent,dict(body,**edit),ACTOR)
        with patch.object(self.app,'busy',return_value=True), self.assertRaises(EvaluationConflict):
            self.c.start_type2_supplement(self.parent,body,ACTOR)
        self.assertEqual(len(list(self.m.root.glob('BATCH_*.json'))),1)
        # Exercise real grant construction & manifest checks, stop before preflight/submission.
        with patch.object(ac.BatchRunner,'run',autospec=True) as run:
            receipt=self.c.start_type2_supplement(self.parent,body,ACTOR);self.m.job.join(5)
            child=self.m.detail(receipt['id'])
            for _ in range(2):
                repeat=self.c.start_type2_supplement(self.parent,body,ACTOR)
                self.assertTrue(repeat['already_exists']);self.assertEqual(repeat['id'],child['id'])
            self.assertEqual(run.call_count,1)
        self.assertNotEqual(self.parent,child['id']);self.assertEqual(child['site_plan'],plan)
        self.assertEqual(self.c.view(self.site['id'])['batch_id'],self.parent)
        self.assertEqual(self.c.type2_supplement(self.parent)['batch_id'],child['id'])
        self.assertEqual([p.read_bytes() for p in immutable],before)
        with self.assertRaises(ValueError):self.c.type2_supplement(child['id'])
        with self.assertRaises(EvaluationConflict):self.c.start_type2_supplement(self.parent,dict(body,limit=39),ACTOR)
        manifest,auth=child['manifest'],child['last_simulation_authorization']
        self.assertEqual((auth['scope'],auth['parent_batch_id'],auth['limit'],auth['preview_sha256']),
                         (TYPE2_SUPPLEMENT,self.parent,len(manifest['items']),body['preview_sha256']))
        ac.validate_site_grant(auth,manifest)
        with self.assertRaises(ac.BatchError):ac.validate_site_grant(dict(auth,limit=41),manifest)
        with self.assertRaises(ac.BatchError):ac.validate_site_grant({k:v for k,v in auth.items() if k not in ('scope','parent_batch_id')},manifest)
        primary=json.loads(self.parent_path.read_text())['manifest']
        with self.assertRaises(ac.BatchError):ac.validate_site_grant(dict(auth,manifest_sha256=ac.digest(primary)),primary)
        self.assertEqual(len(list(self.m.root.glob('BATCH_*.json'))),2)

    def test_independent_motion_child_after_type2_never_overwrites_or_resubmits(self):
        m=MOTION_SUPPLEMENT; get=lambda limit=None:self.c.supplement(self.parent,m,limit)
        e=self.c.type2_supplement(self.parent)['plan']; make_body=lambda p:dict(safety_confirmed=True,site_ref=self.ref,limit=p['limit'],preview_sha256=p['preview_sha256'])
        original=[self.c.sites.root/(self.site['id']+'.json'),self.parent_path,self.state_path]; keep=[p.read_bytes() for p in original]
        with patch.object(ac.BatchRunner,'run',autospec=True) as run:
            ech=self.c.start_type2_supplement(self.parent,make_body(e),ACTOR)['id'];self.m.job.join(5)
            ep=self.m.record(ech)[2];snapshot=ep.read_bytes();v=get();p=v['plan'];self.assertIsNone(v['batch_id']);self.assertIsNone(p['limit'])
            self.assertEqual(set(s['template_id'] for s in p['specs']),GAP_TEMPLATES);self.assertEqual(p['type_counts']['type2'],0)
            self.assertGreater(len(p['specs']),20);self.assertEqual(p['budget_deferred'],0)
            self.assertEqual(get(21)['plan']['specs'],p['specs'][:21]);self.assertEqual(len({s['case_id'] for s in p['specs']}),len(p['specs']))
            for limit in (0,-1,1.5,True):
                with self.assertRaises(ValueError):get(limit)
            body=make_body(p)
            with self.assertRaises(EvaluationConflict):self.c.start_supplement(self.parent,m,dict(body,preview_sha256=e['preview_sha256']),ACTOR)
            with self.assertRaises(ValueError):self.c.start_supplement(self.parent,m,dict(body,safety_confirmed=False),ACTOR)
            with self.assertRaises(ValueError):self.c.supplement(ech,m)
            self.assertEqual(run.call_count,1)
            child=self.c.start_supplement(self.parent,m,body,ACTOR)['id'];self.m.job.join(5)
            self.assertNotEqual(child,ech);self.assertEqual(self.c.start_supplement(self.parent,m,body,ACTOR)['id'],child)
            self.assertEqual(run.call_count,2);self.assertEqual(self.c.type2_supplement(self.parent)['batch_id'],ech);self.assertEqual(get()['batch_id'],child)
            self.assertEqual(self.c.view(self.site['id'])['batch_id'],self.parent);self.assertEqual(ep.read_bytes(),snapshot)
            with self.assertRaises(EvaluationConflict):get(10)
        self.assertEqual([p.read_bytes() for p in original],keep)
        detail=self.m.detail(child);auth=detail['last_simulation_authorization'];manifest=detail['manifest']
        self.assertEqual(auth['scope'],m);ac.validate_site_grant(auth,manifest)
        for edits in (dict(scope=TYPE2_SUPPLEMENT),dict(limit=21),dict(parent_batch_id=child)):
            with self.assertRaises(ac.BatchError):ac.validate_site_grant(dict(auth,**edits),manifest)
        frem=self.m.detail(ech)['manifest']
        with self.assertRaises(ac.BatchError):ac.validate_site_grant(dict(auth,manifest_sha256=ac.digest(frem)),frem)

    def test_motion_deduplicates_unknown_and_failed_by_physical_case_before_budget(self):
        m=MOTION_SUPPLEMENT;p=self.c.supplement(self.parent,m)['plan'];rows=p['specs'][:2]
        e=copy.deepcopy(self.e);e['revision']+=1;other=self.c.sites.save(e,self.session)
        # Other revision, same physical slots; never edit the parent state or re-label failures.
        specs=[dict(s,site_ref=site_ref(other)) for s in rows];op=dict(site_plan(other,limit=2),specs=specs)
        alt=self.m.create({'pilot_specs':specs},ACTOR,site_plan=op);_,directory,_=self.m.record(alt['id'])
        write_json(directory/'state.json',dict(mode='real',items=[dict(case_id=s['case_id'],status=status,post_attempted=True)
            for s,status in zip(rows,('submission_unknown','auto_qa_failed'))]))
        new=self.c.supplement(self.parent,m)['plan'];skip={r['case_id'] for r in new['skipped'] if '已提交' in r['reason']}
        self.assertTrue({s['case_id'] for s in rows}<=skip);self.assertEqual(len(new['specs']),len(p['specs'])-len(rows))
        self.assertNotEqual(new['preview_sha256'],p['preview_sha256'])
