"""Offline synthetic source batches only. Never start UE, approve samples or submit HTTP."""
from unittest.mock import patch
from test_console_workspace import ConsoleFixture, ACTOR
from test_site_collection import picker
from console_portal import atomic, automation as ac
from site_collection import SITE_GATE, TYPE2_RECOVERY, site_plan
from evaluation import EvaluationConflict


class RecoveryTests(ConsoleFixture):
    def setUp(self):
        super().setUp()
        self.c=self.app.site_campaigns; self.b=self.portal.batches
        session=self.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':3})
        site=self.c.sites.save(picker(session),session)
        p=site_plan(site)
        self.failed,self.good,self.skipped=[s for s in p['specs'] if s['template_id'].startswith('SFAT-E')][:3]
        p.update(limit=2,specs=[self.failed,self.good],skipped=[dict(case_id=self.skipped['case_id'],task_id=self.skipped['template_id'].split('-')[1],spec=self.skipped,reason='旧预检')])
        data=self.b.create({'pilot_specs':p['specs']},ACTOR,site_plan=p); m=data['manifest'];self.parent=data['id']
        saved,self.path,disk=self.b.record(self.parent)
        grant=dict(mode=SITE_GATE,confirmed=True,site_ref=p['site_ref'],limit=2,manifest_sha256=ac.digest(m),id=self.parent,**ac.site_consent_fields(p))
        atomic(disk,dict(saved,last_simulation_authorization=grant));atomic(self.path/'manifest.json',m)
        rows=[]
        for idx,item in enumerate(m['items']):
            plan=self.app.compile(dict(item['request'],safety_confirmed=True)); ident,d=self.app.store.create(plan)
            qa={'pass':bool(idx),'synthetic':True};atomic(d/'quality_report.json',qa)
            self.app.store.update(ident,status='pending_review',quality=qa)
            rows.append(dict(case_id=item['case_id'],episode_id=ident,request=plan['request'],quality=qa,
                             post_attempted=True,server_status='pending_review',status=ac.GOOD if idx else 'auto_qa_failed'))
        self.state=dict(mode='real',status='completed_pending_review',items=rows,batch_id=m['batch_id'],
                        manifest_sha256=ac.digest(m),safety_review=grant)
        atomic(self.path/'state.json',self.state)
    def get(self):return self.c.supplement(self.parent,TYPE2_RECOVERY)['plan']
    def test_fails_closed_on_unverified_qa_or_unknown_attempt(self):
        with self.assertRaises(EvaluationConflict):self.get()  # synthetic QA rejected by real validator
        self.state['items'][0]['requires_manual_scene_check']=True;atomic(self.path/'state.json',self.state)
        with self.assertRaises(EvaluationConflict):self.get()
    def test_excludes_passed_and_other_attempts_binds_hash_and_one_child(self):
        with patch.object(ac,'checked_qa_failure',return_value=(True,None)):
            p=self.get()
            self.assertEqual(p['specs'],[self.skipped,self.failed])
            self.assertEqual(p['retry_sources'][1]['episode_id'],self.state['items'][0]['episode_id'])
            original=[x.read_bytes() for x in (self.path/'manifest.json',self.path/'state.json')]
            body=dict(site_ref=p['site_ref'],safety_confirmed=True,limit=p['limit'],preview_sha256=p['preview_sha256'])
            with self.assertRaises(EvaluationConflict):self.c.start_supplement(self.parent,TYPE2_RECOVERY,dict(body,preview_sha256='0'*64),ACTOR)
            with patch.object(ac.BatchRunner,'run',autospec=True) as run:
                child=self.c.start_supplement(self.parent,TYPE2_RECOVERY,body,ACTOR);self.b.job.join(3)
                self.assertEqual(self.c.start_supplement(self.parent,TYPE2_RECOVERY,body,ACTOR)['id'],child['id'])
                self.assertEqual(run.call_count,1)
                grant=self.b.record(child['id'])[0]['last_simulation_authorization']
                invalid=dict(grant,retry_sources_sha256='a'*64)
                with self.assertRaises(ac.BatchError):ac.validate_site_grant(invalid,self.b.record(child['id'])[0]['manifest'])
            self.assertEqual(original,[x.read_bytes() for x in (self.path/'manifest.json',self.path/'state.json')])
    def test_other_batches_do_not_waive_duplicate_guard(self):
        real_history=self.c.history
        def history(*args,**kwargs):
            seen,counts,child=real_history(*args,**kwargs)
            return seen|{self.failed['case_id']},counts,child
        with patch.object(ac,'checked_qa_failure',return_value=(True,None)),patch.object(self.c,'history',history):
            self.assertEqual(self.get()['specs'],[self.skipped])
