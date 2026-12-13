"""Isolated fixtures for operator-authorized E03-only backfill; never start UE."""
import copy
import errno
from collections import Counter
from unittest.mock import patch

from console_portal import automation as ac
from evaluation import EvaluationConflict
from manual_selection import write_json
from planner import InputError
from site_collection import E03_HEIGHT, E03_TEMPLATES, site_plan, site_ref
from test_console_workspace import ACTOR, ConsoleFixture
from test_site_collection import picker
from type2_fixtures import add_body


class E03SupplementTests(ConsoleFixture):
    def setUp(self):
        super().setUp();self.c=self.app.site_campaigns;self.b=self.portal.batches
        s=self.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':60}); e=picker(s);add_body(e['landmark'])
        e['spawn']['center_world_ned_m'][2]-=4
        e['preflight']['scene_population']['center_ue_cm'][2]+=4*e['coordinate_frame']['world_to_meters']
        self.site=self.c.sites.save(e,s)
        with patch('site_landmark.pass_height_shift',side_effect=InputError('E03 需全队从目标前方起步，且飞行高度位于目标实例的垂直范围内')):
            p=site_plan(self.site,**self.site['options'])
        self.parent=self.b.create({'pilot_specs':p['specs']},ACTOR,site_plan=p)['id']
        with patch.object(ac.BatchRunner,'run',autospec=True):
            self.b.start(self.parent,{},ACTOR,site_consent=True);self.b.job.join(5)
        data,self.directory,self.record=self.b.record(self.parent); m=data['manifest']; grant=data['last_simulation_authorization']
        state=dict(status='completed_pending_review',mode='real',batch_id=m['batch_id'],manifest_sha256=ac.digest(m),safety_review=grant,
                   items=[dict(case_id=i['case_id'],post_attempted=True,server_status='pending_review',episode_id=f'UI_{n:016x}',status='auto_qa_failed') for n,i in enumerate(m['items'])]);self.state=state
        write_json(self.directory/'manifest.json',m);write_json(self.directory/'state.json',state)

    def view(self):return self.c.supplement(self.parent,E03_HEIGHT)

    def test_exact_budget_frozen_consent_and_idempotent_receipt(self):
        p=self.view()['plan'];specs=[s for s in site_plan(self.site,**self.site['options'])['specs'] if s['template_id'] in E03_TEMPLATES]
        selected=[s for t in E03_TEMPLATES for s in [r for r in specs if r['template_id']==t][:3]]
        self.assertEqual(p['specs'],[s for s in specs if s in selected]);self.assertEqual(Counter(s['template_id'] for s in p['specs']),dict.fromkeys(E03_TEMPLATES,3))
        body=dict(safety_confirmed=True,site_ref=site_ref(self.site),limit=6,preview_sha256=p['preview_sha256']);start=lambda raw:self.c.start_supplement(self.parent,E03_HEIGHT,raw,ACTOR)
        before=self.record.read_bytes()
        for edit,err in ((dict(limit=7),ValueError),(dict(limit=True),ValueError),(dict(preview_sha256='0'*64),EvaluationConflict)):
            with self.assertRaises(err):start({**body,**edit})
        with patch('site_campaigns.socket.socket') as sock,patch.object(ac.BatchRunner,'run',autospec=True) as run:
            sock.return_value.__enter__.return_value.connect_ex.return_value=errno.ECONNREFUSED
            ident=start(body)['id'];self.b.job.join(5);self.assertTrue(start(body)['already_exists']);self.assertEqual(run.call_count,1)
        d=self.b.detail(ident);m=d['manifest'];a=d['last_simulation_authorization'];ac.validate_site_grant(a,m);self.assertEqual(before,self.record.read_bytes())
        bad=copy.deepcopy(m);bad['items'].reverse()
        with self.assertRaises(ac.BatchError):ac.validate_site_grant({**a,'manifest_sha256':ac.digest(bad)},bad)
        with self.assertRaises(ac.BatchError):ac.validate_site_grant({**a,'completed_batch_id':ident},m)

    def test_no_inflight_unknown_or_duplicate_cases(self):
        case=self.view()['plan']['specs'][0]['case_id']
        with patch.object(self.c,'history',return_value=({case},{},None)),self.assertRaises(EvaluationConflict):self.view()
        for edits in ({'status':'running'},{'status':'interrupted'},{'manifest_sha256':'0'*64}):
            write_json(self.directory/'state.json',{**self.state,**edits})
            with self.assertRaises(EvaluationConflict):self.view()
        self.state['items'][0]['post_attempted']=False;write_json(self.directory/'state.json',self.state)
        with self.assertRaises(EvaluationConflict):self.view()
