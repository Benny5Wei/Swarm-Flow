"""Operator-only submission of the frozen tail from a retired simulator. No UE or real submissions."""
import copy
import errno
from unittest.mock import patch

from console_portal import automation as ac
from evaluation import EvaluationConflict
from manual_selection import write_json
from site_collection import REMAINING, SITE_GATE, site_plan, site_ref
from test_console_workspace import ACTOR, ConsoleFixture
from test_site_collection import picker


class RemainingTests(ConsoleFixture):
    def setUp(self):
        super().setUp();self.c=self.app.site_campaigns;self.m=self.portal.batches
        session=self.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':3});self.site=self.c.sites.save(picker(session),session)
        self.ref=site_ref(self.site);p=site_plan(self.site)
        first=next(s for s in p['specs'] if s['template_id']=='SFAT-M06-default');p['specs']=[first,*[s for s in p['specs'] if s!=first][:2]]
        parent=self.m.create(dict(pilot_specs=p['specs']),ACTOR,site_plan=p);self.parent=parent['id'];self.items=parent['manifest']['items'];m=parent['manifest']
        _,directory,self.source=self.m.record(self.parent);self.sp=directory/'state.json';item=self.items[0]
        plan=self.app.compile(dict(atomic_spec=first,safety_confirmed=True));req=plan['request'];self.ident,where=self.app.store.create(plan)
        ns=2_000_000_000;names={x['vehicle_name'] for x in req['spawn_positions_ned_m']};n='Drone1';case=first['case_id']
        diag=dict(vehicle_name=n,evidence=dict(timestamp_ns=ns,age_s=0.),observed_evidence={v:dict(lidar_timestamp_ns=ns,lidar_age_s=0.,motion_compensated=True,obstacle_points=2) for v in names},candidates=[{}]*40+[dict(physics_label='landing_grid_v1:flat',minimum_observed_envelope_clearance_m=.91,rejected_by=['observed_approach_or_descent_envelope_blocked'])])
        error=f'AvoidanceError: {n} 原槽位下方无已核准垂直通道，不改降其他位置';q={'pass':False,'error':error,'site_geometry_rejection':None,'site_precontrol_status':'passed','final_landing':{},'finished_at':'2026-01-10T12:00:00+00:00',
            'site_motion':dict(task_id='M06',case_id=case,touchdown_verified=False,samples=0,errors=[]),
            'checks':dict(airborne_initialization_verified=True,site_precontrol_corridor_verified=True,execution_completed=False),
            'obstacle_avoidance':dict(sensor_failures=0,safe_landing=dict(policy='physics_swept_fixed_vertical_slots_v1',stage='not_started',sensor_failures=0,observed_clearance_m=1.05,candidate_diagnostics=[diag])),
            'rgb_sampling':dict(end_timestamp_ns=ns,origin_timestamp_ns=ns,control_samples=1,captured_samples=0)}
        prov=dict(id=self.parent,kind='site_auto',site_ref=self.ref,live_route_gate=SITE_GATE,compiled_plan_sha256=item['compiled_plan_sha256'])
        self.app.store.update(self.ident,status='pending_review',quality=q,provenance=prov);write_json(where/'quality_report.json',q);config=where/'config'
        write_json(config/'airborne-initialization-report.json',{'pass':True,'episode_id':self.ident,'execution_error':error,'initial_state_verified_timestamp_ns':ns,'atomic_start_timestamp_ns':ns,'observations':[dict(vehicles={v:dict(stable=True) for v in names})]})
        write_json(config/'atomic-window.json',dict(atomic_start_timestamp_ns=ns,atomic_end_timestamp_ns=None,completed=False));(where/'actions.jsonl').touch()
        write_json(where/'events.json',[dict(name=s) for s in ['airborne_initial_state_verified','atomic_start','phase_started','error']]); self.where=where
        folder=self.root/'system/console/runtime/local-fixture';folder.mkdir(parents=True);nonce='a'*32
        ev=folder/'capture-streaming-response.json'; rq=folder/'capture-streaming-request.json'
        write_json(config/'capture-streaming-report.json',dict(nonce=nonce,evidence=str(ev),request=str(rq)));write_json(ev,dict(nonce=nonce));write_json(rq,dict(nonce=nonce))
        self.log=folder/'ue.log';self.log.write_text("LogInit:  - this process' id (pid) is 1000000,\n[2026.01.10-12.10.00:000][3]LogWorld: BeginTearingDown for /Game/Map/Big_City_LVL\n")
        for f in ('kill','killpg'):
            mock=patch('site_campaigns.os.'+f,side_effect=ProcessLookupError());mock.start();self.addCleanup(mock.stop)
        self.saved=directory/'episodes'/(case+'.json');write_json(self.saved,self.app.store.get(self.ident)[1]); rows=[dict(case_id=i['case_id'],status='not_started',episode_id=None) for i in self.items]
        rows[0].update(episode_id=self.ident,status='invalid_quality_evidence',server_status='pending_review',post_attempted=True,request=req,normalized_request_sha256=ac.digest(req),quality=q)
        h=ac.digest(m);self.state=dict(mode='real',qa_failure_policy='continue',status='halted',batch_id=m['batch_id'],manifest_sha256=h,items=rows,
            safety_review=dict(mode=SITE_GATE,confirmed=True,id=self.parent,site_ref=self.ref,manifest_sha256=h,preview_sha256=p['preview_sha256']));write_json(self.sp,self.state)

    def preview(self):return self.c.supplement(self.parent,REMAINING)
    def body(self):return dict(site_ref=self.ref,limit=None,safety_confirmed=True,preview_sha256=self.preview()['plan']['preview_sha256'])
    def start(self,body):return self.c.start_supplement(self.parent,REMAINING,body,ACTOR)

    def test_same_order_exact_grant_and_idempotent_child(self):
        before=[x.read_bytes() for x in (self.source,self.sp,self.saved)];body=self.body()
        self.assertEqual(self.preview()['plan']['specs'],[i['request']['atomic_spec'] for i in self.items[1:]])
        with patch('site_campaigns.socket.socket') as sock,patch.object(ac.BatchRunner,'run',autospec=True) as run:
            sock.return_value.__enter__.return_value.connect_ex.return_value=errno.ECONNREFUSED
            ident=self.start(body)['id'];self.m.job.join(5);self.assertEqual(run.call_count,1)
            self.assertEqual(self.start(body)['id'],ident);self.assertEqual(run.call_count,1)
        data=self.m.detail(ident);self.assertEqual(data['manifest']['items'],self.items[1:]);auth=data['last_simulation_authorization'];ac.validate_site_grant(auth,data['manifest'])
        wrong=copy.deepcopy(data['manifest']);wrong['items'].reverse()
        with self.assertRaises(ac.BatchError):ac.validate_site_grant(dict(auth,manifest_sha256=ac.digest(wrong)),wrong)
        self.assertEqual(before,[x.read_bytes() for x in (self.source,self.sp,self.saved)])

    def test_block_unknown_duplicate_changed_compilation_or_unretired_scene(self):
        body=self.body()
        for idx,change in [(0,dict(status='submission_unknown')),(0,dict(requires_manual_scene_check=True)),(1,dict(post_attempted=True)),(1,dict(episode_id=self.ident))]:
            with self.subTest(change=change):
                bad=copy.deepcopy(self.state);bad['items'][idx].update(change);write_json(self.sp,bad)
                with self.assertRaises(EvaluationConflict):self.preview()
        write_json(self.sp,self.state)
        with patch.object(self.c,'history',return_value=({self.items[1]['case_id']},{},None)), self.assertRaises(EvaluationConflict):self.preview()
        with patch.object(ac,'pilot_item',return_value={'changed':True}), self.assertRaises(EvaluationConflict):self.preview()
        with self.assertRaises(EvaluationConflict):self.start(dict(body,preview_sha256='b'*64))
        self.app.scenes.state['status']='ready'
        with self.assertRaises(EvaluationConflict):self.start(body)
        self.app.scenes.state['status']='stopped'
        with patch('site_campaigns.socket.socket') as sock:
            sock.return_value.__enter__.return_value.connect_ex.return_value=0
            with self.assertRaises(EvaluationConflict):self.start(body)
        with patch('site_campaigns.os.killpg',return_value=None), self.assertRaises(EvaluationConflict):self.preview()
        with patch('site_campaigns.os.kill',return_value=None), self.assertRaises(EvaluationConflict):self.preview()
        (self.where/'actions.jsonl').write_text('dispatched\n')
        with self.assertRaises(EvaluationConflict):self.preview()
        (self.where/'actions.jsonl').write_text('');self.log.write_text('no teardown recorded')
        with self.assertRaises(EvaluationConflict):self.preview()
        self.assertEqual(len(list(self.m.root.glob('BATCH_*.json'))),1)
