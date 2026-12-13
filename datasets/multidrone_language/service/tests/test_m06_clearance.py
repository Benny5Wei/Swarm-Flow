"""Local fixtures only. No UE, live episode, port listener or flight commands."""
import copy
import errno
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
from unittest.mock import Mock, patch

import numpy as np

import auto_collect as ac
from landing import SafeLanding
from motion_fixtures import kinetic_client
from runtime import SceneManager
from site_collection import SCHEMA as SITE_SCHEMA, SITE_COLLECTOR, SITE_GATE
from site_m06_clearance import SCHEMA, validate_receipt
from test_site_landmark import sample
from test_site_motion import bound


class ClearanceTests(unittest.TestCase):
    def collect(self, when='selection', fault=None, plan=None, ident='UI_'+'1'*16):
        from test_airborne_start import CollectorIntegrationTests
        # Change only the scan in the two landing checks. Airborne initialization remains real code.
        plan=plan or bound('M06-default',n=4,shape='diamond',heading=19); plan['live_route_gate']=SITE_GATE
        req=plan['request']; ids=[p['vehicle_name'] for p in req['spawn_positions_ned_m']]
        origin=req['spawn_positions_ned_m'][-1]; witness=[origin['x']+.837,origin['y'],origin['z']+1]
        round_no=0; original=SafeLanding._refresh_observed
        def refresh(landing,*args):
            nonlocal round_no
            round_no+=1
            return original(landing,*args)
        def setup(manager,avoidance,c,rig):
            manager.process=Mock(pid=333)
            def retire(owned):
                self.assertIs(owned,manager.process);self.assertTrue(c.simIsPause());self.assertEqual(c.armed,set(ids))
                if fault=='reap':raise RuntimeError('isolated exit unconfirmed')
                return dict(pid=333,exit_code=0,scene_stopped=True,rpc_released=True)
            manager.finish_clearance_scene.side_effect=retire
            if fault=='close':rig.restore.side_effect=RuntimeError('camera cleanup failed')
            if fault=='during_close':rig.restore.side_effect=lambda:setattr(c,'simIsPause',lambda:False)
            read=avoidance.read_points.side_effect
            def cloud(client,n,state,pos,ground,**kw):
                _,e=read(client,n,state,pos,ground,**kw)
                blocked=round_no >= (1 if when=='selection' else 2)
                pts=np.array([witness]) if blocked and n==ids[-1] else np.empty((0,3))
                avoidance.world_clouds[n]=pts
                e.update(motion_compensated=True,obstacle_points=len(pts))
                if blocked and n==ids[0] and fault=='lidar':e['lidar_age_s']=1
                if blocked and fault=='pause':c.simIsPause=lambda:False
                if blocked and fault=='collision':c.simGetCollisionInfo=lambda vehicle_name:Mock(has_collided=True,time_stamp=c.stamp)
                return pts,e
            avoidance.read_points.side_effect=cloud
        with tempfile.TemporaryDirectory() as tmp,patch.object(SafeLanding,'_refresh_observed',refresh):
            directory=Path(tmp)/ident;directory.mkdir()
            c,col,q=CollectorIntegrationTests().run_fake(directory,site_plan=plan,client_factory=kinetic_client,configure_fixture=setup)
            self.assertFalse(q['pass']);self.assertFalse(q['checks']['landed_and_disarmed']);self.assertEqual(q['final_landing'],{})
            self.assertFalse(any(event['name']=='landing_descent_verified' for event in col.events))
            if not fault:
                self.assertEqual(q['site_geometry_rejection'],json.loads((directory/'config/m06-clearance-stop.json').read_text()))
            return dict(id=ident,status='pending_review',path=str(directory),request=req,quality=q),col.manager

    def test_collector_and_real_mode_runner_accept_only_documented_refusal(self):
        for step in ('selection','recheck'):
            with self.subTest(step=step):
                e,m=self.collect(step); p=e['quality']['site_geometry_rejection'];self.assertIsNotNone(p,e['quality']['error'])
                self.assertEqual((p['sample_at'],p['vehicle'],p['schema']),(step,'Drone4',SCHEMA))
                self.assertAlmostEqual(p['columns']['Drone4']['clearance_m'],.837)
                m.finish_clearance_scene.assert_called_once();self.assertEqual(ac.checked_qa_failure(e,e['request']),(True,None))
                self.assertFalse(ac.checked_quality(e,e['request'])[0])

    def test_incomplete_evidence_and_cleanup_faults_halt(self):
        for fault in ('lidar','collision','pause','reap','close','during_close'):
            with self.subTest(fault=fault):
                e,m=self.collect(fault=fault)
                self.assertFalse(ac.checked_qa_failure(e,e['request'])[0],e['quality']); self.assertIsNone(e['quality']['site_geometry_rejection'])
                if fault!='reap':m.finish_clearance_scene.assert_not_called()

    def test_receipt_cannot_be_replayed_on_another_case_or_weakened(self):
        e,_=self.collect();req=e['request']
        for path,value in [(('episode_id',),'UI_'+'f'*16),(('case_id',),'other'),(('site_ref',),{}),
            (('reason',),'other'),(('threshold_m',),3),(('sample_at',),'descending'),(('safe_end',),None),
            (('columns','Drone1','lidar','lidar_timestamp_ns'),1),(('columns','Drone4','clearance_m'),1.05),
            (('columns','Drone4','witness'),[0,0,0]),(('columns','Drone4','clearance_m'),float('nan')),
            (('columns','Drone4','witness_source','index'),-1),(('columns','Drone4','points_above_support'),0),
            (('columns','Drone1','label'),'landing_grid_v1:miss'),(('safe_end','fleet','Drone1','stable'),False),
            (('safe_end','case_id'),'other'),(('safe_end','rpc_released'),False),(('safe_end','exit_code'),-9)]:
            with self.subTest(path=path):
                bad=copy.deepcopy(e);node=bad['quality']['site_geometry_rejection']
                for key in path[:-1]:node=node[key]
                node[path[-1]]=value
                self.assertFalse(ac.checked_qa_failure(bad,req)[0])
        self.assertFalse(validate_receipt(dict(e,id='UI_'+'0'*16),req)[0])
        old=copy.deepcopy(e);old['quality'].update(error='AvoidanceError: 原槽位下方无已核准垂直通道',site_geometry_rejection=None)
        self.assertFalse(ac.checked_qa_failure(old,req)[0])

    def test_video_collision_clock_and_cleanup_cannot_be_hidden_under_geometry(self):
        e,_=self.collect('recheck'); req=e['request']
        for path,value in [(('encoded',),{}),(('streams','Drone1','frames'),0),(('encoded','Drone1','width'),1),
                (('checks','no_raw_frame_files'),False),(('checks','all_streams'),False),(('rgb_sampling','end_timestamp_ns'),123),
                (('obstacle_avoidance','collision_detected'),{'vehicle_name':'Drone4'}),(('obstacle_avoidance','sensor_failures'),1),
                (('obstacle_avoidance','safe_landing','stage'),'descending'),(('site_motion','errors'),['drift'])]:
            with self.subTest(path=path):
                bad=copy.deepcopy(e); node=bad['quality']
                for key in path[:-1]:node=node[key]
                node[path[-1]]=value
                self.assertFalse(ac.checked_qa_failure(bad,req)[0])
        self.assertFalse(ac.checked_qa_failure(dict(e,path='/wrong/episode'),req)[0])
        self.assertFalse(ac.checked_qa_failure(dict(e,submitted_at='2099-01-01T00:00:00+00:00'),req)[0])

    def test_owned_scene_requires_same_live_process_clean_exit_and_closed_port(self):
        for fault in (None,'foreign','exited','port','killed','still_owned'):
            with self.subTest(fault=fault):
                m=SceneManager();owned=Mock(pid=12345);m.state.update(status='ready',pid=owned.pid);m.signature='fixture';m.process=owned
                owned.poll.side_effect=[0 if fault=='exited' else None,-9 if fault=='killed' else 0]
                with patch.object(m,'stop') as stop, patch('runtime.socket.socket') as sock:
                    def retire(*,allow_force):
                        self.assertIs(allow_force,False)
                        if fault!='still_owned':m.process=None;m.signature=None;m.state['status']='stopped'
                    stop.side_effect=retire
                    sock.return_value.__enter__.return_value.connect_ex.return_value=0 if fault=='port' else errno.ECONNREFUSED
                    if fault:
                        with self.assertRaises(RuntimeError):m.finish_clearance_scene(Mock() if fault=='foreign' else owned)
                        if fault in ('foreign','exited'):stop.assert_not_called()
                    else:self.assertEqual(m.finish_clearance_scene(owned),dict(pid=12345,exit_code=0,scene_stopped=True,rpc_released=True))

    def test_timed_out_scene_is_not_force_killed_or_signed_off(self):
        m=SceneManager();owned=Mock(pid=333);m.process=owned;m.signature='fixture';m.state.update(pid=333,status='ready')
        owned.poll.return_value=None;owned.wait.side_effect=subprocess.TimeoutExpired('isolated',25)
        with patch('runtime.os.killpg') as sig:
            with self.assertRaises(RuntimeError):m.finish_clearance_scene(owned)
        self.assertEqual(sig.call_count,1);self.assertIs(m.process,owned)

    def test_frozen_two_item_runner_only_advances_after_verified_idle_exit(self):
        from test_airborne_start import CollectorIntegrationTests
        # Real preflight/submit/poll/resume logic. The transport and sensor adapters are in-process only.
        site=sample(); load=lambda _:site
        specs=[bound('M06-default',n=4,shape='diamond',heading=site['heading_degrees'])['request']['atomic_spec']]
        specs.append(dict(specs[0],case_id='LOCAL-second',drone_count=3,formation='column'))
        manifest=ac.prepare_pilot(specs,load)
        for mode in ('continue','halt','ready','missing','foreign'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                rows=[]; api=Mock(test_mode=True,url='memory://m06-test',port=54336)
                def get(path):
                    if path=='/api/collections':return copy.deepcopy(rows)
                    if path=='/api/scenes':return [dict(id='citysample',available=True)]
                    self.assertEqual(path,'/api/health')
                    return dict(ok=True,mode='real',collector_version=SITE_COLLECTOR,site_auto_schema=SITE_SCHEMA,
                        selection_backend_restart_required=False,automation_test_mode=ac.MOCK_MARKER,data_root=tmp,any_busy=False,
                        collection_busy=False,active_id='UI_'+'f'*16 if mode=='foreign' else None,
                        scene=dict(status='ready' if mode=='ready' else 'stopped'))
                def post(path,body):
                    plan=ac.pilot.bind(body,load)
                    if path=='/api/plan':return plan
                    self.assertEqual(path,'/api/collections');ident=f'UI_{len(rows)+1:016x}'
                    if not rows:
                        e,_=self.collect(plan=copy.deepcopy(plan),ident=ident)
                        if mode=='missing':e['quality']['site_geometry_rejection'].pop('safe_end')
                    else:
                        local=Path(tmp)/ident;local.mkdir(); sim=copy.deepcopy(plan);sim['live_route_gate']=SITE_GATE
                        _,_,q=CollectorIntegrationTests().run_fake(local,site_plan=sim,client_factory=kinetic_client)
                        self.assertTrue(q['pass'],q['error']);e=dict(id=ident,request=plan['request'],quality=q,status='pending_review',path=str(local))
                    rows.append(e);return dict(id=ident,plan=plan)
                api.get.side_effect=get;api.post.side_effect=post
                args=dict(load_snapshot=load,qa_failure_policy='halt' if mode=='halt' else 'continue')
                out=Path(tmp)/'batch'; summary=ac.BatchRunner(manifest,api,out,**args).run()
                continued=mode=='continue'
                self.assertEqual(len(rows),2 if continued else 1,summary['stop_reason'])
                self.assertEqual(summary['status'],'completed_pending_review' if continued else 'halted',summary['stop_reason'])
                self.assertEqual(summary['items'][0]['status'],'auto_qa_failed' if mode in ('halt','continue') else 'invalid_quality_evidence')
                self.assertEqual(summary['items'][1]['status'],ac.GOOD if continued else 'not_started')
                self.assertEqual(summary['m06_clearance_skipped'],int(continued));self.assertEqual(summary['auto_qa_pass_pending_review'],int(continued))
                if continued:
                    ac.BatchRunner(manifest,api,out,resume=True,**args).run();self.assertEqual(len(rows),2)
                    saved=out/'episodes'/f'{specs[0]["case_id"]}.json';e=ac.load_json(saved)
                    e['quality']['site_geometry_rejection']['safe_end']=None;ac.atomic_json(saved,e)
                    with self.assertRaises(ac.BatchError):ac.BatchRunner(manifest,api,out,resume=True,**args).run()
                    self.assertEqual(len(rows),2)
