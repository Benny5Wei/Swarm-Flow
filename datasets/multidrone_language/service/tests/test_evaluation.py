"""Synthetic offline fixtures only. No real flight or formal data are used."""
import copy
import http.client
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import (EvaluationStore, EvaluationRunner, EvaluationInput, EvaluationConflict,
                        validate_batch, onboard, public_case, trajectory, score, digest, audit_sample)


def definition():
    audit = {'task_type':'centroid_goal', 'target_id': 'target-private', 'goal_ned_m': [3, 0, -1], 'goal_radius_m': .2,
             'min_separation_m': 1, 'min_clearance_m': .5, 'formation_windows': [],
             'global_map': {'obstacles': [{'min_ned_m':[10,10,-5], 'max_ned_m':[11,11,0]}]}}
    cases = []
    for cls in ('F','A'):
        a=copy.deepcopy(audit)
        if cls=='F':
            a['formation_windows']=[{'start_s':0,'end_s':.3,'slots':{'Drone1':[0,-1,0],'Drone2':[0,1,0]},'tolerance_m':.1}]
        cases.append({'id':cls+'-test','class':cls,'instruction':'OFFLINE TEST: reach target',
                      'scene_id':'offline-test-only','seed':7,'vehicles':['Drone1','Drone2'],
                      'initial_conditions':{'positions':{'Drone1':[0,-1,-1],'Drone2':[0,1,-1]}},
                      'max_steps':3,'audit':a})
    return {'name':'OFFLINE TEST ONLY','protocol':{'observation_spec':{'rgb':None,'depth':None,'lidar':True},
            'dt_s':.1,'horizon_steps':2,'pipeline_id':'test-pipeline'},'cases':cases}


class FakeEnvironment:
    def __init__(self, adapter):
        self.adapter=adapter;self.tick=0;self.closed=False
    def reset(self, case, protocol, directory):
        self.case,self.protocol=case,protocol
        self.positions=copy.deepcopy(case['initial_conditions']['positions'])
        self.adapter.resets.append(copy.deepcopy(case))
        return {'scenario_sha256':digest({k:case[k] for k in ('scene_id','seed','vehicles','initial_conditions')})}
    def observe(self):
        return {'timestamp_s':self.tick*.1,'audit':self.case['audit'],'overview':'SECRET',
                'vehicles':{n:{'position_ned_m':p,'velocity_ned_mps':[0,0,0],
                    'orientation_xyzw':[0,0,0,1],'lidar':[[5,0,0]],'target_id':'SECRET','global_map':'SECRET'}
                    for n,p in self.positions.items()}}
    def audit_sample(self):
        return {'t_s':self.tick*.1,'positions':self.positions,'collision':False,
                'obstacle_clearance_m':2,'min_inter_vehicle_distance_m':2}
    def execute(self, safe, dt):
        self.positions=copy.deepcopy(safe[0]['positions']);self.tick+=1
    def terminated(self):
        return self.tick==3
    def close(self):
        self.closed=True


class FakePolicy:
    def __init__(self, adapter, role):
        self.adapter,self.role=adapter,role
    @property
    def parameters(self):
        raise AssertionError('Scorer must never inspect model parameters')
    def reset(self, context):
        self.adapter.contexts.append(copy.deepcopy(context))
    def act(self, observation):
        self.adapter.observations.append(copy.deepcopy(observation))
        if self.role==self.adapter.fail_role:
            raise RuntimeError('TEST policy failure')
        points=[]
        for i in (1,2):
            points.append({'t_s':i*.1,'positions':{n:[v['position_ned_m'][0]+i,v['position_ned_m'][1],-1]
                           for n,v in observation['vehicles'].items()}})
        return {'target_id':'target-private','trajectory':points}


class FakePipeline:
    def reset(self, context):
        assert 'audit' not in context and 'initial_conditions' not in context
    def energy(self, raw, obs):
        return raw
    def safety(self, energy, obs):
        return energy


class FakeAdapter:
    def __init__(self, fail_role=None):
        self.fail_role=fail_role;self.resets=[];self.contexts=[];self.observations=[];self.environments=[]
    def metadata(self):
        return {'pipeline_id':'test-pipeline','observation_spec':definition()['protocol']['observation_spec'],
                'policies':{'teacher':'test-teacher-v1','learned':'test-learned-v1','baseline':'test-baseline-v1'}}
    def environment(self):
        env=FakeEnvironment(self);self.environments.append(env);return env
    def policy(self, role):
        return FakePolicy(self,role)
    def pipeline(self):
        return FakePipeline()


class DefinitionTests(unittest.TestCase):
    def test_f_and_a_required(self):
        raw=definition();raw['cases']=raw['cases'][:1]
        with self.assertRaises(EvaluationInput):validate_batch(raw)
    def test_a_template_forbidden(self):
        raw=definition();raw['cases'][1]['audit']['formation_windows']=raw['cases'][0]['audit']['formation_windows']
        with self.assertRaises(EvaluationInput):validate_batch(raw)
    def test_f_slots_required(self):
        raw=definition();raw['cases'][0]['audit']['formation_windows']=[]
        with self.assertRaises(EvaluationInput):validate_batch(raw)
    def test_slot_centroid_zero(self):
        raw=definition();raw['cases'][0]['audit']['formation_windows'][0]['slots']['Drone1'][0]=1
        with self.assertRaises(EvaluationInput):validate_batch(raw)
    def test_bad_numbers_and_unknown_fields(self):
        for dt in (0,True,float('nan'),float('inf'),3):
            raw=definition();raw['protocol']['dt_s']=dt
            with self.subTest(dt=dt),self.assertRaises(EvaluationInput):validate_batch(raw)
        raw=definition();raw['weights']='not allowed'
        with self.assertRaises(EvaluationInput):validate_batch(raw)
    def test_unsupported_task_never_silently_becomes_goal_reaching(self):
        raw=definition();raw['cases'][0]['audit']['task_type']='coverage'
        with self.assertRaises(EvaluationInput):validate_batch(raw)

    def test_map_validation(self):
        raw=definition();raw['cases'][0]['audit']['global_map']={'obstacles':[{}]}
        with self.assertRaises(EvaluationInput):validate_batch(raw)
    def test_shared_horizon_and_timestamps(self):
        protocol=definition()['protocol'];names=['Drone1','Drone2']
        with self.assertRaises(EvaluationInput):trajectory([],names,protocol)
        with self.assertRaises(EvaluationInput):audit_sample({'t_s':99},names,0)
    def test_case_context_excludes_privileged_data(self):
        raw=definition();context=public_case(raw['cases'][0],raw['protocol'])
        self.assertEqual(set(context),{'id','class','instruction','vehicles','protocol'})
        self.assertNotIn('target-private',json.dumps(context))
    def test_onboard_allowlist_nested(self):
        adapter=FakeAdapter();env=adapter.environment();raw=definition();env.reset(raw['cases'][0],raw['protocol'],None)
        observation=onboard(env.observe(),raw['cases'][0]['vehicles'],raw['protocol']['observation_spec'])
        self.assertNotIn('SECRET',json.dumps(observation))
        self.assertEqual(set(observation),{'timestamp_s','vehicles'})
    def test_image_shape_and_metadata_not_leaked(self):
        adapter=FakeAdapter();env=adapter.environment();raw=definition();env.reset(raw['cases'][0],raw['protocol'],None)
        obs=env.observe();spec={'rgb':[2,2],'depth':None,'lidar':False}
        for v in obs['vehicles'].values():v['rgb']={'width':2,'height':2,'data_base64':'TEST','global_map':'SECRET'}
        result=onboard(obs,raw['cases'][0]['vehicles'],spec)
        self.assertEqual(set(result['vehicles']['Drone1']['rgb']),{'width','height','data_base64'})
        obs['vehicles']['Drone1']['rgb']['width']=3
        with self.assertRaises(EvaluationInput):onboard(obs,raw['cases'][0]['vehicles'],spec)


class StoreRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=EvaluationStore(self.temp.name);self.batch=self.store.freeze(definition())
    def run_suite(self,adapter=None):
        adapter=adapter or FakeAdapter();runner=EvaluationRunner(self.store,adapter)
        result=runner.start(self.batch['id']);runner.job.join(5);self.assertFalse(runner.busy())
        return self.store.attempts(self.batch['id']),adapter,result
    def test_content_addressed_no_overwrite(self):
        original=(self.store.root/self.batch['id']/'batch.json').read_bytes()
        self.assertEqual(self.store.freeze(definition())['id'],self.batch['id'])
        self.assertEqual((self.store.root/self.batch['id']/'batch.json').read_bytes(),original)
        raw=definition();raw['cases'][0]['seed']=8
        self.assertNotEqual(self.store.freeze(raw)['id'],self.batch['id'])
    def test_tamper_rejected(self):
        path=self.store.root/self.batch['id']/'batch.json';data=json.loads(path.read_text());data['definition']['name']='tampered';path.write_text(json.dumps(data))
        with self.assertRaises(EvaluationConflict):self.store.batch(self.batch['id'])
    def test_no_adapter_never_runs_or_makes_fake_results(self):
        runner=EvaluationRunner(self.store)
        self.assertFalse(runner.capabilities()['configured'])
        with self.assertRaises(EvaluationConflict):runner.start(self.batch['id'])
        self.assertEqual(self.store.attempts(self.batch['id']),[])
    def test_complete_closed_loop_all_roles_same_cases(self):
        results,adapter,run=self.run_suite()
        self.assertEqual(len(results),6);self.assertEqual(run['scheduled'],6)
        self.assertEqual(len(adapter.observations),18)
        self.assertTrue(all(a['scores']['success'] for a in results))
        self.assertTrue(all(e.closed for e in adapter.environments))
        self.assertEqual(adapter.resets[0],adapter.resets[1]);self.assertEqual(adapter.resets[1],adapter.resets[2])
        self.assertNotIn('target-private',json.dumps(adapter.contexts))
        self.assertNotIn('SECRET',json.dumps(adapter.observations))
        for a in results:
            detail=self.store.detail(self.batch['id'],a['id'])
            self.assertEqual(len(detail['steps']),3)
            self.assertEqual(set(detail['steps'][0]) & {'raw','energy','safe','executed'},{'raw','energy','safe','executed'})
            self.assertEqual(detail['scores']['trajectory_differences']['safe_to_executed']['rmse_m'],0)
    def test_failures_kept_in_denominator(self):
        results,adapter,run=self.run_suite(FakeAdapter('learned'))
        self.assertEqual(len(results),6)
        failed=[a for a in results if a['role']=='learned']
        self.assertTrue(all(a['status']=='failed' and not a['scores']['success'] for a in failed))
        summary=self.store.summary(results)['learned'];self.assertEqual(summary['finished'],2);self.assertEqual(summary['failures'],2);self.assertEqual(summary['success_rate'],0)
    def test_missing_safety_evidence_never_passes(self):
        results,_,_=self.run_suite();detail=self.store.detail(self.batch['id'],results[0]['id'])
        for s in detail['steps']:s['executed']['obstacle_clearance_m']=None
        s=score(detail['case'],detail['attempt'],detail['steps'],detail['initial'])
        self.assertIsNone(s['safe']);self.assertFalse(s['success'])
    def test_between_frames_collision_and_separation_fail(self):
        results,_,_=self.run_suite();detail=self.store.detail(self.batch['id'],results[0]['id'])
        detail['steps'][0]['executed']['min_inter_vehicle_distance_m']=.1
        self.assertIs(score(detail['case'],detail['attempt'],detail['steps'],detail['initial'])['safe'],False)
    def test_a_not_scored_against_template(self):
        results,_,_=self.run_suite();a=next(a for a in results if a['class']=='A');d=self.store.detail(self.batch['id'],a['id'])
        for step in d['steps']:
            step['executed']['positions']['Drone1'][1]=-30;step['executed']['positions']['Drone2'][1]=30
        scored=score(d['case'],d['attempt'],d['steps'],d['initial'])
        self.assertIsNone(scored['f_formation_compliant']);self.assertIs(scored['a_template_required'],False)
        self.assertTrue(scored['success'])
    def test_f_role_assignment_not_permutation_invariant(self):
        results,_,_=self.run_suite();a=next(a for a in results if a['class']=='F');d=self.store.detail(self.batch['id'],a['id'])
        d['steps'][0]['executed']['positions']['Drone1'][1]=1;d['steps'][0]['executed']['positions']['Drone2'][1]=-1
        self.assertIs(score(d['case'],d['attempt'],d['steps'],d['initial'])['f_formation_compliant'],False)
    def test_wrong_target_and_timeout_not_success(self):
        results,_,_=self.run_suite();d=self.store.detail(self.batch['id'],results[0]['id'])
        d['steps'][-1]['target_id']='wrong';d['attempt']['status']='timeout'
        scored=score(d['case'],d['attempt'],d['steps'],d['initial'])
        self.assertIs(scored['target_correct'],False);self.assertFalse(scored['task_completed']);self.assertFalse(scored['success'])
    def test_interrupted_attempt_recovered_and_kept(self):
        results,_,_=self.run_suite();a=results[0];path=self.store.directory(self.batch['id'],a['id'])/'result.json';a['status']='running';path.write_text(json.dumps(a))
        store=EvaluationStore(self.temp.name);d=store.detail(self.batch['id'],a['id'])
        self.assertEqual(d['attempt']['status'],'interrupted');self.assertEqual(len(d['steps']),3);self.assertFalse(d['scores']['success'])
    def test_path_traversal_and_symlink_escape_denied(self):
        results,_,_=self.run_suite();a=results[0];directory=self.store.directory(self.batch['id'],a['id'])
        with self.assertRaises(PermissionError):self.store.artifact(self.batch['id'],a['id'],['..','..','batch.json'])
        (directory/'escape.mp4').symlink_to('/tmp/outside.mp4')
        with self.assertRaises(PermissionError):self.store.artifact(self.batch['id'],a['id'],['escape.mp4'])
    def test_duplicate_rounds_not_overwritten(self):
        self.run_suite();results,_,_=self.run_suite();self.assertEqual(len(results),12);self.assertEqual(len({a['suite_id'] for a in results}),2)
    def test_pipeline_mismatch_rejected_before_scheduling(self):
        adapter=FakeAdapter();metadata=adapter.metadata();metadata['pipeline_id']='changed';adapter.metadata=lambda:metadata
        with self.assertRaises(EvaluationConflict):EvaluationRunner(self.store,adapter).start(self.batch['id'])
        self.assertEqual(self.store.attempts(self.batch['id']),[])
    def test_timeouts_are_retained_in_denominator(self):
        adapter=FakeAdapter();factory=adapter.environment
        def environment():
            env=factory();env.terminated=lambda:False;return env
        adapter.environment=environment
        results,_,_=self.run_suite(adapter)
        self.assertTrue(all(a['status']=='timeout' and not a['scores']['success'] for a in results))
        self.assertEqual(self.store.summary(results)['teacher']['failures'],2)

    def test_stage_failure_keeps_available_raw_and_energy_trace(self):
        adapter=FakeAdapter()
        class FailingPipeline(FakePipeline):
            def safety(self, energy, obs):raise RuntimeError('TEST safety rejection')
        adapter.pipeline=FailingPipeline
        results,_,_=self.run_suite(adapter)
        for attempt in results:
            detail=self.store.detail(self.batch['id'],attempt['id'])
            self.assertEqual(attempt['status'],'failed')
            self.assertIn('raw',detail['steps'][0]);self.assertIn('energy',detail['steps'][0])
            self.assertNotIn('executed',detail['steps'][0])
            self.assertIsNone(detail['scores']['trajectory_differences']['safe_to_executed']['rmse_m'])

    def test_four_stages_are_independent_saved_copies(self):
        adapter=FakeAdapter()
        class MutatingPipeline(FakePipeline):
            def energy(self, raw, obs):
                for point in raw:
                    for position in point['positions'].values():position[2]+=1
                return raw
            def safety(self, energy, obs):
                for point in energy:
                    for position in point['positions'].values():position[2]-=.25
                return energy
        adapter.pipeline=MutatingPipeline
        results,_,_=self.run_suite(adapter)
        d=self.store.detail(self.batch['id'],results[0]['id']);step=d['steps'][0]
        self.assertEqual(step['raw'][0]['positions']['Drone1'][2],-1)
        self.assertEqual(step['energy'][0]['positions']['Drone1'][2],0)
        self.assertEqual(step['safe'][0]['positions']['Drone1'][2],-.25)
        self.assertAlmostEqual(d['scores']['trajectory_differences']['raw_to_energy']['rmse_m'],1)
        self.assertAlmostEqual(d['scores']['trajectory_differences']['energy_to_safe']['rmse_m'],.25)

    def test_teardown_failure_cancels_remaining_attempts(self):
        adapter=FakeAdapter()
        def factory():
            env=FakeEnvironment(adapter)
            def fail_close():raise RuntimeError('TEST freeze failed')
            env.close=fail_close
            return env
        adapter.environment=factory
        results,_,_=self.run_suite(adapter)
        self.assertEqual(sum(a['status']=='failed' for a in results),1)
        self.assertEqual(sum(a['status']=='cancelled' for a in results),5)
    def test_measured_clock_mismatch_is_retained_failure(self):
        adapter=FakeAdapter();factory=adapter.environment
        def environment():
            env=factory();original=env.audit_sample
            def sample():
                result=original();result['t_s']+=10;return result
            env.audit_sample=sample
            return env
        adapter.environment=environment
        results,_,_=self.run_suite(adapter)
        self.assertTrue(all(a['status']=='failed' for a in results))


class HTTPTests(unittest.TestCase):
    def setUp(self):
        from server import App,Server,Handler
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.app=App(self.temp.name,swarm=MagicMock())
        self.server=Server(('127.0.0.1',0),Handler);self.server.app=self.app
        self.server.allowed_hosts={f'127.0.0.1:{self.server.server_port}'}
        self.worker=threading.Thread(target=self.server.serve_forever,daemon=True);self.worker.start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.server.shutdown)
    def request(self,path,method='GET',body=None,headers=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=5)
        conn.request(method,path,body=None if body is None else json.dumps(body),headers={'Content-Type':'application/json',**(headers or {})})
        response=conn.getresponse();data=response.read();status=response.status;conn.close();return status,data
    def test_new_page_and_original_page_coexist(self):
        for path,marker in [('/evaluation','冻结 F/A 评测'),('/evaluation/app.js','formationAt'),('/','missionForm')]:
            status,data=self.request(path);self.assertEqual(status,200);self.assertIn(marker,data.decode())
    def test_freeze_and_detail_routes(self):
        status,data=self.request('/api/evaluation/batches','POST',definition());self.assertEqual(status,201)
        status,data=self.request('/api/evaluation/batches');self.assertEqual(len(json.loads(data)),1)
        status,data=self.request('/api/evaluation/capabilities');self.assertFalse(json.loads(data)['configured'])
    def test_cross_origin_and_bad_definition_rejected(self):
        status,_=self.request('/api/evaluation/batches','POST',definition(),{'Origin':'http://evil.test'})
        self.assertEqual(status,403)
        status,_=self.request('/api/evaluation/batches','POST',{});self.assertEqual(status,400)
    def test_evaluation_mutex_blocks_collection(self):
        with patch.object(self.app.evaluation,'busy',return_value=True):
            from server import Conflict
            from test_service import request
            with self.assertRaises(Conflict):self.app.submit(request())
            with self.assertRaises(Conflict):self.app.start_swarm({})
    def test_start_requires_explicit_confirmation(self):
        status,_=self.request('/api/evaluation/start','POST',{'batch_id':'0'*24})
        self.assertEqual(status,400)


if __name__=='__main__':unittest.main()
