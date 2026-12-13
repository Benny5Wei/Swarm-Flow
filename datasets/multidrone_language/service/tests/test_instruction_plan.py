"""Unified /api/plan routing: offline fixtures only, no simulator or GPU."""
import copy
import http.client
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from instruction_plan import CONTEXT_SCHEMA, SCHEMA, resolve_plan_request
from planner import compile_plan, InputError
from server import Handler, Server, Conflict
from console_auth import LoginRequired
from test_console_workspace import ConsoleFixture, PASSWORD
from test_service import request
from test_visual_instruction import request as visual_request


def visual_raw(category='F',source='live_scene_rgb'):
    r=request(category=category,text='编队绕过左侧房屋' if category=='F' else '观察左侧房屋')
    r.pop('safety_confirmed');r.pop('spawn_positions_ned_m')
    v=visual_request(category);v['source']={'type':source}
    r['visual_context']={k:copy.deepcopy(v[k]) for k in ('source','reference_view','formation_contract','continuation')}
    r['visual_context']['schema']=CONTEXT_SCHEMA
    if source=='fpv_video':
        r['visual_context']['source']['frame_index']=0
        r['visual_context']['episode_id']='UI_0123456789abcdef'
    return r


class RouteTests(unittest.TestCase):
    def test_all_legacy_scripts_unchanged(self):
        for n in range(1,11):
            for category,text in [('F',f'{n}架无人机一字起飞3米，向左平移5米，向右移动5米，悬停1秒，然后落地。'),('A',f'{n}架无人机起飞3米，向左飞行5米，向右飞行5米，然后落地。')]:
                raw=request(n,category,text);route,value=resolve_plan_request(raw)
                self.assertEqual(route,'script');self.assertEqual(compile_plan(value),compile_plan(raw))
    def test_unknown_objects_and_unsupported_never_shorten_to_script(self):
        for text in ['编队绕过左侧房屋','编队从右侧绕过左侧房屋','观察空中的紫色大象','给左侧房屋涂色','不要靠近左侧房屋','起飞3米，绕过左侧房屋，然后落地。','起飞3米，观察蓝色旗帜，然后降落。','靠近红色浮标','右转90度']:
            raw=request(text=text);route,out=resolve_plan_request(raw)
            self.assertEqual(route,'clarify',text);self.assertEqual(out['schema'],SCHEMA)
            self.assertFalse(out['execution_authorized']);self.assertFalse(out['model_invoked']);self.assertFalse(out['observation_captured'])
            self.assertNotIn('phases',out)
    def test_bad_legacy_order_or_safety_still_fails_old_compiler(self):
        for text in ['3架无人机一字起飞3米','3架无人机一字起飞3米，落地，再向前5米','3架无人机一字起飞300米，落地']:
            route,raw=resolve_plan_request(request(text=text));self.assertEqual(route,'script')
            with self.assertRaises(InputError):compile_plan(raw)
        raw=request();raw['safety_confirmed']=False
        route,value=resolve_plan_request(raw);self.assertEqual(route,'script')
        with self.assertRaises(InputError):compile_plan(value)
    def test_missing_context_clarifies_without_flight_fields(self):
        raw=visual_raw();del raw['visual_context'];route,out=resolve_plan_request(raw)
        self.assertEqual(route,'clarify');self.assertEqual(len(out['required_fields']),4)
        self.assertEqual(out['request']['instruction'],raw['instruction'])
    def test_null_context_fields_ask_not_guess(self):
        raw=visual_raw()
        for k in ['reference_view','formation_contract','continuation']:raw['visual_context'][k]=None
        route,out=resolve_plan_request(raw);self.assertEqual(route,'clarify');self.assertEqual(len(out['required_fields']),3)
    def test_context_preserves_explicit_contract_and_full_fleet(self):
        raw=visual_raw();original=copy.deepcopy(raw);route,out=resolve_plan_request(raw)
        self.assertEqual(route,'visual');self.assertEqual(out['request']['fleet'],['Drone1','Drone2','Drone3'])
        self.assertEqual(out['request']['formation_contract'],raw['visual_context']['formation_contract']);self.assertEqual(raw,original)
    def test_replay_frame_zero_and_episode(self):
        route,out=resolve_plan_request(visual_raw(source='fpv_video'))
        self.assertEqual(route,'visual');self.assertEqual(out['episode_id'],'UI_0123456789abcdef')
        self.assertEqual(out['request']['source']['frame_index'],0)
    def test_A_no_invented_formation(self):
        route,out=resolve_plan_request(visual_raw('A'));self.assertEqual(route,'visual');self.assertIsNone(out['request']['formation_contract'])
    def test_invalid_sources_paths_context_or_execution_flags_fail(self):
        for mutation in [lambda c:c.update(schema='evil'),lambda c:c.update(execution_authorized=True),lambda c:c.update(source={'type':'depth'}),lambda c:c.update(episode_id='UI_0123456789abcdef'),lambda c:c.update(reference_view={'vehicle_name':'Drone9','camera_name':'0'}),lambda c:c.pop('continuation')]:
            raw=visual_raw();mutation(raw['visual_context'])
            with self.assertRaises(ValueError):resolve_plan_request(raw)
        raw=visual_raw(source='fpv_video');raw['visual_context']['episode_id']='../../private'
        with self.assertRaises(ValueError):resolve_plan_request(raw)
    def test_reserved_semantic_results_never_compile(self):
        for k in ['visual_instruction_ui','schema','execution_authorized','formation_contract','graph','plan_resolution']:
            raw=request();raw[k]={}
            with self.assertRaises(InputError):resolve_plan_request(raw)
        for raw in [visual_raw(),{**request(),'visual_context':{}}]:
            with self.assertRaises(InputError):compile_plan(raw)
    def test_old_context_cannot_force_plain_text_into_visual_model(self):
        raw=request();raw['visual_context']=visual_raw()['visual_context'];route,value=resolve_plan_request(raw)
        self.assertEqual(route,'script');self.assertNotIn('visual_context',value);self.assertEqual(compile_plan(value),compile_plan(request()))
    def test_bad_common_counts_and_types_rejected(self):
        for k,v in [('drone_count',True),('drone_count',3.5),('drone_count',11),('instruction',{}),('instruction_class','X'),('scene_id','other'),('instruction','两架无人机绕过左侧房屋')]:
            raw=visual_raw();raw[k]=v
            with self.assertRaises(InputError):resolve_plan_request(raw)


class AppTests(ConsoleFixture):
    def test_no_context_no_rgb_no_model_no_submit(self):
        raw=visual_raw();del raw['visual_context']
        with patch.object(self.app,'visual_decompose_live') as live,patch.object(self.app,'submit') as submit:
            result=self.app.plan(raw,Mock())
            self.assertEqual(result['status'],'needs_clarification');live.assert_not_called();submit.assert_not_called()
    def test_live_authorize_before_any_capture(self):
        denied=Mock(side_effect=PermissionError('no operate'))
        with patch.object(self.app,'visual_decompose_live') as live:
            with self.assertRaises(PermissionError):self.app.plan(visual_raw(),denied)
            live.assert_not_called()
    def test_replay_does_not_need_operate(self):
        authorize=Mock(side_effect=AssertionError('read route'))
        with patch.object(self.app,'visual_decompose',return_value={'fixture':True}) as replay:
            self.assertEqual(self.app.plan(visual_raw(source='fpv_video'),authorize),{'fixture':True})
            self.assertEqual(replay.call_count,1);authorize.assert_not_called()
    def test_model_error_never_falls_back_to_compiler_or_submit(self):
        for result in ['unsupported','model_unavailable','target_not_visible','invalid_model_output']:
            with patch.object(self.app,'visual_decompose_live',return_value={'status':result}),patch('server.compile_plan',side_effect=AssertionError('fallback')):
                self.assertEqual(self.app.plan(visual_raw(),Mock())['status'],result)
        with patch.object(self.app,'visual_decompose_live',side_effect=Conflict('busy')),patch('server.compile_plan',side_effect=AssertionError('fallback')):
            with self.assertRaises(Conflict):self.app.plan(visual_raw(),Mock())


class HTTPTests(ConsoleFixture):
    def setUp(self):
        super().setUp();self.app.accounts.put({'username':'admin-test','password':PASSWORD},bootstrap=True)
        self.app.accounts.put({'username':'viewer-test','password':PASSWORD,'role':'viewer'})
        self.server=Server(('127.0.0.1',0),Handler);self.server.app=self.app
        self.server.allowed_hosts={f'127.0.0.1:{self.server.server_port}'}
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.server.shutdown)
        token=self.app.accounts.login({'username':'viewer-test','password':PASSWORD},'127.0.0.1')
        self.cookie=f'swarm_session={token}'
    def post(self,path,raw):
        con=http.client.HTTPConnection('127.0.0.1',self.server.server_port)
        con.request('POST',path,body=json.dumps(raw),headers={'Cookie':self.cookie,'Content-Type':'application/json'})
        res=con.getresponse();body=res.read();con.close();return res.status,json.loads(body)
    def test_viewer_can_parse_legacy_and_clarify_but_not_take_live_RGB(self):
        self.assertEqual(self.post('/api/plan',request())[0],200)
        raw=visual_raw();ctx=raw.pop('visual_context')
        self.assertEqual(self.post('/api/plan',raw)[1]['status'],'needs_clarification')
        with patch.object(self.app,'visual_decompose_live') as live:
            raw['visual_context']=ctx;status,_=self.post('/api/plan',raw)
            self.assertEqual(status,403);live.assert_not_called()
    def test_viewer_replay_uses_existing_read_route(self):
        result={'schema':'rgb-grounded-instruction-preview-v1','diagnostic_record_id':'VI_0123456789abcdef','status':'model_unavailable'}
        with patch.object(self.app,'visual_decompose',return_value=result) as replay:
            self.assertEqual(self.post('/api/plan',visual_raw(source='fpv_video')),(200,result));self.assertEqual(replay.call_count,1)
    def test_ordered_visual_semantics_use_the_same_plan_endpoint_without_flight_fallback(self):
        from test_visual_instruction_ordered import ordered_case
        from test_visual_instruction import FixtureBackend, observation
        from visual_instruction import decompose
        r, proposal = ordered_case()
        raw = visual_raw(source='fpv_video'); raw['instruction'] = r['instruction']
        def read_only_decompose(payload):
            self.assertEqual(payload['request'], r)
            result = decompose(payload['request'], observation(), FixtureBackend(proposal))
            result['diagnostic_record_id'] = 'VI_0123456789abcdef'  # synthetic persisted-record stand-in
            return result
        with patch.object(self.app, 'visual_decompose', side_effect=read_only_decompose), \
             patch('server.compile_plan', side_effect=AssertionError('no legacy compiler fallback')), \
             patch.object(self.app, 'submit', side_effect=AssertionError('no flight submit')):
            status, result = self.post('/api/plan', raw)
        self.assertEqual(status, 200)
        self.assertEqual(result['status'], 'decomposed_preview')
        self.assertEqual(len(result['task_contract']['instruction_steps']), 2)
        self.assertFalse(result['execution_authorized'])
    def test_execute_paths_reject_visual_context_even_for_plain_script(self):
        self.cookie='swarm_session='+self.app.accounts.login({'username':'admin-test','password':PASSWORD},'127.0.0.1')
        for path in ['/api/collections','/api/scene/start']:
            for raw in [visual_raw(),{**request(),'visual_context':{}}]:
                self.assertEqual(self.post(path,raw)[0],400)

if __name__=='__main__':unittest.main()
