"""Contract/security tests use explicit synthetic fixtures, NOT VLM capability evidence."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from visual_instruction import (InstructionError, ModelUnavailable, SYSTEM_PROMPT,
                                decompose, normalize_request, parse_proposal)
from visual_instruction_inputs import load_observation, safe_file


def request(mode='F'):
    return {'schema': 'rgb-grounded-instruction-request-v1',
            'instruction': '编队绕过左侧房屋' if mode == 'F' else '绕过左侧房屋',
            'instruction_class': mode, 'fleet': ['Drone1', 'Drone2', 'Drone3'],
            'reference_view': {'vehicle_name': 'Drone1', 'camera_name': '0'},
            'formation_contract': {'frame': 'mission_yaw_at_instruction', 'mission_yaw_rad': 0,
                'offsets_m': {'Drone1': [0, -3, 0], 'Drone2': [0, 0, 0], 'Drone3': [0, 3, 0]},
                'max_error_m': .2, 'scope': 'entire_maneuver', 'deformation': 'forbidden'} if mode == 'F' else None,
            'continuation': 'hold_after_clearance', 'source': {'type': 'fpv_video', 'frame_index': 0}}


def proposal(mode='F'):
    return {'status': 'grounded', 'intent': {'action': 'bypass', 'target_phrase': '左侧房屋',
            'target_category': 'building', 'target_relation': 'left', 'relation_frame': 'reference_image',
            'route_side': 'unspecified', 'route_phrase': None, 'route_frame': 'unspecified',
            'formation_requirement': 'maintain_current' if mode == 'F' else 'unconstrained'},
            'candidates': [{'id': 'c1', 'vehicle_name': 'Drone1', 'bbox_xyxy': [.05, .1, .35, .8],
                            'description': 'synthetic contract fixture, not real recognition', 'matches_target': True}],
            'selected_candidate_id': 'c1', 'ambiguities': []}


def observation():
    return {'images': {n: Image.new('RGB', (64, 64), (20, 50, 100)) for n in request()['fleet']},
            'evidence': {'source_kind': 'synthetic_unit_test_only',
                'private_provenance_example': 'SCENE_SECRET_NOT_FOR_MODEL',
                'frames': {n: {'camera_name': '0', 'rgb_sha256': '0'*64} for n in request()['fleet']}}}


class FixtureBackend:
    """No production fixture/fallback path exists. Used only by interface tests."""
    def __init__(self, p=None):
        self.p = p if p is not None else proposal()
        self.payload = None
    def infer(self, payload, images):
        self.payload = payload
        self.images = images
        return {'text': json.dumps(self.p, ensure_ascii=False), 'identity': {'backend': 'synthetic_test_fixture'}}


class ContractTests(unittest.TestCase):
    def run_case(self, r=None, p=None):
        return decompose(r or request(), observation(), FixtureBackend(p))

    def test_left_target_does_not_become_left_route(self):
        out = self.run_case()
        self.assertEqual(out['status'], 'decomposed_preview')
        self.assertEqual(out['proposal']['intent']['target_relation'], 'left')
        self.assertEqual(out['graph']['route_side'], 'unspecified')
        self.assertFalse(out['grounding_verified'])
        self.assertFalse(out['execution_authorized'])
        self.assertIsNone(out['task_success'])

    def test_explicit_route_direction_is_separate(self):
        r, p = request(), proposal()
        r['instruction'] = '编队从房屋左侧绕过'
        p['intent'].update(target_phrase='房屋', target_relation='none', relation_frame='unspecified',
                           route_side='left', route_phrase='左侧', route_frame='reference_heading')
        self.assertEqual(self.run_case(r, p)['graph']['route_side'], 'left')

    def test_repeated_direction_words_need_separate_literal_occurrence(self):
        r,p=request(),proposal()
        r['instruction']='编队从左侧绕过左侧房屋'
        p['intent'].update(route_side='left',route_phrase='左侧',route_frame='reference_heading')
        self.assertEqual(self.run_case(r,p)['status'],'decomposed_preview')

    def test_target_phrase_cannot_be_reused_as_direction(self):
        p = proposal(); p['intent'].update(route_side='left', route_phrase='左侧', route_frame='reference_heading')
        self.assertEqual(self.run_case(p=p)['status'], 'invalid_model_output')

    def test_missing_reference_is_not_world_left(self):
        r = request(); r['reference_view'] = None
        self.assertEqual(self.run_case(r)['status'], 'needs_clarification')

    def test_missing_f_contract_never_defaults_to_line(self):
        r = request(); r['formation_contract'] = None
        out = self.run_case(r)
        self.assertEqual(out['status'], 'needs_clarification'); self.assertIsNone(out['graph'])

    def test_missing_continuation_never_adds_landing(self):
        r = request(); r['continuation'] = None
        self.assertEqual(self.run_case(r)['status'], 'needs_clarification')

    def test_f_contract_preserves_named_roles_yaw_and_scope(self):
        r = request(); r['formation_contract']['mission_yaw_rad'] = 1.2
        out = self.run_case(r)
        self.assertEqual(out['graph']['formation_contract'], r['formation_contract'])
        self.assertIn('UNAUTHORIZED_DEFORMATION', out['graph']['failure_conditions'])
        self.assertIsNone(out['graph']['metric_geometry'])
        self.assertFalse(out['feasibility_verified'])
        self.assertTrue(all(n['state'] == 'blocked_pending_evidence' for n in out['graph']['nodes']))

    def test_a_has_no_formation_template_or_role_cost(self):
        out = self.run_case(request('A'), proposal('A'))
        self.assertIsNone(out['graph']['formation_contract'])
        self.assertEqual(out['graph']['formation_compliance'], 'not_applicable')
        self.assertNotIn('FORMATION', out['graph']['failure_conditions'])

    def test_a_rejects_explicit_f_contract(self):
        r = request('A'); r['formation_contract'] = request()['formation_contract']
        with self.assertRaises(InstructionError): normalize_request(r)

    def test_a_language_formation_conflict(self):
        r = request('A'); r['instruction'] = request()['instruction']
        self.assertEqual(self.run_case(r, proposal())['status'], 'contract_conflict')

    def test_ambiguous_candidates_do_not_hard_select(self):
        p = proposal(); p['candidates'].append({**p['candidates'][0], 'id': 'c2', 'bbox_xyxy': [.55,.1,.95,.8]})
        p.update(status='ambiguous', selected_candidate_id=None, ambiguities=['两栋房屋均符合描述'])
        out = self.run_case(p=p)
        self.assertEqual(out['status'], 'needs_clarification'); self.assertIsNone(out['graph'])

    def test_grounded_cannot_ignore_second_match(self):
        p = proposal(); p['candidates'].append({**p['candidates'][0], 'id': 'c2'})
        self.assertEqual(self.run_case(p=p)['status'], 'invalid_model_output')

    def test_not_visible_does_not_invent_target(self):
        p = proposal(); p.update(status='not_visible', candidates=[], selected_candidate_id=None)
        out = self.run_case(p=p)
        self.assertEqual(out['status'], 'target_not_visible'); self.assertIsNone(out['graph'])

    def test_unsupported_and_deformation_are_not_silently_dropped(self):
        for change in ({'action': 'unsupported'}, {'target_relation': 'other'}, {'formation_requirement': 'change_requested'}):
            with self.subTest(change=change):
                p = proposal(); p['intent'].update(change)
                self.assertEqual(self.run_case(p=p)['status'], 'unsupported')

    def test_cross_camera_target_cannot_replace_anchor(self):
        p = proposal(); p['candidates'][0]['vehicle_name'] = 'Drone2'
        self.assertEqual(self.run_case(p=p)['status'], 'invalid_model_output')

    def test_missing_fleet_and_wrong_camera_rejected(self):
        obs = observation(); del obs['images']['Drone3']
        with self.assertRaises(InstructionError): decompose(request(), obs, FixtureBackend())
        obs = observation(); obs['evidence']['frames']['Drone1']['camera_name'] = 'other'
        with self.assertRaises(InstructionError): decompose(request(), obs, FixtureBackend())

    def test_model_payload_excludes_source_and_private_metadata(self):
        backend = FixtureBackend(); out = decompose(request(), observation(), backend)
        body = json.dumps(backend.payload, ensure_ascii=False)
        self.assertNotIn('SCENE_SECRET_NOT_FOR_MODEL', body)
        self.assertNotIn('frame_index', body)
        self.assertNotIn('private_provenance', body)
        self.assertEqual(set(backend.images), set(request()['fleet']))
        self.assertIn('model_input_sha256', out)

    def test_actual_pixels_and_instruction_bind_input_hash(self):
        first = self.run_case()
        obs = observation(); obs['images']['Drone1'].putpixel((0,0),(255,255,255))
        second = decompose(request(), obs, FixtureBackend())
        self.assertNotEqual(first['model_input_sha256'], second['model_input_sha256'])
        r = request(); r['instruction'] = '请编队绕过左侧房屋'
        self.assertNotEqual(first['model_input_sha256'], self.run_case(r)['model_input_sha256'])

    def test_graph_is_ordered_and_nonexecutable(self):
        out = self.run_case(); seen = set()
        for node in out['graph']['nodes']:
            self.assertTrue(set(node['depends_on']) <= seen); seen.add(node['id'])
        self.assertNotIn('phases', out); self.assertNotIn('waypoints', json.dumps(out))
        self.assertIn('joint_feasibility_verified', out['graph']['nodes'][3]['requires'])

    def test_bad_boxes_unknown_fields_and_privileged_output(self):
        variants = []
        for box in ([.4,.1,.2,.8], [-.1,0,.2,.2], [0,0,1,float('nan')], [True,0,1,1]):
            p = proposal(); p['candidates'][0]['bbox_xyxy'] = box; variants.append(p)
        p = proposal(); p['target_world_ned_m']=[1,2,3]; variants.append(p)
        p = proposal(); p['intent']['depth_m']=5; variants.append(p)
        p = proposal(); p['candidates'][0]['vehicle_name']='overview'; variants.append(p)
        p = proposal(); p['intent']['target_phrase']='右侧汽车'; variants.append(p)
        for p in variants:
            with self.subTest(p=p): self.assertEqual(self.run_case(p=p)['status'], 'invalid_model_output')

    def test_strict_json_rejects_duplicate_markdown_and_explanation(self):
        for raw in ('{"status":"grounded","status":"ambiguous"}', '```json\n{}\n```', '{} trailing', '[]'):
            with self.subTest(raw=raw), self.assertRaises(InstructionError): parse_proposal(raw, request())

    def test_request_rejects_privileged_and_path_inputs(self):
        for extra in ('depth', 'overview', 'target_world_ned_m', 'gold_ast', 'future_frames'):
            r = request(); r[extra] = 'secret'
            with self.subTest(extra=extra), self.assertRaises(InstructionError): normalize_request(r)
        for source in ({'type':'image','path':'/etc/passwd'}, {'type':'rgb_packet','capture_id':'../../xx'},
                       {'type':'fpv_video','frame_index':True}, {'type':'rgb_packet','capture_id':'00000001','depth':1}):
            r = request(); r['source'] = source
            with self.subTest(source=source), self.assertRaises(InstructionError): normalize_request(r)

    def test_formation_rejects_missing_roles_and_unapproved_deformation(self):
        for mutate in (lambda f:f['offsets_m'].pop('Drone3'), lambda f:f.update(deformation='allowed'),
                       lambda f:f.update(scope='observation_only'), lambda f:f.update(mission_yaw_rad=float('inf'))):
            r = request(); mutate(r['formation_contract'])
            with self.assertRaises(InstructionError): normalize_request(r)

    def test_missing_model_has_no_template_fallback(self):
        class Missing:
            def infer(self, *args): raise ModelUnavailable('missing weights')
        out = decompose(request(), observation(), Missing())
        self.assertEqual(out['status'], 'model_unavailable')
        self.assertIsNone(out['proposal']); self.assertIsNone(out['graph'])

    def test_mutations_do_not_change_source_request(self):
        r = request(); before = copy.deepcopy(r); self.run_case(r)
        self.assertEqual(r, before)

    def test_nonvisual_compiler_refuses_semantic_requests_and_wrappers(self):
        from planner import compile_plan, InputError
        from test_service import request as legacy_request
        for key in ('visual_instruction','visual_decomposition','graph','subtask_graph','schema'):
            r = legacy_request(); r[key] = {'anything':'must not be ignored'}
            with self.subTest(key=key), self.assertRaises(InputError): compile_plan(r)
        with self.assertRaises(InputError): compile_plan(request())


def make_video_episode(root):
    import av
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    (root/'config').mkdir(exist_ok=True)
    (root/'manifest.json').write_text(json.dumps({'id':'UI_0123456789abcdef','status':'pending_review','request':{'drone_count':3}}))
    (root/'config/airsim-settings.json').write_text(json.dumps({'Vehicles':{n:{} for n in request()['fleet']}}))
    for name in request()['fleet']:
        folder=root/'video'/name; folder.mkdir(parents=True)
        with av.open(str(folder/'video.mp4'), 'w') as out:
            stream=out.add_stream('mpeg4',rate=30);stream.width=64;stream.height=64;stream.pix_fmt='yuv420p'
            for i in range(2):
                frame=av.VideoFrame.from_image(Image.new('RGB',(64,64),(40+i,80,120)))
                for packet in stream.encode(frame):out.mux(packet)
            for packet in stream.encode(None):out.mux(packet)
        with (folder/'timestamps.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['frame','simulation_timestamp_ns','image_sha256'])
            for i in range(2):w.writerow([i,1_000_000_000+i*33_333_333,'a'*64])
    return root


class InputTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=make_video_episode(Path(self.tmp.name)/'episode')
    def tearDown(self):self.tmp.cleanup()

    def test_real_video_decode_is_onboard_only_and_labeled_lossy(self):
        before={p.relative_to(self.root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.rglob('*') if p.is_file()}
        obs=load_observation(self.root,request())
        self.assertEqual(set(obs['images']),set(request()['fleet']))
        self.assertEqual(obs['evidence']['source_kind'],'historical_lossy_fpv_video_replay')
        self.assertFalse(obs['evidence']['native_sync_certified'])
        self.assertFalse(obs['evidence']['geometry_available'])
        after={p.relative_to(self.root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_missing_future_index_refused(self):
        r=request();r['source']['frame_index']=2
        with self.assertRaises(InstructionError):load_observation(self.root,r)

    def test_wrong_fleet_refused(self):
        r=request('A');r['fleet']=['Drone1','Drone2']
        with self.assertRaises(InstructionError):load_observation(self.root,r)

    def test_timestamp_skew_refused(self):
        p=self.root/'video/Drone3/timestamps.csv';p.write_text(p.read_text().replace('1000000000','2000000000'))
        with self.assertRaises(InstructionError):load_observation(self.root,request())

    def test_active_source_refused(self):
        p=self.root/'manifest.json';m=json.loads(p.read_text());m['status']='collecting';p.write_text(json.dumps(m))
        with self.assertRaises(InstructionError):load_observation(self.root,request())

    def test_external_camera_refused(self):
        p=self.root/'config/airsim-settings.json';s=json.loads(p.read_text());s['Vehicles']['Drone1']['Cameras']={'0':{'External':True}};p.write_text(json.dumps(s))
        with self.assertRaises(InstructionError):load_observation(self.root,request())

    def test_symlinks_and_traversal_refused(self):
        p=self.root/'link.json';p.symlink_to(self.root/'manifest.json')
        for rel in ('link.json','../episode/manifest.json','/etc/passwd'):
            with self.subTest(rel=rel),self.assertRaises(InstructionError):safe_file(self.root,rel)

    def test_unindexed_raw_packet_cannot_bypass_audit(self):
        r=request();r['source']={'type':'rgb_packet','capture_id':'00000001'}
        with self.assertRaises(InstructionError):load_observation(self.root,r)


class HTTPIntegrationTests(unittest.TestCase):
    def setUp(self):
        import test_service
        test_service.HTTPTests.setUp(self)
        self.req=lambda *a,**kw:test_service.HTTPTests.req(self,*a,**kw)
        self.root=make_video_episode(Path(self.tmp.name)/'staging/UI_0123456789abcdef')
        self.app.store.entries['UI_0123456789abcdef']=(self.root,json.loads((self.root/'manifest.json').read_text()))
        self.app.visual_instruction_backend=FixtureBackend()
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.tmp.cleanup()

    def test_existing_api_actual_video_to_semantic_graph_without_collection(self):
        with patch.object(self.app,'submit',side_effect=AssertionError('flight is forbidden')),patch('server.Collector',side_effect=AssertionError('collection forbidden')):
            status,_,body=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'UI_0123456789abcdef','request':request()})
        self.assertEqual(status,200,body)
        out=json.loads(body);self.assertEqual(out['status'],'decomposed_preview')
        self.assertEqual(out['observation']['source_kind'],'historical_lossy_fpv_video_replay')
        self.assertIsNone(self.app.active_id)

    def test_api_rejects_arbitrary_paths(self):
        status,_,_=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'../../etc','request':request()})
        self.assertEqual(status,400)

    def test_api_refuses_when_collection_busy(self):
        with patch.object(self.app,'health',return_value={'any_busy':True}):
            status,_,_=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'UI_0123456789abcdef','request':request()})
        self.assertEqual(status,409)

    def test_preview_reservation_is_visible_and_released(self):
        seen=[]
        original=self.app.visual_instruction_backend.infer
        def capture(*args):
            health=self.app.health()
            seen.append((health['visual_instruction_busy'], health['any_busy'], health['busy_owner']))
            return original(*args)
        with patch.object(self.app.visual_instruction_backend, 'infer', side_effect=capture):
            status,_,_=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'UI_0123456789abcdef','request':request()})
        self.assertEqual(status,200)
        self.assertEqual(seen,[(True,True,'visual_instruction')])
        self.assertFalse(self.app.visual_instruction_busy)

    def test_preview_reservation_released_on_input_error(self):
        with patch('server.load_visual_instruction_observation', side_effect=InstructionError('bad source')):
            status,_,_=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'UI_0123456789abcdef','request':request()})
        self.assertEqual(status,400)
        self.assertFalse(self.app.visual_instruction_busy)

    def test_other_jobs_and_second_preview_refuse_model_reservation(self):
        from server import Conflict
        self.app.visual_instruction_busy=True
        try:
            with self.assertRaises(Conflict): self.app.start_swarm({})
            with self.assertRaises(Conflict): self.app.start_evaluation({'safety_confirmed':True,'batch_id':'test'})
            with patch('server.compile_plan',return_value={'request':{}}):
                with self.assertRaises(Conflict): self.app.submit({})
            status,_,_=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'UI_0123456789abcdef','request':request()})
            self.assertEqual(status,409)
        finally:
            self.app.visual_instruction_busy=False

    def test_visual_page_and_module_are_served_read_only(self):
        for path in ('/visual-instructions/','/visual-instruction.js'):
            status,_,body=self.req(path)
            self.assertEqual(status,200)
            self.assertNotIn(b'/api/collections',body)

    def live_request(self):
        value=request();value['source']={'type':'live_scene_rgb'}
        return {'request':value}

    def capture_http_fixture(self, manager, value, directory):
        # Adapter behavior is tested independently with fake RPC. This fixture
        # tests the real HTTP/persistence path, NOT real-camera capability.
        out=observation()
        for name,image in out['images'].items():out['evidence']['frames'][name]['rgb_sha256']=hashlib.sha256(image.tobytes()).hexdigest()
        directory.mkdir(parents=True,exist_ok=False)
        (directory/'request.json').write_text(json.dumps(value))
        (directory/'input-evidence.json').write_text(json.dumps(out['evidence']))
        for name,image in out['images'].items():image.save(directory/(name+'.input.png'))
        return out

    def test_live_http_persists_hash_bound_nonexecutable_record_without_flight(self):
        with patch('server.capture_owned_rgb',side_effect=self.capture_http_fixture), \
             patch.object(self.app,'submit',side_effect=AssertionError('flight forbidden')), \
             patch('server.Collector',side_effect=AssertionError('collection forbidden')):
            status,_,body=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
        self.assertEqual(status,200,body)
        out=json.loads(body);self.assertEqual(out['status'],'decomposed_preview')
        self.assertFalse(out['execution_authorized']);self.assertFalse(out['research_accepted'])
        directory=Path(self.tmp.name)/'system/visual_instructions'/out['diagnostic_record_id']
        self.assertEqual(json.loads((directory/'result.json').read_text()),out)
        index=json.loads((directory/'evidence-index.json').read_text())
        self.assertIn('implementation/server.py',index['files_sha256'])
        for name,digest in index['files_sha256'].items():
            self.assertEqual(hashlib.sha256((directory/name).read_bytes()).hexdigest(),digest)
        self.assertFalse(self.app.visual_instruction_busy);self.assertIsNone(self.app.active_id)

    def test_http_rgb_evidence_is_read_only_pinned_and_not_arbitrary_files(self):
        with patch('server.capture_owned_rgb',side_effect=self.capture_http_fixture):
            status,_,body=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
        self.assertEqual(status,200)
        ident=json.loads(body)['diagnostic_record_id']
        url=f'/api/visual-instructions/records/{ident}/rgb/Drone1.png'
        status,headers,data=self.req(url)
        self.assertEqual(status,200)
        self.assertTrue(data.startswith(b'\x89PNG'))
        self.assertEqual(headers['Content-Type'],'image/png')
        for name in ('overview','depth','Drone4','server'):
            status,_,_=self.req(f'/api/visual-instructions/records/{ident}/rgb/{name}.png')
            self.assertEqual(status,400)
        directory=Path(self.tmp.name)/'system/visual_instructions'/ident
        (directory/'Drone1.input.png').write_bytes(b'changed')
        self.assertEqual(self.req(url)[0],400)

    def test_live_http_refuses_stopped_scene_and_offline_source(self):
        for body in (self.live_request(),{'request':request()}):
            status,_,_=self.req('/api/visual-instructions/live-decompose','POST',body)
            self.assertEqual(status,400);self.assertFalse(self.app.visual_instruction_busy)

    def test_live_http_reservation_and_model_failure_are_recorded(self):
        def unavailable(*args):
            self.assertTrue(self.app.health()['visual_instruction_busy'])
            raise ModelUnavailable('deliberate test failure')
        with patch('server.capture_owned_rgb',side_effect=self.capture_http_fixture), \
             patch.object(self.app.visual_instruction_backend,'infer',side_effect=unavailable):
            status,_,body=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
        self.assertEqual(status,200,body)
        out=json.loads(body);self.assertEqual(out['status'],'model_unavailable')
        self.assertFalse(out['execution_authorized']);self.assertFalse(self.app.visual_instruction_busy)
        self.assertTrue((Path(self.tmp.name)/'system/visual_instructions'/out['diagnostic_record_id']/'result.json').is_file())

    def test_live_http_capture_error_releases_reservation(self):
        with patch('server.capture_owned_rgb',side_effect=InstructionError('invalid RGB')):
            status,_,_=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
        self.assertEqual(status,400);self.assertFalse(self.app.visual_instruction_busy)

    def test_live_http_busy_rejects_before_camera(self):
        with patch.object(self.app,'health',return_value={'any_busy':True}), \
             patch('server.capture_owned_rgb',side_effect=AssertionError('must not read camera')):
            status,_,_=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
        self.assertEqual(status,409)

    def test_live_http_operator_permission_and_replay_read_permission(self):
        for role,expected in [('viewer',403),('reviewer',403),('operator',200),('admin',200)]:
            actor={'username':'test-user','role':role,'authenticated':True}
            with self.subTest(role=role),patch.object(self.app.accounts,'identity',return_value=actor), \
                 patch('server.capture_owned_rgb',side_effect=self.capture_http_fixture) as capture:
                status,_,body=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
                self.assertEqual(status,expected,body)
                self.assertEqual(capture.call_count,1 if expected==200 else 0)
                status,_,_=self.req('/api/visual-instructions/decompose','POST',{'episode_id':'UI_0123456789abcdef','request':request()})
                self.assertEqual(status,200)

    def test_visual_page_redirects_anonymous_user_to_login(self):
        from console_auth import LoginRequired
        with patch.object(self.app.accounts,'identity',side_effect=LoginRequired('login required')):
            for path in ('/visual-instructions','/visual-instructions/'):
                status,headers,_=self.req(path)
                self.assertEqual(status,303)
                self.assertTrue(headers['Location'].startswith('/login/?next='))
            status,_,_=self.req('/api/visual-instructions/live-decompose','POST',self.live_request())
            self.assertEqual(status,401)

    def test_flight_api_rejects_semantic_payload(self):
        for path in ('/api/plan','/api/collections','/api/scene/start'):
            status,_,_=self.req(path,'POST',request());self.assertEqual(status,400)
        self.assertIsNone(self.app.active_id)


if __name__ == '__main__':unittest.main()
