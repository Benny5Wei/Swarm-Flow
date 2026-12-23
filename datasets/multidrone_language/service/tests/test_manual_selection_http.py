"""Real HTTP Handler integration with synthetic UE evidence and no simulator.

Only loopback sockets and a temporary dataset are used. SceneManager is mocked,
and constructing a Collector is an explicit test failure.
"""
import copy
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import urlencode

from manual_selection import write_json
from server import App, DATA, Handler, SCENES, Server
from test_manual_selection_contract import selection_fixture


PASSWORD = 'isolated-http-selection-test-password'


class ManualSelectionHTTP(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='manual-selection-http-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

        # Satisfy only the module-existence gate, inside the temporary project.
        # SceneManager is replaced before App construction, so nothing is loaded.
        project = self.root / 'fake-engine' / 'CitySample.uproject'
        plugin = project.parent / 'Plugins/ManualSceneSelection/Binaries/Linux/libUnrealEditor-ManualSceneSelection.so'
        plugin.parent.mkdir(parents=True)
        plugin.write_bytes(b'OFFLINE TEST FIXTURE; NOT AN ENGINE MODULE')
        # Build freshness is covered separately; this fixture never loads UE.
        plugin_patch = patch('selection_plugin.verify_plugin', return_value={})
        plugin_patch.start()
        self.addCleanup(plugin_patch.stop)
        project.write_text('{}')
        level = project.parent / 'Content/Map/Big_City_LVL.umap'
        level.parent.mkdir(parents=True)
        level.write_bytes(b'OFFLINE TEST FIXTURE')
        scene_patch = patch.dict(SCENES, {'citysample': {**SCENES['citysample'], 'project': str(project)}})
        scene_patch.start()
        self.addCleanup(scene_patch.stop)

        self.scenes = MagicMock(name='isolated_scene_manager')
        self.scenes.status.return_value = {'status': 'ready', 'scene_id': 'citysample'}
        manager_patch = patch('server.SceneManager', return_value=self.scenes)
        manager_patch.start()
        self.addCleanup(manager_patch.stop)
        collector_patch = patch('server.Collector', side_effect=AssertionError('HTTP selection tests must never collect'))
        self.collector = collector_patch.start()
        self.addCleanup(collector_patch.stop)
        swarm = MagicMock(name='isolated_swarm_manager')
        swarm.busy.return_value = False
        swarm.status.return_value = {'busy': False}
        self.app = App(self.root, swarm=swarm, require_auth=True)
        self.addCleanup(self.assert_isolated)

        self.app.accounts.put({'username': 'admin-http', 'password': PASSWORD}, bootstrap=True)
        self.app.accounts.put({'username': 'operator-http', 'password': PASSWORD, 'role': 'operator'})
        self.server = Server(('127.0.0.1', 0), Handler)
        self.server.app = self.app
        self.server.allowed_hosts = {f'127.0.0.1:{self.server.server_port}'}
        self.server.secure_cookie = False
        self.worker = threading.Thread(target=self.server.serve_forever,
                                       kwargs={'poll_interval': .01}, daemon=True)
        self.worker.start()
        self.addCleanup(self.close_server)
        self.operator_cookie = self.login('operator-http')

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(5)
        self.assertFalse(self.worker.is_alive())
        if self.app.job:
            self.app.job.join(2)
            self.assertFalse(self.app.job.is_alive())

    def assert_isolated(self):
        self.collector.assert_not_called()
        self.assertEqual(list((self.root / 'staging').iterdir()), [])

    def call(self, method, path, body=None, cookie=None):
        if cookie is None:
            cookie = self.operator_cookie
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
            connection.request(method, path, body=data,
                               headers={'Content-Type': 'application/json', 'Cookie': cookie})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def call_json(self, method, path, body=None, cookie=None, expected=200):
        status, headers, content = self.call(method, path, body, cookie)
        self.assertEqual(status, expected, content.decode(errors='replace'))
        self.assertEqual(headers['Content-Type'], 'application/json')
        return json.loads(content)

    def login(self, username):
        status, headers, content = self.call('POST', '/api/auth/login',
                                             {'username': username, 'password': PASSWORD}, cookie='')
        self.assertEqual(status, 200, content)
        self.assertIn('HttpOnly', headers['Set-Cookie'])
        return headers['Set-Cookie'].split(';')[0]

    def ready_selection(self):
        created = self.call_json('POST', '/api/selection-sessions', {'scene_id': 'citysample'}, expected=202)
        ident = created['id']
        self.assertEqual(created['actor'], 'operator-http')
        self.assertIn(created['status'], ('loading', 'selecting'))
        self.app.job.join(2)
        self.assertFalse(self.app.job.is_alive())
        selecting = self.call_json('GET', f'/api/selection-sessions/{ident}')
        self.assertEqual(selecting['status'], 'selecting')
        self.assertFalse(selecting['flight_verified'])
        self.scenes.ensure.assert_called_once()
        args, kwargs = self.scenes.ensure.call_args
        self.assertNotIn('instruction', args[0])
        request_path = kwargs['selection_request']
        self.assertTrue(request_path.is_relative_to(self.root))
        launch = json.loads(request_path.read_text())
        self.assertEqual(launch['session_id'], ident)
        self.assertTrue(Path(launch['ready_path']).is_file())

        result, _ = selection_fixture()
        result['session_id'] = ident
        write_json(self.app.selections.directory(ident) / 'ue-result.json', result)
        ready = self.call_json('GET', f'/api/selection-sessions/{ident}')
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['revision'], result['revision'])
        self.assertEqual(ready['preview']['landmark_name'], 'selected surface region')
        self.assertEqual(ready['preview']['center_world_ned_m'], result['spawn']['center_world_ned_m'])
        return ident, ready['revision']

    def committed_selection(self):
        ident, revision = self.ready_selection()
        selected = self.call_json('POST', f'/api/selection-sessions/{ident}/commit', {'revision': revision})
        self.assertEqual(selected['status'], 'selected')
        self.assertFalse(selected['request']['safety_confirmed'])
        self.assertFalse(selected['flight_verified'])
        self.assertFalse(self.app.busy())
        self.scenes.stop.assert_called_once_with()
        return ident, selected

    def test_create_ready_commit_restore_and_compile_through_real_handler(self):
        ident, selected = self.committed_selection()
        reference = selected['selection_ref']
        query = urlencode({key: reference[key] for key in ('revision', 'sha256')})
        canonical = self.call_json('GET', f'/api/selections/{ident}?{query}')
        self.assertEqual(canonical, {'request': selected['request'], 'selection_ref': reference,
                                    'original_instruction': selected['request']['instruction']})
        self.assertEqual(canonical['request']['instruction'],
                         'Fly in a triangular formation to the position in front of the selected surface region, then stop.')
        self.assertEqual(self.call_json('GET', f'/api/selections/{ident}'), canonical)
        self.assertFalse(canonical['request']['safety_confirmed'])

        request = dict(copy.deepcopy(canonical['request']), safety_confirmed=True)
        plan = self.call_json('POST', '/api/plan', request)
        self.assertEqual(plan['request']['selection_ref'], reference)
        self.assertEqual(plan['request']['instruction'], request['instruction'])
        self.assertEqual(plan['instruction_resolution']['original_instruction'], request['instruction'])
        self.assertEqual(plan['instruction_resolution']['landmark_id'], 'citysample.manual.' + ident[4:])
        self.assertEqual(plan['instruction_resolution']['goal_world_ned_xy_m'], [-75., 60.])
        self.assertEqual(plan['selection_snapshot']['ue_evidence']['session_id'], ident)
        self.assertEqual(plan['selection_snapshot']['sha256'], reference['sha256'])
        self.assertEqual(plan['terminal_contract']['completion_trigger'], 'complete_fleet_centroid_arrived_and_stopped')
        self.assertFalse(plan['execution_ready'])
        snapshot = json.loads((self.app.selections.directory(ident) / 'selection.json').read_text())
        self.assertEqual(snapshot, plan['selection_snapshot'])

    def test_queue_saved_configuration_during_selection(self):
        ident, revision = self.ready_selection()
        saved=self.call_json('POST',f'/api/selection-sessions/{ident}/save',{'revision':revision})['saved']
        path='/api/selection-queue/'
        body={'selection_ref':saved['selection_ref']}
        first=self.call_json('POST',path+'add',body)
        self.assertEqual(first,self.call_json('POST',path+'add',body))
        self.assertFalse(first['running'])
        self.call_json('POST',path+'start',{},expected=400)
        self.call_json('POST',path+'start',{'safety_confirmed':True})
        with self.app.lock:self.app.selection_queue.tick()
        q=self.call_json('GET','/api/health')['selection_queue']
        self.assertEqual(q['message'],'等待选点结束')
        self.assertEqual(q['items'][0]['status'],'queued')
        self.call_json('POST',path+'pause',{})
        self.assertEqual(self.call_json('POST',path+'remove',{'id':q['items'][0]['id']})['items'],[])

    def test_native_save_exit_is_consumed_by_server_without_browser_polling(self):
        ident, revision = self.ready_selection()
        directory = self.app.selections.directory(ident)
        write_json(directory/'save-exit-trigger.json', {
            'schema':'manual-selection-save-exit-trigger-v1', 'session_id':ident,
            'revision':revision, 'nonce':'a'*32})
        # No HTTP call after the native button writes its trigger.
        deadline = time.monotonic()+5
        path = directory/'save-exit-response.json'
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue(path.exists())
        response = json.loads(path.read_text())
        self.assertEqual(response['status'], 'saved')
        self.assertIsNone(self.app.selection_active)
        self.scenes.stop.assert_called_once_with()
        rows = self.call_json('GET', '/api/selections')['items']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['selection_ref'], response['selection_ref'])
        self.assertEqual(list((self.root/'staging').iterdir()), [])

    def test_english_landmark_name_with_spaces_is_saved_displayed_and_compiled(self):
        ident, revision = self.ready_selection()
        path = self.app.selections.directory(ident)/'ue-result.json'
        result = json.loads(path.read_text())
        result['revision'] = revision + 1
        result['landmark'].pop('name_zh')
        result['landmark']['name_en'] = 'Blue Mailbox Surface'
        write_json(path, result)
        ready = self.call_json('GET', f'/api/selection-sessions/{ident}')
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['preview']['landmark_name'], 'Blue Mailbox Surface')
        self.assertEqual(ready['preview']['instruction'],
                         'Fly in a triangular formation to the position in front of the Blue Mailbox Surface, then stop.')
        selected = self.call_json('POST', f'/api/selection-sessions/{ident}/commit',
                                  {'revision': result['revision']})
        saved = self.call_json('GET', f'/api/selections/{ident}')
        self.assertEqual(saved['request']['instruction'],
                         'Fly in a triangular formation to the position in front of the Blue Mailbox Surface, then stop.')
        self.assertEqual(self.call_json('GET', '/api/selections')['items'][0]['landmark_name'], 'Blue Mailbox Surface')
        plan = self.call_json('POST', '/api/plan', dict(saved['request'], safety_confirmed=True))
        self.assertEqual(plan['request']['instruction'], saved['request']['instruction'])
        self.assertEqual(plan['selection_snapshot']['landmark_record']['name_en'], 'Blue Mailbox Surface')
        self.assertEqual(plan['selection_snapshot']['sha256'], selected['selection_ref']['sha256'])
        self.assertEqual(plan['terminal_contract']['completion_trigger'], 'complete_fleet_centroid_arrived_and_stopped')
        self.assertFalse(plan['execution_ready'])
        snapshot = json.loads((self.app.selections.directory(ident) / 'selection.json').read_text())
        self.assertEqual(snapshot, plan['selection_snapshot'])

    def test_save_library_reuse_and_preview_routes_do_not_start_capture(self):
        ident, revision = self.ready_selection()
        first = self.call_json('POST', f'/api/selection-sessions/{ident}/save', {'revision':revision})
        self.assertEqual(first['session']['status'], 'ready')
        self.assertNotEqual(first['saved']['id'], ident)
        self.assertEqual(self.app.selection_active, ident)
        self.scenes.stop.assert_not_called()
        again = self.call_json('POST', f'/api/selection-sessions/{ident}/save', {'revision':revision})
        self.assertEqual(first['saved'], again['saved'])
        rows = self.call_json('GET', '/api/selections')['items']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['selection_ref'], first['saved']['selection_ref'])
        self.assertFalse(rows[0]['flight_verified'])
        with patch.object(self.app.selection_previews, 'start') as start, \
                patch.object(self.app.selection_previews, 'status', return_value={'status':'planning'}) as status:
            preview = self.call_json('POST', f'/api/selection-sessions/{ident}/preview', {'revision':revision})
            self.assertEqual(preview['route_preview']['status'], 'planning')
            start.assert_called_once_with(ident, {'revision':revision})
            # The server also polls native triggers independently of HTTP.
            status.assert_any_call(ident, revision, consume_trigger=True)
        self.call_json('POST', f'/api/selection-sessions/{ident}/cancel', {})
        canonical = self.call_json('GET', '/api/selections/'+first['saved']['id'])
        reused = self.call_json('POST', '/api/selection-sessions', {'scene_id':'citysample',
            'source_selection_ref':canonical['selection_ref'], 'reuse':'spawn'}, expected=202)
        self.assertNotEqual(reused['id'], ident)
        self.app.job.join(2)
        _, kwargs = self.scenes.ensure.call_args
        request = json.loads(kwargs['selection_request'].read_text())
        self.assertEqual(request['initial_selection']['session_id'], ident)
        self.assertEqual(request['reuse'], 'spawn')
        self.assertEqual(self.call_json('GET', '/api/selections')['items'], rows)

    def test_stale_revision_and_hash_are_rejected_on_restore_and_plan(self):
        ident, selected = self.committed_selection()
        for key in ('revision', 'sha256'):
            with self.subTest(key=key):
                request = dict(copy.deepcopy(selected['request']), safety_confirmed=True)
                reference = request['selection_ref']
                reference[key] = reference[key] + 1 if key == 'revision' else '0' * 64
                error = self.call_json('POST', '/api/plan', request, expected=400)
                self.assertIn('版本或校验码不匹配', error['error'])
                query = urlencode({field: reference[field] for field in ('revision', 'sha256')})
                error = self.call_json('GET', f'/api/selections/{ident}?{query}', expected=400)
                self.assertIn('版本或校验码不匹配', error['error'])
        restored = self.call_json('GET', f'/api/selections/{ident}')
        self.assertEqual(restored['selection_ref'], selected['selection_ref'])
        self.scenes.ensure.assert_called_once()
        self.scenes.stop.assert_called_once()

    def test_saved_selection_template_loads_and_compiles(self):
        ident, selected = self.committed_selection()
        template = self.call_json('POST', '/api/console/templates',
                                 {'name': '手动选点模板', 'request': selected['request']}, expected=201)
        self.assertEqual(template['created_by'], 'operator-http')
        self.assertEqual(template['request']['selection_ref'], selected['selection_ref'])
        self.assertFalse(template['request']['safety_confirmed'])
        templates = self.call_json('GET', '/api/console/templates')
        loaded = next(value for value in templates if value['id'] == template['id'])
        self.assertEqual(loaded, template)
        plan = self.call_json('POST', '/api/plan', dict(loaded['request'], safety_confirmed=True))
        self.assertEqual(plan['selection_snapshot']['id'], ident)
        self.assertEqual(plan['request']['selection_ref'], selected['selection_ref'])
        self.assertEqual(plan['instruction_resolution']['goal_world_ned_xy_m'], [-75., 60.])
        self.assertFalse(plan['execution_ready'])
        self.scenes.ensure.assert_called_once()
        self.scenes.stop.assert_called_once()

    def test_viewer_cannot_create_commit_or_cancel_selection(self):
        ident, revision = self.ready_selection()
        self.app.accounts.put({'username': 'viewer-http', 'password': PASSWORD, 'role': 'viewer'})
        cookie = self.login('viewer-http')
        routes = [('/api/selection-sessions', {'scene_id': 'citysample'}),
                  (f'/api/selection-sessions/{ident}/commit', {'revision': revision}),
                  (f'/api/selection-sessions/{ident}/cancel', {})]
        for path, body in routes:
            with self.subTest(path=path):
                error = self.call_json('POST', path, body, cookie=cookie, expected=403)
                self.assertIn('没有此操作权限', error['error'])
        visible = self.call_json('GET', f'/api/selection-sessions/{ident}', cookie=cookie)
        self.assertEqual(visible['status'], 'ready')
        self.assertEqual(self.app.selection_active, ident)
        self.assertEqual(len(list(self.app.selections.root.glob('SEL_*'))), 1)
        self.assertFalse((self.app.selections.directory(ident) / 'selection.json').exists())
        self.scenes.stop.assert_not_called()
        self.call_json('POST', f'/api/selection-sessions/{ident}/cancel', {})

    def test_selection_script_is_served_with_real_static_route(self):
        status, headers, content = self.call('GET', '/selection.js')
        self.assertEqual(status, 200)
        self.assertIn(headers['Content-Type'], ('text/javascript', 'application/javascript'))
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(content, (DATA / 'frontend/selection.js').read_bytes())
        self.assertIn(b'export function initSceneSelection', content)
        self.scenes.ensure.assert_not_called()
        self.scenes.stop.assert_not_called()

    def test_air_sim_site_launch_checks_actual_level_and_retains_scene(self):
        from test_site_collection import picker
        level = '/Game/SoulCity/Maps/LV_Soul_Slum'
        project = self.root / 'blocks/Blocks.uproject'
        plugin = project.parent/'Plugins/ManualSceneSelection/Binaries/Linux/libUnrealEditor-ManualSceneSelection.so'
        plugin.parent.mkdir(parents=True)
        plugin.write_bytes(b'offline fixture')
        project.write_text('{}')
        asset = project.parent/'Content/SoulCity/Maps/LV_Soul_Slum.umap'
        asset.parent.mkdir(parents=True)
        asset.write_bytes(b'offline fixture')
        self.scenes.status.return_value = {'status':'ready','scene_id':'soulcity'}
        def activate(request, cancel, *, selection_request):
            self.assertEqual(request['scene_id'],'soulcity')
            self.assertEqual(request['spawn_positions_ned_m'], [dict(vehicle_name='Drone1', x=65,y=-9,z=-2.1)])
            launch = json.loads(selection_request.read_text())
            self.assertEqual(launch['scene_id'],'soulcity')
            self.assertEqual(launch['observer_ned_m'],[65,-9,-6.1])
            result = picker(self.app.selections.get(launch['session_id']))
            result.update(scene_id='soulcity',map_asset=loaded)
            del result['preflight']['scene_population']
            write_json(launch['output_path'],result)
        self.scenes.ensure.side_effect = activate
        url = '/api/selection-sessions'
        with patch.dict(SCENES, soulcity=dict(SCENES['soulcity'],project=str(project))):
            for loaded in ('/Game/Maps/Blocks',level):
                session = self.call_json('POST',url,dict(scene_id='soulcity',mode='site_auto'), expected=202)
                self.app.job.join(2)
                status = self.call_json('GET',url+'/'+session['id'])
                if loaded != level:
                    self.assertEqual(status['status'],'error')
                    self.assertIn('关卡',status['message'])
                    self.assertIsNone(self.app.selection_active)
                    continue
                self.assertEqual(status['status'],'ready')
                self.assertEqual(status['scene_id'],'soulcity')
                directory = self.app.selections.directory(session['id'])
                write_json(directory/'save-exit-trigger.json',dict(schema='manual-selection-save-exit-trigger-v1',
                      session_id=session['id'],revision=status['revision'],nonce='e'*32,action='site_save'))
                self.assertTrue(self.app.consume_selection_save_exit(session['id']))
                self.app.selection_save_worker.join(2)
                site, = self.call_json('GET','/api/sites')['items']
                self.assertEqual(site['scene_id'],'soulcity')
                self.assertFalse(site['site_batch_supported'])
                detail = '/api/sites/'+site['site_ref']['id']
                self.assertIsNone(self.call_json('GET',detail)['plan'])
                with patch.object(self.app.remote,'enqueue') as enqueue:
                    self.call_json('POST',detail+'/remote',dict(site_ref=site['site_ref']),expected=409)
                    enqueue.assert_not_called()

    def test_set_site_landmark_name_is_a_versioned_edit_not_a_save(self):
        from test_site_collection import picker
        session=self.call_json('POST','/api/selection-sessions',{'scene_id':'citysample','mode':'site_auto'},expected=202)
        self.app.job.join(2);ident=session['id'];url='/api/selection-sessions/'+ident;directory=self.app.selections.directory(ident)
        self.assertIsNone(session['site_options']['limit'])
        self.assertIsNone(json.loads((directory/'ue-request.json').read_text())['site_options']['limit'])
        result=picker(session);result['state']='editing';rev=result['revision'];label='Blue Mailbox (A-2)'
        body={'revision':rev,'name_en':' '+label+' '}; edit=url+'/landmark-name'; output=directory/'ue-result.json'
        self.call_json('POST',edit,body,expected=409)  # picker is open but no result yet
        before_pick=dict(result);del before_pick['landmark'];write_json(output,before_pick)
        self.assertIsNone(self.call_json('GET',url)['preview']);self.call_json('POST',edit,body,expected=409)
        write_json(output,result);before=output.read_bytes();mail=directory/f'landmark-name-{rev}.json'
        self.assertEqual(self.call_json('GET',url)['preview']['landmark_name'],'selected surface region')
        self.app.accounts.put({'username':'name-viewer','password':PASSWORD,'role':'viewer'})
        self.call_json('POST',edit,body,cookie=self.login('name-viewer'),expected=403)
        self.call_json('POST',edit,dict(body,revision=rev-1),expected=409)
        for invalid in (dict(body,name_en='red\nmailbox'),dict(body,name_en=''),dict(body,revision=True),dict(body,start=True)):
            self.call_json('POST',edit,invalid,expected=400)
        self.assertFalse(mail.exists())
        receipt=self.call_json('POST',edit,body,expected=202)
        self.assertEqual(receipt,{'status':'queued','session_id':ident,'revision':rev,'name_en':label})
        self.assertEqual(self.call_json('POST',edit,body,expected=202),receipt)
        self.call_json('POST',edit,dict(body,name_en='Different'),expected=409)
        hit=result['landmark']['hit_record'];command=json.loads(mail.read_text())
        self.assertEqual(command,dict(schema='site-landmark-name-v1',session_id=ident,revision=rev,
                             component_path=hit['component_path'],hit_item=hit['hit_item'],name_en=label))
        self.assertEqual(output.read_bytes(),before);self.assertEqual(self.call_json('GET','/api/sites')['items'],[])
        # Only the UE writer can acknowledge it. Replay that response without starting a simulator.
        result['landmark']['name_en']=command['name_en'];result.update(revision=rev+1,name_applied_from_revision=rev)
        write_json(output,result);preview=self.call_json('GET',url)['preview']
        self.assertEqual(preview,{'landmark_name':label,'landmark_actor':hit['actor_name'],'name_applied_from_revision':rev})
        self.call_json('POST',edit,body,expected=409)
        result['state']='ready';write_json(output,result);self.call_json('POST',edit,dict(body,revision=rev+1),expected=409)
        write_json(directory/'save-exit-trigger.json',{'schema':'manual-selection-save-exit-trigger-v1','session_id':ident,
                   'revision':rev+1,'nonce':'e'*32,'action':'site_save'})
        response=directory/'save-exit-response.json';deadline=time.monotonic()+5
        while not response.exists() and time.monotonic()<deadline:time.sleep(.02)
        self.assertEqual(json.loads(response.read_text())['status'],'saved')
        site=self.call_json('GET','/api/sites')['items'][0];self.assertEqual(site['landmark_name'],label)
        plan=self.call_json('GET','/api/sites/'+site['site_ref']['id'])['plan']
        self.assertIsNone(plan['limit']);self.assertGreater(len(plan['specs']),20);self.assertEqual(plan['budget_deferred'],0)
        self.assertEqual(site['target'],hit['actor_name']);self.call_json('POST',edit,dict(body,revision=rev+1),expected=409)
        self.assertFalse(list(self.app.portal.batches.root.glob('BATCH_*.json')))

    def test_site_detail_is_read_only_and_start_requires_role_and_current_preview(self):
        from test_site_collection import picker
        from site_collection import site_ref
        session=self.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':2})
        site=self.app.site_campaigns.sites.save(picker(session),session);ref=site_ref(site)
        self.app.accounts.put({'username':'viewer-site','password':PASSWORD,'role':'viewer'})
        viewer=self.login('viewer-site'); url='/api/sites/'+ref['id']
        self.assertEqual(self.call_json('GET','/api/sites',cookie=viewer)['items'][0]['site_ref'],ref)
        plan=self.call_json('GET',url,cookie=viewer)['plan'];self.assertEqual(len(plan['specs']),2)
        body={'site_ref':ref,'safety_confirmed':True,'preview_sha256':plan['preview_sha256']}
        self.call_json('POST',url+'/start',body,cookie=viewer,expected=403)
        self.call_json('POST',url+'/start',dict(body,preview_sha256='a'*64),expected=409)
        self.call_json('POST',url+'/start',dict(body,site_ref=dict(ref,sha256='0'*64)),expected=400)
        self.call_json('POST',url+'/start',dict(body,safety_review={'confirmed':True}),expected=400)
        self.call_json('GET','/api/sites/SITE_0000000000000000',expected=404)
        self.assertEqual(self.call('GET','/site-collection.js',cookie=viewer)[2],(DATA/'frontend/site-collection.js').read_bytes())
        self.assertFalse(list(self.app.portal.batches.root.glob('BATCH_*.json')));self.scenes.ensure.assert_not_called()

    def test_supplement_http_preview_is_read_only_and_requires_operator_to_start(self):
        from site_collection import site_ref, site_plan
        from test_site_collection import picker
        from console_portal import automation as ac
        session=self.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':1})
        site=self.app.site_campaigns.sites.save(picker(session),session);ref=site_ref(site)
        m=self.app.portal.batches;p=site_plan(site,limit=1)
        parent=m.create({'pilot_specs':p['specs']},{'username':'operator-http','role':'operator'},site_plan=p)
        ident=parent['id'];mf=parent['manifest'];url='/api/console/batches/'+ident+'/type2-supplement'
        self.call_json('GET',url+'?limit=40',expected=409)
        _,directory,_=m.record(ident);sha=ac.digest(mf)
        write_json(directory/'state.json',dict(mode='real',status='completed_pending_review',batch_id=mf['batch_id'],
            manifest_sha256=sha,safety_review=dict(id=ident,mode=ac.SITE_GATE,site_ref=ref,confirmed=True,manifest_sha256=sha),
            items=[dict(case_id=p['specs'][0]['case_id'],status='auto_qa_failed',post_attempted=True,episode_id='UI_'+'f'*16)]))
        self.app.accounts.put({'username':'viewer-supp','password':PASSWORD,'role':'viewer'})
        viewer=self.login('viewer-supp');preview=self.call_json('GET',url+'?limit=40',cookie=viewer)
        self.assertIsNone(preview['batch_id']);self.assertEqual(preview['plan']['type_counts']['type2'],21)
        body=dict(site_ref=ref,preview_sha256=preview['plan']['preview_sha256'],limit=40,safety_confirmed=True)
        self.call_json('GET',url+'?limit=41',expected=400)
        self.call_json('POST',url,body,cookie=viewer,expected=403)
        self.call_json('POST',url,dict(body,preview_sha256='a'*64),expected=409)
        self.assertEqual(len(list(m.root.glob('BATCH_*.json'))),1)
        with patch.object(ac.BatchRunner,'run',autospec=True) as runner:
            child=self.call_json('POST',url,body,expected=202)['id'];m.job.join(5)
            self.assertEqual(self.call_json('POST',url,body,expected=202)['id'],child)
            self.assertEqual(runner.call_count,1)
        self.assertEqual(self.call_json('GET',url)['batch_id'],child)
        motion='/api/console/batches/'+ident+'/motion-supplement';new=self.call_json('GET',motion+'?limit=4',cookie=viewer)
        self.assertIsNone(new['batch_id']);self.assertEqual(new['plan']['scope'],'motion_supplement');self.assertEqual(new['plan']['type_counts']['type2'],0)
        mb=dict(body,limit=4,preview_sha256=new['plan']['preview_sha256'])
        self.assertEqual(len(self.call_json('GET',motion+'?limit=21')['plan']['specs']),21)
        self.assertIsNone(self.call_json('GET',motion)['plan']['limit'])
        self.call_json('POST',motion,mb,cookie=viewer,expected=403);self.call_json('POST',motion,dict(mb,safety_confirmed=False),expected=400)
        self.call_json('POST',motion,dict(mb,preview_sha256=body['preview_sha256']),expected=409)
        with patch.object(ac.BatchRunner,'run',autospec=True) as runner:
            motion_child=self.call_json('POST',motion,mb,expected=202)['id'];m.job.join(5)
            self.assertEqual(self.call_json('POST',motion,mb,expected=202)['id'],motion_child);self.assertEqual(runner.call_count,1)
        self.assertNotEqual(child,motion_child);self.assertEqual(self.call_json('GET',motion,cookie=viewer)['batch_id'],motion_child)
        self.assertEqual(self.call_json('GET',motion)['plan']['limit'],4)
        self.call_json('POST',motion,dict(mb,limit=None),expected=409)
        self.assertEqual(self.call_json('GET',url)['batch_id'],child)
        self.scenes.ensure.assert_not_called()


if __name__ == '__main__':
    unittest.main()
