"""Selection lifecycle integration with an isolated store and fake scene manager."""
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from manual_selection import write_json
from runtime import launch_args_for, picker_environment, SCENES
from server import App, Conflict


class SelectionSessions(unittest.TestCase):
    def test_new_picker_is_blocked_when_backend_source_changed_without_restart(self):
        with patch('server.backend_source_hashes', return_value={'changed':'not_loaded'}):
            self.assertTrue(self.app.health()['selection_backend_restart_required'])
            with self.assertRaisesRegex(Conflict, '尚未重启'):
                self.app.start_selection({'scene_id':'citysample'})
        self.app.scenes.ensure.assert_not_called()

    def setUp(self):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        swarm=MagicMock()
        swarm.busy.return_value=False
        swarm.status.return_value={'busy':False}
        project = self.root / 'CitySample.uproject'
        project.write_text('{}')
        level = self.root / 'Content/Map/Big_City_LVL.umap'
        level.parent.mkdir(parents=True)
        level.write_bytes(b'fixture')
        scene = patch.dict(SCENES, citysample=dict(SCENES['citysample'], project=str(project)))
        scene.start()
        self.addCleanup(scene.stop)
        self.app=App(self.root,swarm=swarm)
        self.app.scenes=MagicMock()
        self.app.scenes.status.return_value={'status':'ready','scene_id':'citysample'}

    def start(self):
        # Only the plugin existence check is replaced; no real engine is invoked.
        with patch('server.Path.is_file', return_value=True), patch('selection_plugin.verify_plugin', return_value={}):
            session=self.app.start_selection({'scene_id':'citysample'},'operator')
        self.app.job.join(2)
        self.assertFalse(self.app.job.is_alive())
        self.ident=session['id']
        return self.app.selections.get(self.ident)

    def test_launch_requires_no_task_and_holds_control_until_cancel(self):
        session=self.start()
        self.assertEqual(session['status'],'selecting')
        self.assertTrue(self.app.busy())
        self.assertEqual(self.app.health()['busy_owner'],'selection')
        args,kwargs=self.app.scenes.ensure.call_args
        self.assertNotIn('instruction',args[0])
        self.assertNotIn('safety_confirmed',args[0])
        request=json.loads(kwargs['selection_request'].read_text())
        self.assertEqual(request['session_id'],self.ident)
        self.assertTrue(Path(request['ready_path']).is_file())
        self.assertEqual(list((self.root/'staging').iterdir()),[])
        with self.assertRaises(Conflict):
            self.app.start_selection({'scene_id':'citysample'})
        self.assertEqual(self.app.cancel_selection(self.ident)['status'],'cancelled')
        self.assertFalse(self.app.busy())
        self.app.scenes.stop.assert_called_once()

    def test_missing_plugin_rejected_before_creating_session(self):
        with patch('server.Path.is_file', return_value=False), self.assertRaises(Conflict):
            self.app.start_selection({'scene_id':'citysample'})
        self.assertIsNone(self.app.selection_active)
        self.app.scenes.ensure.assert_not_called()

    def test_stale_plugin_rejected_before_creating_session(self):
        with patch('server.Path.is_file', return_value=True), \
                patch('selection_plugin.verify_plugin', side_effect=ValueError('插件已过期')), \
                self.assertRaisesRegex(Conflict, '插件已过期'):
            self.app.start_selection({'scene_id':'citysample'})
        self.assertIsNone(self.app.selection_active)
        self.app.scenes.ensure.assert_not_called()

    def test_readiness_withdrawn_after_edit_and_stale_commit_rejected(self):
        self.start()
        path=self.app.selections.directory(self.ident)/'ue-result.json'
        from test_manual_selection_contract import selection_fixture
        result,_=selection_fixture()
        result.update(session_id=self.ident,revision=2)
        result['landmark']['name_en']='Test Surface Region'
        write_json(path,result)
        value=self.app.selection_status(self.ident)
        self.assertEqual(value['status'],'ready')
        self.assertEqual(value['preview']['landmark_name'],'Test Surface Region')
        write_json(path,dict(result,revision=3,state='editing'))
        self.assertEqual(self.app.selection_status(self.ident)['status'],'selecting')
        with self.assertRaises(Conflict):
            self.app.commit_selection(self.ident,{'revision':2})
        self.assertFalse((path.parent/'selection.json').exists())
        self.app.scenes.stop.assert_not_called()

    def test_ready_preview_uses_the_saved_registered_landmark_name(self):
        from test_manual_selection_contract import selection_fixture
        self.start()
        result,_=selection_fixture(existing=True)
        result['session_id']=self.ident
        result['landmark']['name_zh']='本次输入的表面区域'
        write_json(self.app.selections.directory(self.ident)/'ue-result.json',result)
        preview=self.app.selection_status(self.ident)
        self.assertEqual(preview['status'],'ready')
        self.assertEqual(preview['preview']['landmark_origin'],'复用已登记地标')
        selected=self.app.commit_selection(self.ident,{'revision':result['revision']})
        self.assertIn(preview['preview']['landmark_name'],selected['request']['instruction'])
        self.assertNotEqual(preview['preview']['landmark_name'],result['landmark']['name_zh'])

    def test_foreign_result_cannot_become_ready(self):
        self.start()
        path=self.app.selections.directory(self.ident)/'ue-result.json'
        write_json(path,{'schema':'manual-selection-ue-result-v1','session_id':'SEL_'+'0'*16,
                         'revision':1,'state':'ready'})
        self.assertEqual(self.app.selection_status(self.ident)['status'],'selecting')

    def test_loader_failure_releases_reservation(self):
        self.app.scenes.ensure.side_effect=RuntimeError('synthetic launch failure')
        self.start()
        self.assertEqual(self.app.selections.get(self.ident)['status'],'error')
        self.assertFalse(self.app.busy())
        self.app.scenes.stop.assert_called_once()

    def test_user_closing_window_invalidates_session(self):
        self.start()
        self.app.scenes.status.return_value={'status':'error'}
        self.assertEqual(self.app.selection_status(self.ident)['status'],'error')
        self.assertFalse(self.app.busy())

    def test_service_started_before_login_gets_picker_display_at_launch(self):
        with patch.dict(os.environ, {'INVOCATION_ID':'service', 'PATH':'/usr/bin'}, clear=True), \
                patch('runtime.subprocess.run') as show_environment:
            show_environment.return_value.stdout = json.dumps({
                'DISPLAY':':1', 'XAUTHORITY':'/run/user/1000/gdm/Xauthority', 'PATH':'/other'
            })
            env = picker_environment()
            self.assertEqual(env['DISPLAY'], ':1')
            self.assertEqual(env['XAUTHORITY'], '/run/user/1000/gdm/Xauthority')
            self.assertEqual(env['PATH'], '/usr/bin')
            self.assertNotIn('DISPLAY', os.environ)

    def test_visible_selection_mode_preserves_normal_offscreen_collection(self):
        scene=SCENES['citysample']
        normal=launch_args_for(scene,Path('/tmp/settings.json'),Path('/tmp/log'))
        select=launch_args_for(scene,Path('/tmp/settings.json'),Path('/tmp/log'),
                               selection_request=Path('/tmp/manual request.json'))
        self.assertIn('-RenderOffscreen',normal)
        self.assertNotIn('-RenderOffscreen',select)
        self.assertIn('-windowed',select)
        self.assertIn('-ManualSelectionRequest=/tmp/manual request.json',select)
        self.assertIn('-ForceDPCVars=r.RHICmd.ParallelTranslate.Enable=0',select)

    def ready_result(self):
        from test_manual_selection_contract import selection_fixture
        self.start()
        result,_=selection_fixture()
        result['session_id']=self.ident
        write_json(self.app.selections.directory(self.ident)/'ue-result.json',result)
        return result

    def test_commit_load_compile_and_archive_use_one_frozen_snapshot(self):
        result=self.ready_result()
        selected=self.app.commit_selection(self.ident,{'revision':result['revision']})
        self.assertEqual(selected['status'],'selected')
        self.assertFalse(self.app.busy())
        self.app.scenes.stop.assert_called_once()
        self.assertFalse(selected['request']['safety_confirmed'])
        saved=self.app.selections.saved(self.ident)
        request=dict(saved['request'],safety_confirmed=True)
        plan=self.app.compile(request)
        self.assertEqual(plan['collection_type'], 'type2')
        self.assertEqual(self.app.compile(dict(request, collection_type='type2')), plan)
        with self.assertRaisesRegex(ValueError, 'collection_type'):
            self.app.compile(dict(request, collection_type='type1'))
        self.assertEqual(plan['instruction_resolution']['landmark_id'],'citysample.manual.'+self.ident[4:])
        _,directory=self.app.store.create(plan)
        snapshot=json.loads((directory/'config/manual-selection.json').read_text())
        self.assertEqual(snapshot['sha256'],saved['selection_ref']['sha256'])
        self.assertEqual(snapshot,plan['selection_snapshot'])
        stale=copy.deepcopy(request)
        stale['selection_ref']['revision']+=1
        with self.assertRaises(ValueError):
            self.app.compile(stale)
        with self.assertRaises(ValueError):
            self.app.selections.save_snapshot(snapshot)

    def test_invalid_geometry_does_not_close_picker(self):
        result=self.ready_result()
        result['preflight']['pass']=False
        write_json(self.app.selections.directory(self.ident)/'ue-result.json',result)
        with self.assertRaises(ValueError):
            self.app.commit_selection(self.ident,{'revision':result['revision']})
        self.assertTrue(self.app.busy())
        self.app.scenes.stop.assert_not_called()

    def test_edit_during_window_close_is_not_committed(self):
        result=self.ready_result()
        def changed():
            write_json(self.app.selections.directory(self.ident)/'ue-result.json',
                       dict(result,revision=result['revision']+1,state='editing'))
        self.app.scenes.stop.side_effect=changed
        with self.assertRaises(Conflict):
            self.app.commit_selection(self.ident,{'revision':result['revision']})
        self.assertEqual(self.app.selections.get(self.ident)['status'],'error')
        self.assertFalse((self.app.selections.directory(self.ident)/'selection.json').exists())

    def test_service_restart_invalidates_uncommitted_session(self):
        self.start()
        self.app.selections.recover()
        self.assertEqual(self.app.selections.get(self.ident)['status'],'error')

    def test_missing_result_after_close_releases_reservation(self):
        result=self.ready_result()
        path=self.app.selections.directory(self.ident)/'ue-result.json'
        self.app.scenes.stop.side_effect=path.unlink
        with self.assertRaises(FileNotFoundError):
            self.app.commit_selection(self.ident,{'revision':result['revision']})
        self.assertFalse(self.app.busy())
        self.assertEqual(self.app.selections.get(self.ident)['status'],'error')
        self.assertFalse((path.parent/'selection.json').exists())


if __name__=='__main__':
    unittest.main()
