import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from selection_queue import SelectionQueue


class QueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = app = MagicMock()
        app.root = Path(tmp.name)
        app.selection_active = 'picker'
        app.active_id = None
        app.job = None
        for owner in (app, app.portal.batches, app.evaluation, app.swarm):
            owner.busy.return_value = False
        app.selections.load_snapshot.return_value = {
            'request':{'instruction':'English label', 'initial_state':{'formation':'triangle','center_world_ned_m':[0,1,2]},'drone_count':3},
            'landmark_record':{'name_en':'White car'}}
        app.submit.side_effect = [{'id':'a'},{'id':'b'},{'id':'c'}]
        app.store.get.return_value=(None,{'status':'collecting'})
        self.queue = SelectionQueue(app)

    def edit(self, op, **body):
        return self.queue.edit(op,body,'operator')

    def add(self, letter):
        self.edit('add',selection_ref={'id':letter,'revision':1,'sha256':letter*64})

    def test_run_wait_edit_pause_and_finish(self):
        self.add('a');self.add('a');self.add('b');self.add('c')
        self.assertEqual(self.queue.view()['collection_type'], 'type2')
        a,b,c = self.queue.items
        self.edit('up',id=c['id']);self.edit('remove',id=b['id'])
        self.queue.tick();self.app.submit.assert_not_called()
        with self.assertRaises(ValueError):self.edit('start')
        self.edit('start',safety_confirmed=True);self.queue.tick()
        self.assertEqual(self.queue.note,'等待选点结束');self.app.submit.assert_not_called()
        self.app.selection_active = None
        self.queue.tick();self.app.active_id='a';self.app.job=MagicMock()
        self.app.job.is_alive.return_value=True
        self.add('b');self.edit('down',id=c['id']);self.edit('pause');self.queue.tick()
        with self.assertRaises(ValueError):self.edit('remove',id=a['id'])
        self.app.job.is_alive.return_value=False
        self.app.store.get.return_value=(None,{'status':'pending_review','quality':{'pass':True}})
        self.queue.tick();self.assertEqual(self.app.submit.call_count,1)
        self.assertEqual(self.queue.view()['items'][0]['status'],'pending_review')
        self.edit('start',safety_confirmed=True);self.queue.tick()
        self.assertEqual(self.app.submit.call_args.args[0]['selection_ref']['id'],'b')
        self.app.store.get.return_value=(None,{'status':'pending_review','quality':{'pass':False}})
        self.queue.tick()
        self.assertEqual(self.app.submit.call_args.args[0]['selection_ref']['id'],'c')
        self.assertEqual(self.queue.view()['items'][1]['status'],'qa_failed')
        self.assertEqual(c['phase'],'submitted')
        self.queue.tick();self.assertIsNone(self.queue.operator)
        self.assertEqual(self.queue.note,'队列已执行完毕')
        self.assertEqual(self.app.submit.call_count,3)

    def test_pause_during_failed_episode_prevents_next_dispatch(self):
        self.add('a');self.add('b');self.app.selection_active=None
        self.edit('start',safety_confirmed=True);self.queue.tick();self.edit('pause')
        self.app.store.get.return_value=(None,{'status':'pending_review','quality':{'pass':False}})
        self.queue.tick()
        self.assertEqual(self.app.submit.call_count,1)
        self.assertEqual([i['status'] for i in self.queue.view()['items']],['qa_failed','queued'])

    def test_restart_preserves_order_without_implicit_retry(self):
        self.add('a');self.add('b');self.edit('start',safety_confirmed=True)
        self.queue.items[0]['phase']='dispatching';self.queue.persist()
        restarted=SelectionQueue(self.app);self.app.selection_active=None
        restarted.tick();self.app.submit.assert_not_called()
        self.assertEqual([i['phase'] for i in restarted.items],['failed','queued'])
