"""Operator-owned FIFO of frozen picker configurations, serialized by App.lock."""
import copy
import json
import uuid

from english_landmark_instruction import landmark_name
from collection_workflow import PICKER
from runtime import dump
from selection_contract import capture_request


class SelectionQueue:
    def __init__(self, app):
        self.app = app
        self.path = app.root/'system/console/selection-queue.json'
        self.items = json.loads(self.path.read_text()) if self.path.exists() else []
        # Consent to dispatch is not restored after a service restart.
        self.operator = None
        self.note = ''
        for item in self.items:
            if item['phase'] == 'dispatching':
                episode = next((m['id'] for _, m in app.store.entries.values()
                                if (m.get('provenance') or {}).get('queue_item') == item['id']), None)
                item.update(phase='submitted' if episode else 'failed', episode=episode,
                            message='服务重启，未自动重试')
                self.persist()

    def persist(self):
        dump(self.path, self.items)

    def edit(self, action, body, actor):
        if not isinstance(body, dict):
            raise ValueError('请求应为对象')
        if action == 'add':
            ref = body.get('selection_ref')
            snapshot = self.app.selections.load_snapshot(ref)
            if not any(i['selection_ref'] == ref and i['phase'] in ('queued','dispatching','submitted') for i in self.items):
                req = capture_request(snapshot)
                self.items.append(dict(id=uuid.uuid4().hex, selection_ref=copy.deepcopy(ref),
                                       landmark=landmark_name(snapshot['landmark_record']),
                                       spawn=req['initial_state']['center_world_ned_m'],
                                       formation=req['initial_state']['formation'], count=req['drone_count'],
                                       phase='queued', episode=None, message=''))
                try:
                    self.persist()
                except OSError:
                    self.items.pop()
                    raise
        elif action == 'start':
            if body.get('safety_confirmed') is not True:
                raise ValueError('请确认开始自动采集')
            if not any(i['phase'] == 'queued' for i in self.items):
                raise ValueError('没有等待采集的配置')
            self.operator = self.operator or actor
            self.note = ''
        elif action == 'pause':
            self.operator = None
            self.note = '已暂停派发'
        elif action in ('remove','up','down'):
            item = next((i for i in self.items if i['id'] == body.get('id')), None)
            if item is None or item['phase'] != 'queued':
                raise ValueError('只能调整尚未开始的配置，请刷新队列')
            previous = self.items.copy()
            if action == 'remove':
                self.items.remove(item)
            else:
                waiting = [i for i in self.items if i['phase'] == 'queued']
                target = waiting.index(item) + (-1 if action == 'up' else 1)
                if 0 <= target < len(waiting):
                    a,b = self.items.index(item),self.items.index(waiting[target])
                    self.items[a],self.items[b] = self.items[b],self.items[a]
            if not any(i['phase'] in ('queued','submitted') for i in self.items):
                self.operator = None
            try:
                self.persist()
            except OSError:
                self.items = previous
                self.operator = None
                raise
        else:
            raise KeyError('未知队列操作')
        return self.view()

    def episode_state(self, item):
        with self.app.store.lock:
            try:
                _,m = self.app.store.get(item['episode'])
            except KeyError:
                return 'discarded','样本已不在采集库'
            if m['status'] == 'pending_review' and not (m.get('quality') or {}).get('pass'):
                return 'qa_failed',m.get('message','')
            return m['status'],m.get('message','')

    def view(self):
        rows = []
        for item in self.items:
            state,message = (self.episode_state(item) if item.get('episode') else (item['phase'],item['message']))
            rows.append(dict(item,status=state,message=message))
        return {'collection_type': PICKER, 'running': self.operator is not None, 'message':self.note, 'items':rows}

    def tick(self):
        app = self.app
        active = next((i for i in self.items if i['phase'] == 'submitted'), None)
        if active:
            if app.active_id == active['episode'] and app.job and app.job.is_alive():
                return
            state,_ = self.episode_state(active)
            active['phase'] = 'finished'
            if state not in ('pending_review','qa_failed','saved'):
                self.operator = None
                self.note = '上一项已丢弃或状态异常，已暂停派发'
            self.persist()
        if self.operator is None:
            return
        item = next((i for i in self.items if i['phase'] == 'queued'), None)
        if item is None:
            self.operator = None
            self.note = '队列已执行完毕'
            return
        if app.selection_active:
            self.note = '等待选点结束'
            return
        if app.busy() or app.portal.batches.busy() or app.evaluation.busy() or app.swarm.busy():
            self.note = '等待控制台空闲'
            return
        # Persist the claim before submitting. An ambiguous crash never replays a flight.
        item['phase'] = 'dispatching'
        self.persist()
        try:
            ref = item['selection_ref']
            req = capture_request(app.selections.load_snapshot(ref))
            result = app.submit(dict(req,selection_ref=ref,safety_confirmed=True),
                                provenance={'kind':'selection_queue','queue_item':item['id'],'actor':self.operator})
            item.update(phase='submitted',episode=result['id'])
            self.note = '自动采集中'
        except Exception as exc:
            item.update(phase='failed',message=str(exc))
            self.operator = None
            self.note = '启动失败，已暂停派发'
        self.persist()
