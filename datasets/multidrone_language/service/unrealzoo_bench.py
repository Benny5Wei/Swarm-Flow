"""Run a private UnrealZoo three-drone Bench job or verify its published run."""
from contextlib import ExitStack
from datetime import datetime
import json
import sys

from PIL import Image
from bench_job import BenchJob
from runtime import DATA, VideoSink
from scene_catalog import ROOT, SCENES, available
from unrealzoo_preview import UnrealZooPreviewWorker
from unrealzoo_task import evaluate, make_task

sys.path.append(str(DATA / 'skills/multidrone-benchmark/scripts'))
from verify_media import verify_media


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def verify(directory):
    task = json.loads((directory / 'task.json').read_text(encoding='utf-8'))
    with (directory / 'trajectory.jsonl').open(encoding='utf-8') as stream:
        result = evaluate(task, [json.loads(line) for line in stream])
    if not result['success'] or result != json.loads((directory / 'success.json').read_text(encoding='utf-8')):
        raise ValueError(f'试飞复核未通过：{result}')
    return dict(result, **verify_media(directory, ['overview']))


def capture(worker, task, ready, cancel):
    goals = [agent['goal_cm'] for agent in task['agents'].values()]
    views = ['overview', *task['agents']]
    rows = []
    contact_sheet = Image.new('RGB', (4 * 480, 2 * 270))
    with ExitStack() as stack:
        trajectory = stack.enter_context((ready / 'trajectory.jsonl').open('w', encoding='utf-8'))
        sinks = {}
        for name in views:
            sinks[name] = VideoSink(ready / 'video' / name, 960, 540, nominal_hz=5)
            stack.callback(sinks[name].close)
        for index in range(101):
            images, info = worker.preview(cancel=cancel, step=index > 0, goals=goals if index == 1 else None)
            row = dict(info['scene_view'], frame=index)
            if index == 0:
                write_json(ready / 'scene.json', info)
            rows.append(row)
            trajectory.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            score = evaluate(task, rows)
            for column, name in enumerate(views):
                image = images[name]
                sinks[name].add(image.tobytes(), row['simulation_timestamp_ns'],
                                rows[0]['simulation_timestamp_ns'], image=image)
                if index == 0 or score['success']:
                    contact_sheet.paste(image.resize((480, 270)), (column * 480, 0 if index == 0 else 270))
            if score['success']:
                contact_sheet.save(ready / 'start_finish.jpg', quality=93)
                write_json(ready / 'success.json', score)
                return
    raise RuntimeError(f'20 秒内未共同稳定到位：{score}')


def run(key, *, root=DATA, worker=None, cancel=None):
    scene = SCENES[key]
    if not available(scene):
        raise RuntimeError('UnrealZoo 运行环境未就绪，详见 FIELD_SCENES.md')
    task = make_task(scene)
    now = datetime.now()
    output = root / 'runs' / now.strftime('%Y-%m-%d') / (task['id'] + now.strftime('_%H%M%S_%f'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with BenchJob(root, task['id'], task['title'], output) as job:
        session = root / 'system/console/runtime' / job.id
        session.mkdir(parents=True)
        ready = session / 'episode'
        ready.mkdir()
        write_json(ready / 'task.json', task)
        owned = worker is None
        try:
            if owned:
                worker = UnrealZooPreviewWorker(ROOT, scene, session)
                job.stage('加载 ' + scene['name'])
                worker.start(cancel=cancel)
            job.stage('三机同步飞行与采集')
            capture(worker, task, ready, cancel)
        finally:
            if owned and worker is not None:
                worker.stop()
        job.stage('复核三机轨迹与四路视频')
        verify(ready)
        if cancel is not None and cancel.is_set():
            raise RuntimeError('试飞已取消')
        job.publish(ready)
    return output
