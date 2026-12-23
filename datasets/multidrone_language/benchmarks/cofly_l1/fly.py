"""Collect a bounded CoFly-S pilot or rescore a published Bench instance offline."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import sys
import traceback

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / 'service'))
sys.path.insert(0, str(DATA / 'skills/multidrone-benchmark/scripts'))
from bench_job import BenchJob
from scene_catalog import FROZEN_SCENES, UNREALZOO_SCENES, SCENES, FrozenSceneError, installed, require_scene_enabled
import unrealzoo_bench as zoo
import unrealzoo_task
from verify_media import verify_media

CASES = {'stadium': 'L1-1', 'cargo_port': 'L1-1', 'retreat': 'L1-2',
         'orbit': 'L1-3', 'expand': 'L1-5'}
FIELD_MAPS = {'retreat': 'coast', 'orbit': 'coast', 'expand': 'canyon'}


def definition(case):
    level = CASES[case]
    if level == 'L1-1':
        task = unrealzoo_task.make_task(dict(UNREALZOO_SCENES[case], id=case))
        task.update(backend='unrealzoo', max_arrival_spread_s=0.4, deadline_s=20.1)
        task['instruction'] += '一机一组，各机首次进入指定观测位 0.5 米范围的时差不超过 0.4 秒。'
    else:
        from field_task import make_task
        task = make_task(case, SCENES[FIELD_MAPS[case]])
    version = 2 if case in ('retreat', 'expand') else 1
    task.update(id=f'cofly_{level.lower().replace("-", "_")}_{case}_v{version}',
                case=case, level=level, version=version, rgb_hz=5, usage='pilot',
                title=f'CoFly-S {level} · ' + task['title'])
    return task


def approach_score(task, rows):
    # First entry is positional. The native score separately requires a common
    # settled suffix (including yaw, speed, navigation, overlap and spacing).
    score = unrealzoo_task.evaluate(task, rows)
    start = rows[0]['simulation_timestamp_ns']
    arrivals = {}
    for row in rows:
        for name, state in row['agents'].items():
            if math.dist(state['world_cm'], task['agents'][name]['goal_cm']) <= task['max_error_cm']:
                arrivals.setdefault(name, (row['simulation_timestamp_ns'] - start) / 1e9)
    spread = None
    if arrivals.keys() == task['agents'].keys():
        spread = max(arrivals.values()) - min(arrivals.values())
    checks = dict(navigation_and_hold=score['success'], deadline=score['duration_s'] <= task['deadline_s'],
                  synchronous_arrival=spread is not None and spread <= task['max_arrival_spread_s'] + 1e-9)
    return dict(score, success=all(checks.values()), first_arrival_s=arrivals,
                arrival_spread_s=spread, checks=checks)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def score_run(directory):
    task = read(directory / 'task.json')
    if task['version'] not in (1, 2) or CASES[task['case']] != task['level']:
        raise ValueError('Unknown CoFly-S pilot definition')
    rows = [json.loads(line) for line in (directory / 'trajectory.jsonl').read_text().splitlines()]
    scene = read(directory / 'scene.json')
    if task['level'] == 'L1-1':
        if dict(scene['scene_view'], frame=0) != rows[0]:
            raise ValueError('UnrealZoo opening scene differs from trajectory')
        if read(directory / 'navigation.json') != unrealzoo_task.evaluate(task, rows):
            raise ValueError('UnrealZoo navigation score differs from telemetry')
        return approach_score(task, rows)
    from field_task import score_recording
    return score_recording(task, scene, rows, directory)


def verify(directory):
    score = score_run(directory)
    if not score['success'] or score != read(directory / 'success.json'):
        raise ValueError(f'CoFly-S verification failed: {score}')
    media = verify_media(directory, ['overview'])
    if len(media['streams']) != 4 or not (directory / 'start_finish.jpg').is_file():
        raise ValueError('Expected three FPVs, overview and review sheet')
    return dict(score, **media)


def run(case, *, user_requested_scene=None):
    if case not in FIELD_MAPS:
        raise ValueError('旧版观测任务只支持离线复核，不能用于 AirSim 飞行')
    task = definition(case)
    require_scene_enabled(task['scene_id'], user_requested_scene)
    if not installed(SCENES[task['scene_id']]):
        raise RuntimeError('Scene assets unavailable')
    now = datetime.now()
    output = DATA / 'runs' / now.date().isoformat() / (task['id'] + now.strftime('_%H%M%S_%f'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with BenchJob(DATA, task['id'], task['title'], output) as job:
        work = DATA / 'system/console/runtime' / job.id
        ready = work / 'episode'
        ready.mkdir(parents=True)
        print(task['title'], work, flush=True)
        zoo.write_json(ready / 'task.json', task)
        try:
            from flight import capture_field
            capture_field(task, work, job, user_requested_scene=user_requested_scene)
            job.stage('重判实测轨迹与解码四路视频')
            zoo.write_json(ready / 'success.json', score_run(ready))
            result = verify(ready)
            zoo.write_json(ready / 'verification.json', result)
            job.publish(ready)
        except BaseException:
            (work / 'failure.log').write_text(traceback.format_exc())
            raise
    print(output, json.dumps(result, ensure_ascii=False), flush=True)


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=FIELD_MAPS, nargs='+', help='One or more cases, serial, stop on error')
    mode.add_argument('--verify', type=Path, nargs='+')
    mode.add_argument('--define', choices=CASES)
    parser.add_argument('--user-requested-scene', choices=sorted(FROZEN_SCENES),
                        help='仅在用户本次明确点名冻结场景后指定该 ID，不从案例名推断')
    args = parser.parse_args()
    if args.run:
        # Check the entire list before starting even the first simulation.
        try:
            for case in args.run:
                require_scene_enabled(FIELD_MAPS.get(case, case), args.user_requested_scene)
        except FrozenSceneError as exc:
            parser.error(str(exc))
        signal.signal(signal.SIGTERM, interrupt)
        for case in args.run:
            run(case, user_requested_scene=args.user_requested_scene)
    elif args.verify:
        for path in args.verify:
            print(path, json.dumps(verify(path), ensure_ascii=False))
    else:
        print(json.dumps(definition(args.define), ensure_ascii=False, indent=2))
