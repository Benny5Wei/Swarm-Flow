#!/usr/bin/env python3
"""Live test in an isolated, owned UE instance. Never writes a dataset episode."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time
from threading import Event

import cosysairsim as airsim


DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / 'service'))
from scene_catalog import FIELD_SCENES, SCENES, FrozenSceneError, preview_request
from planner import compile_plan
from runtime import Collector, SceneManager, dump, managed_client, utc, xyz
from field_preview import capture_preview


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def geometry(sim, key, directory):
    output = directory/'geometry.json'
    request = key,SCENES[key]['map'],str(output)
    script = directory/'verify_ue.py'
    source = Path(__file__).with_name('verify_ue.py').read_text()
    script.write_text(source.replace('REQUEST = None','REQUEST = '+repr(request),1))
    with managed_client(timeout=30,factory=sim.client_factory) as client:
        require(client.simIsPause(), 'physics check requires paused UE')
        require(client.simRunConsoleCommand('py '+str(script)),'UE refused geometry check')
    deadline = time.monotonic()+30
    while not output.is_file() and time.monotonic()<deadline:
        time.sleep(.1)
    require(output.is_file(), 'UE did not return geometry after 30 seconds')
    result = json.loads(output.read_text())
    print(result,flush=True)
    require('error' not in result,result.get('error'))
    landmark = {'forest': 'Roof', 'canyon': 'StoneArch', 'coast': 'Finial'}[key]
    require(result['ground']==key.title()+'Terrain' and result['landmark']==landmark, 'collision control failed')
    require(result['corridor_hits']==[None]*3, 'obstructed test corridor')
    if key=='canyon':
        require(result['arch_hits']==[None]*3, 'obstructed arch')
    if key=='forest':
        require((result['trunk'] or '').startswith('Oak'),'tree trunk has no collision')
    return result


def check(key, port, geometry_only, *, user_requested_scene=None):
    req = preview_request(key, user_requested_scene=user_requested_scene)
    scene = SCENES[key]
    directory = DATA / 'system/field_scenes/checks' / key / time.strftime('%Y%m%d-%H%M%S')
    directory.mkdir(parents=True)
    print(directory, flush=True)
    sim = SceneManager(DATA, port=port)
    report = dict(started=utc(), scene_id=key, map=scene['map'], geometry_only=geometry_only,
                  geometry_passed=False, flight_qa=None, passed=False)
    try:
        sim.ensure(req, None)
        report['log'] = sim.status()['log']
        print('RPC ready', report['log'], flush=True)
        report['geometry'] = geometry(sim,key,directory)
        report['geometry_passed'] = True
        if geometry_only:
            print('PASS geometry',key,flush=True)
            return
        plan = compile_plan(dict(req, instruction_class='F', safety_confirmed=True,
                                 instruction='3架无人机一字起飞5米，向前飞行8米，悬停1秒，然后落地。'))
        req = plan['request']
        images, evidence = capture_preview(sim,req,directory)
        report.update(evidence)
        for name,image in images.items():
            image.save(directory / (name+'.jpg'),quality=95,subsampling=0)
        def update(**data):
            if 'status' in data:
                print(data['status'],data.get('message'),flush=True)
        job = directory/'flight'
        job.mkdir()
        Collector(sim,job,plan,lambda *_:None,update,Event(),
                  rpc_factory=sim.client_factory).run()
        quality = json.loads((job/'quality_report.json').read_text())
        report['flight_qa'] = quality['pass']
        require(quality['pass'],quality.get('error') or quality.get('errors') or 'see quality_report.json')
        # The collector's landing gate and its original report stay unchanged.
        with managed_client(timeout=30, factory=sim.client_factory) as client:
            client.simContinueForTime(2.)
            after = {}
            for row in req['spawn_positions_ned_m']:
                name = row['vehicle_name']
                state = client.getMultirotorState(vehicle_name=name)
                kinematics = state.kinematics_estimated
                after[name] = dict(native_landed=state.landed_state==airsim.LandedState.Landed,
                                   position_world_ned_m=[row[k]+v for k,v in zip('xyz',xyz(kinematics.position))],
                                   speed_mps=math.hypot(*xyz(kinematics.linear_velocity)))
            report['post_disarm_2s'] = after
            print('After disarm',after,flush=True)
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        sim.stop()
        report['finished'] = utc()
        dump(directory/'result.json',report)
    print('PASS',key,quality['checks'],flush=True)


if __name__ == '__main__':
    def stop_validation(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_validation)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=FIELD_SCENES)
    parser.add_argument('--user-requested-scene', choices=FIELD_SCENES,
                        help='仅在用户本次明确点名冻结场景后指定该 ID')
    parser.add_argument('--port',type=int,default=41591)
    parser.add_argument('--geometry-only',action='store_true',help='只检查静态碰撞，不起飞')
    args = parser.parse_args()
    try:
        check(args.scene, args.port, args.geometry_only, user_requested_scene=args.user_requested_scene)
    except FrozenSceneError as exc:
        parser.error(str(exc))
