"""Owned, offscreen field runs. Freeze UE for joint state, camera and control steps."""
from contextlib import ExitStack
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import time

import cosysairsim as air
import numpy as np
from PIL import Image, ImageStat

from capture_rendering import configure_capture_rendering
from capture_schedule import CaptureSchedule
from field_task import NAMES, VIEWS, check_probe, reference
from image_capture import ImageCapture
from landmark_framing import quaternion, xyz
from runtime import DATA, CameraRig, SceneManager, VideoSink, apply_collection_lighting, managed_client
from unrealzoo_bench import write_json

STEP = .04
SIZE = (1280, 720)
PORT = 41592  # SceneManager refuses to attach if this port is already in use.


def observe(client, homes):
    agents, stamps = {}, set()
    for n in NAMES:
        k = client.simGetGroundTruthKinematics(vehicle_name=n)
        stamps.add(int(client.getMultirotorState(vehicle_name=n).timestamp))
        col = client.simGetCollisionInfo(vehicle_name=n)
        agents[n] = dict(position_world_ned_m=[a+b for a, b in zip(homes[n], xyz(k.position))],
                         velocity_world_ned_mps=xyz(k.linear_velocity), quaternion_xyzw=quaternion(k.orientation),
                         collision=bool(col.has_collided), collision_object=col.object_name)
    if len(stamps) != 1 or not client.simIsPause():
        raise RuntimeError(f'Unsynchronized UE state: {stamps}')
    return stamps.pop(), agents


def command(client, task, agents, t):
    target, heading = reference(task, t)
    feed = (reference(task, t + STEP)[0] - target) / STEP
    actions = {}
    for i, n in enumerate(NAMES):
        state = agents[n]
        delta = target[i] - state['position_world_ned_m']
        if not np.linalg.norm(delta) < 1.0:
            raise RuntimeError(f'{n} not tracking reference at {t}s: {delta}')
        velocity = feed[i] + delta - .32 * (state['velocity_world_ned_mps'] - feed[i])
        velocity /= max(1., np.linalg.norm(velocity) / 3.5)
        client.moveByVelocityAsync(*map(float, velocity), .3, drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                                   yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=heading), vehicle_name=n)
        actions[n] = dict(reference_m=target[i].tolist(), velocity_mps=velocity.tolist(), yaw_deg=heading)
    return actions


def sweep(client, work, stage, task, agents, paths):
    request, result = work / f'{stage}-request.json', work / f'{stage}-sweep.json'
    script = work / f'{stage}-sweep.py'
    write_json(request, dict(map=task['map'], label=task['landmark'], radius_m=task['sweep_radius_m'],
                             paths=paths, result=str(result),
                             positions={n: a['position_world_ned_m'] for n, a in agents.items()}))
    source = Path(__file__).with_name('sweep_ue.py').read_text()
    script.write_text(source.replace('REQUEST = None', 'REQUEST = ' + repr(str(request)), 1))
    if not client.simIsPause() or not client.simRunConsoleCommand('py ' + str(script)):
        raise RuntimeError('UE refused sweep')
    deadline = time.monotonic() + 30
    while not result.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Sweep timed out, see {work}')
        time.sleep(.05)
    probe = json.loads(result.read_text())
    if 'error' in probe:
        raise RuntimeError(probe['error'])
    check_probe(task, probe, len(paths['Drone1']))
    print(stage, probe['target_hit'], probe['segments'], 'clear static segments', flush=True)
    return probe


def setup_cameras(client, task, homes):
    rig = CameraRig(client, homes)
    # Fixed view of the entire corridor: oblique across the line, not along it.
    eye, center, fov = {
        'retreat': ([23, -10, -24], [32, -7, -10], 76),
        'orbit': ([30, -14, -28], [40, -13, -10], 65),
        'expand': ([6, -8, -27], [8, 0, -6], 67),
    }[task['case']]
    dx, dy, dz = np.subtract(center, eye)
    rot = air.euler_to_quaternion(0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    pose = air.Pose(air.Vector3r(*map(float, np.subtract(eye, rig.offset))), rot)
    client.simSetCameraPose('overview', pose, vehicle_name='Drone1')
    client.simSetCameraFov('overview', fov, vehicle_name='Drone1')
    for n in NAMES:
        client.simSetCameraFov('0', 90., vehicle_name=n)
    fovs = {n: float(client.simGetCameraInfo('0', vehicle_name=n).fov) for n in NAMES}
    fovs['overview'] = float(client.simGetCameraInfo('overview', vehicle_name='Drone1').fov)
    if not all(abs(v - (fov if n == 'overview' else 90.)) < .01 for n, v in fovs.items()):
        raise ValueError(f'Unexpected camera FOVs: {fovs}')
    return ImageCapture(client, NAMES, mode='batch'), fovs


def images(sensor, homes, stamp, fovs):
    _, channels, responses, _, _ = next(sensor.groups())
    frames, cameras = {}, {}
    for (n, _), im in zip(channels, responses):
        if im.time_stamp != stamp or (im.width, im.height) != SIZE:
            raise RuntimeError(f'{n} image size or timestamp mismatch at {stamp}')
        frames[n] = Image.frombytes('RGB', SIZE, im.image_data_uint8)
        origin = homes['Drone1'] if n == 'overview' else homes[n]
        cameras[n] = dict(size_px=SIZE, simulation_timestamp_ns=im.time_stamp, hfov_deg=fovs[n],
                          position_world_ned_m=[a+b for a, b in zip(origin, xyz(im.camera_position))],
                          quaternion_xyzw=quaternion(im.camera_orientation))
    return frames, cameras


def guard(task, agents, stamp):
    for n, state in agents.items():
        if state['collision']:
            raise RuntimeError(f"Collision at {stamp}: {n}, {state['collision_object']}")
    for a, b in combinations(agents.values(), 2):
        if not math.dist(a['position_world_ned_m'], b['position_world_ned_m']) >= task['min_spacing_m']:
            raise RuntimeError(f'Insufficient spacing at {stamp}')


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')


def record(client, task, ready, homes, sensor, fovs):
    schedule = CaptureSchedule(VIEWS)
    paths = {n: [] for n in NAMES}
    sheet = Image.new('RGB', (4 * 480, 3 * 270))
    until = task['motion_start_s'] + task['motion_s'] + 3.
    checkpoints = [0., task['motion_start_s'] + task['motion_s']/2, until]
    with ExitStack() as stack:
        telemetry = stack.enter_context((ready / 'telemetry.jsonl').open('w'))
        trajectory = stack.enter_context((ready / 'trajectory.jsonl').open('w'))
        sinks = {}
        for n in VIEWS:
            sinks[n] = VideoSink(ready / 'video' / n, *SIZE, nominal_hz=5)
            stack.callback(sinks[n].close)
        for step in range(1500):
            stamp, agents = observe(client, homes)
            due = schedule.advance(stamp)
            t = (stamp - schedule.zero) / 1e9
            row = dict(step=step, simulation_timestamp_ns=stamp, agents=agents)
            for n, a in agents.items():
                paths[n].append(a['position_world_ned_m'])
            try:
                guard(task, agents, stamp)
                if due:
                    raw, cameras = images(sensor, homes, stamp, fovs)
                row['commands'] = command(client, task, agents, t)
            finally:
                write_row(telemetry, row)
            if due:
                idx = len(schedule.rows)
                schedule.record({n: c['simulation_timestamp_ns'] for n, c in cameras.items()}, 'L1')
                frame = dict(row, frame=idx, overview=cameras['overview'],
                             agents={n: dict(a, camera=cameras[n]) for n, a in agents.items()})
                write_row(trajectory, frame)
                for n, image in raw.items():
                    sinks[n].add(image.tobytes(), stamp, schedule.zero, image=image)
                if t >= checkpoints[0]:
                    print(f'RGB {idx} at {t:.3f}s', flush=True)
                    for col, n in enumerate(('overview', *NAMES)):
                        thumb = raw[n].resize((480, 270))
                        if ImageStat.Stat(thumb.convert('L')).stddev[0] <= 5:
                            raise ValueError(f'Low contrast: {n}, frame {idx}')
                        sheet.paste(thumb, (col * 480, (3 - len(checkpoints)) * 270))
                    checkpoints.pop(0)
                    if not checkpoints:
                        sheet.save(ready / 'start_finish.jpg', quality=93)
                        return agents, paths
            client.simContinueForTime(STEP)
    raise RuntimeError('Simulation did not reach the last capture slot')


def capture_field(task, work, job, *, user_requested_scene=None):
    ready = work / 'episode'
    homes = {n: a['start_m'] for n, a in task['agents'].items()}
    req = dict(scene_id=task['scene_id'], user_requested_scene=user_requested_scene,
               capture={}, drone_count=len(NAMES),
               initial_state=dict(mode='airborne_formation', heading_degrees=0.),
               spawn_positions_ned_m=[dict(vehicle_name=n, **dict(zip('xyz', p))) for n, p in homes.items()])
    manager = SceneManager(DATA, port=PORT)
    try:
        job.stage('加载独立 AirSim 野外关卡')
        manager.ensure(req)
        status = manager.status()
        write_json(work / 'runtime.json', status)
        shutil.copy(status['settings'], ready)
        with managed_client(timeout=60, factory=manager.client_factory) as client:
            settings = json.loads(client.getSettingsString())
            if (settings['ApiServerPort'] != PORT or settings['SimMode'] != 'Multirotor'
                    or set(client.listVehicles()) != set(NAMES) or not client.simIsPause()):
                raise RuntimeError('Unexpected simulation instance')
            job.stage('核对地标、机体坐标、静态扫掠')
            # UE may have advanced before RPC became reachable. Reset while paused
            # before calibrating the true home transform or priming SimpleFlight.
            client.reset()
            client.simPause(True)
            configure_capture_rendering(client, work, task['map'], 4)
            scene = dict(lighting=apply_collection_lighting(client, req), planned_points=101)
            _, agents = observe(client, homes)
            samples = np.linspace(task['motion_start_s'], task['motion_start_s'] + task['motion_s'],
                                  scene['planned_points'])
            path = np.stack([reference(task, t)[0] for t in samples])
            paths = {n: path[:, i].tolist() for i, n in enumerate(NAMES)}
            scene['planned'] = sweep(client, work, 'planned', task, agents, paths)
            write_json(ready / 'scene.json', scene)
            sensor, fovs = setup_cameras(client, task, homes)
            for n in NAMES:
                client.enableApiControl(True, vehicle_name=n)
                if not client.armDisarm(True, vehicle_name=n):
                    raise RuntimeError('Could not arm ' + n)
            for step in range(65):
                stamp, agents = observe(client, homes)
                guard(task, agents, stamp)
                command(client, task, agents, -1.)
                if step % 5 == 0:
                    images(sensor, homes, stamp, fovs)
                client.simContinueForTime(STEP)
            job.stage('SimpleFlight 闭环飞行与四路同步采集')
            agents, paths = record(client, task, ready, homes, sensor, fovs)
            scene['measured'] = sweep(client, work, 'measured', task, agents, paths)
            write_json(ready / 'scene.json', scene)
    finally:
        # Airborne benchmark ends while paused; destroy only this owned simulation.
        manager.stop()
