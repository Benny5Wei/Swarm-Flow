#!/usr/bin/env python3
"""Persistent Gym-UnrealCV worker used by the Swarm-Flow scene preview."""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


def emit(stream, payload):
    stream.write(json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n')
    stream.flush()


class ChildOutputToStderr:
    """Keep Unreal child stdout out of the JSON-lines control pipe."""
    def __enter__(self):
        sys.stdout.flush()
        self.saved_fd = os.dup(1)
        os.dup2(2, 1)
        return self

    def __exit__(self, *_):
        sys.stdout.flush()
        os.dup2(self.saved_fd, 1)
        os.close(self.saved_fd)


def image_jpeg(client, camera_id):
    import numpy as np
    from PIL import Image

    array = np.asarray(client.get_observation(int(camera_id), 'Color', mode='bmp'))
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise RuntimeError(f'UnrealCV 相机 {camera_id} 返回无效画面：{array.shape}')
    array = array[:, :, :3][:, :, ::-1]  # UnrealCV's BMP decoder returns BGR.
    array = np.asarray(array, dtype=np.uint8)
    image = Image.fromarray(array, mode='RGB')
    image.thumbnail((960, 540), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format='JPEG', quality=90, optimize=True)
    return base64.b64encode(output.getvalue()).decode('ascii')


def gym_compatible_get_image(client, camera_id, viewmode, mode='bmp', return_cmd=False, show=False, inverse=False):
    """Use ordinary UnrealCV image replies; v1.3.2 shared mmap is Windows-only."""
    if viewmode == 'depth':
        return client.get_depth(camera_id, inverse=inverse, return_cmd=return_cmd, show=show)
    command = f'vget /camera/{camera_id}/{viewmode} {mode}'
    if return_cmd:
        return command
    image = client.decoder.decode_img(client.client.request(command), mode, inverse)
    if show:
        import cv2
        cv2.imshow('image_' + viewmode, image)
        cv2.waitKey(1)
    return image


def gym_compatible_pose_img_batch(client, objs_list, cam_ids, img_flag=(False, True, False, False)):
    """Read Gym observations one command at a time for UnrealCV 2 shared images.

    Gym-UnrealCV's legacy batch decoder decodes shared-memory RGB twice with
    UnrealCV 2.x. Scalar requests keep the same decoded outputs without
    patching the vendored Gym/UnrealCV packages.
    """
    import numpy as np

    use_cam_pose, use_color, use_mask, use_depth = img_flag
    obj_poses = [client.get_obj_location(obj) + client.get_obj_rotation(obj) for obj in objs_list]
    cam_poses, images, masks, depths = [], [], [], []
    for camera_id in cam_ids:
        if camera_id < 0:
            if use_color:
                images.append(np.zeros((client.resolution[1], client.resolution[0], 3), dtype=np.uint8))
            if use_mask:
                masks.append(np.zeros((client.resolution[1], client.resolution[0], 3), dtype=np.uint8))
            if use_depth:
                depths.append(np.zeros((client.resolution[1], client.resolution[0], 1), dtype=np.float32))
            continue
        if use_cam_pose:
            cam_poses.append(client.get_cam_location(camera_id) + client.get_cam_rotation(camera_id))
        if use_color:
            images.append(client.get_image(camera_id, 'lit', 'bmp'))
        if use_mask:
            masks.append(client.get_image(camera_id, 'object_mask', 'png'))
        if use_depth:
            depths.append(np.expand_dims(client.get_depth(camera_id, show=False), axis=-1))
    return obj_poses, cam_poses, images, masks, depths


def make_env(args):
    import gym
    from gym.envs.registration import register
    from gym_unrealcv.envs.agent.character import Character_API
    from gym_unrealcv.envs.wrappers import augmentation, configUE

    # UnrealCV 2.x shared images use Windows-only named mmap in unrealcv 1.3.2.
    Character_API.get_image = gym_compatible_get_image
    Character_API.get_pose_img_batch = gym_compatible_pose_img_batch

    env_id = 'SwarmFlowUnrealZoo-' + ''.join(ch for ch in args.map if ch.isalnum()) + '-v0'
    register(
        id=env_id,
        entry_point='gym_unrealcv.envs:Navigation',
        kwargs={
            'env_file': str(Path(args.settings).resolve()),
            'action_type': 'Continuous',
            'observation_type': 'Color',
            'resolution': (960, 540),
            'reset_type': 0,
        },
        max_episode_steps=1000,
    )
    env = gym.make(env_id)
    env.unwrapped.agents_category = ['drone']
    env = configUE.ConfigUEWrapper(
        env,
        offscreen=True,
        resolution=(960, 540),
        render_quality=5,
        sleep_time=8.0,
        comm_mode='tcp',
    )
    env = augmentation.RandomPopulationWrapper(env, 3, 3, random_target=False)
    env.seed(10)
    env.reset()
    base = env.unwrapped
    players = list(base.player_list)
    layout = json.loads(Path(args.settings).read_text(encoding='utf-8'))['swarmflow']
    cameras = configure_scene(base, args.map, players, layout)
    return env, players, cameras


def request(client, command):
    reply = client.client.request(command)
    if not isinstance(reply, str) or not reply or reply.lower().startswith('error'):
        raise RuntimeError(f'UnrealCV {command}: {reply!r}')
    return reply.strip()


def blueprint(client, player, command):
    return json.loads(request(client, f'vbp {player} {command}'))['ReturnValue']


def configure_scene(base, level, players, layout):
    client = base.unrealcv
    loaded = request(client, 'vget /level/name')
    if loaded != level:
        raise RuntimeError(f'UnrealZoo 关卡不匹配，实际为 {loaded}，预期为 {level}')
    # BP_Drone_customized creates a native camera with each pawn. Never
    # silently substitute Gym's top-down camera for a missing drone sensor.
    cameras = [int(base.agents[name]['cam_id']) for name in players]
    if (len(players) != 3 or len(set(players)) != 3 or len(layout['stations']) != 3
            or len(set(cameras)) != 3 or min(cameras) < 0):
        raise RuntimeError(f'UnrealZoo 未建立三路独立机载相机：{players}, {cameras}')
    request(client, 'vset /action/game/pause')
    overview = int(client.get_camera_num())
    client.set_new_camera()
    deadline = time.monotonic() + 5
    while client.get_camera_num() == overview and time.monotonic() < deadline:
        time.sleep(.05)
    if client.get_camera_num() != overview + 1 or overview in cameras:
        raise RuntimeError('UnrealZoo 全景相机创建失败')
    x, y, z, pitch, yaw, fov = layout['overview']
    client.set_cam_location(overview, [x, y, z])
    client.set_cam_rotation(overview, [pitch, yaw, 0])
    client.set_cam_fov(overview, fov)
    for name, cam, station in zip(players, cameras, layout['stations']):
        _, x, y, z, pitch, yaw, fov = station
        client.set_obj_location(name, [x, y, z])
        request(client, f'vbp {name} set_phy 1')
        radius = float(blueprint(client, name, 'nav_update_collision'))
        if not math.isfinite(radius) or radius <= 0:
            raise RuntimeError(f'{name} 无有效导航碰撞范围')
        # The blueprint's controller zero points along -X. Set both the
        # controller reference and the paused actor before the first frame.
        request(client, f'vbp {name} set_rotation {yaw + 180}')
        client.set_obj_rotation(name, [0, yaw, 0])
        pose = client.get_obj_pose(name)
        if (not all(map(math.isfinite, pose)) or math.dist(pose[:3], [x, y, z]) > 2
                or abs((pose[4] - yaw + 180) % 360 - 180) > 1):
            raise RuntimeError(f'{name} 初始位姿不匹配：{pose}')
        client.set_cam_fov(cam, fov)
        client.set_cam_rotation(cam, [pitch, yaw, 0])
    base._swarmflow_overview_camera_id = overview
    base._swarmflow_layout = layout
    base._swarmflow_level = loaded
    for _ in range(4):
        for camera_id in [overview, *cameras]:
            client.get_observation(camera_id, 'Color', mode='bmp')
    return cameras


def advance(client, players, goals):
    if request(client, 'vget /action/game/is_paused') != 'true':
        raise RuntimeError('UnrealZoo 步进前未暂停')
    if goals is not None:
        if len(goals) != len(players) or any(len(g) != 3 or not all(map(math.isfinite, g)) for g in goals):
            raise ValueError('无效的三机导航目标')
        for name, (x, y, z) in zip(players, goals):
            request(client, f'vbp {name} nav_to_goal {x} {y} {z}')
    request(client, 'vset /action/game/step_ticks 6')
    deadline = time.monotonic() + 15
    while request(client, 'vget /action/game/step_ticks/status') != 'completed 0':
        if time.monotonic() >= deadline:
            raise TimeoutError('UnrealZoo 仿真步进超时')
        time.sleep(.02)


def capture_frames(env, players, cameras):
    base = env.unwrapped
    client = base.unrealcv
    if request(client, 'vget /action/game/is_paused') != 'true':
        raise RuntimeError('四路同步采样要求 UE 暂停')
    overview = base._swarmflow_overview_camera_id
    stamp = round(blueprint(client, players[0], 'GetGameTimeSinceCreation') * 1e9)
    frames = {'overview': image_jpeg(client, overview)}
    agents = {}
    for index, (name, cam, station) in enumerate(zip(players, cameras, base._swarmflow_layout['stations']), 1):
        drone = f'Drone{index}'
        pose = client.get_obj_pose(name)
        location = client.get_cam_location(cam)
        if (len(pose) != 6 or not all(map(math.isfinite, pose + location))
                or math.dist(location, pose[:3]) > 100):
            raise RuntimeError(f'{drone} 机载相机与机体位置不符：{location}, {pose}')
        velocity = blueprint(client, name, 'GetVelocity')
        status = blueprint(client, name, 'get_nav_status').split(';')[0].split('::')[-1]
        overlaps = json.loads(request(client, f'vbp {name} GetOverlappingActors'))['OverlappingActors']
        agents[drone] = dict(actor=name, landmark=station[0], world_cm=pose[:3], ryp_deg=pose[3:],
                             velocity_cm_s=[velocity[k] for k in 'XYZ'], navigation=status, overlaps=overlaps,
                             camera=dict(id=cam, world_cm=location, pitch_yaw_roll_deg=client.get_cam_rotation(cam),
                                         fov_deg=float(client.get_cam_fov(cam)), size_px=[960, 540],
                                         simulation_timestamp_ns=stamp))
        frames[drone] = image_jpeg(client, cam)
    if stamp != round(blueprint(client, players[0], 'GetGameTimeSinceCreation') * 1e9):
        raise RuntimeError('四路图像采样期间仿真时钟发生变化')
    return frames, dict(level=base._swarmflow_level, simulation_timestamp_ns=stamp, agents=agents,
                        overview_camera_id=overview, overview_camera_world_cm=client.get_cam_location(overview),
                        overview_pitch_yaw_degrees=client.get_cam_rotation(overview),
                        overview_fov_deg=float(client.get_cam_fov(overview)))


def restore_ini(path, existed, original):
    if path is None:
        return
    if existed:
        path.write_bytes(original)
    elif path.exists():
        path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--settings', required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--binary', required=True)
    args = parser.parse_args()
    protocol_stdout = sys.stdout
    env = None
    ini_path = None
    ini_existed = False
    ini_original = None
    try:
        with redirect_stdout(sys.stderr):
            from pathlib import Path as FilePath
            binary = FilePath(args.binary).resolve()
            ini_path = binary.parent / 'unrealcv.ini'
            ini_existed = ini_path.is_file()
            ini_original = ini_path.read_bytes() if ini_existed else None
            extras = []
            if ini_path.is_file():
                extras = [line for line in ini_path.read_text(encoding='utf-8', errors='replace').splitlines()
                          if line and not line.startswith('[')
                          and not line.casefold().startswith(('port=', 'width=', 'height='))]
            ini_path.write_text('\n'.join(['[UnrealCV.Core]', f'Port={args.port}',
                                             'Width=960', 'Height=540', *extras]) + '\n', encoding='utf-8')
            with ChildOutputToStderr():
                env, players, cameras = make_env(args)
        emit(protocol_stdout, {'event': 'ready', 'map': args.map, 'players': players,
                               'camera_ids': cameras, 'port': args.port, 'binary': args.binary})
        for line in sys.stdin:
            try:
                command = json.loads(line)
                action = command.get('action')
                if action == 'stop':
                    with redirect_stdout(sys.stderr):
                        env.close()
                    env = None
                    restore_ini(ini_path, ini_existed, ini_original)
                    emit(protocol_stdout, {'event': 'stopped'})
                    return 0
                if action not in ('preview', 'step'):
                    raise ValueError(f'未知的 worker 命令：{action!r}')
                with redirect_stdout(sys.stderr):
                    if action == 'step':
                        advance(env.unwrapped.unrealcv, players, command.get('goals'))
                    frames, scene_view = capture_frames(env, players, cameras)
                emit(protocol_stdout, {'event': 'preview', 'players': players,
                                       'camera_ids': cameras, 'frames': frames,
                                       'scene_view': scene_view})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                emit(protocol_stdout, {'event': 'error', 'message': f'{type(exc).__name__}: {exc}'})
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit(protocol_stdout, {'event': 'error', 'message': f'{type(exc).__name__}: {exc}'})
        return 1
    finally:
        if env is not None:
            try:
                with redirect_stdout(sys.stderr):
                    env.close()
            except Exception:
                traceback.print_exc(file=sys.stderr)
        try:
            restore_ini(ini_path, ini_existed, ini_original)
        except Exception:
            traceback.print_exc(file=sys.stderr)


if __name__ == '__main__':
    raise SystemExit(main())
