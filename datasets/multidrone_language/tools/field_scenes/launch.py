#!/usr/bin/env python3
"""Open a field level in a window with the same three vehicles as the bench."""
from argparse import ArgumentParser
from datetime import datetime
import os
from pathlib import Path
import socket
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / 'service'))
from runtime import ENGINE, dump, launch_args_for, settings_for
from scene_catalog import FIELD_SCENES, SCENES, FrozenSceneError, installed, preview_request


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=FIELD_SCENES)
    parser.add_argument('--user-requested-scene', choices=FIELD_SCENES,
                        help='仅在用户本次明确点名冻结场景后指定该 ID')
    parser.add_argument('--editor', action='store_true', help='只在关卡编辑器中打开')
    parser.add_argument('--port', type=int, default=41592, help='本机 AirSim RPC 端口')
    args = parser.parse_args()
    scene = SCENES[args.scene]
    try:
        req = preview_request(args.scene, user_requested_scene=args.user_requested_scene)
    except FrozenSceneError as exc:
        parser.error(str(exc))
    if not installed(scene):
        parser.error('未安装地图，请先运行 tools/field_scenes/build.sh')
    if args.editor:
        os.execv(ENGINE, [str(ENGINE),scene['project'],scene['map']])
    if not 1024 <= args.port <= 65535:
        parser.error('端口必须在 1024 至 65535 之间')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',args.port)) == 0:
            parser.error(f'端口 {args.port} 正在使用中')
    directory = DATA/'system/field_scenes/windows'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    config = directory/'settings.json'
    dump(config,dict(settings_for(req),ApiServerPort=args.port))
    cmd = launch_args_for(scene,config,directory/'ue.log',capture=req['capture'],
                          user_requested_scene=args.user_requested_scene)
    cmd[cmd.index('-RenderOffscreen')] = '-windowed'
    cmd.append('-Multiprocess')
    print(f"{scene['name']} · 127.0.0.1:{args.port} · {directory}",flush=True)
    os.execv(ENGINE,cmd)


if __name__ == '__main__':
    main()
