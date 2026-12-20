"""Managed worker for previewing packaged UnrealZoo scenes through Gym-UnrealCV."""
from __future__ import annotations

import base64
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import threading
import time

from PIL import Image, ImageStat


class UnrealZooPreviewWorker:
    def __init__(self, root, scene, session_dir):
        self.root = Path(root).resolve()
        self.scene = dict(scene)
        self.session_dir = Path(session_dir).resolve()
        self.process = None
        self.port = None
        self.settings_path = self.session_dir / 'unrealzoo-gym-settings.json'
        self.log_path = self.session_dir / 'unrealzoo-worker.log'
        self.ini_path = None
        self.package_lock = None
        self.ini_existed = False
        self.ini_original = None
        self.lock = threading.RLock()

    @staticmethod
    def _free_port():
        for port in range(9100, 10000):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                try:
                    probe.bind(('127.0.0.1', port))
                except OSError:
                    continue
                return port
        raise RuntimeError('UnrealZoo 找不到可用的四位 UnrealCV 端口')

    def _write_settings(self):
        source = Path(self.scene['gym_setting']).resolve()
        binary = Path(self.scene['binary']).resolve()
        if not source.is_file():
            raise FileNotFoundError(f'缺少 UnrealZoo Gym 场景配置：{source}')
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(f'UnrealZoo Linux 运行文件不存在或不可执行：{binary}')
        setting = json.loads(source.read_text(encoding='utf-8'))
        if setting.get('env_map') != self.scene['map']:
            raise ValueError(f'Gym 配置与所选关卡不一致：{source}')
        # The stock BP_drone01 in Track/*.json lacks navigation and set_move
        # in the packaged Linux maps. Modify only this session's copy.
        setting['agents']['drone'].update(
            class_name=['BP_Drone_customized_C'],
            asset_path=['/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized'])
        setting['swarmflow'] = {k: self.scene[k] for k in ('stations', 'overview')}
        setting['env_bin'] = str(binary)
        self.settings_path.write_text(json.dumps(setting, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return binary

    def start(self, cancel=None):
        binary = self._write_settings()
        # The console and standalone Bench generators share one unrealcv.ini.
        self.package_lock = binary.open('rb')
        try:
            fcntl.flock(self.package_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.package_lock.close()
            raise RuntimeError('UnrealZoo 已被占用，请先结束预览或等待试飞结束') from exc
        self.ini_path = binary.parent / 'unrealcv.ini'
        self.ini_existed = self.ini_path.is_file()
        self.ini_original = self.ini_path.read_bytes() if self.ini_existed else None
        self.port = self._free_port()
        python = Path(self.scene['runtime_python']).resolve()
        if not python.is_file():
            raise RuntimeError(f'缺少 UnrealZoo Python 运行环境：{python}；请运行 tools/install_unrealzoo_runtime.sh')
        worker = Path(__file__).with_name('unrealzoo_scene_worker.py').resolve()
        package = Path(self.scene['gym_package']).resolve()
        runtime_packages = Path(self.scene['runtime_packages']).resolve()
        env = os.environ.copy()
        compatibility = (self.root / 'datasets/multidrone_language/tools/unrealzoo_compat').resolve()
        python_paths = [str(runtime_packages), str(compatibility), str(package)]
        if env.get('PYTHONPATH'):
            python_paths.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(python_paths)
        command = [str(python), '-u', str(worker), '--settings', str(self.settings_path),
                   '--map', str(self.scene['map']), '--port', str(self.port), '--binary', str(binary)]
        with self.log_path.open('ab') as log:
            self.process = subprocess.Popen(command, cwd=self.root, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=log, env=env,
                                            start_new_session=True, bufsize=0)
        self._await_message(600, cancel=cancel, expected='ready')
        return {'settings': str(self.settings_path), 'log': str(self.log_path),
                'port': self.port, 'pid': self.process.pid, 'binary': str(binary)}

    def _read_message(self, timeout):
        process = self.process
        if process is None or process.stdout is None:
            raise RuntimeError('UnrealZoo worker 尚未启动')
        deadline = time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        try:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError('等待 UnrealZoo Gym 响应超时；请查看 worker 日志')
                line = process.stdout.readline()
                if not line:
                    code = process.poll()
                    raise RuntimeError(f'UnrealZoo worker 已退出（exit {code}）；请查看 {self.log_path}')
                try:
                    return json.loads(line.decode('utf-8'))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f'UnrealZoo worker 返回无效状态：{line[:200]!r}') from exc
        finally:
            selector.close()

    def _await_message(self, timeout, *, cancel=None, expected=None):
        deadline = time.monotonic() + timeout
        while True:
            if cancel is not None and cancel.is_set():
                self.stop()
                raise RuntimeError('操作者取消了 UnrealZoo 场景启动')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'UnrealZoo 启动超过 {timeout} 秒；请查看 {self.log_path}')
            try:
                message = self._read_message(min(remaining, 1.0))
            except TimeoutError:
                continue
            kind = message.get('event')
            if kind == 'error':
                raise RuntimeError(message.get('message', 'UnrealZoo Gym 启动失败'))
            if expected is None or kind == expected:
                return message

    def preview(self, cancel=None, *, step=False, goals=None):
        with self.lock:
            if cancel is not None and cancel.is_set():
                raise RuntimeError('操作者取消了 UnrealZoo 场景预览')
            if not self.process or self.process.poll() is not None:
                raise RuntimeError('UnrealZoo 场景进程已退出')
            command = {'action': 'step' if step else 'preview', 'goals': goals}
            self.process.stdin.write((json.dumps(command, allow_nan=False) + '\n').encode())
            self.process.stdin.flush()
            message = self._await_message(90, cancel=cancel, expected='preview')
        frames = {}
        for name, encoded in message.get('frames', {}).items():
            raw = base64.b64decode(encoded, validate=True)
            with Image.open(BytesIO(raw)) as image:
                frames[name] = image.convert('RGB').copy()
        required = {'overview', 'Drone1', 'Drone2', 'Drone3'}
        if set(frames) != required:
            raise RuntimeError(f'UnrealZoo 预览图不完整：收到 {sorted(frames)}')
        for view, image in frames.items():
            if image.size != (960, 540) or ImageStat.Stat(image.convert('L')).stddev[0] <= 5:
                raise RuntimeError(f'UnrealZoo {view} 图像分辨率或对比度异常')
        cameras = message.get('camera_ids', [])
        view = message['scene_view']
        ids = [*cameras, view.get('overview_camera_id')]
        if len(ids) != 4 or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != 4:
            raise RuntimeError(f'UnrealZoo 全景与机载相机需要四路独立 ID：{ids}')
        if view.get('level') != self.scene['map']:
            raise RuntimeError(f"UnrealZoo 实际关卡与所选地图不一致：{view.get('level')}")
        return frames, {'backend': 'gym-unrealcv', 'map': self.scene['map'],
                        'players': message.get('players', []), 'camera_ids': cameras,
                        'scene_view': view}

    @staticmethod
    def _group_exists(pgid):
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _terminate_group(self, process, *, allow_force):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if not allow_force:
                raise RuntimeError('受管 UnrealZoo 场景未在期限内退出')
        deadline = time.monotonic() + 15
        while self._group_exists(process.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if self._group_exists(process.pid):
            if not allow_force:
                raise RuntimeError('受管 UnrealZoo 子进程未在期限内退出')
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            process.wait(timeout=10)

    def _restore_ini(self):
        try:
            if self.ini_path is not None:
                if self.ini_existed:
                    self.ini_path.write_bytes(self.ini_original)
                else:
                    self.ini_path.unlink(missing_ok=True)
                self.ini_path = None
        finally:
            if self.package_lock is not None:
                self.package_lock.close()
                self.package_lock = None

    def stop(self, *, allow_force=True):
        process = self.process
        if process is None:
            self._restore_ini()
            return
        try:
            if process.poll() is None:
                try:
                    with self.lock:
                        process.stdin.write(b'{"action":"stop"}\n')
                        process.stdin.flush()
                        self._read_message(30)
                    process.wait(timeout=30)
                except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired):
                    if not allow_force:
                        raise RuntimeError('受管 UnrealZoo 场景未在期限内退出')
                    self._terminate_group(process, allow_force=True)
            if self._group_exists(process.pid):
                self._terminate_group(process, allow_force=allow_force)
        finally:
            if process.poll() is not None:
                self._restore_ini()
                for stream in (process.stdin, process.stdout):
                    if stream:
                        try:
                            stream.close()
                        except OSError:
                            pass
                self.process = None
