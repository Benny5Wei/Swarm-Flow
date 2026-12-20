"""Owned UE process management and real, pause/step multi-camera collection."""
from contextlib import ExitStack, contextmanager
import asyncio
import copy
import csv
import errno
import hashlib
import io
import json
import math
import os
import queue
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from fractions import Fraction

import av
import cosysairsim as airsim
from PIL import Image

from avoidance import LIDAR_NAME, LIDAR_SETTINGS, ObstacleAvoidance, AvoidanceError
from ground_calibration import assess_ground
import airborne_start
import site_m06_clearance as m06_clearance
from landmark_environment import ensure_environment, LandmarkEnvironmentError
from ambient_population import prepare_population
from native_surface_target import verify_surface, prepare_junction_targets
from landing import LANDING_SENSOR, LANDING_SETTINGS, SafeLanding
from image_capture import ImageCapture
from capture_schedule import CaptureSchedule, RGB_HZ, normalize_sampling
from capture_quality import capture_dimensions
from scene_catalog import FIELD_SCENES, SCENES, available
from unrealzoo_preview import UnrealZooPreviewWorker
from capture_rendering import configure_capture_rendering
from landmark_framing import LandmarkCameraRig
from landmark_arrival import LandmarkArrival
from single_target_camera import SingleTargetCameraRig
from single_target_task import landing_centroid_report, arrival_terminal_report, registered_target_report
# Load the pre-arm resolver and its measurement adapter together at service startup.
# Lazy first-use imports can combine a running old caller with newly edited files.
from automatic_altitude import ground_plan, resolve as resolve_altitude, require_resolved
from landmark_altitude import measure_camera_offsets

# v12: native batch capture; both scene projects pin the validated matching plugin.
IMAGE_CAPTURE_MODE = 'batch'

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'datasets/multidrone_language'
ENGINE = ROOT / 'UE5/Engine/Binaries/Linux/UnrealEditor'
COLLECTOR_VERSION = 74
PORT = 41461  # Separate from legacy collector's 41451. Never control a foreign UE.
SELECTION_TRIAL_PORT = 41481  # Keep the interactive picker and formal endpoint untouched.
FIXED_DAYLIGHT = {
    'Enabled': False,
    'StartDateTime': '2026-06-21 12:00:00',
    'StartDateTimeDst': False,
    'CelestialClockSpeed': 0.0,
    'UpdateIntervalSecs': 0.1,
    'MoveSun': False,
}
FIXED_SUN_PITCH_DEG = -60.0
FIXED_SUN_YAW_DEG = -35.0
DAYLIGHT_EXPOSURE_COMPENSATION = 0.5
CAPTURE_ANTIALIASING_DPCVARS = (
    'r.AntiAliasingMethod=4,'
    'r.PostProcessAAQuality=6,'
    'r.TSR.History.ScreenPercentage=200,'
    'r.TSR.ShadingRejection.Flickering=1,'
    'r.TSR.ShadingRejection.Flickering.AdjustToFrameRate=0,'
    'r.TSR.History.R11G11B10=0,'
    'r.MaxAnisotropy=16,'
    'r.AirSim.SceneCaptureSupersample=2'
)
UE_STARTUP_TIMEOUT_SECONDS = int(os.environ.get('SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS', '600'))
if UE_STARTUP_TIMEOUT_SECONDS <= 0:
    raise ValueError('SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS must be positive')
CITYSAMPLE_STABILITY_SECONDS = 20.0
CITYSAMPLE_STABILITY_POLL_SECONDS = 1.0


def utc():
    return datetime.now(timezone.utc).isoformat()

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as handle:
        handle.write(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def client(timeout=60):
    return airsim.MultirotorClient(ip='127.0.0.1', port=PORT, timeout_value=timeout)

@contextmanager
def managed_client(timeout=60, *, factory=None):
    # msgpackrpc attaches a periodic timer and a background reader to the
    # current Tornado loop. Closing its TCP transport alone leaves both alive.
    from tornado.ioloop import IOLoop
    try:
        previous = asyncio.get_event_loop()
    except RuntimeError:  # fresh worker thread
        previous = None
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        with ExitStack() as cleanup:
            io_loop = IOLoop.current()
            cleanup.callback(io_loop.close, all_fds=True)
            def drain():
                tasks = asyncio.all_tasks(loop)
                for task in tasks:
                    task.cancel()
                if tasks:
                    loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            cleanup.callback(drain)
            c = (factory or client)(timeout=timeout)
            if isinstance(c, airsim.VehicleClient):
                rpc = c.client
                cleanup.callback(rpc.close)
                cleanup.callback(rpc._loop.dettach_periodic_callback)
            yield c
    finally:
        if not loop.is_closed():
            loop.close()
        asyncio.set_event_loop(previous)

def xyz(v):
    return [float(v.x_val), float(v.y_val), float(v.z_val)]

def fatal_flight_contact(has_collided, stamp, previous, z, ground, *, airborne_contact):
    # E-series flights have no landing phase or floor-contact exemption.
    return has_collided and (airborne_contact or (stamp > previous and z < ground-.5))


def collision_state_evidence(c, states, positions):
    """Read-only diagnostics: physics estimates are not proof of UE actor poses.

    Keep the original collision fatal even if a diagnostic RPC fails. Never
    reset/reposition a pawn or discard a collision based on estimated spacing.
    """
    evidence = {'estimated_positions_world_ned_m': copy.deepcopy(positions),
                'velocities_ned_mps': {n:xyz(s.kinematics_estimated.linear_velocity)
                                       for n,s in states.items()},
                'actor_positions_world_ned_m': {}, 'actor_estimate_errors_m': {},
                'actor_read_errors': {}}
    for name in positions:
        try:
            actual = xyz(c.simGetObjectPose(name, ned=True).position)
            if not all(math.isfinite(v) for v in actual):
                raise ValueError('UE actor pose is non-finite or actor is missing')
            evidence['actor_positions_world_ned_m'][name] = actual
            evidence['actor_estimate_errors_m'][name] = math.dist(actual, positions[name])
        except Exception as exc:
            evidence['actor_read_errors'][name] = str(exc)
    return evidence


def settings_for(req, initial_headings=None):
    exposure = SCENES[req['scene_id']].get('exposure', DAYLIGHT_EXPOSURE_COMPENSATION)
    width, height = capture_dimensions(req, 'overview')
    fpv_width, fpv_height = capture_dimensions(req, 'Drone1')
    vehicles = {}
    for p in req['spawn_positions_ned_m']:
        vehicles[p['vehicle_name']] = {'VehicleType': 'SimpleFlight', 'AutoCreate': True, **{k.upper(): p[k] for k in ('x','y','z')}}
        # Default junction orientation when no compiled outbound heading is supplied.
        if (req['scene_id'] == 'citysample' and abs(p['z']-4.5) < 1e-6
                and math.hypot(p['x']-SCENES['citysample']['default_spawn'][0],
                               p['y']-SCENES['citysample']['default_spawn'][1]) <= 15.):
            vehicles[p['vehicle_name']]['Yaw'] = SCENES['citysample']['default_yaw_degrees']
    if req.get('initial_state', {}).get('mode') == 'airborne_formation':
        for vehicle in vehicles.values():
            vehicle.update(DefaultVehicleState='Armed', Roll=0., Pitch=0.,
                           Yaw=req['initial_state']['heading_degrees'])
            vehicle['Sensors'] = {LANDING_SENSOR: copy.deepcopy(LANDING_SETTINGS)}
    if initial_headings is not None:
        if set(initial_headings) != set(vehicles):
            raise ValueError('Initial headings require the complete fleet')
        for name, angle in initial_headings.items():
            if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
                raise ValueError('Initial body heading must be finite')
            vehicles[name]['Yaw'] = float(angle)
    if req['capture'].get('obstacle_avoidance_enabled', False):
        for vehicle in vehicles.values():
            vehicle['Sensors'] = {LIDAR_NAME: copy.deepcopy(LIDAR_SETTINGS),
                                  LANDING_SENSOR: copy.deepcopy(LANDING_SETTINGS)}
    vehicles['Drone1']['Cameras'] = {'overview': {'External': True, 'ExternalLocal': True, 'X': -5, 'Y': 0, 'Z': -45, 'Pitch': -85, 'Roll': 0.0, 'Yaw': 0.0, 'CaptureSettings': [{'ImageType':0, 'ForceUpdate':False, 'Width':width, 'Height':height, 'FOV_Degrees':55, 'AutoExposureCompensation':exposure}]}}
    from site_landmark_audit import site_e_task
    fpv=[{'ImageType':0,'ForceUpdate':False,'Width':fpv_width,'Height':fpv_height,'FOV_Degrees':90,'MotionBlurAmount':0,'AutoExposureCompensation':exposure}]
    if site_e_task(req):
        # Same optical intrinsics as camera 0's RGB; requested only for a disputed view.
        fpv.append({'ImageType':1,'ForceUpdate':False,'Width':fpv_width,'Height':fpv_height,'FOV_Degrees':90,'MotionBlurAmount':0})
    return {'SettingsVersion':1.2, 'SimMode':'Multirotor', 'ApiServerPort':PORT, 'LocalHostIp':'127.0.0.1', 'ClockSpeed':1., 'ClockType':'SteppableClock',
            'TimeOfDay':copy.deepcopy(FIXED_DAYLIGHT),
            'Vehicles':vehicles, 'CameraDefaults':{'CaptureSettings':fpv}}


def apply_fixed_daylight(c):
    # City Sample streams the sun actor after AirSim's startup-time discovery.
    # Disable the celestial clock and set the loaded directional light directly.
    c.simSetTimeOfDay(False, '', False, 0.0, 0.1, False)

    for actor in c.simListSceneObjects('.*[Nn]ightmode.*'):
        if all(ch.isalnum() or ch in '_.-' for ch in actor):
            c.simRunConsoleCommand(f'ke {actor} set_dayTime')

    lights = c.simListSceneObjects('.*DirectionalLight.*')
    if not lights:
        raise RuntimeError('固定日照失败：场景中未找到 DirectionalLight')
    light = 'DirectionalLight2' if 'DirectionalLight2' in lights else sorted(lights)[0]

    pose = c.simGetObjectPose(light, ned=False)
    pose.orientation = airsim.euler_to_quaternion(
        0.0,
        math.radians(FIXED_SUN_PITCH_DEG),
        math.radians(FIXED_SUN_YAW_DEG),
    )
    if not c.simSetObjectPose(light, pose, teleport=True):
        raise RuntimeError(f'固定日照失败：无法设置 {light} 姿态')

    actual = c.simGetObjectPose(light, ned=False)
    _, pitch, yaw = airsim.quaternion_to_euler_angles(actual.orientation)
    if (abs(math.degrees(pitch) - FIXED_SUN_PITCH_DEG) > 1.0
            or abs(math.degrees(yaw) - FIXED_SUN_YAW_DEG) > 1.0):
        raise RuntimeError(f'固定日照失败：{light} 姿态未生效')


def apply_collection_lighting(c, req):
    """Keep authored daylight for CitySample and the outdoor levels.

    The old collection-only dayTime event and sun rotation changed the world
    after selection. Do not compensate by changing the preview to that world.
    Camera viewpoints/FOV and sensor rendering remain separate from lighting.
    """
    if req['scene_id'] == 'soulcity':
        apply_fixed_daylight(c)
        return {'schema':'collection-scene-lighting-v1', 'policy':'legacy_fixed_daylight',
                'scene_id':req['scene_id'], 'sun_overridden':True}
    if not c.simIsPause():
        raise RuntimeError('场景光照核查需要暂停仿真，禁止边飞行边改变场景')
    # Apply this at both picker and collector startup and again after reset.
    # Freeze the authored daytime sun rather than rotating it only in capture.
    c.simSetTimeOfDay(False, '', False, 0.0, 0.1, False)
    lights = sorted(c.simListSceneObjects('.*DirectionalLight.*'))
    if not lights:
        raise RuntimeError('选点场景光照核查失败：未加载 DirectionalLight')
    observed = {}
    for name in lights:
        pose = c.simGetObjectPose(name, ned=False)
        q = pose.orientation
        values = [*xyz(pose.position), q.x_val, q.y_val, q.z_val, q.w_val]
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError(f'选点场景光照核查失败：{name} 姿态无效')
        observed[name] = {'position_api_ned_false':values[:3], 'orientation_xyzw':values[3:]}
    return {'schema':'collection-scene-lighting-v1', 'policy':('preserve_authored_field_lighting' if req['scene_id'] in FIELD_SCENES else 'preserve_authored_picker_lighting'),
            'scene_id':req['scene_id'], 'map':SCENES[req['scene_id']]['map'],
            'sun_overridden':False, 'daytime_event_sent':False,
            'time_progression_enabled':False,
            'directional_lights':observed,
            'selection_ref':copy.deepcopy(req.get('selection_ref')),
            'scope':'Read-only lighting inventory; not full scene or pixel-equivalence certification'}

def picker_environment():
    # The user service can start before GDM imports the desktop environment.
    if 'INVOCATION_ID' not in os.environ:
        return None
    try:
        result = subprocess.run(
            ['systemctl', '--user', 'show-environment', '--output=json'],
            capture_output=True, check=True, timeout=3,
        )
        desktop = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None  # Inherit the caller's environment when systemd is unavailable.
    if not (desktop.get('DISPLAY') or desktop.get('WAYLAND_DISPLAY')):
        return None
    env = os.environ.copy()
    for key in ('DISPLAY', 'WAYLAND_DISPLAY', 'XAUTHORITY'):
        env.pop(key, None)
        if desktop.get(key):
            env[key] = desktop[key]
    return env


def launch_args_for(scene, settings_path, log_path, *, selection_request=None, capture=None, streaming_request=None):
    # Keep the interactive picker readable; offscreen collection follows the chosen quality.
    width, height = ((1920, 1080) if selection_request is not None
                     else capture_dimensions({'capture': capture or {}}, 'Drone1'))
    args = [str(ENGINE), scene['project'],
            scene['map']+'?game=/Script/AirSim.AirSimGameMode',
            '-game', '-windowed' if selection_request is not None else '-RenderOffscreen',
            f'-ResX={width}', f'-ResY={height}', '-nosound',
            f'-dpcvars={CAPTURE_ANTIALIASING_DPCVARS}']
    if selection_request is not None:
        args.append(f'-ManualSelectionRequest={Path(selection_request).resolve()}')
    if streaming_request is not None:
        if selection_request is not None:
            raise ValueError('选点与采集区域加载必须分别启动')
        args.append(f'-CaptureStreamingRequest={Path(streaming_request).resolve()}')
    if scene['id'] in FIELD_SCENES:
        args.extend(['-noraytracing', '-FixedSeed'])
    if scene['id'] == 'citysample':
        # Keep World Partition's normal async loader: forcing synchronous
        # loading crashes UE 5.8 inside FlushLoading while GenerateStreaming.
        # The Vulkan material crash occurred in a Parallel RHI Translate task.
        # Disable only that translation path early, before device profiles and
        # render startup, while preserving bindless shader compatibility/cache.
        args.extend([
            '-noraytracing',
            '-FixedSeed', '-CollectionPopulation',
            '-ForceDPCVars=r.RHICmd.ParallelTranslate.Enable=0',
        ])
    args.extend([f'-settings={settings_path}', f'-abslog={log_path}'])
    return args


class SceneManager:
    def __init__(self, root=DATA, *, port=PORT, selection_snapshot=None):
        self.root = Path(root)
        self.port = port
        self.selection_snapshot = copy.deepcopy(selection_snapshot)
        self.client_factory = (None if port == PORT else
                               lambda timeout: airsim.MultirotorClient(ip='127.0.0.1', port=port, timeout_value=timeout))
        self.process = None
        self.signature = None
        self.unrealzoo_worker = None
        self.state = {'status':'stopped', 'scene_id':None, 'message':'尚未启动 UE 场景'}
        self.lock = threading.RLock()

    def status(self):
        with self.lock:
            if self.process and self.process.poll() is not None and self.state['status'] == 'ready':
                self.state.update(status='error', message=f'UE 已退出：{self.process.returncode}')
            return copy.deepcopy(self.state)

    def stop(self, *, allow_force=True):
        if self.unrealzoo_worker is not None:
            self.unrealzoo_worker.stop(allow_force=allow_force)
            self.unrealzoo_worker = None
        elif self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                if not allow_force:
                    raise RuntimeError('受管 UE 未在期限内退出，不签发安全回执')
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=10)
        self.process = None
        self.signature = None
        with self.lock:
            self.state.pop('scene_view', None)
            self.state.update(status='stopped', message='服务管理的 UE 场景已停止')

    def ensure_unrealzoo(self, req, scene, cancel=None):
        signature = json.dumps({'scene':req['scene_id'], 'map':scene['map'],
                                'binary':scene['binary'], 'drones':req.get('drone_count', 3)}, sort_keys=True)
        if (self.signature == signature and self.process and self.process.poll() is None
                and self.state['status'] == 'ready'):
            return dict(backend='gym-unrealcv', map=scene['map'], settings=self.state.get('settings'))
        self.stop()
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        session = self.root/'system/console/runtime'/stamp
        session.mkdir(parents=True)
        worker = UnrealZooPreviewWorker(ROOT, scene, session)
        with self.lock:
            self.state = {'status':'starting', 'scene_id':req['scene_id'], 'backend':'unrealzoo', 'map':scene['map'],
                          'message':'正在启动 UnrealZoo UE5.7 场景与三架无人机',
                          'settings':str(worker.settings_path), 'log':str(worker.log_path),
                          'drone_count':3}
        self.unrealzoo_worker = worker
        try:
            info = worker.start(cancel=cancel)
            self.process = worker.process
            self.signature = signature
            with self.lock:
                self.state.update(status='ready', message='UnrealZoo 场景已就绪，等待预览采集',
                                  pid=info['pid'], unrealcv_port=info['port'], binary=info['binary'])
            return dict(backend='gym-unrealcv', map=scene['map'], settings=info['settings'],
                        pid=info['pid'], unrealcv_port=info['port'])
        except Exception:
            try:
                worker.stop()
            finally:
                self.unrealzoo_worker = None
                self.process = None
                self.signature = None
            raise

    def capture_unrealzoo_preview(self, cancel=None):
        if self.unrealzoo_worker is None:
            raise RuntimeError('UnrealZoo 预览进程未启动')
        result = self.unrealzoo_worker.preview(cancel=cancel)
        with self.lock:
            self.state['scene_view'] = result[1]
            self.state['message'] = 'UnrealZoo 三机已暂停，四路预览已就绪'
        return result

    def finish_clearance_scene(self, owned):
        """Reap only the UE process captured for this episode. Paused alone is not terminal."""
        with self.lock:
            if (owned is None or self.process is not owned or owned.poll() is not None or not self.signature or
                    self.state.get('status')!='ready' or self.state.get('pid')!=owned.pid):
                raise RuntimeError('无法确认本条受管 UE 的进程归属')
            self.stop(allow_force=False)
            code=owned.poll()
            if (self.process is not None or self.signature is not None or self.state.get('status')!='stopped' or
                    type(code) is not int or code not in (0,-int(signal.SIGTERM),128+int(signal.SIGTERM))):
                raise RuntimeError(f'受管 UE 未正常结束：{code}')
            with socket.socket() as sock:
                sock.settimeout(1.)
                if sock.connect_ex(('127.0.0.1',self.port))!=errno.ECONNREFUSED:
                    raise RuntimeError('无法确认本条仿真 RPC 端口已释放')
            return dict(pid=owned.pid,exit_code=code,scene_stopped=True,rpc_released=True)

    def wait_for_scene_stability(self, c, expected_vehicles, cancel=None, seconds=None):
        """Hold CitySample paused until RPC, streaming, and render startup settle."""
        seconds = CITYSAMPLE_STABILITY_SECONDS if seconds is None else max(0.0, float(seconds))
        expected_vehicles = set(expected_vehicles)
        deadline = time.monotonic() + seconds
        checks = 0
        c.simPause(True)
        with self.lock:
            self.state.update(message=f'CitySample 正在稳定加载（约 {seconds:g} 秒）')
        while True:
            if cancel and cancel.is_set():
                raise RuntimeError('操作者取消了场景启动')
            if not self.process or self.process.poll() is not None:
                code = None if not self.process else self.process.returncode
                raise RuntimeError(f'UE 在场景稳定期退出（exit {code}）')
            if not c.ping():
                raise RuntimeError('AirSim RPC 在场景稳定期失联')
            vehicles = set(c.listVehicles())
            if vehicles != expected_vehicles:
                raise RuntimeError(f'场景稳定期车辆列表不一致：{sorted(vehicles)}')
            checks += 1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Keep simulation time frozen. World Partition and render startup
            # continue on engine frames while paused, whereas simContinueForTime
            # can block indefinitely when a streamed CitySample frame stalls.
            time.sleep(min(CITYSAMPLE_STABILITY_POLL_SECONDS, remaining))
        with self.lock:
            self.state['stability_checks'] = checks

    def prepare_environment(self, c, req):
        if req.get('scene_id') == 'citysample':
            lighting = apply_collection_lighting(c, req)
            with self.lock:
                self.state['scene_lighting'] = lighting
        # Disable moving traffic/crowds while preserving parked vehicles.
        snapshot_args = {'selection_snapshot': self.selection_snapshot} if self.selection_snapshot else {}
        population = prepare_population(c, self.root, req, **snapshot_args)
        with self.lock:
            if population is not None:
                self.state['ambient_population'] = population
            else:
                self.state.pop('ambient_population', None)
        junction = prepare_junction_targets(c, self.root, req)
        with self.lock:
            if junction is not None:
                self.state['junction_targets'] = junction
            else:
                self.state.pop('junction_targets', None)
        report = ensure_environment(c, self.root, req)
        with self.lock:
            if report is not None:
                self.state['landmark_environment'] = report
            else:
                self.state.pop('landmark_environment', None)

    def ensure(self, req, cancel=None, initial_headings=None, *, selection_request=None):
        scene = SCENES[req['scene_id']]
        if not available(scene):
            if scene.get('backend') == 'unrealzoo':
                raise RuntimeError(f"UnrealZoo 运行包或 Gym 运行环境未就绪：{scene['map']}")
            raise RuntimeError(f"未安装工程或地图 {scene['name']} · {scene['map']}")
        if scene.get('backend') == 'unrealzoo':
            if selection_request is not None:
                raise RuntimeError('UnrealZoo 当前支持三机预览，不支持 AirSim UE 选点插件')
            return self.ensure_unrealzoo(req, scene, cancel=cancel)
        settings = settings_for(req, initial_headings=initial_headings)
        settings['ApiServerPort'] = self.port
        from capture_streaming import atomic_region, prepare, wait_ready
        atomic_area = atomic_region(self.root, req) if selection_request is None else None
        signature_parts = [req['scene_id'], settings, str(selection_request) if selection_request else None,
                           req.get('selection_ref')]
        if atomic_area:
            signature_parts.append(atomic_area)
        signature = json.dumps(signature_parts, sort_keys=True)
        if self.signature == signature and self.process and self.process.poll() is None and self.state['status'] == 'ready':
            if self.state.get('capture_streaming'):
                wait_ready(self.state['capture_streaming']['request'],self.process,cancel)
            with managed_client(timeout=40, factory=self.client_factory) as c:
                self.prepare_environment(c, req)
            return settings
        self.stop()
        # Never attach to an unrelated simulator or terminate it.
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',self.port)) == 0:
                raise RuntimeError(f'端口 {self.port} 被外部进程占用；拒绝接管')
        if not ENGINE.is_file():
            raise RuntimeError(f'找不到 UnrealEditor {ENGINE}')
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        session = self.root/'system/console/runtime'/stamp
        session.mkdir(parents=True)
        settings_path = session/'airsim-settings.json'
        dump(settings_path, settings)
        log_path = session/'ue.log'
        with self.lock:
            self.state = {'status':'starting', 'scene_id':req['scene_id'], 'message':'正在启动 UE、加载地图和着色器', 'log':str(log_path), 'drone_count':req['drone_count'], 'settings':str(settings_path)}
        snapshot_args = {'selection_snapshot': self.selection_snapshot} if self.selection_snapshot else {}
        streaming_request = (prepare(self.root,req,session,scene['project'],atomic_area=atomic_area,**snapshot_args) if selection_request is None else None)
        args = launch_args_for(scene, settings_path, log_path, selection_request=selection_request,
                               capture=req['capture'],streaming_request=streaming_request)
        if self.port != PORT:
            args.append('-Multiprocess')  # Do not write shared editor/project settings.
        with (session/'launcher.log').open('wb') as log:
            self.process = subprocess.Popen(
                args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env=picker_environment() if selection_request is not None else None,
            )
        # A clean City Sample install builds Nanite meshes before RPC is available.
        deadline = time.monotonic() + UE_STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if cancel and cancel.is_set():
                self.stop()
                raise RuntimeError('操作者取消了场景启动')
            if self.process.poll() is not None:
                raise RuntimeError(f'UE 启动失败（exit {self.process.returncode}），请查看 {log_path}')
            try:
                with socket.create_connection(('127.0.0.1',self.port), timeout=.5):
                    pass
                with managed_client(timeout=3, factory=self.client_factory) as c:
                    if c.ping() and set(c.listVehicles()) == set(settings['Vehicles']):
                        c.simPause(True)
                        if req['scene_id'] == 'citysample':
                            self.wait_for_scene_stability(c, settings['Vehicles'], cancel=cancel)
                        if streaming_request:
                            loaded = wait_ready(streaming_request,self.process,cancel)
                            with self.lock:
                                self.state['capture_streaming'] = loaded
                        with managed_client(timeout=40, factory=self.client_factory) as environment_client:
                            self.prepare_environment(environment_client, req)
                        self.signature = signature
                        with self.lock:
                            self.state.update(status='ready', message='真实 AirSim RPC 已就绪', pid=self.process.pid)
                        return settings
            except LandmarkEnvironmentError:
                self.stop()
                raise
            except Exception:
                pass
            time.sleep(1)
        self.stop()
        raise RuntimeError(f'UE 加载超时；查看 {log_path}')

class CameraRig:
    def __init__(self, c, origins):
        self.c, self.origins = c, origins
        c.simSetCameraPose('overview', airsim.Pose(airsim.Vector3r(0,0,0), airsim.Quaternionr(0,0,0,1)), vehicle_name='Drone1')
        # FOV is fixed for this collector. Re-sending it before every paused frame
        # adds a synchronous RPC without changing the requested framing.
        c.simSetCameraFov('overview',75.,vehicle_name='Drone1')
        reported = xyz(c.simGetCameraInfo('overview', vehicle_name='Drone1').pose.position)
        self.offset = [reported[k]+origins['Drone1'][k] for k in range(3)]

    def track(self, positions):
        center = [sum(p[k] for p in positions)/len(positions) for k in range(3)]
        # Fit actual horizontal extents, not a 30 m minimum sphere: small groups
        # should stay large in the frame, especially in Soul City's narrow streets.
        single = len(positions)==1
        margin = .8 if single else 1.5
        half_x = max(abs(p[0]-center[0]) for p in positions)+margin
        half_y = max(abs(p[1]-center[1]) for p in positions)+margin
        fov = 75.
        tangent = math.tan(math.radians(fov)/2)
        height = max(2.5 if single else 4., half_x/(tangent/(16/9))/.8, half_y/tangent/.8)
        setback = .25 if single else 1.
        world = [center[0]-setback, center[1], center[2]-height]
        pitch = -math.atan2(height,setback)
        pose = airsim.Pose(airsim.Vector3r(*[world[k]-self.offset[k] for k in range(3)]), airsim.utils.euler_to_quaternion(0,pitch,0))
        self.c.simSetCameraPose('overview', pose, vehicle_name='Drone1')
        return {'camera_world_ned_m':world, 'target_world_ned_m':center, 'horizontal_fov_degrees':fov,
                'occlusion_checked':False}


class EncoderPipeline:
    """Bounded, ordered archive and preview stages; neither stage drops frames.

    Keep unsafe UE image requests serial. Only CPU-side processing is pipelined.
    Each stream owns one archive worker and one preview worker. Slow publication
    eventually backpressures capture instead of consuming unbounded memory.
    """
    _STOP = object()

    def __init__(self, sinks, publish, timings, pending_per_stream=2):
        if isinstance(pending_per_stream, bool) or not isinstance(pending_per_stream, int) or pending_per_stream < 1:
            raise ValueError('pending_per_stream must be a positive integer')
        self.sinks, self.publish, self.timings = sinks, publish, timings
        self._queues = {name:queue.Queue(maxsize=pending_per_stream) for name in sinks}
        self._previews = {name:queue.Queue(maxsize=pending_per_stream) for name in sinks}
        self._lock = threading.Lock()
        self._errors = []
        self._threads, self._preview_threads = [], []
        self._closed = False
        for name in sinks:
            for target, label, threads in ((self._work, 'encode', self._threads),
                                           (self._preview_work, 'preview', self._preview_threads)):
                thread = threading.Thread(target=target, args=(name,), name=f'{label}-{name}', daemon=True)
                thread.start()
                threads.append(thread)

    def _add_timing(self, key, elapsed):
        with self._lock:
            self.timings[key] = self.timings.get(key, 0.) + elapsed

    def _remember_error(self, name, exc):
        with self._lock:
            self._errors.append(f'{name}: {type(exc).__name__}: {exc}')

    def _raise_if_failed(self):
        with self._lock:
            if self._errors:
                raise RuntimeError('异步图像编码失败：'+self._errors[0])

    def _put(self, items, item, timing):
        started = time.monotonic()
        try:
            while True:
                self._raise_if_failed()
                try:
                    items.put(item, timeout=.1)
                    return
                except queue.Full:
                    continue
        finally:
            self._add_timing(timing, time.monotonic()-started)

    def _work(self, name):
        items = self._queues[name]
        sink = self.sinks[name]
        while True:
            item = items.get()
            try:
                if item is self._STOP:
                    return
                self._raise_if_failed()
                response, zero, captured_at = item
                started = time.monotonic()
                data = raw_scene_bytes(response, (sink.width, sink.height))
                self._add_timing('raw_validation_s', time.monotonic()-started)
                started = time.monotonic()
                sink.add(data, int(response.time_stamp), zero, raw_rgb=True, captured_at=captured_at)
                self._add_timing('video_encode_s', time.monotonic()-started)
                started = time.monotonic()
                metrics = sink.metrics()
                self._add_timing('metrics_s', time.monotonic()-started)
                # Snapshot at encoding time: a slow preview must not publish the
                # later frame count/timestamps of a subsequent archive frame.
                self._put(self._previews[name], (data, metrics, captured_at), 'preview_queue_wait_s')
            except Exception as exc:
                self._remember_error(name, exc)
            finally:
                items.task_done()

    def _preview_work(self, name):
        items = self._previews[name]
        sink = self.sinks[name]
        while True:
            item = items.get()
            try:
                if item is self._STOP:
                    return
                self._raise_if_failed()
                data, metrics, captured_at = item
                started = time.monotonic()
                image = Image.frombytes('RGB', (sink.width, sink.height), data)
                self._add_timing('preview_conversion_s', time.monotonic()-started)
                started = time.monotonic()
                preview = preview_jpeg(image)
                self._add_timing('preview_encode_s', time.monotonic()-started)
                started = time.monotonic()
                self.publish(name, preview, {**metrics, 'captured_monotonic_s':captured_at,
                                             'preview_content_type':'image/jpeg'})
                self._add_timing('preview_publish_s', time.monotonic()-started)
            except Exception as exc:
                self._remember_error(name, exc)
            finally:
                items.task_done()

    def submit(self, name, response, zero, captured_at):
        if self._closed:
            raise RuntimeError('编码队列已关闭')
        self._put(self._queues[name], (response, zero, captured_at), 'archive_queue_wait_s')

    def close(self):
        if not self._closed:
            self._closed = True
            # Even after a worker failure, drain both bounded stages and join all
            # workers BEFORE reporting it; never leave daemon workers on a sink
            # which the Collector is about to close.
            for items in self._queues.values():
                items.put(self._STOP)
            for thread in self._threads:
                thread.join()
            for items in self._previews.values():
                items.put(self._STOP)
            for thread in self._preview_threads:
                thread.join()
        self._raise_if_failed()

class VideoSink:
    """Encode each source once with source simulation PTS, never manufacture CFR frames."""
    def __init__(self, directory, width, height, *, nominal_hz=50):
        directory.mkdir(parents=True)
        self.path = directory/'video.mp4'
        self.container = av.open(str(self.path), mode='w')
        self.nominal_hz = nominal_hz
        self.stream = self.container.add_stream('libx264', rate=nominal_hz)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = 'yuv420p'
        self.stream.time_base = Fraction(1,1000000)
        self.stream.codec_context.time_base = Fraction(1,1000000)
        self.stream.options = {'crf':'14','preset':'fast', 'threads':'2', 'bf':'0'}
        self.rows_file = (directory/'timestamps.csv').open('w', newline='')
        self.rows = csv.writer(self.rows_file)
        self.rows.writerow(['frame','simulation_timestamp_ns','simulation_elapsed_s','wall_timestamp_ns','image_sha256'])
        self.width, self.height = width, height
        self.times = []
        self.max_source_gap_ns = 0
        self.stage_timings = {key:0. for key in ('frame_conversion_s', 'codec_mux_s', 'hash_log_s', 'flush_s')}
        self.wall_times = []
        self.count = 0
        self.last_hash = None
        self.equal_images = 0
        self.closed = False

    def add(self, data, stamp, zero, *, image=None, captured_at=None, raw_rgb=False):
        if self.times and stamp <= self.times[-1]:
            raise RuntimeError('仿真图像时间戳重复或倒退，拒绝重复帧')
        started = time.monotonic()
        if raw_rgb:
            frame = packed_rgb_frame(data, self.width, self.height)
        else:
            if image is None:
                with Image.open(io.BytesIO(data)) as source:
                    image = source.convert('RGB')
            if image.size != (self.width,self.height):
                raise RuntimeError(f'原生分辨率不符：{image.size} != {(self.width,self.height)}')
            frame = av.VideoFrame.from_image(image)
        self.stage_timings['frame_conversion_s'] += time.monotonic()-started
        frame.pts = round((stamp-zero)/1000)
        frame.time_base = Fraction(1,1000000)
        started = time.monotonic()
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.stage_timings['codec_mux_s'] += time.monotonic()-started
        started = time.monotonic()
        digest = hashlib.sha256(data).hexdigest()
        self.equal_images += int(digest == self.last_hash)
        self.last_hash = digest
        if self.times:
            self.max_source_gap_ns = max(self.max_source_gap_ns, stamp-self.times[-1])
        self.times.append(stamp)
        self.wall_times.append(time.monotonic() if captured_at is None else captured_at)
        self.rows.writerow([self.count,stamp,(stamp-zero)/1e9,time.time_ns(),digest])
        self.count += 1
        self.stage_timings['hash_log_s'] += time.monotonic()-started

    def close(self):
        if self.closed:
            return
        self.closed = True
        started = time.monotonic()
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
            if self.path.is_file():  # No output is created if the first source frame was rejected.
                with self.path.open('rb') as handle:
                    os.fsync(handle.fileno())
            self.rows_file.flush()
            os.fsync(self.rows_file.fileno())
            self.rows_file.close()
            self.stage_timings['flush_s'] += time.monotonic()-started

    def metrics(self):
        duration = (self.times[-1]-self.times[0])/1e9 if len(self.times)>1 else 0
        wall = self.wall_times[-1]-self.wall_times[0] if len(self.wall_times)>1 else 0
        return {'width':self.width,'height':self.height,'frames':self.count,'simulation_duration_s':duration,
                'wall_capture_fps':(self.count-1)/wall if wall>0 else 0,
                'wall_capture_duration_s':wall, 'simulation_speed_ratio':duration/wall if wall>0 else 0,
                'source_simulation_fps':(self.count-1)/duration if duration else 0,
                'max_source_gap_s':self.max_source_gap_ns/1e9,'equal_adjacent_images':self.equal_images,
                'nominal_hz':self.nominal_hz,
                'note':'静止时独立渲染的图像可能相同；哈希相同不用于虚增或删除帧', 'codec':'H264 CRF14', 'variable_pts':True}

def packed_rgb_frame(data, width, height):
    """One explicit RGB copy, without the RGB -> PIL -> ndarray round trip.

    PyAV pads some row strides. Preserve all pixels, including odd widths, and
    never treat stride padding as image content. No colour conversion here.
    """
    if len(data) != width*height*3:
        raise RuntimeError('原始 RGB 字节长度异常')
    frame = av.VideoFrame(width, height, 'rgb24')
    plane = frame.planes[0]
    row = width*3
    if plane.line_size == row and plane.buffer_size == len(data):
        plane.update(data)
    else:
        padded = bytearray(plane.buffer_size)
        source = memoryview(data)
        for y in range(height):
            padded[y*plane.line_size:y*plane.line_size+row] = source[y*row:(y+1)*row]
        plane.update(padded)
    return frame


def raw_scene_bytes(response, expected_size):
    """Validate the plugin's packed RGB before either output stage uses it."""
    size = (response.width, response.height)
    data = bytes(response.image_data_uint8)
    if size != expected_size or len(data) != size[0]*size[1]*3:
        raise RuntimeError(f'原始 RGB 尺寸/长度异常：{size}, {len(data)} bytes；预期 {expected_size}')
    return data


def raw_scene_image(response, expected_size):
    data = raw_scene_bytes(response, expected_size)
    return data, Image.frombytes('RGB', expected_size, data)


def preview_jpeg(image):
    # Native pixels, high quality, no chroma subsampling. Never used for training MP4.
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=95, subsampling=0)
    return out.getvalue()


def final_capture_progress(report):
    """Publish drained archive metrics, not the last throttled in-flight snapshot.

    With unequal failed streams, frames is the number present in EVERY stream;
    per-stream counts remain visible. This does not approve the sample.
    """
    streams = report['streams']
    landed = report['checks'].get('landed_and_disarmed', False)
    return {'frames': min((stream['frames'] for stream in streams.values()), default=0),
            'streams': streams, 'wall_elapsed_s': report['wall_elapsed_s'],
            'simulation_elapsed_s': report['simulation_elapsed_s'],
            'phase': '采集完成，等待人工复核' if report['pass'] else '采集结束，质检未通过',
            'landing_stage': 'landed_and_disarmed' if landed else 'not_verified'}


class Collector:
    def __init__(self, manager, directory, plan, publish, update, cancel, *, rpc_factory=None):
        self.manager,self.dir,self.plan = manager,Path(directory),plan
        self.publish,self.update,self.cancel = publish,update,cancel
        self.rpc_factory = rpc_factory
        self.sinks = {}
        self.events = []
        self.pipeline = {key:0. for key in ('image_rpc_s','video_encode_s','preview_encode_s')}
        self.image_rpc_by_vehicle_s = {}
        self.last_collisions = {}

    def event(self,name,**kw):
        self.events.append({'at':utc(),'name':name,**kw})
        dump(self.dir/'events.json',self.events)

    def run(self):
        with ExitStack() as resources:
            return self._run(resources)

    def _run(self, resources):
        target_rig = None
        initial_visibility_report = {'required':False,'pass':False}
        arrival_audit = None
        req = self.plan['request']
        site_group = req.get('atomic_spec',{}).get('site_ref')
        from site_landmark import NO_PREFLIGHT_POLICY
        site_type2 = 'site_landmark' in self.plan.get('atomic_contract',{})
        motion = self.plan.get('atomic_contract',{}).get('site_motion',{}).get('task_id')
        sync_slots = self.plan.get('atomic_contract',{}).get('slot_progress_profile')=='synchronized_smoothstep_v1'
        vertical = motion=='M06'
        corridor_evidence = {'pass':False}
        site_rejection = None
        pending_clearance = owned_scene = None
        cleanup_errors = []
        airborne = req.get('initial_state', {}).get('mode') == 'airborne_formation'
        airborne_end = (airborne and self.plan.get('terminal_mode') == 'airborne_hold'
                        and not self.plan.get('terminal_contract'))
        initialization_report = (airborne_start.new_report(req, self.dir.name, COLLECTOR_VERSION, check_geometry=not site_type2)
                                 if airborne else None)
        atomic_window = {'mode': 'airborne_formation', 'atomic_start_timestamp_ns': None,
                         'atomic_end_timestamp_ns': None, 'completed': False}
        names = [p['vehicle_name'] for p in req['spawn_positions_ned_m']]
        origins = {p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in req['spawn_positions_ned_m']}
        error, c, completed = None, None, False
        landing_disarmed = False
        simulated = 0.
        final_landing = {}
        terminal_report = {'enabled':False}
        landing_center_report = {'enabled':False}
        terminal_contract = self.plan.get('terminal_contract', {})
        arrival_end = terminal_contract.get('terminal_mode') == 'arrive_hold'
        trajectory_file = action_file = sample_file = None
        from atomic_pilot import PilotAudit
        pilot = PilotAudit(self.plan) if 'atomic_contract' in self.plan else None
        schedule = CaptureSchedule([*names, 'overview'])
        render_policy = {}
        encoder = None
        avoidance = ObstacleAvoidance() if req['capture'].get('obstacle_avoidance_enabled', False) else None
        landing = SafeLanding(avoidance=avoidance, fixed_slots=vertical) if avoidance else None
        if landing and terminal_contract.get('terminal_mode') == 'near_land':
            landing.centroid_constraint = {'goal_xy':terminal_contract['final_landing_centroid_world_ned_xy_m'], 'tolerance_m':terminal_contract['landing_centroid_tolerance_m']}
        if avoidance:
            avoidance.stats['safe_landing'] = landing.stats
        started = time.monotonic()
        try:
            if req['capture'].get('rgb_hz') != RGB_HZ:
                raise RuntimeError('采集请求不是当前5 Hz协议，请重新预览后开始')
            normalize_sampling(req['capture'])
            if avoidance:
                avoidance.enable_navigation(require_preflight=not site_type2)
            self.update(status='starting', message='准备场景及相机')
            # Spawn the body facing the same outbound tangent as the prearm camera.
            # A backward camera at a fixed forward mount otherwise sees its own body.
            initial_headings = None
            if terminal_contract and not airborne:
                from initial_visibility import validate_policy
                initial_headings = validate_policy(self.plan)['headings_degrees']
            settings = self.manager.ensure(req, self.cancel, initial_headings=initial_headings)
            if vertical:
                owned_scene = self.manager.process
            dump(self.dir/'config/airsim-settings.json',settings)
            if self.manager.state.get('capture_streaming'):
                dump(self.dir/'config/capture-streaming-report.json',self.manager.state['capture_streaming'])
            c = resources.enter_context(managed_client(factory=self.rpc_factory) if self.rpc_factory else managed_client())
            if airborne:
                c.simPause(True)
            c.reset()
            c.simPause(True)
            dump(self.dir/'config/scene-lighting.json', apply_collection_lighting(c, req))
            self.manager.prepare_environment(c, req)
            if req.get('scene_id') == 'citysample':
                population = self.manager.state.get('ambient_population', {})
                dump(self.dir/'config/scene-population.json', population)
                if (req.get('selection_ref') or site_group and not site_type2) and population.get('preview_comparison', {}).get('pass') is not True:
                    raise RuntimeError('此选点缺少可复核的人车场景记录，请重新打开预览并保存；禁止使用不同场景采集')
            for command in ('r.MotionBlurQuality 0','r.DefaultFeature.MotionBlur 0','r.DepthOfFieldQuality 0','r.SceneColorFringeQuality 0','r.LensFlareQuality 0'):
                if not c.simRunConsoleCommand(command):
                    raise RuntimeError(f'关闭运动模糊失败：{command}')
            # Each vehicle has its own home origin established by settings.
            # Global positions = home + local state. Never pose all nodes to one origin.
            if airborne:
                self.update(status='starting', message='初始化空中编队' if site_type2 else '验证空中编队出生与稳定悬停')
                try:
                    if (site_type2 or motion or sync_slots) and (not site_group or self.plan.get('live_route_gate')!='site-paused-ue-corridors-v1'):
                        raise RuntimeError('点位动作只允许在已授权的本机 UE 仿真执行')
                    if self.plan.get('live_route_gate') and not site_type2:
                        from airborne_start import verify_atomic_corridors
                        evidence = corridor_evidence
                        try:
                            if motion=='M03':
                                from site_landmark_live import measure_route
                                measure_route(c,self.plan,origins,self.manager.state.get('capture_streaming'),self.cancel,evidence)
                            else:
                                verify_atomic_corridors(c,self.plan,origins,evidence)
                        finally:
                            filename = 'site-paused-corridor-sweeps.json' if site_group else 'prearm-route-sweeps.json'
                            dump(self.dir/'config'/filename,evidence)
                    ground = airborne_start.initialize(c, req, origins, self.cancel, airsim,
                                                        avoidance, initialization_report, check_geometry=not site_type2)
                    if vertical:
                        if any(abs(ground[n]-corridor_evidence['vehicles'][n]['support'][2])>.12 for n in names):
                            raise RuntimeError('垂直落地支撑面与接管前的正下方实测不一致')
                        pilot.motion.ground=dict(ground)
                    if not site_type2:
                        self.plan = airborne_start.resolve_surfaces(self.plan, ground)
                finally:
                    dump(self.dir/'config/airborne-initialization-report.json', initialization_report)
                if terminal_contract:
                    resolution = self.plan['instruction_resolution']
                    surface = resolution.get('native_surface_registration')
                    target_pose = (verify_surface(c, self.manager.root, surface) if surface is not None
                        else registered_target_report(self.plan, xyz(c.simGetObjectPose(resolution['target_actor_name'], ned=True).position)))
                    dump(self.dir/'config/registered-target-pose-report.json', target_pose)
                    if not target_pose['pass']:
                        raise RuntimeError('已登记地标缺失或位置改变，禁止开始空中地标采集')
                    states = {n:c.getMultirotorState(vehicle_name=n) for n in names}
                    positions = {n:[a+b for a,b in zip(xyz(states[n].kinematics_estimated.position), origins[n])] for n in names}
                    clouds, sensors = {}, {}
                    for n in names:
                        points, sensors[n] = avoidance.read_points(c, n, states[n], positions[n], ground[n],
                            calibrate_ground=False, peer_names=[peer for peer in names if peer != n])
                        clouds[n] = points + positions[n]
                    altitude_report = {}
                    dump(self.dir/'config/automatic-altitude-observations.json', {
                        'positions':positions, 'ground':ground, 'sensors':sensors,
                        'obstacles_world_ned_m':{n:p.tolist() for n,p in clouds.items()}})
                    try:
                        camera_fovs = {}
                        camera_offsets = measure_camera_offsets(c, names,fovs=camera_fovs)
                        dump(self.dir/'config/camera-mount-altitude-measurements.json', {
                            'schema':'paused-airborne-camera-body-offsets-v1', 'paused':True,
                            'vehicle_names':names, 'body_offsets_m':camera_offsets})
                        from selection_preview import matching_static_candidate
                        self.plan = resolve_altitude(self.plan, ground, origins, positions,
                            clouds, sensors, altitude_report, camera_offsets=camera_offsets,camera_fovs=camera_fovs,
                            preferred_candidate_index=matching_static_candidate(self.manager.root, self.plan))
                        self.plan = airborne_start.resolve_surfaces(self.plan, ground)
                    except Exception as exc:
                        altitude_report.update(status='failed', error=str(exc))
                        raise
                    finally:
                        dump(self.dir/'config/automatic-altitude-report.json', altitude_report)
                    terminal_contract = self.plan['terminal_contract']
                    self.event('automatic_altitude_resolved', report=altitude_report)
            else:
                # Settle unarmed on actual terrain before assigning relative flight heights.
                # A settings Z is a spawn coordinate, not the ground-contact height.
                for _ in range(100):
                    if self.cancel.is_set():
                        raise RuntimeError('操作者取消地面标定')
                    c.simContinueForTime(.020)
                    c.simPause(True)
                    for name in names:
                        settled_state = c.getMultirotorState(vehicle_name=name)
                        if avoidance:
                            position = [xyz(settled_state.kinematics_estimated.position)[k]+origins[name][k] for k in range(3)]
                            avoidance.record_pose(name, settled_state, position)
                if terminal_contract:
                    actor = self.plan['instruction_resolution']['target_actor_name']
                    surface = self.plan['instruction_resolution'].get('native_surface_registration')
                    if surface is not None:
                        target_pose = verify_surface(c, self.manager.root, surface)
                    else:
                        target_pose = registered_target_report(self.plan, xyz(c.simGetObjectPose(actor, ned=True).position))
                    dump(self.dir/'config/registered-target-pose-report.json', target_pose)
                    if not target_pose['pass']:
                        raise RuntimeError(f'已登记地标 {actor} 缺失或位置改变，禁止沿旧坐标起飞；请重新登记并预览')
                ground_states = {name:c.getMultirotorState(vehicle_name=name) for name in names}
                calibration = assess_ground(ground_states, origins)
                # Persist the measurements BEFORE a gate can reject this task.
                # Previously a failed five-drone task had no ground-height evidence.
                dump(self.dir/'config/ground-calibration-report.json', calibration)
                if not calibration['pass']:
                    self.event('ground_calibration_failed', report=calibration)
                    raise RuntimeError('; '.join(calibration['errors']) or '地面标定没有有效飞机')
                ground = calibration['ground_world_ned_m']
                automatic = self.plan.get('instruction_resolution', {}).get('automatic_altitude')
                altitude_clouds, altitude_sensors, altitude_positions = {}, {}, {}
                dump(self.dir/'config/ground-calibration.json',ground)
                if avoidance:
                    for name in names:
                        state = c.getMultirotorState(vehicle_name=name)
                        position = [xyz(state.kinematics_estimated.position)[k]+origins[name][k] for k in range(3)]
                        points, sensor = avoidance.read_points(c, name, state, position, ground[name],
                            calibrate_ground=True, peer_names=[peer for peer in names if peer != name])
                        altitude_clouds[name] = points + position
                        altitude_sensors[name] = sensor
                        altitude_positions[name] = position
                        landing.read_grid(c, name, state, position)  # Capability check BEFORE arming.
                        avoidance.preflight_motion(c, name)  # Required for temporary ascent/descent.
                if automatic:
                    altitude_report = {}
                    dump(self.dir/'config/automatic-altitude-observations.json', {
                        'positions':altitude_positions, 'ground':ground, 'sensors':altitude_sensors,
                        'obstacles_world_ned_m':{name:points.tolist() for name,points in altitude_clouds.items()}})
                    try:
                        camera_fovs = {}
                        camera_offsets = (measure_camera_offsets(c, names,fovs=camera_fovs)
                            if automatic.get('mode') == 'registered_middle_world_altitude' else None)
                        if camera_offsets is not None:
                            altitude_report['measured_camera_body_offsets_m'] = camera_offsets
                            dump(self.dir/'config/camera-mount-altitude-measurements.json', {
                                'schema':'prearm-camera-body-offsets-v1', 'paused':True,
                                'vehicle_names':names, 'body_offsets_m':camera_offsets})
                        self.plan = resolve_altitude(self.plan, ground, origins, altitude_positions,
                                                     altitude_clouds, altitude_sensors, altitude_report,
                                                     camera_offsets=camera_offsets,camera_fovs=camera_fovs)
                    except Exception as exc:
                        altitude_report.update(status='failed', error=str(exc))
                        raise
                    finally:
                        dump(self.dir/'config/automatic-altitude-report.json', altitude_report)
                    terminal_contract = self.plan.get('terminal_contract', {})
                    arrival_end = terminal_contract.get('terminal_mode') == 'arrive_hold'
                    self.event('automatic_altitude_resolved', report=altitude_report)
                else:
                    self.plan = ground_plan(self.plan, ground, origins)
            require_resolved(self.plan)
            dump(self.dir/'config/resolved-execution-plan.json', self.plan)
            render_policy['apply'] = configure_capture_rendering(
                c, self.dir, SCENES[req['scene_id']]['map'], len(names)+1)
            capture = ImageCapture(c, names, mode=IMAGE_CAPTURE_MODE)  # Probe before training sinks; legacy mode is still unarmed.
            rig_class = SingleTargetCameraRig if terminal_contract else LandmarkCameraRig
            target_rig = rig_class(c, airsim, self.plan, names, origins)
            if terminal_contract:
                from initial_visibility import run_gate
                self.update(status='starting', message='记录前验证每架飞机的目标初始几何可见性' if airborne else '解锁前验证每架飞机的目标初始几何可见性')
                initial_visibility_report = run_gate(c, airsim, self.plan, origins, target_rig,
                    self.dir/'config/initial-visibility', self.cancel, initialization_report=initialization_report)
                self.event('initial_target_visibility_verified',
                           report='config/initial-visibility/initial-visibility-report.json',
                           nonce=initial_visibility_report['nonce'],
                           camera_headings_degrees=initial_visibility_report['policy']['headings_degrees'])
                if self.cancel.is_set():
                    raise RuntimeError('操作者取消：初始可见检查后不解锁')
            arrival_audit = LandmarkArrival(self.plan)
            if avoidance and avoidance.navigator:
                avoidance.navigator.configure_motion_frame(self.plan)
            if not airborne:
                for name in names:
                    c.enableApiControl(True,vehicle_name=name)
                    if not c.armDisarm(True,vehicle_name=name):
                        raise RuntimeError(f'{name} 解锁失败')
            rig = CameraRig(c,origins)
            dump(self.dir/'config/coordinates.json',{'vehicle_home_world_ned_m':origins,'overview_command_to_world_offset':rig.offset})
            if airborne:
                # Probe actual RGB before opening any training sink. No simulation
                # time advances between verification and the first task frame.
                states = {n:c.getMultirotorState(vehicle_name=n) for n in names}
                initial_sample = airborne_start.readback(states, origins, req['initial_state'], check_geometry=not site_type2)
                if not site_type2 and not all(v['stable'] for v in initial_sample.values()):
                    raise RuntimeError('空中编队在首帧之前失去稳定')
                stamp = int(states[names[0]].timestamp)
                rig.track([v['position_world_ned_m'] for v in initial_sample.values()])
                initial_groups = list(capture.groups())
                initialization_report['rgb_probe'] = airborne_start.verify_rgb(initial_groups, names, req, stamp)
                del initial_groups
                initialization_report['checks']['sensors_ready_and_causal'] = True
                initialization_report['initial_state_verified_timestamp_ns'] = stamp
                self.event('airborne_initial_state_verified', simulation_timestamp_ns=stamp,
                           report='config/airborne-initialization-report.json')
            render_policy['before_training'] = configure_capture_rendering(
                c, self.dir, SCENES[req['scene_id']]['map'], len(names)+1, verify_only=True)
            for name in [*names,'overview']:
                w,h = capture_dimensions(req, name)
                self.sinks[name] = VideoSink(self.dir/'video'/name,w,h,nominal_hz=RGB_HZ)
            # One UE-safe native batch per due sample; bounded archive/preview workers.
            encoder = EncoderPipeline(self.sinks,self.publish,self.pipeline)
            (self.dir/'trajectory').mkdir()
            trajectory_file = (self.dir/'trajectory/all_drones.csv').open('w',newline='')
            trajectory = csv.writer(trajectory_file)
            trajectory.writerow(['simulation_timestamp_ns','simulation_elapsed_s','wall_timestamp_ns','drone_id','x_ned_m','y_ned_m','z_ned_m','vx_mps','vy_mps','vz_mps','qx','qy','qz','qw','landed_state','phase'])
            action_file = (self.dir/'actions.jsonl').open('w')
            sample_file = (self.dir/'rgb_samples.jsonl').open('w')
            self.update(status='collecting',message='正在按仿真时间采集5 Hz RGB（控制与安全检查保持原频率）')
            zero = None
            simulated = 0.
            phase_index = 0
            phase_start = None
            settled_since = None
            samples = 0
            landing_contacts = {}
            landing_started_ns = None
            contact_measurements={}
            disarmed_at = None
            disarmed_positions = {}
            # At ClockSpeed=1 the physics executor advances ~20 ms of simulation
            # per 20 ms of resumed wall time; all capture/encoding happens paused.
            # Actual source timestamps, not the requested step, define video PTS/FPS.
            while phase_index < len(self.plan['phases']):
                if self.cancel.is_set():
                    raise RuntimeError('操作者停止：仿真已冻结，未完成的样本仅供复核后丢弃')
                phase = self.plan['phases'][phase_index]
                states = {name:c.getMultirotorState(vehicle_name=name) for name in names}
                stamp = int(states[names[0]].timestamp)
                if zero is None:
                    zero = stamp
                    if airborne:
                        first_sample = airborne_start.readback(states, origins, req['initial_state'], check_geometry=not site_type2)
                        if (stamp != initialization_report['initial_state_verified_timestamp_ns']
                                or not site_type2 and not all(v['stable'] for v in first_sample.values())):
                            raise RuntimeError('初态验收与首帧之间状态改变；拒绝开始任务')
                        initialization_report['atomic_start_timestamp_ns'] = stamp
                        initialization_report['pass'] = all(initialization_report['checks'].values())
                        atomic_window['atomic_start_timestamp_ns'] = stamp
                        dump(self.dir/'config/airborne-initialization-report.json', initialization_report)
                        self.event('atomic_start', simulation_timestamp_ns=stamp)
                simulated = (stamp-zero)/1e9
                capture_due = schedule.advance(stamp)
                if phase_start is None:
                    phase_start = simulated
                    self.event('phase_started',phase=phase_index,name_zh=phase['name'],targets=phase['targets'])
                    if phase['kind']=='land' and not landing:
                        landing_started_ns = stamp
                positions = {name:[xyz(states[name].kinematics_estimated.position)[k]+origins[name][k] for k in range(3)] for name in names}
                control_targets = phase['targets']
                if avoidance and avoidance.navigator:
                    control_targets = avoidance.navigator.effective_targets(phase_index, phase['kind'], control_targets)
                    if isinstance(target_rig, SingleTargetCameraRig):
                        target_rig.navigation_mode = avoidance.navigator.mode
                        target_rig.formation_motion_heading = avoidance.navigator.body_heading_degrees
                descent_allowed = phase['kind']=='land' and not landing
                if phase['kind']=='land' and landing:
                    if landing.stage is None:
                        landing.begin(c, states, positions, ground, avoidance.ground_planes, phase['targets'])
                        self.event('landing_sites_selected', **copy.deepcopy(landing.stats))
                    old_stage = landing.stage
                    old_attempt = landing.replans
                    # Grounded entries are still checked for stable contact below;
                    # no contact-distorted scan is needed after all are disarmed.
                    if not landing_disarmed:
                        control_targets = landing.update(c, states, positions, simulated)
                    descent_allowed = landing.stage == 'descending'
                    if old_stage != landing.stage and descent_allowed:
                        landing_started_ns = stamp
                        landing_contacts.clear()
                        contact_measurements.clear()
                        for name, target in landing.targets.items():
                            ground[name] = target[2]
                            avoidance.ground_planes[name] = landing.planes[name]
                        self.event('landing_descent_verified', targets=copy.deepcopy(landing.targets),
                                   simulation_timestamp_ns=stamp)
                    landing_center_report = landing_centroid_report(self.plan, landing.targets)
                    if landing_center_report.get('enabled') and not landing_center_report['pass']:
                        raise RuntimeError('安全落点组合使编队中心超出目标附近登记区域；保持冻结，不下降')
                    phase['targets'] = copy.deepcopy(landing.targets)
                    if old_attempt != landing.replans:
                        self.event('landing_sites_reselected', **copy.deepcopy(landing.stats))
                    if old_stage != landing.stage or old_attempt != landing.replans or phase_start == simulated:
                        dump(self.dir/'config/resolved-execution-plan.json', self.plan)
                        dump(self.dir/'config/landing-adjustments.json', landing.stats)
                for i,name in enumerate(names):
                    for other in names[:i]:
                        if math.dist(positions[name],positions[other]) < 1.25:
                            raise RuntimeError(f'{name}/{other} 实时间距不足 1.25 m，冻结仿真')
                    col = c.simGetCollisionInfo(vehicle_name=name)
                    ts = int(col.time_stamp)
                    if fatal_flight_contact(col.has_collided, ts, self.last_collisions.get(name,0),
                                           positions[name][2], ground[name], airborne_contact=site_type2):
                        evidence = {'vehicle_name': name, 'phase': phase['name'],
                                    'simulation_timestamp_ns': stamp, 'collision_timestamp_ns': ts,
                                    'object_name': col.object_name, 'position_world_ned_m': positions[name],
                                    'impact_world_ned_m': [xyz(col.impact_point)[k]+origins[name][k] for k in range(3)],
                                    'normal_ned': xyz(col.normal),
                                    'penetration_depth_m': getattr(col, 'penetration_depth', None),
                                    **collision_state_evidence(c, states, positions)}
                        self.event('airborne_collision', **evidence)
                        if avoidance:
                            avoidance.stats['collision_detected'] = evidence
                        raise RuntimeError(f"{name} 空中碰撞：{col.object_name}；阶段：{phase['name']}；"
                                           f"位置 NED：{[round(v, 3) for v in positions[name]]}。"
                                           '已冻结；请核查路径/落地点的场景碰撞体，不能忽略碰撞继续采集。')
                    fresh_collision=ts>self.last_collisions.get(name,0)
                    self.last_collisions[name] = max(ts,self.last_collisions.get(name,0))
                    if vertical and descent_allowed:
                        if col.has_collided and ts>=landing_started_ns and fresh_collision:
                            from site_motion import contact_geometry
                            impact=[a+b for a,b in zip(xyz(col.impact_point),origins[name])]
                            body=[a+b for a,b in zip(xyz(col.position),origins[name])]
                            if not (0<=int(states[name].timestamp)-ts<=50_000_000 and -1.001<=col.normal.z_val<-.9 and
                                    contact_geometry(impact,body,origins[name],pilot.motion.ground[name])):
                                raise RuntimeError(f'{name} 缺少与当前时刻及正下方实测支撑面一致的接地证据')
                            landing_contacts[name]=ts
                            contact_measurements[name]=dict(contact_normal_z=col.normal.z_val,contact_impact_world_ned_m=impact,contact_body_world_ned_m=body)
                        if name in landing_contacts and math.dist(positions[name],contact_measurements[name]['contact_body_world_ned_m'])>.15:
                            # The simulator may retain the *last* hit after bouncing. Require a new contact.
                            del landing_contacts[name],contact_measurements[name]
                    elif descent_allowed and col.has_collided and ts >= landing_started_ns and col.normal.z_val < -.5:
                        landing_contacts[name] = ts
                framing = rig.track(list(positions.values()))
                target_rig.prepare(phase_index, simulated, positions, states)
                if capture_due:
                    frame_groups = list(capture.groups())
                    if airborne:
                        airborne_start.verify_rgb(frame_groups, names, req, stamp)
                        if any(int(r.time_stamp) < zero for _,_,rs,_,_ in frame_groups for r in rs):
                            raise RuntimeError('RGB 时间戳早于 atomic_start，拒绝写入训练片段')
                    image_stamps, fpv_poses = {}, {}
                    for vehicle,channels,responses,captured_at,elapsed in frame_groups:
                        self.pipeline['image_rpc_s'] += elapsed
                        self.image_rpc_by_vehicle_s[vehicle] = self.image_rpc_by_vehicle_s.get(vehicle,0.) + elapsed
                        for (name,camera),response in zip(channels,responses):
                            if name in image_stamps:
                                raise RuntimeError('RGB 批次包含重复通道')
                            image_stamps[name] = int(response.time_stamp)
                            encoder.submit(name,response,zero,captured_at)
                            if name in names and camera == '0':
                                target_rig.observe(name, response, phase_index)
                                position = getattr(response, 'camera_position', None)
                                orientation = getattr(response, 'camera_orientation', None)
                                if position is not None and orientation is not None:
                                    fpv_poses[name] = {'position_world_ned_m': [a+b for a,b in zip(xyz(position),origins[name])],
                                                       'quaternion_xyzw': [orientation.x_val,orientation.y_val,orientation.z_val,orientation.w_val]}
                    if isinstance(target_rig,SingleTargetCameraRig):
                        target_rig.check_fleet_frame(phase_index,names)
                    sample_file.write(json.dumps({**schedule.record(image_stamps, phase_index), 'fpv_poses':fpv_poses})+'\n')
                elif target_rig.controller.active(phase_index):
                    # Geometric camera guards remain at control rate. This RPC
                    # reads the camera pose without rendering or transferring RGB.
                    for name in names:
                        target_rig.observe_state(name, phase_index)
                for name,s in states.items():
                    q=s.kinematics_estimated.orientation
                    trajectory.writerow([int(s.timestamp),simulated,time.time_ns(),name,*positions[name],*xyz(s.kinematics_estimated.linear_velocity),q.x_val,q.y_val,q.z_val,q.w_val,int(s.landed_state),phase_index])
                distances = {name:math.dist(positions[name],control_targets[name]) for name in names}
                speeds = {name:math.sqrt(sum(x*x for x in xyz(states[name].kinematics_estimated.linear_velocity))) for name in names}
                tilts=None
                if vertical:
                    from site_motion import tilt_deg
                    tilts={n:tilt_deg(s.kinematics_estimated.orientation) for n,s in states.items()}
                if pilot:
                    pilot.observe(stamp, positions, speeds, phase_index,
                                  {n:int(s.timestamp) for n,s in states.items()} if site_type2 or motion else None, tilts)
                profiled=None
                if sync_slots:
                    from site_motion import synchronized_commands
                    reference_start=origins if phase_index==0 else self.plan['phases'][phase_index-1]['targets']
                    profiled,profile_done=synchronized_commands(reference_start,phase['targets'],simulated-phase_start,positions,
                                                                {n:xyz(s.kinematics_estimated.linear_velocity) for n,s in states.items()})
                # Require fresh upward-facing ground contact, low speed and correct
                # height. A loose position sphere must never count as a landing.
                grounded = set()
                if phase['kind']=='land':
                    grounded = {name for name in names if descent_allowed
                                if name in landing_contacts and abs(positions[name][2]-ground[name])<.5
                                and math.dist(positions[name][:2],phase['targets'][name][:2])<.3
                                and (not vertical or (math.dist(positions[name][:2],origins[name][:2])<=.15 and tilts[name]<=5))
                                and speeds[name]<.08}
                    arrived = len(grounded) == len(names)
                    if terminal_contract.get('terminal_mode') == 'near_land':
                        landing_center_report = landing_centroid_report(self.plan, positions)
                        arrived = arrived and landing_center_report['pass']
                    if landing_disarmed:
                        # SimpleFlight's raw enum can stay Flying after verified
                        # ground contact + successful disarm (observed after XY flight).
                        # Never overwrite it or reset/teleport the vehicle to fake it.
                        arrived = arrived and all(math.dist(positions[name], disarmed_positions[name]) < .03 for name in names)
                        if simulated-disarmed_at > 3:
                            raise RuntimeError('上锁后未能保持接地静止，拒绝确认落地')
                else:
                    arrived = all(d < .2 for d in distances.values()) and all(v < .2 for v in speeds.values())
                if sync_slots:arrived = arrived and profile_done
                if motion=='M03':
                    arrived = arrived and (pilot.motion.at_goal if phase_index==len(self.plan['phases'])-1 else pilot.motion.at_waypoint)
                if (avoidance and avoidance.navigator and avoidance.navigator.motion is not None
                        and avoidance.navigator.enabled and avoidance.navigator.phase == phase_index):
                    arrived = arrived and avoidance.navigator.mode == 'goal_reached'
                if target_rig.controller.active(phase_index):
                    arrived = arrived and target_rig.aligned()
                # Explicit synchronized centroid gate supplements (never weakens)
                # the existing all-slot, low-speed and camera-alignment guards.
                centroid_ok = arrival_audit.observe(phase_index, simulated, positions, speeds,
                    {name:int(states[name].timestamp) for name in names},
                    aligned=(not target_rig.controller.active(phase_index) or target_rig.aligned()),
                    motion_targets=control_targets if self.plan.get('instruction_resolution',{}).get('formation_motion_policy') else None)
                arrived = arrived and centroid_ok
                if arrived:
                    if settled_since is None:
                        settled_since = simulated
                    if simulated-settled_since >= max(.25,phase['hold_s']):
                        if phase['kind']=='land' and not landing_disarmed:
                            for name in names:
                                if not c.armDisarm(False,vehicle_name=name):
                                    raise RuntimeError(f'{name} 接地后上锁失败')
                            landing_disarmed = True
                            disarmed_at = simulated
                            disarmed_positions = copy.deepcopy(positions)
                            settled_since = None
                            self.event('ground_contact_disarmed',simulation_elapsed_s=simulated,positions=positions)
                            c.simContinueForTime(.020)
                            c.simPause(True)
                            continue
                        if phase['kind']=='land':
                            if landing:
                                landing.stats['stage'] = 'landed_and_disarmed'
                                landing.stats['actual_touchdown_world_ned_m'] = copy.deepcopy(positions)
                                dump(self.dir/'config/landing-adjustments.json', landing.stats)
                            final_landing = {name:{'landed_state':int(states[name].landed_state),'speed_mps':speeds[name],
                                                   'ground_contact_timestamp_ns':landing_contacts.get(name),'position':positions[name],
                                                   'disarm_acknowledged':True, 'post_disarm_stable_s':simulated-settled_since,
                                                   'post_disarm_drift_m':math.dist(positions[name],disarmed_positions[name]),
                                                   'landing_evidence':'fresh upward ground collision + low speed + disarm acknowledgment + stable post-disarm pose',
                                                   'raw_landed_state_disagrees':int(states[name].landed_state)!=int(airsim.LandedState.Landed)} for name in names}
                            if vertical:
                                for name in names:final_landing[name].update(body_tilt_deg=tilts[name],**contact_measurements[name])
                        if isinstance(target_rig, SingleTargetCameraRig):
                            target_rig.phase_completed(phase_index)
                        if avoidance and avoidance.navigator:
                            avoidance.navigator.complete_phase(phase_index, positions)
                        if arrival_audit.active(phase_index):
                            self.event('landmark_centroid_arrived', simulation_elapsed_s=simulated,
                                       report=arrival_audit.report())
                        self.event('phase_completed',phase=phase_index,simulation_elapsed_s=simulated,positions=positions)
                        phase_index += 1
                        phase_start,settled_since = None,None
                        if phase_index >= len(self.plan['phases']):
                            completed = True
                            break
                        c.simContinueForTime(.020)
                        c.simPause(True)
                        continue
                else:
                    settled_since = None
                route_active = bool(avoidance and avoidance.navigator and avoidance.navigator.enabled
                                    and avoidance.navigator.phase==phase_index)
                phase_budget = avoidance.navigator.phase_budget_s if route_active else 100
                if phase_start is not None and simulated-phase_start > phase_budget:
                    raise RuntimeError(f"阶段超时：{phase['name']}; errors={distances}")
                task_budget = 600 if avoidance and avoidance.navigator and avoidance.navigator.stats['activated_phases'] else 240
                if simulated > task_budget or time.monotonic()-started > 7200:
                    raise RuntimeError(f'任务超过 {task_budget} 仿真秒或 2 小时安全预算')
                # Velocity feedback to world targets; velocities have common NED axes.
                commands = {}
                for name,s in states.items():
                    delta = [control_targets[name][k]-positions[name][k] for k in range(3)]
                    vel = xyz(s.kinematics_estimated.linear_velocity)
                    command = [.9*delta[k]-.5*vel[k] for k in range(3)]
                    length = math.sqrt(sum(v*v for v in command))
                    limit = .7 if phase['kind']=='land' else 2.
                    command = [v*min(1,limit/max(length,1e-8)) for v in command]
                    if descent_allowed:
                        command[2] = .5 if not landing_disarmed else 0.
                        if name in grounded:
                            command = [0., 0., 0.]
                    commands[name] = command
                if profiled is not None:commands=profiled  # Still subject to the full fleet/obstacle gates below.
                if isinstance(target_rig, SingleTargetCameraRig):
                    commands = target_rig.limit_translation(commands)
                avoidance_diagnostics = {}
                if avoidance and not landing_disarmed:
                    # A fresh upward collision + correct landing position + low
                    # speed confirms touchdown. Do not keep descending or feed
                    # a contact-distorted rolling scan into airborne avoidance
                    # while waiting for the other vehicles to settle/disarm.
                    # Grounded peers remain in positions for airborne checks.
                    airborne_commands = {name: command for name, command in commands.items() if name not in grounded}
                    if airborne_commands:
                        adjusted, avoidance_diagnostics = avoidance.apply(c, states, positions, ground, airborne_commands,
                            targets=control_targets, phase=phase_index, kind=phase['kind'])
                        while avoidance.navigator and avoidance.navigator.events:
                            route = avoidance.navigator.events.pop(0)
                            self.event('swarm_route_planned', **route)
                            dump(self.dir/'config/swarm-navigation.json', avoidance.navigator.stats)
                        commands.update(adjusted)
                    for name in grounded:
                        avoidance_diagnostics[name] = {'ground_contact_confirmed': True, 'command_mode': 'touchdown_hold'}
                if isinstance(target_rig, SingleTargetCameraRig):
                    target_rig.note_safe_commands(commands)
                if not landing_disarmed:
                    for name, command in commands.items():
                        gaze = target_rig.records.get(name)
                        if gaze:
                            c.moveByVelocityAsync(*command,.25,vehicle_name=name,
                                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                yaw_mode=airsim.YawMode(is_rate=True,yaw_or_rate=gaze['yaw_rate_deg_s']))
                        else:
                            c.moveByVelocityAsync(*command,.25,vehicle_name=name)
                action_file.write(json.dumps({'simulation_timestamp_ns':stamp,'phase':phase_index,
                                             'velocity_commands_ned_mps':commands,'velocity_commands_dispatched':not landing_disarmed,'overview':framing,
                                             'obstacle_avoidance':avoidance_diagnostics,
                                             'landmark_framing':target_rig.records})+'\n')
                samples += 1
                if samples % 5 == 0:
                    trajectory_file.flush(); action_file.flush(); sample_file.flush()
                    phase_label = ('降落避障：保持高度，横移至安全落点'
                                   if landing and phase['kind']=='land' and landing.stage=='reposition' else phase['name'])
                    if avoidance and avoidance.navigator and avoidance.navigator.enabled:
                        phase_label += {'aligning_formation':'：减速后按当前航段转动编队', 'braking':'：绕障前协同减速', 'waiting_for_route':'：正在重规划绕障路径',
                                        'following':'：沿安全绕行路点飞行（必要时临时升高）', 'goal_reached':'：已到达原终点'}.get(avoidance.navigator.mode,'')
                    self.update(phase=phase_label,landing_stage=landing.stage if landing else None,phase_index=phase_index,phase_count=len(self.plan['phases']),simulation_elapsed_s=simulated,
                                frames=min((v.count for v in self.sinks.values()), default=0),control_samples=schedule.control_samples,streams={k:v.metrics() for k,v in self.sinks.items()},wall_elapsed_s=time.monotonic()-started)
                c.simContinueForTime(.020)
                c.simPause(True)
            render_policy['after_training'] = configure_capture_rendering(
                c, self.dir, SCENES[req['scene_id']]['map'], len(names)+1, verify_only=True)
            if completed and airborne:
                c.simPause(True)
                atomic_window.update(atomic_end_timestamp_ns=stamp, completed=True)
                self.event('atomic_end', simulation_timestamp_ns=stamp)
            if completed and airborne_end:
                terminal_report = {'mode': 'airborne_hold', 'paused': bool(c.simIsPause()),
                    'positions_world_ned_m': positions, 'speeds_mps': speeds,
                    'api_control_enabled': {n:bool(c.isApiControlEnabled(vehicle_name=n)) for n in names}}
                terminal_report['pass'] = (terminal_report['paused']
                    and all(terminal_report['api_control_enabled'].values())
                    and all(v < .2 for v in speeds.values())
                    and all(math.dist(positions[n],control_targets[n]) < .2 for n in names))
                if not terminal_report['pass']:
                    raise RuntimeError('空中任务结束状态未通过暂停悬停验收')
                self.event('airborne_task_ended_paused', report=terminal_report)
            if completed and arrival_end:
                c.simPause(True)
                terminal_report = arrival_terminal_report(self.plan, positions, speeds,
                    {n:int(states[n].timestamp) for n in names}, paused=c.simIsPause(),
                    camera_verified=target_rig.aligned() and terminal_contract['camera_verification_phase_index'] in target_rig.completed_phases,
                    completed=completed, motion_targets=control_targets if self.plan.get('instruction_resolution',{}).get('formation_motion_policy') else None)
                if self.plan.get('instruction_resolution',{}).get('selected_approach_heading_degrees') is not None:
                    evidence = getattr(getattr(avoidance,'navigator',None),'stats',{}).get('terminal_approach_course',{})
                    terminal_report['terminal_approach_course'] = evidence
                    terminal_report['pass'] = terminal_report['pass'] and evidence.get('pass') is True
                if not terminal_report['pass']:
                    raise RuntimeError('到达结束验收失败；保持暂停，不停桨、不伪造落地')
                self.event('arrival_task_ended_paused', report=terminal_report)
            if completed and not arrival_end and not airborne_end:
                for name in names:
                    c.armDisarm(False,vehicle_name=name)
                    c.enableApiControl(False,vehicle_name=name)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            if site_group and isinstance(exc,airborne_start.MeasuredGeometryRejection):
                site_rejection = exc.record
            if isinstance(exc,m06_clearance.FixedSlotClearanceError) and vertical and site_group:
                try:
                    if (self.plan.get('live_route_gate')!='site-paused-ue-corridors-v1' or self.cancel.is_set() or
                            not corridor_evidence['pass'] or not initialization_report['pass'] or
                            landing.stage not in (None,'reposition') or landing_started_ns is not None or completed):
                        raise RuntimeError('无法确认在本条 M06 开始下降前停止')
                    proof=dict(exc.proof,case_id=req['atomic_spec']['case_id'],site_ref=site_group,episode_id=self.dir.name)
                    m06_clearance.validate_measurement(proof,origins)
                    fleet=m06_clearance.frozen_fleet(c,req,origins,proof)
                    pending_clearance=(proof,fleet)
                except Exception as stop_error:
                    cleanup_errors.append(str(stop_error))
            if avoidance and isinstance(exc, AvoidanceError):
                avoidance.stats['emergency_stop'] = True
            if self.manager.status()['status']=='starting':
                with self.manager.lock:
                    self.manager.state.update(status='error', message=error)
            self.event('error',message=error)
        finally:
            if c:
                try:
                    c.simPause(True)
                except Exception as exc:
                    cleanup_errors.append(f'暂停失败：{exc}')
            if target_rig:
                try:
                    target_rig.restore()
                except Exception as exc:
                    error = error or str(exc)
                    cleanup_errors.append(str(exc))
            self.update(status='encoding',message='正在完成视频封装和质量检查')
            if encoder:
                try:
                    encoder.close()
                except Exception as exc:
                    error = error or f'异步视频编码失败：{exc}'
                    cleanup_errors.append(str(exc))
            for sink in self.sinks.values():
                try:
                    sink.close()
                except Exception as exc:
                    error = error or f'视频封装失败：{exc}'
                    cleanup_errors.append(str(exc))
            for f in (trajectory_file,action_file,sample_file):
                if f:
                    f.close()
        if airborne:
            if error:
                initialization_report['execution_error'] = error
            dump(self.dir/'config/airborne-initialization-report.json', initialization_report)
            atomic_window['execution_passed'] = completed and error is None
            dump(self.dir/'config/atomic-window.json', atomic_window)
            dump(self.dir/'config/terminal-report.json', terminal_report)
        streams = {name:sink.metrics() for name,sink in self.sinks.items()}
        encoded = {}
        for name in streams:
            path=self.dir/'video'/name/'video.mp4'
            if pending_clearance and streams[name]['frames']==0 and not path.exists():
                continue  # The first landing measurement precedes the first RGB frame.
            try:
                with av.open(str(path)) as video:
                    s=video.streams.video[0]
                    encoded[name]={'frames':s.frames,'width':s.width,'height':s.height,'average_fps':float(s.average_rate or 0)}
            except Exception as exc:
                error = error or f'视频验证失败：{exc}'
                cleanup_errors.append(str(exc))
        sampling_report = schedule.report({n:sink.times for n,sink in self.sinks.items()})
        dump(self.dir/'config/rgb-sampling.json', sampling_report)
        dump(self.dir/'config/capture-rendering.json', render_policy)
        checks = {'execution_completed':completed and error is None, 'all_streams':len(streams)==len(names)+1,
                  'landed_and_disarmed':landing_disarmed and len(final_landing)==len(names),
                  **sampling_report['checks'],
                  'on_demand_rendering_verified': all(render_policy.get(stage,{}).get('pass') is True
                      for stage in ('apply','before_training','after_training')),
                  'encoded_all_frames':len(encoded)==len(names)+1 and all(encoded[n]['frames']==s['frames'] for n,s in streams.items() if n in encoded),
                  'encoded_native_dimensions':len(encoded)==len(names)+1 and all(
                      (item['width'],item['height']) == capture_dimensions(req,name) for name,item in encoded.items()),
                  'no_raw_frame_files':not any(self.dir.rglob('*.png'))}
        if airborne:
            checks['airborne_initialization_verified'] = initialization_report.get('pass', False)
            checks['atomic_window_complete'] = atomic_window['completed']
        if pilot:
            pilot_report = pilot.report(final_landing)
            checks['pilot_task_semantics_verified'] = pilot_report['pass']
            dump(self.dir/'config/pilot-task-report.json', pilot_report)
        if airborne_end:
            checks.pop('landed_and_disarmed')
            checks['airborne_hold_terminal_verified'] = terminal_report.get('pass', False)
        if arrival_end:
            checks.pop('landed_and_disarmed')
            checks['arrival_hold_terminal_verified'] = terminal_report.get('pass', False)
        if terminal_contract:
            checks['initial_target_geometric_visibility'] = initial_visibility_report.get('pass', False)
            dump(self.dir/'config/terminal-report.json', {'terminal':terminal_report, 'landing_centroid':landing_center_report, 'contract':terminal_contract})
        if terminal_contract.get('terminal_mode') == 'near_land':
            checks['landing_centroid_verified'] = landing_center_report.get('pass',False)
        if self.plan.get('instruction_resolution', {}).get('arrival_contract'):
            arrival_report = arrival_audit.report() if arrival_audit else {'enabled':True,'pass':False,'reason':'execution_failed_before_arrival_initialization'}
            checks['landmark_centroid_arrival'] = arrival_report.get('pass', False)
            if terminal_contract:
                semantic_observation = (arrival_report.get('last_observation') or {}).get('semantic_arrival', {})
                checks['landmark_semantic_arrival'] = bool(arrival_report.get('semantic_policy') and semantic_observation.get('pass'))
            dump(self.dir/'config/landmark-arrival-report.json', arrival_report)
        framing_report = target_rig.report() if target_rig else {'enabled':False}
        if terminal_contract:
            checks['initial_video_matches_prearm'] = framing_report.get('initial_video_matches_prearm', False)
        if self.plan.get('instruction_resolution', {}).get('target_framing'):
            from landmark_camera_yaw import MODE as SMOOTH_FORWARD
            check = ('camera_smooth_motion_forward' if framing_report.get('camera_policy') == SMOOTH_FORWARD
                     else 'camera_level_motion_forward' if terminal_contract else 'landmark_target_framing')
            checks[check] = framing_report.get('pass', False)
            dump(self.dir/'config/target-framing-report.json', framing_report)
        if landing and not arrival_end and not airborne_end:
            checks['safe_landing_verified'] = (landing.stats['stage']=='landed_and_disarmed'
                                                and landing.stats['sensor_failures']==0
                                                and len(landing.targets)==len(names))
            dump(self.dir/'config/landing-adjustments.json', landing.stats)
        if avoidance:
            checks['obstacle_avoidance_healthy'] = (avoidance.stats['sensor_reads'] >= len(names)
                                                     and avoidance.stats['sensor_failures'] == 0
                                                     and not avoidance.stats.get('emergency_stop', False)
                                                     and not avoidance.stats.get('collision_detected'))
        if avoidance and avoidance.navigator:
            navigation = avoidance.navigator.stats
            checks['swarm_routes_completed'] = (completed and
                set(navigation['activated_phases']) == set(navigation['completed_phases']))
            if navigation.get('formation_motion_policy'):
                routes = navigation.get('routes', [])
                from formation_motion import ROUTE_OBJECTIVE
                checks['motion_routes_time_ranked'] = bool(routes) and all(
                    (route.get('route_optimization') or {}).get('objective') == ROUTE_OBJECTIVE
                    for route in routes)
                navigation['route_quality_scope'] = 'estimated motion time among generated candidates on observed geometry; not globally time optimal'
                audit = navigation.get('motion_frame_audit', {})
                checks['formation_follows_measured_motion'] = (audit.get('moving_samples',0) > 0
                    and audit.get('misaligned_samples',0) == 0)
            dump(self.dir/'config/swarm-navigation.json', navigation)
            dump(self.dir/'config/swarm-obstacle-map.json', {'coordinate_frame':'world NED metres',
                'voxel_size_m':.25, 'points':list(avoidance.navigator.memory.values())})
        if site_type2:
            checks['site_landmark_task_verified'] = pilot_report['pass']
        if site_group and not site_type2:
            checks['site_precontrol_corridor_verified'] = corridor_evidence['pass']
        report = {'pass':all(checks.values()),'checks':checks,'streams':streams,'encoded':encoded,'error':error,
                  'final_landing':final_landing, 'collector_version':COLLECTOR_VERSION,
                  'rgb_sampling':sampling_report, 'capture_rendering':render_policy,
                  'obstacle_avoidance':avoidance.stats if avoidance else {'enabled':False},
                  'time_basis':'5 Hz simulation-clock grid; actual source timestamps as VFR MP4 PTS; paused on-demand RGB; no interpolation',
                  'wall_elapsed_s':time.monotonic()-started,'finished_at':utc(),
                  'simulation_elapsed_s':simulated,
                  'pipeline_timings_s':{**self.pipeline,'image_rpc_by_vehicle_s':self.image_rpc_by_vehicle_s},
                  'encoder_detail_by_stream_s':{name:dict(sink.stage_timings) for name,sink in self.sinks.items()},
                  'pipeline_timing_note':'Cumulative per-worker wall durations overlap; do not sum them into elapsed time.',
                  'image_transport':f'packed RGB; {IMAGE_CAPTURE_MODE} UE-safe image RPC; bounded per-stream archive and preview workers; native JPEG95 per sampled frame; 5 Hz MP4 encoded directly from RGB',
                  'image_capture_mode':IMAGE_CAPTURE_MODE,
                  'realtime_preview_guaranteed':False}
        if site_type2:
            report['site_type2'] = {'task_id':self.plan['task_id'],'case_id':req['atomic_spec']['case_id'],
                'preflight_policy':NO_PREFLIGHT_POLICY,'trajectory':pilot_report}
        if motion:report['site_motion']=pilot_report
        if pending_clearance:
            proof,fleet=pending_clearance
            try:
                if cleanup_errors or self.cancel.is_set():
                    raise RuntimeError('封装、暂停或取消状态异常')
                m06_clearance.validate_attempt(report,req,proof,origins)
                # Media/camera finalization must not have advanced or disturbed the frozen scene.
                if m06_clearance.frozen_fleet(c,req,origins,proof)!=fleet:
                    raise RuntimeError('封装期间机群状态改变')
                resources.close()  # No further RPC calls may reach the scene being retired.
                end=self.manager.finish_clearance_scene(owned_scene)
                if self.cancel.is_set():raise RuntimeError('退场期间收到停止请求')
                site_rejection={**proof,'safe_end':dict(end,episode_id=self.dir.name,case_id=proof['case_id'],
                    paused=True,before_descent=True,fleet=fleet,confirmed_at=utc())}
            except Exception as exc:
                cleanup_errors.append(str(exc))
            dump(self.dir/'config/m06-clearance-stop.json',site_rejection or dict(proof,safe_end=None,errors=cleanup_errors))
            report.update(finished_at=utc(),wall_elapsed_s=time.monotonic()-started)
        if cleanup_errors and error and error.startswith('FixedSlotClearanceError:'):
            report['error']=error+'；不能确认安全结束：'+'；'.join(cleanup_errors)
        if site_group:
            report['site_geometry_rejection'] = site_rejection
            report['site_precontrol_status'] = ('skipped' if site_type2 else
                'passed' if corridor_evidence['pass'] else corridor_evidence.get('status','not_verified'))
        dump(self.dir/'quality_report.json',report)
        self.update(status='pending_review',quality=report,**final_capture_progress(report),message='采集结束，等待人工复核' if report['pass'] else '自动质检不通过；请检查错误后丢弃或重采')
        return report
