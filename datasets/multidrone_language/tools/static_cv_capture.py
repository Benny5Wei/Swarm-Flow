#!/usr/bin/env python3
"""Create a fresh static ComputerVision RGB-D capture package in an owned UE process.

This is an acquisition runner, not a calibration acceptance tool. It never
attaches to an occupied RPC port, never uses Multirotor/flight APIs, and only
moves the camera rigs through ComputerVision simSetVehiclePose. All calibration
limits/annotations remain pending independent freeze and review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
SERVICE = ROOT / 'datasets/multidrone_language/service'
sys.path.insert(0, str(SERVICE))
import cosysairsim as airsim  # noqa: E402
from rgbd import RGBDCapture, RGBDArchive, sha256, vector, quaternion, write_json  # noqa: E402
from rgbd_validation import verify_archive  # noqa: E402

PORT_DEFAULT = 41521
NAMES = ('Drone1', 'Drone2')
HOMES = {'Drone1': [0.0, 0.0, 0.0], 'Drone2': [0.0, 1.0, 0.0]}
RESOLUTION = (640, 360)
FOV_DEG = 90.0
# Capture guardrails only. These are not plane/edge/motion acceptance thresholds.
CAPTURE_CONFIG = {'depth_min_m': 0.1, 'depth_max_m': 100.0,
                  'max_timestamp_spread_ns': 1_000_000_000}
BASE_MAP = '/Game/FlyingCPP/Maps/FlyingExampleMap'
PROJECT = ROOT / 'Cosys-AirSim/Unreal/Environments/Blocks/Blocks.uproject'
MAP_FILE = ROOT / 'Cosys-AirSim/Unreal/Environments/Blocks/Content/FlyingCPP/Maps/FlyingExampleMap.umap'
ENGINE = ROOT / 'UE5/Engine/Binaries/Linux/UnrealEditor'
AIRSIM_BLOCKS_PLUGIN = ROOT / 'Cosys-AirSim/Unreal/Environments/Blocks/Plugins/AirSim'

# Simulator-authored fiducials. These are part of the UE scene declaration,
# not image-space overlays or post-processing labels.
FIDUCIAL_TARGETS = (
    {
        'beacon_name': 'StaticFiducial0',
        'id': 0,
        'position_ned_m': [4.0, -1.35, -0.50],
        'rotation_ypr_deg': [0.0, 0.0, 0.0],
        'scale': 1.50,
    },
    {
        'beacon_name': 'StaticFiducial1',
        'id': 1,
        'position_ned_m': [4.0, 1.35, -0.50],
        'rotation_ypr_deg': [0.0, 0.0, 0.0],
        'scale': 1.50,
    },
)
FIDUCIAL_RESOURCE_FILES = {
    'mesh': AIRSIM_BLOCKS_PLUGIN / 'Content/Beacons/fiducials/aruco.uasset',
    'material': AIRSIM_BLOCKS_PLUGIN / 'Content/Beacons/fiducials/materials/6x6_default.uasset',
    'texture_id_0': AIRSIM_BLOCKS_PLUGIN / 'Content/Beacons/fiducials/textures/DICT_6X6_1000_0.uasset',
    'texture_id_1': AIRSIM_BLOCKS_PLUGIN / 'Content/Beacons/fiducials/textures/DICT_6X6_1000_1.uasset',
}


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def digest_json(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def ensure_free_port(port):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('RPC port must be an unprivileged TCP port')
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        if sock.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'RPC port {port} is occupied; refusing to attach or replace')


def owned_listener(port, owner_pgid):
    """Return whether the local AirSim listener socket belongs to our process group."""
    wanted = f'{port:04X}'
    inodes = set()
    try:
        with Path('/proc/net/tcp').open(encoding='ascii') as stream:
            next(stream, None)
            for line in stream:
                fields = line.split()
                if len(fields) > 9 and fields[1].endswith(':' + wanted) and fields[3] == '0A':
                    inodes.add(fields[9])
    except OSError:
        return False
    if not inodes:
        return False
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if os.getpgid(pid) != owner_pgid:
                continue
            for fd in (entry / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith('socket:[') and target[8:-1] in inodes:
                    return True
        except (OSError, ProcessLookupError, PermissionError):
            continue
    return False


def stop_owned_process(process):
    """Terminate only the new process group represented by this Popen handle."""
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def build_settings(port):
    captures = [
        {'ImageType': 0, 'Width': RESOLUTION[0], 'Height': RESOLUTION[1],
         'FOV_Degrees': FOV_DEG, 'MotionBlurAmount': 0.0,
         'AutoExposureMinBrightness': 0.03, 'AutoExposureMaxBrightness': 0.64},
        {'ImageType': 1, 'Width': RESOLUTION[0], 'Height': RESOLUTION[1],
         'FOV_Degrees': FOV_DEG},
    ]
    beacons = {}
    for target in FIDUCIAL_TARGETS:
        yaw, pitch, roll = target['rotation_ypr_deg']
        x, y, z = target['position_ned_m']
        beacons[target['beacon_name']] = {
            'BeaconType': 'fiducialmarker',
            'BeaconPawnName': str(target['id']),
            'AutoCreate': True,
            'EnableCollisions': False,
            'Scale': target['scale'],
            'X': x, 'Y': y, 'Z': z,
            'Yaw': yaw, 'Pitch': pitch, 'Roll': roll,
        }
    return {
        'SettingsVersion': 1.2,
        'SimMode': 'ComputerVision',
        'ApiServerPort': port,
        'LocalHostIp': '127.0.0.1',
        'ClockType': 'SteppableClock',
        'ClockSpeed': 1.0,
        'ViewMode': 'NoDisplay',
        'CameraDefaults': {'CaptureSettings': captures},
        'Vehicles': {
            name: {'VehicleType': 'ComputerVision', 'AutoCreate': True,
                   'X': pose[0], 'Y': pose[1], 'Z': pose[2]}
            for name, pose in HOMES.items()
        },
        'Beacons': beacons,
    }


def pose_record(pose):
    return {'position_world_ned_m': vector(pose.position),
            'orientation_xyzw': quaternion(pose.orientation)}


def vehicle_pose_record(pose):
    # simGetVehiclePose uses each pawn's NED origin, unlike world-object pose RPCs.
    return {'position_vehicle_local_ned_m': vector(pose.position),
            'orientation_xyzw': quaternion(pose.orientation)}


def scale_record(scale):
    return vector(scale)


def read_static_objects(client, records):
    result = {}
    for item in records:
        actual_pose = pose_record(client.simGetObjectPose(item['actual_name']))
        actual_scale = scale_record(client.simGetObjectScale(item['actual_name']))
        if actual_pose != item['readback_pose'] or actual_scale != item['readback_scale']:
            raise RuntimeError(f"static fixture transform drifted: {item['actual_name']}")
        result[item['actual_name']] = {'pose': actual_pose, 'scale': actual_scale}
    return result


def assert_static_objects(client, records):
    return read_static_objects(client, records)


def advance_and_pause(client, frames=3, timeout_s=15.0):
    """Advance rendered frames and wait for ComputerVision's automatic pause."""
    if type(frames) is not int or frames < 1:
        raise ValueError('frame count must be a positive integer')
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('frame-step timeout must be finite and positive')
    if client.simIsPause() is not True:
        raise RuntimeError('frame stepping requires the simulator to start paused')
    # Do not issue simPause immediately after continue: that can stop the world
    # before the camera/render tick publishes a fresh RGB-D timestamp.
    client.simContinueForFrames(frames)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if client.simIsPause() is True:
            return
        time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f'ComputerVision did not finish {frames}-frame step within {timeout_s:g}s')


def translate_vehicle_poses(client, names, delta_ned_m):
    """Apply and verify the same NED translation to every camera rig."""
    if len(delta_ned_m) != 3 or not all(math.isfinite(float(x)) for x in delta_ned_m):
        raise ValueError('camera translation must be a finite 3-vector')
    before = {name: client.simGetVehiclePose(vehicle_name=name) for name in names}
    before_records = {name: vehicle_pose_record(pose) for name, pose in before.items()}
    expected = {}
    for name, pose in before.items():
        position = vector(pose.position)
        moved_position = [position[i] + float(delta_ned_m[i]) for i in range(3)]
        target = airsim.Pose(
            airsim.Vector3r(*moved_position),
            airsim.Quaternionr(pose.orientation.x_val, pose.orientation.y_val,
                               pose.orientation.z_val, pose.orientation.w_val))
        expected[name] = moved_position
        client.simSetVehiclePose(target, True, vehicle_name=name)

    after = {name: client.simGetVehiclePose(vehicle_name=name) for name in names}
    after_records = {name: vehicle_pose_record(pose) for name, pose in after.items()}
    tolerance = 1e-3
    for name in names:
        actual = after_records[name]['position_vehicle_local_ned_m']
        if any(abs(actual[i] - expected[name][i]) > tolerance for i in range(3)):
            raise RuntimeError(f'{name}: camera rig pose did not match requested common translation')
        q_before = before_records[name]['orientation_xyzw']
        q_after = after_records[name]['orientation_xyzw']
        if any(abs(q_after[i] - q_before[i]) > tolerance for i in range(4)):
            raise RuntimeError(f'{name}: camera rig orientation changed during translation')
    return {
        'delta_ned_m': [float(x) for x in delta_ned_m],
        'before_by_vehicle': before_records,
        'after_by_vehicle': after_records,
        'pose_readback_tolerance_m': tolerance,
    }


def read_states(client):
    wall = {}
    states = {}
    for name in NAMES:
        raw = client.getComputerVisionState(vehicle_name=name)
        # Normalize msgpack's integer representation for rgbd's strict timestamp check.
        states[name] = SimpleNamespace(timestamp=int(raw.timestamp),
                                       kinematics_estimated=raw.kinematics_estimated)
        wall[name] = time.time_ns()
    return states, wall


def capture_once(client, capture, archive, fixtures, case_name):
    if client.simIsPause() is not True:
        raise RuntimeError('capture requested while simulator is not paused')
    fixture_before = assert_static_objects(client, fixtures)
    states, wall = read_states(client)
    packet, _ = capture.collect(states, state_read_wall_ns=wall)
    packet['acquisition_case'] = case_name
    fixture_after = assert_static_objects(client, fixtures)
    packet['static_fixture_readbacks'] = {
        'before': fixture_before, 'after': fixture_after,
        'exactly_unchanged': fixture_before == fixture_after,
    }
    archive.append(packet)
    return packet


def resolve_registry_asset(assets, expected):
    """Resolve only an exact base asset name from the simulator's own registry."""
    matches = [name for name in assets if name == expected or name.rsplit('/', 1)[-1].split('.', 1)[0] == expected]
    if len(matches) != 1:
        raise RuntimeError(f'required exact static asset {expected!r} not uniquely present in registry; matches={matches[:10]}')
    return matches[0]


def spawn_fixtures(client, capture_set_id, assets=None):
    specs = [
        {'requested_name': f'{capture_set_id}_KnownPlane', 'asset': '1M_Cube_Chamfer',
         'pose_ned_m': [8.0, 0.0, 0.0], 'scale': [0.10, 20.0, 12.0],
         'role': 'large static plane candidate; geometry must be independently confirmed'},
        {'requested_name': f'{capture_set_id}_EdgeBlock', 'asset': '1M_Cube_Chamfer',
         'pose_ned_m': [5.0, 0.0, 0.0], 'scale': [1.0, 2.0, 3.0],
         'role': 'static foreground edge candidate; ROI and reference remain pending'},
    ]
    assets = sorted(set(client.simListAssets() if assets is None else assets))
    out = []
    for spec in specs:
        registry_asset = resolve_registry_asset(assets, spec['asset'])
        p = spec['pose_ned_m']
        s = spec['scale']
        spawned = client.simSpawnObject(
            spec['requested_name'], registry_asset,
            airsim.Pose(airsim.Vector3r(*p), airsim.Quaternionr(0.0, 0.0, 0.0, 1.0)),
            airsim.Vector3r(*s), physics_enabled=False, is_blueprint=False)
        if not isinstance(spawned, str) or not spawned:
            raise RuntimeError(f"simSpawnObject failed for {spec['requested_name']}")
        record = {**spec, 'registry_asset_name': registry_asset, 'actual_name': spawned, 'physics_enabled': False}
        record['readback_pose'] = pose_record(client.simGetObjectPose(spawned))
        record['readback_scale'] = scale_record(client.simGetObjectScale(spawned))
        out.append(record)
    return out, assets


def fiducial_scene_records():
    records = []
    for target in FIDUCIAL_TARGETS:
        record = {
            'beacon_name': target['beacon_name'],
            'beacon_type': 'fiducialmarker',
            'fiducial_dictionary': 'DICT_6X6_1000',
            'fiducial_id': target['id'],
            'expected_actor_name': f"{target['beacon_name']}:{target['id']}",
            'position_ned_m': list(target['position_ned_m']),
            'rotation_ypr_deg': list(target['rotation_ypr_deg']),
            'scale': target['scale'],
            'physics_enabled': False,
            'auto_created_by_airsim_settings': True,
            'resource_files': {},
        }
        for key, path in FIDUCIAL_RESOURCE_FILES.items():
            if not path.is_file():
                raise FileNotFoundError(f'required fiducial resource is missing: {path}')
            record['resource_files'][key] = {
                'path': str(path.relative_to(ROOT)),
                'sha256': sha256(path),
            }
        records.append(record)
    return records


def package_template(capture_set_id, scene_id, scene_sha, deployment_id):
    return {
        'schema': 'visual-static-capture-set-v2',
        'capture_set_id': capture_set_id,
        'capture_provenance': {
            'schema': 'rgbd-static-capture-provenance-v1',
            'capture_set_id': capture_set_id,
            'sim_mode': 'ComputerVision',
            'scene_id': scene_id,
            'scene_manifest_sha256': scene_sha,
            'deployment_id': deployment_id,
            'static_scene_asserted': True,
            'vehicle_physics_enabled': False,
        },
        'rgbd_qualification': {
            'version': 'rgbd-qualification-v1', 'source': '',
            'deployment_id': deployment_id, 'max_timestamp_spread_ns': '', 'checks': [],
        },
        'detection_contract': {
            'instruction': '', 'min_confidence': '', 'min_iou': '',
            'target_labels': [], 'detector_identity_sha256': '', 'assertions': [],
        },
    }


def write_package_readme(out, capture_set_id, deployment_id):
    text = f'''# Dedicated static ComputerVision RGB-D acquisition package\n\n- Capture set: `{capture_set_id}`\n- Deployment: `{deployment_id}`\n- Scope: fresh Unreal/AirSim ComputerVision run; two camera rigs; Scene RGB + DepthPlanar; static spawned calibration candidates; no vehicle physics.\n- Status: raw acquisition only; independent plane/edge/motion calibration and static detector acceptance are **PENDING**.\n- Safety: isolated RPC port; runner launched and stopped only its own Unreal process group; no arm, reset, Multirotor, or flight API calls. `simSetVehiclePose` is used only for camera-rig translation during the motion pair; fixture transforms are read back before/after each packet.\n\n## Contents\n\n- `episode/policy/rgbd/`: atomic per-frame RGB PNG, float32 DepthPlanar NPY, validity mask and packet metadata.\n- `settings.json`, `scene_manifest.json`: exact acquisition configuration and scene declaration; SHA-256 values are in `SHA256SUMS.txt`.\n- `static_capture_manifest.pending.json`: real provenance filled; qualification thresholds, independent references and detector assertions deliberately empty. It must be rejected by the calibration/detection acceptance verifier until completed by independent review.\n- `acquisition_report.json`, `archive_integrity.json`: process/transport and archive integrity results. Neither is a physical-registration certificate.\n- `capture_index.json`: capture IDs, intended plane/edge/motion case usage, per-frame timestamps and pose readbacks. Vehicle poses are explicitly in each pawn's local NED frame.\n- `reports/package-qa.json`: reproducible file/content QA; this is not an independent calibration certificate.\n- `tools/static_cv_capture.py`: exact acquisition runner used.\n- `tools/audit_static_cv_package.py`: offline package QA auditor; it does not connect to AirSim.\n\n## Re-run package QA\n\nFrom this package directory, with Python, NumPy and Pillow available:\n\n```bash\npython tools/audit_static_cv_package.py --package . --report /tmp/static-cv-package-recheck.json\n```\n\n## Independent calibration and detector acceptance still required\n\n1. Independently confirm the spawned mesh geometry/scale, surface direction, coordinate transforms, and material/lighting stability.\n2. Freeze plane/edge/motion error limits and timestamp limits before annotation; do not derive limits from observed results.\n3. Add per-camera plane and edge ROIs/references, and independently annotate a stationary landmark in both motion frames.\n4. Freeze the detector identity/weight/version/parameters and contract; provide positive and negative label cases for every referenced capture × camera. This package contains no accepted detector evaluation.\n5. Complete `static_capture_manifest.pending.json` without changing raw packets; run the repository's `verify_static_visual_capture.py` to a new report path; obtain an independent signed review. The pending manifest is intentionally incomplete.\n\nThe raw captures are real simulator outputs, not synthetic unit-test fixtures. This QA verifies package consistency and data integrity only; it does not demonstrate physical-camera calibration, research readiness, detector generalization, deployment certification, or flight readiness.\n'''
    text = text.replace(
        'qualification thresholds, independent references and detector assertions deliberately empty.',
        'independent references, detector identity hash, target labels and per-label assertions deliberately empty.')
    text = text.replace(
        'Freeze the detector identity/weight/version/parameters and contract;',
        'Use `verify_static_visual_capture.py --detector aruco-native --aruco-binary PATH --print-detector-identity` to record the canonical identity hash; then freeze detector weights/version/parameters and contract;')
    text = text.replace(
        'provide positive and negative label cases for every referenced capture × camera.',
        'provide a positive or negative annotation for every referenced capture × camera × target label, and pin the canonical detector identity hash.')
    text = text.replace(
        "run the repository's `verify_static_visual_capture.py` to a new report path;",
        "run `verify_static_visual_capture.py` with an explicit `--detector green-marker` or `--detector aruco-native --aruco-binary PATH` to a new report path;")
    (out / 'README.md').write_text(text, encoding='utf-8')


def write_sha256s(out):
    lines = []
    for path in sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt'):
        lines.append(f'{sha256(path)}  {path.relative_to(out).as_posix()}')
    (out / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n', encoding='ascii')


def run(output, port=PORT_DEFAULT, *, launch=False):
    if not launch:
        raise ValueError('explicit --launch-owned-renderer required; this runner never auto-attaches')
    ensure_free_port(port)
    output = Path(output).expanduser().resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'refusing to overwrite existing output: {output}')
    if not (ENGINE.is_file() and PROJECT.is_file() and MAP_FILE.is_file()):
        raise FileNotFoundError('required UE engine/project/map file is missing')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'tools').mkdir()
    shutil.copy2(Path(__file__).resolve(), output / 'tools/static_cv_capture.py')
    package_auditor = ROOT / 'datasets/multidrone_language/tools/audit_static_cv_package.py'
    if not package_auditor.is_file():
        raise FileNotFoundError(f'required offline package auditor is missing: {package_auditor}')
    shutil.copy2(package_auditor, output / 'tools/audit_static_cv_package.py')

    capture_set_id = f"static-cv-20261028-{time.strftime('%H%M%S', time.gmtime())}-{os.getpid()}"
    deployment_id = f'{capture_set_id}-cv-deployment'
    scene_id = f'{capture_set_id}-blocks-static-fixtures-fiducials'
    report = {
        'schema': 'static-cv-acquisition-report-v1', 'status': 'running',
        'capture_set_id': capture_set_id, 'deployment_id': deployment_id,
        'sim_mode': 'ComputerVision', 'port': port,
        'physical_registration_verified': False, 'research_ready': False,
        'execution_enabled': False, 'error': None,
        'process_ownership': 'owned Popen process group only',
        'control_scope': 'pause/continue, read APIs, static object spawn, camera-only simSetVehiclePose',
    }
    process = None
    archive = None
    try:
        settings = build_settings(port)
        write_json(output / 'settings.json', settings)
        with (output / 'launcher.log').open('wb') as log:
            command = [str(ENGINE), str(PROJECT), BASE_MAP + '?game=/Script/AirSim.AirSimGameMode',
                       '-game', '-RenderOffscreen', '-ResX=640', '-ResY=360', '-nosound',
                       '-NoSplash', '-Unattended', '-NoVSync', '-NoTextureStreaming',
                       f'-settings={output}/settings.json', f'-userdir={output}/user',
                       f'-abslog={output}/ue.log']
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        report.update(owned_pid=process.pid, command=command)
        write_json(output / 'owner.json', {'pid': process.pid, 'pgid': process.pid, 'port': port})
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'owned Unreal process exited with {process.returncode}')
            if owned_listener(port, process.pid):
                break
            time.sleep(1)
        else:
            raise TimeoutError('new Unreal process did not own/listen on its isolated RPC port in 180 s')

        client = airsim.ComputerVisionClient(ip='127.0.0.1', port=port, timeout_value=20)
        if not client.ping() or set(client.listVehicles()) != set(NAMES):
            raise RuntimeError('owned ComputerVision RPC did not expose the expected two-camera fleet')
        client.simPause(True)
        report['stage'] = 'list_static_assets'
        assets = sorted(set(client.simListAssets()))
        write_json(output / 'asset_registry.json', {'count': len(assets), 'assets': assets})
        report['asset_registry_count'] = len(assets)
        report['asset_registry_sha256'] = digest_json(assets)
        report['stage'] = 'spawn_static_fixtures'
        fixtures, assets = spawn_fixtures(client, capture_set_id, assets)
        report['stage'] = 'bind_fiducial_scene_assets'
        fiducials = fiducial_scene_records()
        report['stage'] = 'settle_static_fixtures'
        advance_and_pause(client)

        scene = {
            'schema': 'static-computervision-scene-manifest-v1',
            'scene_id': scene_id, 'capture_set_id': capture_set_id,
            'scope': 'simulator-only static calibration candidate scene; no physical registration claim',
            'simulator': {
                'sim_mode': 'ComputerVision', 'physics_enabled': False,
                'clock_type': 'SteppableClock', 'rpc_port': port,
                'project': str(PROJECT.relative_to(ROOT)), 'project_sha256': sha256(PROJECT),
                'map_asset': BASE_MAP, 'map_file': str(MAP_FILE.relative_to(ROOT)),
                'map_file_sha256': sha256(MAP_FILE),
                'settings_sha256': sha256(output / 'settings.json'),
            },
            'camera_rigs': [{'vehicle_name': name, 'vehicle_type': 'ComputerVision',
                             'home_world_ned_m': HOMES[name], 'resolution_wh': list(RESOLUTION),
                             'horizontal_fov_deg': FOV_DEG, 'camera_name': '0'} for name in NAMES],
            'static_objects': fixtures,
            'fiducial_targets': fiducials,
            'required_assets_seen': sorted({item['registry_asset_name'] for item in fixtures}),
            'asset_registry_sha256': digest_json(assets),
            'asset_registry_count': len(assets),
            'physics_enabled_on_spawned_objects': False,
            'static_transform_readback_checks': 'exact pose and scale queried before/after each RGB-D packet',
            'provenance_note': 'Operator-declared; not simulator attestation or independent acceptance.',
        }
        write_json(output / 'scene_manifest.json', scene)
        scene_manifest_sha = sha256(output / 'scene_manifest.json')
        provenance = {
            'schema': 'rgbd-static-capture-provenance-v1',
            'capture_set_id': capture_set_id, 'sim_mode': 'ComputerVision',
            'scene_id': scene_id, 'scene_manifest_sha256': scene_manifest_sha,
            'deployment_id': deployment_id, 'static_scene_asserted': True,
            'vehicle_physics_enabled': False,
        }
        capture = RGBDCapture(client, list(NAMES), HOMES, CAPTURE_CONFIG,
                              size=RESOLUTION, overview=False,
                              capture_provenance=provenance)
        capture.preflight()
        archive = RGBDArchive(output / 'episode')
        index = {'schema': 'static-cv-capture-index-v1', 'capture_set_id': capture_set_id,
                 'scene_manifest_sha256': scene_manifest_sha,
                 'case_plan': {
                     '00000000': ['plane_candidate', 'edge_candidate', 'fiducial_static_targets'],
                     '00000001': ['motion_before'], '00000002': ['motion_after']},
                 'captures': []}

        report['stage'] = 'capture_plane_edge_candidates'
        advance_and_pause(client)
        packet = capture_once(client, capture, archive, fixtures, 'plane_and_edge_candidates')
        index['captures'].append({'capture_id': packet['capture_id'], 'case': packet['acquisition_case'],
                                  'vehicle_pose_local_ned_m': {
                                      name: packet['vehicles'][name]['state']['position_local_ned_m']
                                      for name in NAMES},
                                  'timestamps_ns': {name: packet['vehicles'][name]['timestamps_ns']
                                                    for name in NAMES}})
        report['stage'] = 'capture_motion_before'
        advance_and_pause(client)
        packet = capture_once(client, capture, archive, fixtures, 'motion_before')
        index['captures'].append({'capture_id': packet['capture_id'], 'case': packet['acquisition_case'],
                                  'vehicle_pose_local_ned_m': {
                                      name: packet['vehicles'][name]['state']['position_local_ned_m']
                                      for name in NAMES},
                                  'timestamps_ns': {name: packet['vehicles'][name]['timestamps_ns']
                                                    for name in NAMES}})

        report['stage'] = 'translate_camera_rigs'
        motion_transform = translate_vehicle_poses(client, NAMES, (0.0, 0.35, 0.0))
        report['stage'] = 'capture_motion_after_camera_only_translation'
        advance_and_pause(client)
        packet = capture_once(client, capture, archive, fixtures, 'motion_after_camera_only_translation')
        index['captures'].append({'capture_id': packet['capture_id'], 'case': packet['acquisition_case'],
                                  'vehicle_pose_local_ned_m': {
                                      name: packet['vehicles'][name]['state']['position_local_ned_m']
                                      for name in NAMES},
                                  'timestamps_ns': {name: packet['vehicles'][name]['timestamps_ns']
                                                    for name in NAMES}})
        index['motion_pair_camera_only_translation'] = motion_transform

        report['stage'] = 'finalize_archive'
        index['camera_configuration_sha256_by_vehicle'] = {
            name: digest_json(capture.calibration[name]) for name in NAMES}
        index['capture_guardrails_not_acceptance_thresholds'] = CAPTURE_CONFIG
        write_json(output / 'capture_index.json', index)
        report.update(status='raw_acquisition_complete_pending_independent_qualification',
                      complete_packets=archive.count, archive=archive.report(),
                      scene_manifest_sha256=scene_manifest_sha,
                      camera_configuration_sha256_by_vehicle=index['camera_configuration_sha256_by_vehicle'],
                      calibration_status_by_vehicle={name: {'plane': 'pending_independent_reference_and_limit',
                                                           'edge': 'pending_independent_annotation_and_limit',
                                                           'motion': 'pending_independent_landmark_annotation_and_limit'}
                                                     for name in NAMES},
                      detector_acceptance='pending; no frozen positive/negative annotations')
        write_json(output / 'static_capture_manifest.pending.json',
                   package_template(capture_set_id, scene_id, scene_manifest_sha, deployment_id))
        integrity = verify_archive(archive.root)
        write_json(output / 'archive_integrity.json', integrity)
        report['archive_integrity'] = integrity
        if not integrity.get('integrity_pass'):
            raise RuntimeError(f"new archive integrity failed: {integrity.get('errors')}")
        write_package_readme(output, capture_set_id, deployment_id)
    except Exception as exc:
        report.update(status='failed_or_partial', failed_stage=report.get('stage'),
                      error=f'{type(exc).__name__}: {exc}')
        if archive is not None:
            try:
                report['archive'] = archive.report()
                report['archive_integrity'] = verify_archive(archive.root)
            except Exception as nested:
                report['archive_check_error'] = f'{type(nested).__name__}: {nested}'
    finally:
        stop_owned_process(process)
        report['owned_process_stopped'] = process is None or process.poll() is not None
        report['source_sha256'] = {
            'runner': sha256(Path(__file__)), 'rgbd.py': sha256(SERVICE / 'rgbd.py'),
            'rgbd_validation.py': sha256(SERVICE / 'rgbd_validation.py'),
            'visual_static_capture.py': sha256(SERVICE / 'visual_static_capture.py'),
            'rgbd_qualification.py': sha256(SERVICE / 'rgbd_qualification.py'),
            'audit_static_cv_package.py': sha256(package_auditor),
        }
        write_json(output / 'acquisition_report.json', report)
        write_sha256s(output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'raw_acquisition_complete_pending_independent_qualification' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='new, nonexistent package directory')
    parser.add_argument('--port', type=int, default=PORT_DEFAULT)
    parser.add_argument('--launch-owned-renderer', action='store_true',
                        help='explicitly authorize launching a new isolated Unreal process')
    args = parser.parse_args()
    return run(args.output, args.port, launch=args.launch_owned_renderer)


if __name__ == '__main__':
    raise SystemExit(main())
