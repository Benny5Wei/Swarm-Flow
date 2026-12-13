"""Recheck a registered static surface; FastGeo actor origins are not target poses."""
import json
import math
from pathlib import Path
import time
import uuid


def verify_surface(client, root, registration):
    if not client.simIsPause():
        raise RuntimeError('Static target verification requires a paused scene')
    nonce = uuid.uuid4().hex
    directory = Path(root) / 'system/console/native_targets' / nonce
    directory.mkdir(parents=True)
    response = directory / 'response.json'
    pawn = client.simGetObjectPose('Drone1', ned=True).position
    position = [pawn.x_val, pawn.y_val, pawn.z_val]
    if not all(math.isfinite(v) for v in position):
        raise RuntimeError('Cannot establish world coordinates from Drone1')
    request = directory / 'request.json'
    request.write_text(json.dumps({'nonce': nonce, 'registration': registration,
                                  'pawn_world_ned_m': position, 'result_path': str(response.resolve())}))
    template = Path(__file__).with_name('native_surface_target_ue.py').read_text()
    script = directory / 'verify.py'
    script.write_text(template.replace('REQUEST_PATH = None', 'REQUEST_PATH = '+repr(str(request.resolve())), 1))
    if not client.simRunConsoleCommand('py '+str(script.resolve())):
        raise RuntimeError('UE refused static target verification')
    deadline = time.monotonic()+30
    while not response.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError('Static target verification timed out')
        time.sleep(.1)
    result = json.loads(response.read_text())
    if result.get('nonce') != nonce or result.get('pass') is not True:
        raise RuntimeError('已登记静态目标缺失或几何改变：'+str(result.get('error', result)))
    result['evidence'] = str(response)
    return result


def prepare_junction_targets(client, root, request):
    """Validate all three visible targets only for the new junction spawn."""
    from landmark_environment import LandmarkEnvironmentError
    poses = request.get('spawn_positions_ned_m', [])
    if request.get('scene_id') != 'citysample' or not poses or not all(
            abs(p['x']+76.) < 1e-6 and abs(p['z']-4.5) < 1e-6 and abs(p['y']-28.5) <= 13.5
            for p in poses):
        return None
    try:
        site = json.loads((Path(root)/'config/environments/citysample_junction_targets_v1.json').read_text())
        catalog = json.loads((Path(root)/'config/landmarks/citysample.json').read_text())
        reports = []
        for ident in site['target_ids']:
            record = next(r for r in catalog['landmarks'] if r['landmark_id'] == ident)
            report = verify_surface(client, root, record['teacher_metadata']['native_surface_registration'])
            reports.append({'landmark_id': ident, 'name_zh': record['name_zh'], **report})
        return {'pass': all(r['pass'] for r in reports), 'targets': reports,
                'initial_yaw_degrees': site['initial_yaw_degrees'], 'flight_verified': False}
    except Exception as exc:
        raise LandmarkEnvironmentError('Junction target verification failed: '+str(exc)) from exc
