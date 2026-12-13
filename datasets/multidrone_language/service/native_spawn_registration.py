"""Exact native-map spawn allowlist; variants never imply live flight certification."""
import math


def validate_request(meta, spawns, count, *, airborne=False):
    from map_landmark_instruction import LandmarkInstructionError
    base = meta.get('spawn_profile')
    variants = meta.get('spawn_profile_variants', [])
    if not isinstance(base, dict) or not isinstance(variants, list):
        raise LandmarkInstructionError('原生地图地标缺少有效出生点登记')
    profiles = [base] + variants
    ids = set()
    for profile in profiles:
        if not isinstance(profile, dict):
            raise LandmarkInstructionError('原生地图出生点登记必须是配置对象')
        ident = profile.get('id'); n = profile.get('drone_count'); points = profile.get('spawn_positions_ned_m')
        if not isinstance(ident, str) or not ident or ident in ids:
            raise LandmarkInstructionError('原生地图出生点登记ID必须非空且唯一')
        ids.add(ident)
        if type(n) is not int or not isinstance(points, list) or len(points) != n or n < 1:
            raise LandmarkInstructionError('原生地图出生点登记机数不一致')
        if any(not isinstance(p, dict) or p.get('vehicle_name') != f'Drone{i+1}' or
               any(type(p.get(k)) not in (int,float) or not math.isfinite(p[k]) for k in ('x','y','z'))
               for i,p in enumerate(points)):
            raise LandmarkInstructionError('原生地图出生点登记需要逐机唯一名称和有限坐标')
        if any(math.hypot(a['x']-b['x'],a['y']-b['y']) < 3.0-1e-6
               for i,a in enumerate(points) for b in points[i+1:]):
            raise LandmarkInstructionError('原生地图已登记出生点水平间距不得小于3米')
    eligible = [p for p in profiles if p['drone_count'] == count]
    if not eligible or len(spawns) != count:
        raise LandmarkInstructionError('原生地图地标缺少与机数对应的出生点登记')
    if airborne:
        # Normalized airborne slots replace ground slots, not the registered
        # region or fleet size. Multiple ground layouts may share this center.
        center = [sum(s[k] for s in spawns)/count for k in ('x','y')]
        matches = [p for p in eligible if math.dist(center,
            [sum(s[k] for s in p['spawn_positions_ned_m'])/count for k in ('x','y')]) <= 1e-6]
        if not matches:
            raise LandmarkInstructionError('空中编队中心必须匹配该地标已登记出生区域与机数')
        return matches[0]['id']
    matches = [p for p in eligible if all(s.get('vehicle_name') == e['vehicle_name'] and
        all(type(s.get(k)) in (int,float) and math.isfinite(s[k]) and abs(s[k]-e[k]) <= 1e-6 for k in ('x','y','z'))
        for s,e in zip(spawns,p['spawn_positions_ned_m']))]
    if len(matches) != 1:
        raise LandmarkInstructionError('该原生地图地标要求逐机精确匹配唯一已登记出生点配置')
    return matches[0]['id']
