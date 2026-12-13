"""Server-registered, coordinate-only intermediate waypoints.

No endpoint/formation/height changes; never a clearance certificate. The regular
numeric planner, calibrated full-path preflight, runtime avoidance and QA apply.
"""
import math


def select_registered_route(metadata, start, goal, *, count, formation, height, task_kind):
    profiles=metadata.get('coordinate_route_profiles_v1',[])
    if not isinstance(profiles,list): raise ValueError('登记航路配置必须是列表')
    selected=[]
    for p in profiles:
        if not isinstance(p,dict): raise ValueError('登记航路条目必须是对象')
        if (p.get('drone_count'),p.get('formation_kind'),p.get('takeoff_height_m'),p.get('task_kind')) == (count,formation,height,task_kind):
            selected.append(p)
    if not selected: return None
    if len(selected)!=1: raise ValueError('同一机数/编队/高度/动作存在重复登记航路')
    p=selected[0]
    if not isinstance(p.get('profile_id'),str) or not p['profile_id'].strip(): raise ValueError('登记航路缺少唯一标识')
    if type(p.get('drone_count')) is not int or type(p.get('takeoff_height_m')) not in (int,float): raise ValueError('登记航路机数和高度必须是数值，不能是布尔值')
    if task_kind not in ('roundtrip','near_land'): raise ValueError('登记中间航路不能覆盖语义指定的左右绕行')
    path=p.get('centroid_waypoints_world_ned_xy_m')
    if not isinstance(path,list) or not 2<=len(path)<=16: raise ValueError('登记航路必须包含2到16个XY航点')
    for point in path:
        if not isinstance(point,list) or len(point)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in point): raise ValueError('登记航点必须是有限XY数值')
    if math.dist(path[0],start[:2])>1e-8 or math.dist(path[-1],goal[:2])>1e-8: raise ValueError('登记航路不能改变出生编队中心或到达目标')
    for a,b in zip(path,path[1:]):
        delta=[abs(b[k]-a[k]) for k in (0,1)]
        if sum(d>1e-8 for d in delta)!=1 or max(delta)<.2-1e-8: raise ValueError('登记航路必须逐段轴向且每段至少0.2米')
    return [list(p) for p in path[1:]], {
        'schema':'registered-coordinate-route-v1','axis_order':'registered_waypoints',
        'profile_id':p['profile_id'], 'reason':'server_registered_intermediate_waypoints_preserve_exact_goal',
        'registration_evidence':p.get('registration_evidence'),
        'geometry_live_preflight_required':True,'visual_processing_enabled':False,
        'clearance_certified_by_registration':False}
