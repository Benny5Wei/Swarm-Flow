"""Three simultaneous approaches in UnrealZoo scenes. UE cm, Z up."""
from itertools import combinations
import math


def make_task(scene):
    agents = {}
    for i, (label, x, y, z, pitch, yaw, fov) in enumerate(scene['stations'], 1):
        angle = math.radians(yaw)
        goal = [x + 800 * math.cos(angle), y + 800 * math.sin(angle), z]
        agents[f'Drone{i}'] = dict(landmark=label, start_cm=[x, y, z], goal_cm=goal,
                                   yaw_deg=yaw, pitch_deg=pitch, fov_deg=fov)
    return dict(id='unrealzoo_' + scene['id'] + '_approach_v1', title=scene['name'] + ' · 三机分区接近',
                instruction='三架无人机各沿初始航向平飞 8 米，在各自观测点保持朝向并共同悬停至少 1 秒。',
                map=scene['map'], scene_id=scene['id'], coordinates='UE world cm, +Z up', agents=agents,
                overview=scene['overview'], max_error_cm=50, max_yaw_error_deg=10,
                max_speed_cm_s=25, min_spacing_cm=300, hold_s=1.0)


def evaluate(task, frames):
    """Score measured states only. Invalid or incomplete observations cannot pass."""
    names = set(task['agents'])
    if len(names) != 3 or not frames:
        raise ValueError('需要三机联合采样')
    minimum = math.inf
    previous = settled = None
    for index, row in enumerate(frames):
        stamp, agents = row['simulation_timestamp_ns'], row['agents']
        if (row['frame'] != index or row['level'] != task['map'] or set(agents) != names
                or type(stamp) is not int or stamp < 0 or (previous is not None
                and not 0 < stamp - previous <= 250_000_000)):
            raise ValueError(f'第 {index} 帧的关卡、机群或时间轴不符')
        previous = stamp
        ids = [row['overview_camera_id'], *(a['camera']['id'] for a in agents.values())]
        if (any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != 4
                or row['overview_camera_id'] != frames[0]['overview_camera_id']):
            raise ValueError('四路相机重复')
        if len({a['actor'] for a in agents.values()}) != 3:
            raise ValueError('三架机体标识重复')
        reached = True
        errors = {}
        for name, state in agents.items():
            spec = task['agents'][name]
            p, v, angles = state['world_cm'], state['velocity_cm_s'], state['ryp_deg']
            if (any(len(vec) != 3 or not all(map(math.isfinite, vec)) for vec in (p, v, angles))
                    or state['camera']['simulation_timestamp_ns'] != stamp
                    or state['actor'] != frames[0]['agents'][name]['actor']
                    or state['camera']['id'] != frames[0]['agents'][name]['camera']['id']):
                raise ValueError(f'第 {index} 帧 {name} 遥测或相机不同步')
            yaw_error = abs((angles[1] - spec['yaw_deg'] + 180) % 360 - 180)
            if index == 0 and (math.dist(p, spec['start_cm']) > 2 or yaw_error > 1):
                raise ValueError(f'{name} 初始位置或航向不符')
            if state['overlaps'] != [] or state['navigation'] not in ('Idle', 'Flying', 'Succeeded'):
                raise ValueError(f'第 {index} 帧 {name} 出现重叠或导航异常：{state}')
            error = math.dist(p, spec['goal_cm'])
            speed = math.hypot(*v)
            errors[name] = dict(position_cm=error, yaw_deg=yaw_error, speed_cm_s=speed)
            reached &= (state['navigation'] == 'Succeeded' and speed <= task['max_speed_cm_s']
                        and error <= task['max_error_cm'] and yaw_error <= task['max_yaw_error_deg'])
        for a, b in combinations(agents.values(), 2):
            minimum = min(minimum, math.dist(a['world_cm'], b['world_cm']))
        if minimum < task['min_spacing_cm']:
            raise ValueError(f'第 {index} 帧机间距不足')
        if not reached:
            settled = None
        elif settled is None:
            settled = stamp
    hold = 0 if settled is None else (stamp - settled) / 1e9
    return dict(success=hold >= task['hold_s'], frames=len(frames), hold_s=hold,
                duration_s=(stamp - frames[0]['simulation_timestamp_ns']) / 1e9,
                min_sampled_spacing_cm=minimum, final_errors=errors)
