"""Auditable unarmed ground checks; never relocate spawn or mission endpoints."""
import math


def assess_ground(states, origins):
    samples, ground, errors = {}, {}, []
    for name, origin in origins.items():
        k = states[name].kinematics_estimated
        local = [k.position.x_val, k.position.y_val, k.position.z_val]
        velocity = [k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val]
        position = [a+b for a,b in zip(local, origin)]
        if not all(math.isfinite(x) for x in [*position, *velocity]):
            samples[name] = {'valid':False, 'position_world_ned_m':None,
                             'velocity_mps':None, 'reason':'non_finite_state'}
            errors.append(f'{name} 地面标定位置或速度非有限；禁止解锁')
            continue
        speed = math.dist(velocity, [0,0,0])
        stable = speed <= .08 and abs(position[2]-origin[2]) <= 3. and math.dist(position[:2],origin[:2]) <= .5
        ground[name] = position[2]
        samples[name] = {'valid':True, 'stable':stable, 'position_world_ned_m':position,
                         'velocity_mps':velocity, 'speed_mps':speed,
                         'spawn_world_ned_m':list(origin)}
        if not stable:
            errors.append(f'{name} 出生点不能稳定接地；请换到平坦无障碍地面：{position}, speed={speed}')
    span = max(ground.values())-min(ground.values()) if len(ground)==len(origins) and ground else None
    if span is not None and span > .5:
        high = min(ground, key=ground.get)  # NED: smaller z is physically higher.
        low = max(ground, key=ground.get)
        errors.append(f'实际起降地面高差超过 0.5 m（实测 {span:.3f} m；{high} 与 {low}）；'
                      '请选择同一平坦区域，未自动移动出生点或任务终点')
    return {'pass':not errors and bool(origins), 'errors':errors, 'vehicles':samples,
            'ground_world_ned_m':ground, 'height_spread_m':span,
            'maximum_height_spread_m':.5, 'maximum_settled_speed_mps':.08,
            'maximum_spawn_xy_drift_m':.5, 'maximum_spawn_z_drift_m':3.,
            'spawn_or_goal_changed':False}
