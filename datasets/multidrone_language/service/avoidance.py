"""Local LiDAR steering for the normal collector (not a separate mission).

Cosys-AirSim returns sensor-body points and a *relative* sensor pose. This
sensor is mounted at the vehicle origin; de-skew rotating rays using pose history.
This layer enforces local sensor/braking/peer constraints. The collector can
attach SwarmNavigation for persistent-map formation-space path search; the
local hard safety checks remain active for every planned command.
"""
import math
from collections import deque

import numpy as np

LIDAR_NAME = 'collection_obstacles'
LIDAR_SETTINGS = {
    'SensorType': 6, 'Enabled': True,
    'X': 0, 'Y': 0, 'Z': 0, 'Roll': 0, 'Pitch': 0, 'Yaw': 0,
    'NumberOfChannels': 13, 'MeasurementsPerCycle': 180,
    'RotationsPerSecond': 10, 'UpdateFrequency': 50,
    'Range': 30, 'HorizontalFOVStart': 0, 'HorizontalFOVEnd': 360,
    'VerticalFOVUpper': 90, 'VerticalFOVLower': -90,
    'DrawDebugPoints': False, 'GenerateNoise': False,
}


class AvoidanceError(RuntimeError):
    pass


class ObstacleAvoidance:
    """One controller per collection, with independent steering per vehicle."""
    def __init__(self):
        self.previous = {}
        self.braking = set()
        self.navigator = None
        self.motion_guard = None
        self.last_stamps = {}
        self.ground_planes = {}
        self.world_clouds = {}  # Fresh de-skewed non-self/non-peer returns, before ground filtering.
        self.pose_history = {}
        self.stats = {'enabled': True, 'sensor_range_m': LIDAR_SETTINGS['Range'], 'sensor_reads': 0, 'adjusted_commands': 0,
                      'blocked_commands': 0, 'sensor_failures': 0,
                      'min_obstacle_distance_m': None}

    def enable_navigation(self, *, require_preflight=True):
        # Loaded only for an enabled collection, before any vehicle is armed.
        from swarm_navigation import SwarmNavigation
        self.navigator = SwarmNavigation()
        from motion_guard import MotionGuard
        self.motion_guard = MotionGuard()
        self.motion_guard.require_preflight = require_preflight
        if not require_preflight:
            self._enable_ascent()
        self.stats['motion_guard'] = self.motion_guard.stats
        self.stats['swarm_navigation'] = self.navigator.stats

    def preflight_motion(self, client, name):
        self.motion_guard.preflight(client, name)
        self._enable_ascent()

    def _enable_ascent(self):
        self.navigator.allow_ascent = True
        self.navigator.stats['maximum_temporary_climb_m'] = 30.

    def record_pose(self, name, state, position):
        """Keep simulation-time poses, including the unarmed settling interval."""
        q = state.kinematics_estimated.orientation
        quaternion = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=float)
        norm = np.linalg.norm(quaternion)
        position = np.asarray(position, dtype=float)
        if not np.isfinite(quaternion).all() or norm < 1e-6 or not np.isfinite(position).all():
            raise ValueError('无人机姿态或位置无效')
        stamp = int(state.timestamp)
        history = self.pose_history.setdefault(name, deque())
        if history and stamp < history[-1][0]:
            raise ValueError('无人机状态时间戳倒退')
        pose = (stamp, position.copy(), quaternion / norm)
        if history and stamp == history[-1][0]:
            history[-1] = pose
        else:
            history.append(pose)
        while len(history) > 2 and history[1][0] < stamp - 1_000_000_000:
            history.popleft()

    def motion_compensated_points(self, name, state, position, stamp, points, indices):
        """Approximate per-azimuth de-skew of Cosys' completed rotating scan.

        The local UE implementation stores each ray in the body frame AT ITS
        ACQUISITION, not the frame at packet publication. It publishes on the
        next azimuth wrap and provides no per-ray timestamps. Infer acquisition
        times from the configured rotation period and column index, centered
        within one sensor update interval (20 ms). Interpolate recorded poses,
        then express all returns relative to the CURRENT world position. Never
        repeatedly attach an old packet to the moving current body frame.
        """
        history = list(self.pose_history[name])
        columns = indices // LIDAR_SETTINGS['NumberOfChannels']
        offsets = ((1 - columns / LIDAR_SETTINGS['MeasurementsPerCycle'])
                   / LIDAR_SETTINGS['RotationsPerSecond']
                   + .5 / LIDAR_SETTINGS['UpdateFrequency'])
        times = stamp - np.rint(offsets * 1e9).astype(np.int64)
        if len(history) == 1:
            # Static standalone/preflight reads can use their one known pose;
            # a moving vehicle must never silently fall back to current-pose rays.
            v = state.kinematics_estimated.linear_velocity
            if math.sqrt(v.x_val*v.x_val + v.y_val*v.y_val + v.z_val*v.z_val) > .001:
                raise ValueError('缺少扫描期间的位姿历史，无法补偿运动点云')
            poses = np.repeat(history[0][1][None, :], len(points), axis=0)
            qs = np.repeat(history[0][2][None, :], len(points), axis=0)
        else:
            stamps = np.array([entry[0] for entry in history], dtype=np.int64)
            if len(times) and times.min() < stamps[0]:
                raise ValueError('位姿历史未覆盖完整 LiDAR 扫描')
            upper = np.clip(np.searchsorted(stamps, times, side='right'), 1, len(stamps)-1)
            lower = upper - 1
            weight = np.clip((times-stamps[lower]) / (stamps[upper]-stamps[lower]), 0, 1)[:, None]
            all_positions = np.array([entry[1] for entry in history])
            all_qs = np.array([entry[2] for entry in history])
            poses = all_positions[lower]*(1-weight) + all_positions[upper]*weight
            q0, q1 = all_qs[lower], all_qs[upper]
            q1 = np.where((q0*q1).sum(axis=1)[:, None] < 0, -q1, q1)
            qs = q0*(1-weight) + q1*weight
            qs /= np.linalg.norm(qs, axis=1)[:, None]
        # Vectorized quaternion rotation, with each ray's historical attitude.
        t = 2 * np.cross(qs[:, :3], points)
        world = points + qs[:, 3:4]*t + np.cross(qs[:, :3], t) + poses
        return world - np.asarray(position)

    def read_points(self, client, name, state, position, ground, calibrate_ground=False, peer_names=()):
        try:
            self.record_pose(name, state, position)
            data = client.getLidarData(lidar_name=LIDAR_NAME, vehicle_name=name)
            stamp = int(data.time_stamp)
            age = (int(state.timestamp) - stamp) / 1e9
            if stamp <= 0 or age < -.05 or age > .5 or stamp < self.last_stamps.get(name, 0):
                raise ValueError('LiDAR 时间戳缺失、倒退或超过 0.5 仿真秒未更新')
            raw = np.asarray(data.point_cloud, dtype=float)
            # Cosys encodes missed rays as zero triples; an empty packet is NOT
            # evidence of a completed scan. Fail closed on missing/malformed data.
            expected = LIDAR_SETTINGS['NumberOfChannels'] * LIDAR_SETTINGS['MeasurementsPerCycle'] * 3
            if raw.ndim != 1 or raw.size != expected or not np.isfinite(raw).all():
                raise ValueError('LiDAR 点云缺失或格式无效')
            points = raw.reshape(-1, 3)
            valid = np.linalg.norm(points, axis=1) > .001
            # The deployed Cosys sensor also hits its own vehicle mesh. Only
            # exclude exact self actor labels, never all nearby points/vehicles.
            labels = getattr(data, 'groundtruth', [])
            self_hits = np.zeros(len(points), dtype=bool)
            if len(labels) == len(points):
                self_hits = np.asarray(labels) == name
            self.stats['self_returns_filtered'] = self.stats.get('self_returns_filtered', 0) + int(self_hits.sum())
            # Only exact configured peer actor names are dynamic. Buildings
            # beside a peer must NEVER be discarded by proximity alone here.
            peer_hits = np.isin(np.asarray(labels), list(peer_names)) if len(labels)==len(points) else np.zeros(len(points),dtype=bool)
            indices = np.flatnonzero(valid & ~self_hits & ~peer_hits)
            points = self.motion_compensated_points(name, state, position, stamp,
                                                   points[indices], indices)
            if calibrate_ground:
                # The landed state reports BODY CENTER, not the floor plane.
                # Measure the floor below the body while unarmed; never assume
                # spawn/landed Z is the terrain height or ignore raised objects.
                below = points[(np.linalg.norm(points[:, :2], axis=1) < .25)
                               & (points[:, 2] > .001) & (points[:, 2] < .8)]
                if not len(below):
                    raise ValueError('LiDAR 无法确认机体下方的起降地面')
                self.ground_planes[name] = float(np.median(below[:, 2]) + position[2])
                self.stats['ground_plane_ned_z_m'] = dict(self.ground_planes)
            # This collector requires a flat surveyed takeoff/landing area.
            # Returns at/below its fixed terrain plane are not flight obstacles.
            # A rotating scan contains older rays: during descent they can be
            # reconstructed BELOW the plane. An absolute thin-band test wrongly
            # turned those floor returns back into obstacles on landing.
            # Keep every return ABOVE the plane (including raised obstacles);
            # never learn a new floor from a rooftop encountered in flight.
            self.world_clouds[name] = points + np.asarray(position)
            plane = self.ground_planes.get(name, ground)
            if plane is not None:
                points = points[points[:, 2] + position[2] < plane - .12]
            self.last_stamps[name] = stamp
            self.stats['sensor_reads'] += 1
            if len(points):
                nearest = float(np.linalg.norm(points, axis=1).min())
                old = self.stats['min_obstacle_distance_m']
                self.stats['min_obstacle_distance_m'] = nearest if old is None else min(old, nearest)
            return points, {'lidar_timestamp_ns': stamp, 'lidar_age_s': age,
                            'motion_compensated': True, 'obstacle_points': len(points), 'self_returns_filtered': int(self_hits.sum())}
        except Exception as exc:
            self.stats['sensor_failures'] += 1
            raise AvoidanceError(f'{name} 避障传感器不可用，冻结采集：{exc}') from exc

    @staticmethod
    def clear_segment(command, obstacles, radii, velocity=None):
        """Swept body clearance including reaction time and stopping distance."""
        speed = float(np.linalg.norm(command))
        # Plan 0.5 s EARLIER than the hard current-velocity braking envelope.
        # Using the same horizon for both made the next tick hit the emergency
        # boundary before any slow/side-step command could take effect.
        horizon = 1.2 + speed / 2
        end = command * horizon
        if not len(obstacles):
            return True
        length2 = float(end @ end)
        fraction = np.clip(obstacles @ end / max(length2, 1e-12), 0, 1)
        distances = np.linalg.norm(obstacles - fraction[:, None] * end, axis=1)
        if np.any(distances < radii):
            return False
        if velocity is not None:
            # Also check the current motion while the new command takes effect.
            drift = velocity * (.7 + float(np.linalg.norm(velocity)) / 2)
            fraction = np.clip(obstacles @ drift / max(float(drift @ drift), 1e-12), 0, 1)
            if np.any(np.linalg.norm(obstacles - fraction[:, None] * drift, axis=1) < radii):
                raise AvoidanceError('当前速度的制动距离内存在障碍，冻结采集')
        return True

    def steer(self, name, desired, velocity, points, peers):
        desired = np.asarray(desired, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        obstacles = np.concatenate((points, np.asarray(peers, dtype=float).reshape(-1, 3)))
        radii = np.concatenate((np.full(len(points), .65), np.full(len(peers), 1.5)))
        if len(obstacles) and np.any(np.linalg.norm(obstacles, axis=1) < radii):
            raise AvoidanceError(f'{name} 障碍物或邻机进入安全距离（最近 {np.linalg.norm(obstacles, axis=1).min():.3f} m），冻结采集')
        # Check current braking envelope even when the desired path is obstructed.
        self.clear_segment(np.zeros(3), obstacles, radii, velocity)
        # Keep a planning cushion outside HARD safety boundaries. Point-cloud
        # sampling and turning transients must not consume the last centimetres
        # of the emergency envelope even when flying slowly.
        planning_radii = radii + np.concatenate((np.full(len(points), .2), np.full(len(peers), .3)))
        selected = desired
        blocked = not self.clear_segment(desired, obstacles, planning_radii)
        motion_blocked = not self.clear_segment(velocity, obstacles, planning_radii)
        speed = float(np.linalg.norm(velocity))
        if blocked or motion_blocked or name in self.braking:
            # A sideways target velocity does not instantly turn a flying body.
            # Brake while still OUTSIDE the unchanged hard envelope; then skirt
            # the obstruction slowly rather than keeping full forward momentum.
            # Also anticipate residual motion at LOW speed: a clear sideways
            # command does not cancel the previous forward velocity instantly.
            if (blocked and speed > .65) or (motion_blocked and speed > .1):
                self.braking.add(name)
            if name in self.braking and speed <= .1:
                self.braking.discard(name)
            candidates = []
            horizontal = float(np.linalg.norm(desired[:2]))
            # Do not invent horizontal travel for a vertical takeoff or landing.
            angles = (0, 30, -30, 60, -60, 90, -90) if horizontal > .05 else (0,)
            for angle in angles:
                a = math.radians(angle)
                rotated = np.array([desired[0]*math.cos(a)-desired[1]*math.sin(a),
                                    desired[0]*math.sin(a)+desired[1]*math.cos(a), desired[2]])
                rotated *= min(1., .5 / max(float(np.linalg.norm(rotated)), 1e-12))
                for scale in (1., .5, .25):
                    candidate = rotated * scale
                    if self.clear_segment(candidate, obstacles, planning_radii):
                        # Prefer progress, then side-stepping; retain direction
                        # to reduce left/right oscillation at a frontal obstacle.
                        score = float(candidate @ desired) + .2*float(np.linalg.norm(candidate))
                        score += .15*float(candidate @ self.previous.get(name, np.zeros(3)))
                        candidates.append((score, candidate))
            selected = (max(candidates, key=lambda pair: pair[0])[1]
                        if candidates and name not in self.braking else np.zeros(3))
        self.previous[name] = selected
        correction = selected - desired
        adjusted = bool(np.linalg.norm(correction) > 1e-6)
        stopped = (blocked or motion_blocked or name in self.braking) and float(np.linalg.norm(selected)) < 1e-6
        self.stats['adjusted_commands'] += int(adjusted)
        self.stats['blocked_commands'] += int(stopped)
        return selected.tolist(), {'adjusted': adjusted, 'blocked': stopped,
                                   'correction_ned_mps': correction.tolist(), 'braking_before_turn': name in self.braking}

    def apply(self, client, states, positions, ground, commands, *, targets=None, phase=None, kind=None):
        result, diagnostics, clouds, sensors = {}, {}, {}, {}
        for name in commands:
            clouds[name], sensors[name] = self.read_points(client, name, states[name], positions[name], ground[name], peer_names=[n for n in positions if n!=name])
        navigation = None
        if self.navigator:
            stamp = min(int(s.timestamp) for s in states.values())/1e9
            self.navigator.observe(clouds, positions, stamp)
            self.motion_guard.scan(client, states, positions, self.navigator, stamp)
            if targets is not None:
                commands, navigation = self.navigator.update(states, positions, commands, targets, phase, kind)
        for name, desired in commands.items():
            points, sensor = clouds[name], sensors[name]
            v = states[name].kinematics_estimated.linear_velocity
            # Shared-route peers are checked below using relative ACTUAL and
            # commanded velocities; treating co-moving peers as stationary
            # obstacles creates a false deadlock whenever the group turns.
            peers = [] if navigation else [np.asarray(p)-positions[name] for other, p in positions.items() if other != name]
            try:
                result[name], steering = self.steer(name, desired, [v.x_val, v.y_val, v.z_val], points, peers)
            except AvoidanceError as exc:
                raise AvoidanceError(f'{name}：{exc}') from exc
            diagnostics[name] = {**sensor, **steering}
            if navigation:
                diagnostics[name]['swarm_navigation'] = navigation
        physical_hold = bool(navigation and self.motion_guard.check(client, states, positions,
                                result, self.navigator, navigation))
        map_hold = bool(navigation and self.navigator.map_motion_blocked(states, positions, result))
        if navigation and (physical_hold or map_hold or any(d.get('adjusted') for d in diagnostics.values())):
            # New geometry invalidated a planned leg. Brake the WHOLE formation
            # and replan; never let individual steering destroy the shared route.
            self.navigator.request_replan()
            for name in result:
                was_adjusted = diagnostics[name]['adjusted']
                was_blocked = diagnostics[name].get('blocked',False)
                result[name] = [0.,0.,0.]
                self.previous[name] = np.zeros(3)
                adjusted = bool(np.linalg.norm(commands[name])>1e-6)
                diagnostics[name].update(adjusted=adjusted, blocked=True, route_replanning=True, physical_sweep_hold=physical_hold, map_envelope_hold=map_hold,
                                         correction_ned_mps=(-np.asarray(commands[name])).tolist())
                self.stats['adjusted_commands'] += int(adjusted)-int(was_adjusted)
                self.stats['blocked_commands'] += int(not was_blocked)
        # Actual-motion prediction remains a HARD stop. Candidate commands,
        # however, are still hypothetical: coordinate braking before sending
        # them instead of terminating a perfectly safe, stationary formation.
        names = list(result)
        pairs = [(name, other) for i,name in enumerate(names) for other in names[:i]]
        def clearance(name, other, va, vb):
            delta = np.asarray(positions[name]) - positions[other]
            relative = np.asarray(va)-vb
            t = float(np.clip(-delta @ relative / max(float(relative @ relative), 1e-12), 0, 1.5))
            return float(np.linalg.norm(delta+relative*t))
        for name, other in pairs:
            va = states[name].kinematics_estimated.linear_velocity
            vb = states[other].kinematics_estimated.linear_velocity
            if clearance(name, other, [va.x_val,va.y_val,va.z_val], [vb.x_val,vb.y_val,vb.z_val]) < 1.5:
                raise AvoidanceError(f'{name}/{other} 当前速度预测间距不足，冻结采集')
        coordinated = set()
        for _ in range(max(1, len(pairs)*3)):
            conflicts = [(a,b) for a,b in pairs if clearance(a,b,result[a],result[b]) < 1.8]
            if not conflicts:
                break
            a,b = conflicts[0]
            options = []
            for fa,fb in ((1,.5),(.5,1),(1,0),(0,1),(.5,.5),(.5,0),(0,.5),(0,0)):
                va,vb = np.asarray(result[a])*fa,np.asarray(result[b])*fb
                if clearance(a,b,va,vb) >= 1.8:
                    options.append((float(np.linalg.norm(va)+np.linalg.norm(vb)),va,vb))
            if not options:
                # Already inside the extra PLANNING margin, not the hard
                # 1.5 m boundary: hold rather than invent an unverified escape.
                result = {n:[0.,0.,0.] for n in names}
                coordinated.update(names)
                break
            _,va,vb = max(options,key=lambda x:x[0])
            result[a],result[b] = va.tolist(),vb.tolist()
            coordinated.update((a,b))
        else:
            result = {n:[0.,0.,0.] for n in names}
            coordinated.update(names)
        # Retain the hard guard even if the bounded coordinator is changed.
        for a,b in pairs:
            if clearance(a,b,result[a],result[b]) < 1.5:
                raise AvoidanceError(f'{a}/{b} 避障后预测间距不足，冻结采集')
        for name in coordinated:
            self.previous[name] = np.asarray(result[name])
            was_adjusted = diagnostics[name]['adjusted']
            was_blocked = diagnostics[name].get('blocked', False)
            correction = np.asarray(result[name])-commands[name]
            adjusted = bool(np.linalg.norm(correction) > 1e-6)
            blocked = adjusted and float(np.linalg.norm(result[name])) < 1e-6
            diagnostics[name].update(adjusted=adjusted, blocked=blocked, coordinated_peer_braking=True,
                                     correction_ned_mps=correction.tolist())
            self.stats['adjusted_commands'] += int(adjusted)-int(was_adjusted)
            self.stats['blocked_commands'] += int(blocked)-int(was_blocked)
        return result, diagnostics
