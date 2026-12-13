"""Bounded alternate landing sites, using a versioned UE physics sweep sensor.

Never infer clearance from absent visual LiDAR returns. Each candidate has a
0.8 m sphere-swept approach and descent against BOTH simple and complex geometry
on the vehicle's collision channel. Only the surveyed flat ground is accepted;
rooftops, missing hits and unknown plugin versions are not landing sites.
"""
import copy
import math

import numpy as np

from avoidance import AvoidanceError
import site_m06_clearance as clearance_gate

LANDING_SENSOR = 'collection_landing_clearance'
LANDING_SETTINGS = {
    'SensorType': 6, 'Enabled': True, 'LandingClearanceGrid': True,
    'X': 0, 'Y': 0, 'Z': 0, 'Roll': 0, 'Pitch': 0, 'Yaw': 0,
    'NumberOfChannels': 9, 'MeasurementsPerCycle': 9,
    'RotationsPerSecond': 10, 'UpdateFrequency': 20, 'Range': 40,
    'VerticalFOVUpper': 90, 'VerticalFOVLower': -90,
    'HorizontalFOVStart': 0, 'HorizontalFOVEnd': 360,
    'DrawDebugPoints': False, 'GenerateNoise': False,
}
LABELS = {'landing_grid_v1:' + suffix for suffix in ('flat', 'blocked', 'path_blocked', 'miss')}


def segment_distance(a, b, c, d):
    """XY swept paths must not intersect, even at different progress rates."""
    a, b, c, d = (np.asarray(p, dtype=float)[:2] for p in (a, b, c, d))
    def point_segment(p, x, y):
        delta = y-x
        t = np.clip((p-x) @ delta / max(float(delta @ delta), 1e-12), 0, 1)
        return float(np.linalg.norm(p-x-t*delta))
    u, v = b-a, d-c
    cross = lambda x, y: x[0]*y[1]-x[1]*y[0]
    det = cross(u, v)
    if abs(det) > 1e-9:
        t, s = cross(c-a, v)/det, cross(c-a, u)/det
        if 0 <= t <= 1 and 0 <= s <= 1:
            return 0.
    return min(point_segment(a,c,d), point_segment(b,c,d), point_segment(c,a,b), point_segment(d,a,b))


class SafeLanding:
    def __init__(self, avoidance=None, *, fixed_slots=False):
        self.avoidance = avoidance
        self.fixed_slots = fixed_slots
        self.centroid_constraint = None
        self.observed_world = np.empty((0, 3))
        self.observed_evidence = {}
        self.last_stamps = {}
        self.stage = None
        self.requested = {}
        self.targets = {}
        self.altitudes = {}
        self.approach_starts = {}
        self.planes = {}
        self.body_offsets = {}
        self.settled_since = None
        self.replans = 0
        self.verified_centers = {}
        self.stats = {'policy': 'physics_swept_nearby_flat_ground_v1', 'sensor_reads': 0,
                      'sensor_failures': 0, 'max_adjustment_m': 4., 'sweep_radius_m': .8,
                      'adjustments': [], 'candidate_diagnostics': [], 'stage': 'not_started',
                      'observed_envelope_enabled': avoidance is not None,
                      'observed_clearance_m': clearance_gate.CLEARANCE_M, 'observed_envelope_checks': 0}
        if fixed_slots:self.stats.update(policy='physics_swept_fixed_vertical_slots_v1',max_adjustment_m=.15)

    def read_grid(self, client, name, state, position):
        try:
            data = client.getLidarData(lidar_name=LANDING_SENSOR, vehicle_name=name)
            stamp = int(data.time_stamp)
            age = (int(state.timestamp)-stamp)/1e9
            if stamp <= 0 or not (0 if self.fixed_slots else -.05) <= age <= .15 or stamp < self.last_stamps.get(name, 0):
                raise ValueError('降落探测时间戳缺失、倒退或过期')
            points = np.asarray(data.point_cloud, dtype=float)
            labels = list(data.groundtruth)
            if points.shape != (243,) or not np.isfinite(points).all() or len(labels) != 81 or any(x not in LABELS for x in labels):
                raise ValueError('UE 插件缺少 landing_grid_v1 物理扫掠能力或返回格式无效；禁止用旧雷达猜测落点')
            points = points.reshape(81, 3)
            local = state.kinematics_estimated.position
            origin = np.asarray(position)-[local.x_val, local.y_val, local.z_val]
            points = points + origin
            # These points are local-NED candidate centers, not rolling/body rays.
            center = points[40, :2]
            expected = center + np.array([(x, y) for x in range(-4,5) for y in range(-4,5)])
            if not np.allclose(points[:, :2], expected, atol=.005) or math.dist(center, position[:2]) > .15:
                raise ValueError('降落扫掠网格错位或飞机尚未稳定，拒绝过期的通道证据')
            self.last_stamps[name] = stamp
            self.stats['sensor_reads'] += 1
            return points, labels, {'timestamp_ns': stamp, 'age_s': age, 'center_world_xy_m': center.tolist()}
        except Exception as exc:
            self.stats['sensor_failures'] += 1
            raise AvoidanceError(f'{name} 安全降落探测不可用：{exc}') from exc

    def begin(self, client, states, positions, ground, planes, targets):
        self.requested = copy.deepcopy(targets)
        self.planes = dict(planes)
        self.body_offsets = {n: planes[n]-ground[n] for n in targets}
        self.altitudes = {n: p[2] for n, p in positions.items()}
        self._select(client, states, positions)

    def _refresh_observed(self, client, states, positions):
        if self.avoidance is None:
            return  # Protocol-only unit tests; production always injects avoidance.
        clouds = []
        evidence = {}
        for name in self.requested:
            _, evidence[name] = self.avoidance.read_points(
                client, name, states[name], positions[name], self.planes[name],
                peer_names=[n for n in positions if n != name])
            clouds.append(self.avoidance.world_clouds[name])
        self.observed_world = np.concatenate(clouds) if clouds else np.empty((0, 3))
        self.observed_evidence = evidence

    def _observed_clearance(self, start, target, plane):
        """Extra rejection gate, never a replacement for the physical sweep.

        Keep the exact runtime 0.12m ground filter. The 1.05m corridor is
        0.65m hard radius + 0.20m planning cushion + 0.15m allowed drift
        + 0.05m observation margin. Empty observed space is not proof of
        clearance: the independent physics sweep MUST still pass.
        """
        if self.avoidance is None:
            return None
        points = self.observed_world[self.observed_world[:, 2] < plane - .12]
        if not len(points):
            return None
        self.stats['observed_envelope_checks'] += 1
        return clearance_gate.nearest_observation(points,start,target)[0]

    def _refuse_observed_column(self, vehicle, step, grids, states, positions):
        proof = dict(schema=clearance_gate.SCHEMA, stage=clearance_gate.STAGE, reason=clearance_gate.REASON,
                     threshold_m=self.stats['observed_clearance_m'], vehicle=vehicle, sample_at=step, columns={})
        for n,(points,labels,grid) in grids.items():
            support=points[40].tolist()
            xy=self.requested[n][:2] if step=='selection' else support[:2]
            target=[*xy, support[2]-self.body_offsets[n]]
            cloud=self.observed_world[self.observed_world[:,2] < support[2]-.12]
            distance,witness=clearance_gate.nearest_observation(cloud,positions[n],target)
            source=None
            if witness is not None:
                for sensor in grids:
                    indices=np.flatnonzero(np.all(self.avoidance.world_clouds[sensor]==witness,axis=1))
                    if len(indices):
                        source=dict(vehicle=sensor, index=int(indices[0]), timestamp_ns=self.observed_evidence[sensor]['lidar_timestamp_ns'])
                        break
            proof['columns'][n]=dict(state_stamp_ns=int(states[n].timestamp), position=list(positions[n]),
                support=support, sweep_target=target, survey_z=self.planes[n], label=labels[40],
                grid=grid, lidar=self.observed_evidence[n], world_return_count=len(self.avoidance.world_clouds[n]),
                points_above_support=len(cloud), witness=witness, witness_source=source, clearance_m=distance)
        # Runtime and runner both check the evidence; only this typed result is eligible.
        clearance_gate.validate_measurement(proof,self.requested)
        raise clearance_gate.FixedSlotClearanceError(proof)

    def _select(self, client, states, positions):
        self._refresh_observed(client, states, positions)
        choices = {}
        evidence = {}
        grids = {n:self.read_grid(client,n,states[n],positions[n]) for n in self.requested} if self.fixed_slots else {}
        for name in self.requested:
            points, labels, evidence[name] = grids[name] if self.fixed_slots else self.read_grid(client, name, states[name], positions[name])
            candidates = []
            diagnostic = {'vehicle_name':name, 'attempt':self.replans,
                          'requested_target_world_ned_m':self.requested[name],
                          'surveyed_ground_z_m':self.planes[name],
                          'maximum_ground_height_delta_m':.12, 'maximum_adjustment_m':self.stats['max_adjustment_m'],
                          'evidence':evidence[name], 'observed_evidence':self.observed_evidence, 'candidates':[]}
            self.stats['candidate_diagnostics'].append(diagnostic)
            for index,(point, label) in enumerate(zip(points, labels)):
                distance = math.dist(point[:2], self.requested[name][:2])
                height_delta = abs(point[2]-self.planes[name])
                reasons = []
                if label != 'landing_grid_v1:flat': reasons.append('physics_sweep_not_flat')
                if height_delta > .12: reasons.append('ground_height_mismatch')
                if distance > self.stats['max_adjustment_m']: reasons.append('outside_requested_radius')
                if self.fixed_slots and index!=40:reasons.append('not_original_vertical_column')
                # Do not substitute a short "clear" descent from an already
                # overlapping sphere or from below the surveyed support plane.
                if point[2]-positions[name][2] < 1.: reasons.append('insufficient_descent_clearance')
                xy=self.requested[name][:2] if self.fixed_slots else point[:2]
                target = [float(xy[0]), float(xy[1]), float(point[2]-self.body_offsets[name])]
                clearance = self._observed_clearance(positions[name], target, float(point[2])) if not reasons else None
                if clearance is not None and clearance < self.stats['observed_clearance_m']:
                    reasons.append('observed_approach_or_descent_envelope_blocked')
                diagnostic['candidates'].append({'world_ned_m':point.tolist(), 'physics_label':label,
                    'minimum_observed_envelope_clearance_m':clearance,
                    'ground_height_delta_m':float(height_delta), 'requested_xy_distance_m':distance,
                    'rejected_by':reasons})
                if reasons:
                    continue
                cost = math.dist(point[:2],self.requested[name][:2]) + .1*math.dist(point[:2],positions[name][:2])
                candidates.append((cost, target))
            choices[name] = [target for _, target in sorted(candidates, key=lambda item: item[0])]
            diagnostic['eligible_count']=len(choices[name])
            if not choices[name]:
                if self.fixed_slots and diagnostic['candidates'][40]['rejected_by']==['observed_approach_or_descent_envelope_blocked']:
                    self._refuse_observed_column(name,'selection',grids,states,positions)
                if self.fixed_slots:raise AvoidanceError(f'{name} 原槽位下方无已核准垂直通道，不改降其他位置')
                raise AvoidanceError(f'{name} 终点附近 4 m 内没有通过物理扫掠及下降包络检查的平坦落点；保持冻结，不强制下降')
        # Most constrained first, bounded backtracking instead of greedy choices
        # that reserve the only possible site of a later vehicle.
        order = sorted(choices, key=lambda n: len(choices[n]))
        selected, nodes = {}, 0
        def assign(index):
            nonlocal nodes
            if index == len(order):
                if self.centroid_constraint:
                    center=[sum(p[k] for p in selected.values())/len(selected) for k in (0,1)]
                    if math.dist(center,self.centroid_constraint['goal_xy'])>self.centroid_constraint['tolerance_m']:
                        return False
                return True
            name = order[index]
            for target in choices[name]:
                nodes += 1
                if nodes > 10000:
                    return False
                if any(segment_distance(positions[name], target, positions[other], site) < 2.
                       for other, site in selected.items()):
                    continue
                selected[name] = target
                if assign(index+1):
                    return True
                del selected[name]
            return False
        if not assign(0):
            raise AvoidanceError('附近落点不能同时满足机间距离/互不交叉的接近路径；冻结，不强制下降')
        self.targets = {n: selected[n] for n in self.requested}
        self.approach_starts = copy.deepcopy(positions)
        for name, target in self.targets.items():
            adjustment = math.dist(target[:2], self.requested[name][:2])
            self.stats['adjustments'].append({
                'vehicle_name': name, 'requested_target_world_ned_m': self.requested[name],
                'selected_target_world_ned_m': target, 'horizontal_adjustment_m': adjustment,
                'reason': '原落点未通过物理扫掠/下降包络/机间间隔检查，选择附近平坦地面' if adjustment > .3 else '原落点附近已通过物理扫掠',
                'evidence': evidence[name], 'attempt': self.replans,
            })
        self.stage = self.stats['stage'] = 'reposition'
        self.settled_since = None

    def update(self, client, states, positions, simulated, grounded=()):
        speeds = {n: math.sqrt(sum(getattr(s.kinematics_estimated.linear_velocity, k)**2
                                  for k in ('x_val','y_val','z_val'))) for n,s in states.items()}
        if self.stage == 'reposition':
            for n, target in self.targets.items():
                if (abs(positions[n][2]-self.altitudes[n]) > .15
                        or segment_distance(positions[n], positions[n], self.approach_starts[n], target) > .12):
                    raise AvoidanceError(f'{n} 偏离已验证的水平接近通道，冻结降落调整')
            stable = all(math.dist(positions[n][:2], self.targets[n][:2]) < .10
                         and abs(positions[n][2]-self.altitudes[n]) < .15 and speeds[n] < .10
                         for n in self.targets)
            if not stable:
                self.settled_since = None
            elif self.settled_since is None:
                self.settled_since = simulated
            elif simulated-self.settled_since >= .25:
                grids = {n: self.read_grid(client,n,states[n],positions[n]) for n in self.targets}
                self._refresh_observed(client, states, positions)
                center_clearance = {n: self._observed_clearance(positions[n],
                    [*g[0][40,:2], g[0][40,2]-self.body_offsets[n]], float(g[0][40,2]))
                    for n,g in grids.items()}
                self.stats['pre_descent_observed_clearance_m'] = center_clearance
                if not all(self._center_clear(n,*grids[n][:2]) and
                           (center_clearance[n] is None or center_clearance[n] >= self.stats['observed_clearance_m'])
                           for n in self.targets):
                    if self.fixed_slots:
                        if all(self._center_clear(n,*grids[n][:2]) for n in self.targets):
                            for name,distance in center_clearance.items():
                                if distance is not None and distance < self.stats['observed_clearance_m']:
                                    self._refuse_observed_column(name,'recheck',grids,states,positions)
                        raise AvoidanceError('原槽位着陆通道复测未通过，禁止备降')
                    self.replans += 1
                    if self.replans > 3:
                        raise AvoidanceError('调整后落点反复受阻，停止下降；请检查场景')
                    self._select(client, states, positions)
                else:
                    # Lock to the measured center, not to a neighboring grid ray.
                    for n, (points, _, _) in grids.items():
                        xy=self.requested[n][:2] if self.fixed_slots else points[40,:2].tolist()
                        self.targets[n] = [*xy, float(points[40,2]-self.body_offsets[n])]
                        self.verified_centers[n] = points[40,:2].copy()
                        self.planes[n] = float(points[40,2])
                    self.stage = self.stats['stage'] = 'descending'
                    self.stats['verified_targets_world_ned_m'] = copy.deepcopy(self.targets)
        if self.stage == 'descending':
            for n in self.targets:
                if n in grounded:
                    continue
                if math.dist(positions[n][:2], self.targets[n][:2]) > .15:
                    raise AvoidanceError(f'{n} 离开已验证降落通道，冻结下降')
                # A swept sphere overlaps the FLOOR near touchdown. The full
                # column was verified from above; retain the 0.15 m XY margin
                # and existing fresh-ground-contact/disarm tests, not a new floor.
                if self.planes[n]-positions[n][2] > 1.:
                    points, labels, _ = self.read_grid(client,n,states[n],positions[n])
                    if not self._center_clear(n, points, labels):
                        raise AvoidanceError(f'{n} 已验证降落通道出现新障碍，冻结下降')
                    self.verified_centers[n] = points[40,:2].copy()
                elif math.dist(positions[n][:2], self.verified_centers[n]) > .12:
                    raise AvoidanceError(f'{n} 接地前偏离最后验证的落点，冻结下降')
        return {n: [*p[:2], self.altitudes[n] if self.stage == 'reposition' else p[2]]
                for n,p in self.targets.items()}

    def _center_clear(self, name, points, labels):
        return (labels[40] == 'landing_grid_v1:flat' and abs(points[40,2]-self.planes[name]) <= .12
                and math.dist(points[40,:2], self.requested[name][:2]) <= self.stats['max_adjustment_m'])
