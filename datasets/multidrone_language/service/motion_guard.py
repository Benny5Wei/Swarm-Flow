"""Versioned local UE swept-body sensing; missing capability fails before arming.

Sweeps start at the REAL actor, not an arbitrary route point. Both simple and
complex collision geometry participate. Configured peers cannot occlude geometry;
the controller checks their relative actual and commanded motion separately.
"""
import itertools
import math
import numpy as np
from avoidance import AvoidanceError


class MotionGuard:
    def __init__(self):
        self.ready=set()
        self.require_preflight=True
        self.last_scan=-math.inf
        self.stats={'version':1,'body_radius_m':1.,'max_range_m':12.,
                    'reads':0,'geometry_hits':0,'peer_hits':0,'coordinated_holds':0}

    def read(self, client, name, offsets):
        offsets=np.asarray(offsets,dtype=float)
        if offsets.ndim!=2 or offsets.shape[1]!=3 or not 1<=len(offsets)<=32 or not np.isfinite(offsets).all() or np.max(np.linalg.norm(offsets,axis=1))>12.:
            raise AvoidanceError('物理扫掠请求超出有界范围')
        try:
            wire=[dict(zip(('x_val','y_val','z_val'),map(float,p))) for p in offsets]
            result=np.asarray(client.client.call('simSweepVehicleMotionV1',wire,name),dtype=float)
            if result.shape!=(len(offsets),13) or not np.isfinite(result).all():
                raise ValueError('物理扫掠返回缺失或格式无效')
            if (not np.all(result[:,0]==1) or not np.isin(result[:,1],[0,1,2]).all()
                    or not np.isin(result[:,9],[0,1]).all()
                    or np.any(result[:,8]<0) or np.any(result[:,8]>1)):
                raise ValueError('物理扫掠版本或状态无效')
            self.stats['reads']+=1
            self.stats['geometry_hits']+=int(np.sum(result[:,1]==1))
            self.stats['peer_hits']+=int(np.sum(result[:,1]==2))
            return result
        except Exception as exc:
            raise AvoidanceError(f'{name} 三维绕障物理扫掠不可用，禁止无保护飞行：{exc}') from exc

    def preflight(self, client, name):
        # Ground overlaps are expected here. This is a capability/schema check,
        # not permission to ignore airborne overlaps or ground contact later.
        self.read(client,name,[[0.,0.,0.]])
        self.ready.add(name)

    def remember(self, rows, name, states, positions, navigator):
        v=states[name].kinematics_estimated.position
        origin=np.asarray(positions[name])-np.array([v.x_val,v.y_val,v.z_val])
        for row in rows:
            if np.linalg.norm(row[10:13]-np.array([v.x_val,v.y_val,v.z_val])) > .25:
                raise AvoidanceError(f'{name} 实际机体与物理估计偏差超过0.25米，不能按失真位置继续绕障')
            if row[1]!=1:  # Do not turn a moving peer into a persistent building.
                continue
            point=row[2:5]+origin
            navigator.remember_obstacles([point])

    def scan(self, client, states, positions, navigator, stamp):
        if self.require_preflight and not set(positions).issubset(self.ready):
            raise AvoidanceError('三维绕障物理扫掠未完成解锁前预检')
        # Keep mapping while following a route. Sparse LiDAR and a 1 m
        # forward sweep alone do not certify the wider 1.45 m planner
        # envelope at a side wall, especially during altitude transitions.
        if not navigator.enabled or stamp-self.last_scan<.5:
            return
        self.last_scan=stamp
        self.stats['local_environment_scans']=self.stats.get('local_environment_scans',0)+1
        directions=np.array([p for p in itertools.product((-1.,0.,1.),repeat=3) if any(p)])
        offsets=directions/np.linalg.norm(directions,axis=1)[:,None]*10.
        for name in positions:
            rows=self.read(client,name,offsets)
            self.remember(rows,name,states,positions,navigator)

    def check(self, client, states, positions, commands, navigator, info):
        if self.require_preflight and not set(positions).issubset(self.ready):
            raise AvoidanceError('三维绕障物理扫掠未完成解锁前预检')
        if not navigator.enabled:
            return False
        blocked=False
        for i,name in enumerate(navigator.names):
            v=states[name].kinematics_estimated.linear_velocity
            velocity=np.array([v.x_val,v.y_val,v.z_val])
            command=np.asarray(commands[name])
            offsets=[velocity*(.7+np.linalg.norm(velocity)/2),
                     command*(1.2+np.linalg.norm(command)/2)]
            if navigator.path is not None:
                endpoint=np.asarray(info['control_targets_world_ned_m'][name]) if 'control_targets_world_ned_m' in info else navigator.path[navigator.index]+navigator.slots[i]
                offsets.append(endpoint-positions[name])
            rows=self.read(client,name,offsets)
            self.remember(rows,name,states,positions,navigator)
            # Kind 2 certifies no static geometry on this entire swept segment,
            # including behind the peer. A full waypoint sweep incorrectly
            # assumes peers stay stationary; synchronized turns would deadlock.
            # apply() MUST still coordinate relative actual/candidate motion
            # after this check and before sending any velocity to the simulator.
            blocked=blocked or bool(np.any(rows[:,1]==1))
        if blocked:
            self.stats['coordinated_holds']+=1
            navigator.request_replan()
        return blocked
