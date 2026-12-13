"""Normal collector formation navigation with explicit, auditable backends.

Default: adapted upstream A* plus shared formation-space routes.
Opt-in swarmformation-polynomial-v1: upstream MinJerk/MINCO, L-BFGS and
SwarmGraph adapted for labelled tangent tracking, with independent whole-fleet
acceptance and the same live safety guards. Neither backend is a ROS demo
replay or a global-map oracle. Failed polynomial planning never silently
falls back to the default backend.
"""
import ctypes
from collections import deque
import hashlib
import json
import math
from volume_navigation import VolumeGrid, search_volume, MAX_CLIMB_M, GridCapacityError
from pathlib import Path

import numpy as np

from avoidance import AvoidanceError
from obstacle_map import SpatialObstacleMap
from flight_corridor import FlightCorridor
from approach_course import course, final_course, error as course_error, suffix_matches, MEASURED_TOLERANCE_DEG, PLAN_TOLERANCE_DEG
from formation_motion import FormationMotion, heading as motion_heading, MAP_CLEARANCE_M, ROUTE_OBJECTIVE
from navigation_progress import RepeatedRouteGuard

NATIVE = Path(__file__).resolve().parents[3] / 'swarmcv/expert/swarm_formation/native_collection'
STEP = .5
# Long city-block detours measured >240 s while still making safe progress.
# Keep a finite phase cap below the unchanged 600 s task / 7200 s wall caps.
MAX_ROUTE_PHASE_S = 360.
# Retain fine measured geometry for a whole bounded mission. A fresh City
# exploration exceeded 250k cells; spatial tiles now keep route checks local
# instead of scanning/copying every retained point. One million cells is still
# a hard capacity, with atomic rejection and no distance-based eviction.
MAP_STEP_M = .25
MAX_MAP_VOXELS = 1000000


class NativeSearch:
    def __init__(self):
        self.last_start_connector = None
        self.last_goal_connector = None
        try:
            manifest = json.loads((NATIVE/'build/build-manifest.json').read_text())
            for name, digest in manifest['files'].items():
                if hashlib.sha256((NATIVE/name).read_bytes()).hexdigest() != digest:
                    raise ValueError('路径规划源码与已编译插件不一致，请重新运行 native_collection/build.sh')
            binary = NATIVE/'build/libswarmformation_collection.so'
            if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest['binary_sha256']:
                raise ValueError('路径规划二进制校验失败')
            self.lib = ctypes.CDLL(str(binary))
            if self.lib.swarmformation_native_abi() != 3:
                raise ValueError('不兼容的路径规划 ABI')
            self.lib.swarmformation_astar.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
                ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
            self.lib.swarmformation_astar.restype = ctypes.c_int
            self.lib.swarmformation_astar3d.argtypes = [ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                *([ctypes.POINTER(ctypes.c_double)]*4), ctypes.c_int]
            self.lib.swarmformation_astar3d.restype = ctypes.c_int

            self.digest = manifest['binary_sha256']
        except Exception as exc:
            raise AvoidanceError(f'SwarmFormation 路径规划不可用（解锁前停止）：{exc}') from exc

    def search(self, grid, start, goal):
        self.last_start_connector = None
        if not grid.clear(goal, goal):
            return None  # Never relocate a mission goal, even by one voxel.
        if grid.clear(start, start):
            return self._search(grid, start, goal)
        # A conservative raster cell can be occupied while the EXACT stopped
        # formation has ample clearance. Connect it to a nearby free cell by an
        # explicitly verified flown segment, not by clearing cells or teleporting.
        ij = grid.index(start[:2])
        if (not ((ij > 0) & (ij < np.asarray(grid.cells.shape)-1)).all()
                or not len(grid.obstacles_xy) or not grid.geometric_clear(start, start)):
            return None
        candidates = []
        for dx in range(-4,5):
            for dy in range(-4,5):
                candidate = grid.center + (ij+[dx,dy]-np.asarray(grid.cells.shape)//2)*grid.step
                distance = math.dist(candidate, start[:2])
                if (0 < distance <= 2. and grid.clear(candidate, candidate)
                        and grid.geometric_clear(start, candidate)):
                    candidates.append((distance, math.dist(candidate,goal[:2]), candidate))
        for _,_,candidate in sorted(candidates,key=lambda item:item[:2])[:8]:
            path = self._search(grid, candidate, goal)
            if path is not None:
                self.last_start_connector = [list(start[:2]), candidate.tolist()]
                return np.vstack((np.asarray(start)[:2], path))
        return None

    def _search(self, grid, start, goal):
        output = np.empty((4096, 2), dtype=np.float64)
        cells = np.ascontiguousarray(grid.cells, dtype=np.uint8)
        count = self.lib.swarmformation_astar(cells.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            *cells.shape, grid.step, *start[:2], *goal[:2], *grid.center,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(output))
        if count < 0:
            raise AvoidanceError(f'SwarmFormation 原生路径搜索失败（状态 {count}）')
        if not count:
            return None
        # Upstream searches voxel centres; never silently move exact endpoints.
        path = np.vstack((np.asarray(start)[:2], output[:count], np.asarray(goal)[:2]))
        if not all(grid.clear(a, b) for a, b in zip(path, path[1:])):
            return None
        return path


class FormationGrid:
    def __init__(self, points, start, goal, slots, altitude, margin=18., radius=1.35):
        midpoint = (np.asarray(start)[:2]+np.asarray(goal)[:2])/2
        self.radius = radius
        # Keep both EXACT endpoints and the requested search margin. Never
        # silently crop a long mission into the 401-cell native grid. A 1 m
        # grid is a bounded fallback, with its own larger rounding envelope
        # and continuous clearance checks; observed points stay at 0.25 m.
        for step in (STEP, 1.):
            self.step = step
            self.center = np.floor(midpoint/step+.5)*step
            half = np.maximum(np.abs(np.asarray(start)[:2]-self.center),
                              np.abs(np.asarray(goal)[:2]-self.center))+margin
            shape = np.ceil(half/step).astype(int)*2+5
            if np.max(shape) <= 401:
                break
        else:
            raise GridCapacityError('平面绕障地图超过有界容量；未裁掉原终点或缩小安全间距')
        self.cells = np.zeros(tuple(shape), dtype=np.uint8)
        self.cells[[0,-1],:] = 1
        self.cells[:,[0,-1]] = 1
        # Configuration space: union of obstacle clouds shifted by EVERY slot.
        # No hard-coded 3/7-agent preset and no centroid-only collision check.
        occupied = []
        geometry = []
        points = np.asarray(points, dtype=float).reshape(-1,3)
        for slot in slots:
            relevant = points[np.abs(points[:,2]-(altitude+slot[2])) <= radius]
            if len(relevant):
                xy = relevant[:,:2]-slot[:2]
                geometry.append(xy)
                occupied.append(self.index(xy))
        self.obstacles_xy = np.concatenate(geometry) if geometry else np.empty((0,2))
        if occupied:
            indices = np.unique(np.concatenate(occupied), axis=0)
            # Include voxel half diagonal in the body/tracking safety envelope.
            inflate = radius+self.step/math.sqrt(2)
            r = math.ceil(inflate/self.step)
            for dx in range(-r,r+1):
                for dy in range(-r,r+1):
                    if math.hypot(dx,dy)*self.step > inflate:
                        continue
                    ij = indices+[dx,dy]
                    valid = ((ij>=0)&(ij<shape)).all(axis=1)
                    self.cells[ij[valid,0],ij[valid,1]] = 1

    def geometric_clear(self, start, end):
        # Continuous segment clearance for the exceptional start connector only.
        # The 1.35 m formation envelope is unchanged, with 0.10 m extra margin.
        a,b = np.asarray(start)[:2],np.asarray(end)[:2]
        delta = b-a
        pad = self.radius+.1
        points = self.obstacles_xy
        points = points[((points >= np.minimum(a,b)-pad)
                         & (points <= np.maximum(a,b)+pad)).all(axis=1)]
        t = np.clip(np.sum((points-a)*delta,axis=1)/max(float(delta@delta),1e-12),0,1)
        return bool(np.all(np.linalg.norm(points-a-t[:,None]*delta,axis=1) >= pad))

    def index(self, points):
        return np.floor((np.asarray(points)-self.center)/self.step+.5).astype(int)+np.array(self.cells.shape)//2

    def clear(self, start, end):
        count = max(2, math.ceil(math.dist(start[:2],end[:2])/.1)+1)
        indices = self.index(np.linspace(start[:2],end[:2],count))
        if not ((indices>=0)&(indices<self.cells.shape)).all():
            return False
        return (not self.cells[indices[:,0],indices[:,1]].any()
                and (self.step == STEP or self.geometric_clear(start, end)))

    def no_route_diagnostic(self, start, goal):
        """Explain failure in the measured horizontal map, never infer 3D impossibility."""
        if not self.clear(goal, goal):
            return {'reason': 'goal_occupied_in_configuration_grid'}
        if not self.clear(start, start):
            return {'reason': 'no_verified_start_connector'}
        seed = tuple(self.index(goal[:2]))
        visited = np.zeros(self.cells.shape, dtype=bool)
        visited[seed] = True
        queue = deque([seed])
        touches_boundary = False
        count = 0
        # Four-neighbour connectivity is equivalent to eight-neighbour
        # connectivity with forbidden diagonal corner-cutting.
        while queue:
            x,y = queue.popleft()
            count += 1
            if x in (1,self.cells.shape[0]-2) or y in (1,self.cells.shape[1]-2):
                touches_boundary = True
            for nx,ny in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if (0 < nx < self.cells.shape[0]-1 and 0 < ny < self.cells.shape[1]-1
                        and not self.cells[nx,ny] and not visited[nx,ny]):
                    visited[nx,ny] = True
                    queue.append((nx,ny))
        connected = bool(visited[tuple(self.index(start[:2]))])
        enclosed = not touches_boundary and not connected
        return {'reason': 'goal_region_disconnected_at_requested_altitude' if enclosed
                        else 'no_route_within_bounded_observed_map',
                'goal_component_cells': count,
                'goal_component_touches_map_edge': touches_boundary,
                'start_in_goal_component': connected,
                'scope': 'measured horizontal formation-space map; not all 3D routes'}

    def simplify(self, path):
        result = [path[0]]
        i = 0
        while i < len(path)-1:
            chosen = i+1
            for j in range(i+1, len(path)):
                if math.dist(path[i],path[j]) > 6.:
                    break
                if self.clear(path[i],path[j]):
                    chosen = j
            result.append(path[chosen])
            i = chosen
        return np.asarray(result)


class SwarmNavigation:
    # Existing per-body translation/waypoint acceptance envelope. Reuse it for
    # measured final-level feedback; do not enlarge the planner's clearance.
    TRANSLATION_TRACKING_TOLERANCE_M = .22

    def __init__(self):
        self.native = NativeSearch()
        self.trajectory_backend = None
        self.polynomial = None
        self.motion_policy = None
        self.smooth_landmark_descent = False
        self.approach_phase = self.selected_course = self.approach_entry = None
        self.final_approach_no_descent_radius_m = 0.
        self.motion = None
        self.planned_motion = None
        self.route_start_scale = 1.
        self.adjustment_stage = None
        self.adjustment_center = None
        self.aligned_leg_key = None
        self.flight_corridor = FlightCorridor()
        self.progress_guard = RepeatedRouteGuard()
        # Enabled only after the versioned real-physics guard preflight succeeds.
        self.allow_ascent = False
        self.phase = object()
        self.enabled = False
        self.memory = {}
        self.last_observed = -math.inf
        self.last_checked = -math.inf
        self.path = None
        self.index = 0
        self.mode = 'inactive'
        self.wait_since = None
        self.phase_budget_s = 100.
        self.last_plan = -math.inf
        self.events = []
        self.stats = {'engine': 'Swarm-Formation native AStar + shared formation-space routing',
                      'upstream_revision': '967a4bdfae949e994691f8ffc87dbb0147cbebb7',
                      'binary_sha256': self.native.digest, 'replans': 0, 'routes': [],
                      'map_resolution_m': MAP_STEP_M, 'map_capacity_voxels': MAX_MAP_VOXELS,
                      'map_eviction': 'never', 'map_query': 'persistent_spatial_tiles',
                      'mapped_voxels': 0, 'fly_through_waypoints': 0, 'coordinated_holds': 0, 'active': False,
                      'activated_phases': [], 'completed_phases': [], 'mode': 'inactive', 'phase_budgets_s': {}}

    def configure_motion_frame(self, plan):
        policy = plan.get('instruction_resolution', {}).get('formation_motion_policy')
        route_contract = plan.get('instruction_resolution', {}).get('navigation_path_contract', {})
        self.final_approach_no_descent_radius_m = float(route_contract.get('final_approach_no_descent_radius_m', 0.))
        if not math.isfinite(self.final_approach_no_descent_radius_m) or not 0 <= self.final_approach_no_descent_radius_m <= 10:
            raise AvoidanceError('地标最终接近约束无效')
        if self.final_approach_no_descent_radius_m:
            self.stats['final_approach_no_descent_radius_m'] = self.final_approach_no_descent_radius_m
        resolution = plan.get('instruction_resolution', {})
        self.selected_course = resolution.get('selected_approach_heading_degrees')
        self.smooth_landmark_descent = (self.selected_course is not None or resolution.get('source')=='frozen_manual_scene_selection')
        self.approach_phase = None
        if self.selected_course is not None:
            indices = resolution.get('outbound_phase_indices') or []
            if (not indices or not policy or indices[-1] not in policy['phase_indices'] or
                    type(self.selected_course) not in (float,int) or not -180<=self.selected_course<=180):
                raise AvoidanceError('所选接近朝向缺少有效的最终编队平移阶段')
            self.approach_phase = indices[-1]
        if policy:
            if policy.get('schema') != 'safe-route-tangent-formation-v1':
                raise AvoidanceError('Unknown formation motion policy')
            self.motion_policy = dict(policy)
            self.stats['formation_motion_policy'] = dict(policy)
            backend = policy.get('trajectory_backend')
            if backend:
                from full_trajectory import BACKEND, load_library
                if backend != BACKEND:
                    raise AvoidanceError('Unknown full trajectory backend')
                load_library()  # Fail before arming if source/build is inconsistent.
                self.trajectory_backend = backend
                self.stats['engine'] = 'Swarm-Formation adapted MINCO/LBFGS/SwarmGraph + live safety guards'

    @property
    def required_course(self):
        return self.selected_course if self.phase == self.approach_phase else None

    @property
    def body_heading_degrees(self):
        return self.motion.heading if self.motion is not None else None

    def effective_targets(self, phase, kind, targets):
        if self.motion is None or (phase != self.phase and kind != 'hover'):
            return targets
        if set(targets) != set(self.names) or kind == 'land':
            return targets
        center = np.mean([targets[n] for n in self.names], axis=0)
        nominal = self.motion.nominal_slots_at(self.motion.heading)
        result = {n:(center+nominal[i]).tolist() for i,n in enumerate(self.names)}
        from formation_motion import validate_rotated_targets
        return validate_rotated_targets(targets, result)

    @property
    def memory(self):
        return self._memory

    @memory.setter
    def memory(self, values):
        self._memory = SpatialObstacleMap(values)

    def remember_obstacles(self, points):
        """LiDAR and sweeps share a bounded, non-evicting observation map.

        Keep a measured point (not a coarse voxel centre) so narrow, verified
        start/goal connectors are not lost to an enlarged approximation. The
        physical sweep and local sensor checks still guard every commanded leg.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise AvoidanceError('障碍地图包含无效坐标，不能继续规划')
        keys = np.floor(points/MAP_STEP_M+.5).astype(np.int64)
        additions = {tuple(k): tuple(p) for k,p in zip(keys, points) if tuple(k) not in self.memory}
        if len(self.memory)+len(additions) > MAX_MAP_VOXELS:
            raise AvoidanceError('全程绕障地图超过有界容量；保留已有障碍，不遗忘建筑或缩小安全间距')
        self.memory.update(additions)
        self.stats['mapped_voxels'] = len(self.memory)

    def observe(self, points_by_name, positions, stamp):
        if stamp-self.last_observed < .1:
            return
        self.last_observed = stamp
        for name, points in points_by_name.items():
            world = np.asarray(points, dtype=float).reshape(-1, 3)+positions[name]
            # read_points removes exact known peer actor labels. Never erase
            # unlabelled building geometry merely because a peer is nearby.
            self.remember_obstacles(world)

    def request_replan(self):
        if self.enabled:
            self.polynomial = None
            self.mode = self.stats['mode'] = 'braking'
            self.path = None
            self.planned_motion = None
            self.adjustment_stage = None
            # Keep the no-route wait budget across repeated safety holds.

    def complete_phase(self, phase, positions):
        if phase != self.phase or not self.enabled:
            return
        if self.motion is not None and (abs(self.motion.scale-1.) > 1e-10 or self.adjustment_stage is not None):
            raise AvoidanceError('受限编队微调尚未恢复原编队，不能完成该阶段')
        errors = {n:float(np.linalg.norm(np.asarray(positions[n])-(self.goal+self.slots[i])))
                  for i,n in enumerate(self.names)}
        if max(errors.values()) > .25:
            raise AvoidanceError('绕行尚未到达原任务终点，不能完成该阶段')
        if self.required_course is not None:
            center = np.mean([positions[n] for n in self.names],axis=0)
            actual = course(self.approach_entry,center) if self.approach_entry is not None else None
            frame = self.motion.observation([positions[n] for n in self.names], np.zeros_like(self.slots),
                                            [self.motion.heading]*len(self.names))['measured_frame_heading_degrees']
            passed = (actual is not None and course_error(actual,self.required_course)<=MEASURED_TOLERANCE_DEG
                      and course_error(frame,self.required_course)<=MEASURED_TOLERANCE_DEG)
            self.stats['terminal_approach_course'] = {'selected_degrees': self.required_course,
                'measured_centroid_course_degrees':actual,'measured_formation_heading_degrees':frame,
                'tolerance_degrees':MEASURED_TOLERANCE_DEG,'pass':passed}
            if not passed: raise AvoidanceError('实测编队中心进场方向或终点队形与所选朝向不符，禁止完成')
        if phase not in self.stats['completed_phases']:
            self.stats['completed_phases'].append(phase)
        self.stats['last_goal_errors_m'] = errors
        self.flight_corridor.finish(positions)
        self.mode = self.stats['mode'] = 'goal_reached'

    def _grid(self, positions, margin=18.):
        center = np.mean([positions[n] for n in self.names],axis=0)
        return FormationGrid(list(self.memory.values()), center, self.goal, self.slots,
                             self.goal[2], margin=margin, radius=MAP_CLEARANCE_M)

    def _plan(self, positions, stamp):
        """Prefer nominal routes, then bounded shapes using the SAME planner."""
        if self.trajectory_backend:
            from full_navigation import plan_full
            return plan_full(self, positions, stamp)
        self.path = None
        self.last_plan = stamp
        live = self.motion
        if live is None:
            return self._plan_for_motion(positions,stamp)
        policy = (self.motion_policy or {}).get('bounded_adjustment')
        live.configure_adjustment(policy)
        self.route_start_scale = live.scale
        center = np.mean([positions[n] for n in self.names],axis=0)
        factors = [1., *live.candidate_scales()]
        attempts = []
        capacity_failures = []
        last_capacity_error = None
        self.planned_motion = None
        self.adjustment_stage = None
        try:
            for factor in factors:
                candidate = live.clone(scale=factor)
                candidate.planning_start_scale = live.scale
                self.motion, self.slots = candidate, candidate.slots
                if not candidate.transition_clear(center,candidate.heading,live.scale,factor,self._planning_route_clear):
                    attempts.append({'scale':factor,'result':'start_transition_blocked'})
                    continue
                try:
                    self._plan_for_motion(positions,stamp,search_only=bool(policy))
                except GridCapacityError as exc:
                    # A smaller legal shape may have a verified direct route
                    # even when a larger shape exhausts its search capacity.
                    last_capacity_error = exc
                    capacity_failures.append({'scale':factor,'reason':str(exc)})
                    attempts.append({'scale':factor,'result':'search_capacity_exhausted'})
                    continue
                attempts.append({'scale':factor,'result':'verified' if self.path is not None else 'unverified'})
                if self.path is not None:
                    self.planned_motion = candidate
                    self.adjustment_center = center.copy()
                    self.adjustment_stage = ('adjusting_formation' if abs(factor-live.scale) > 1e-10 else None)
                    if (abs(factor-1.) > 1e-10 or abs(live.scale-1.) > 1e-10) and self.flight_corridor.current is not None:
                        # A centroid-only rigid trace cannot replay shape changes.
                        self.flight_corridor.current['valid'] = False
                    self.aligned_leg_key = None
                    self.stats['bounded_adjustment_search'] = attempts
                    if capacity_failures:
                        self.stats['bounded_adjustment_capacity_rejections'] = capacity_failures
                    return
            if capacity_failures:
                self.stats['bounded_adjustment_capacity_rejections'] = capacity_failures
                self.stats['bounded_adjustment_search'] = attempts
                if not policy or all(item['result'] != 'unverified' for item in attempts):
                    raise last_capacity_error
            if policy:
                self.mode = self.stats['mode'] = 'waiting_for_route'
                self.stats['bounded_adjustment_search'] = attempts
                self.stats.setdefault('last_no_route',{}).update(
                    formation_scale_candidates=factors, global_impossibility_proven=False,
                    reason='no_verified_route_within_bounded_shape_search')
                if self.wait_since is None:
                    self.wait_since = stamp
                elif stamp-self.wait_since > 5.:
                    raise AvoidanceError('已搜索原编队及受限压缩绕行，当前预算内仍未验证安全路线；'
                                         '这不代表全局不可达，未修改原终点或安全间距')
        finally:
            self.motion, self.slots = live, live.slots

    def _grid_to_selected_approach(self, center, angle):
        """Search to a staging point, never shortcut across the fixed final leg."""
        from full_navigation import route_seeds
        radians = math.radians(angle)
        unit = np.array([math.cos(radians),math.sin(radians),0.])
        slots = self.motion.slots_at(angle)
        clear = self._planning_route_clear
        if not self.motion.transition_clear(self.goal,angle,self.motion.scale,1.,clear):
            return None
        for length in (1.5, 3., 6., 9.):
            stage = self.goal-length*unit
            if not clear(stage,self.goal,slots=slots):
                continue
            for source, seed in route_seeds(self,center,stage,self.goal):
                if source != 'centroid_astar_initializer_only':
                    continue
                prefix = self.motion.optimize_route(seed[:-1],clear)
                for path in ([np.vstack((prefix,self.goal)),seed] if prefix is not None else [seed]):
                    route = self.motion.subdivide(path)
                    if suffix_matches(route,angle) and self.motion.trajectory_clear(route,clear,start_scale=self.route_start_scale):
                        return route
        return None

    def _plan_for_motion(self, positions, stamp, search_only=False):
        center = np.mean([positions[n] for n in self.names],axis=0)
        self.last_plan = stamp
        if not hasattr(self, 'phase_floor_z'):
            self.phase_start_z = float(center[2])
            self.phase_floor_z = float(max(center[2], self.goal[2])+.4)
        if self.motion is None and self._try_reverse_corridor(center, stamp):
            return
        selected = None
        capacity_rejections = []
        grid = None
        last_grid_margin = None
        last_volume_grid = None
        tangent_fallback_checked = False
        tangent_fallback_route = None
        # Check the exact, rotating full-fleet segment BEFORE voxel/grid search.
        # A grid-capacity failure or an off-grid connector must not invent a
        # detour when this unchanged-envelope segment is already safe.
        direct = np.asarray([center, self.goal])
        required = self.required_course
        direct_safe = self.motion is not None and suffix_matches(direct,required) and self.motion.trajectory_clear(
            direct, self._planning_route_clear, start_scale=self.route_start_scale)
        approach_source = 'bounded_approach'
        if required is not None and not direct_safe:
            tangent_fallback_route = self.motion.bounded_approach(center,self.goal,self._planning_route_clear,
                MAX_CLIMB_M if self.allow_ascent else 0.,required_heading=required, smooth_descent=self.smooth_landmark_descent)
            tangent_fallback_checked = True
            if tangent_fallback_route is None:
                tangent_fallback_route = self._grid_to_selected_approach(center,required)
                approach_source = 'grid_to_selected_approach'
            if tangent_fallback_route is None and self.smooth_landmark_descent:
                tangent_fallback_route = self.motion.glide_detour(center,self.goal,required,self._planning_route_clear)
                approach_source = 'full_fleet_glide_detour'
            if tangent_fallback_route is None:
                self.mode = self.stats['mode'] = 'waiting_for_route'
                self.stats['last_no_route'] = {'reason':'selected_approach_course_unverified',
                    'selected_degrees':required,'global_impossibility_proven':False}
                if not search_only:
                    if self.wait_since is None: self.wait_since = stamp
                    elif stamp-self.wait_since > 5.:
                        raise AvoidanceError('未验证所选朝向的安全进场路线；未替换终点或朝向')
                return
        for margin in ((None,) if direct_safe or tangent_fallback_route is not None else (18., 35., 60.)):
            planar = volume = None
            if direct_safe:
                selected = self.motion.subdivide(direct)
                start_connector = goal_connector = None
                route_space = 'motion_direct'
            elif tangent_fallback_route is not None:
                selected = tangent_fallback_route
                start_connector = goal_connector = None
                route_space = 'selected_approach_heading'
            else:
                try:
                    grid = self._grid(positions,margin)
                    last_grid_margin = margin
                except GridCapacityError as exc:
                    capacity_rejections.append({'space':'planar','margin_m':margin,'reason':str(exc)})
                    continue
                planar = None
                if abs(center[2]-self.goal[2]) < .05:
                    raw = self.native.search(grid,center,self.goal)
                    if raw is not None:
                        xy = grid.simplify(raw)
                        planar = np.column_stack((xy,np.full(len(xy),self.goal[2])))
                        planar[0] = center
                planar_connector = self.native.last_start_connector
                length = lambda p: sum(float(np.linalg.norm(b-a)) for a,b in zip(p,p[1:]))
                volume = None
                if self.allow_ascent and (planar is None or
                        length(planar)>math.dist(center,self.goal)*1.2+6.):
                    try:
                        volume_grid = VolumeGrid(list(self.memory.values()),center,self.goal,self.slots,margin=margin,radius=MAP_CLEARANCE_M,
                                                 floor_z=self.phase_floor_z)
                    except GridCapacityError as exc:
                        # An optional 3-D candidate cannot invalidate an already
                        # verified planar detour. Continue other bounded domains.
                        capacity_rejections.append({'space':'volume','margin_m':margin,'reason':str(exc)})
                    else:
                        last_volume_grid = volume_grid
                        volume = search_volume(self.native,volume_grid,center,self.goal,exact_direct=True)
                if volume is not None and (planar is None or length(volume)+2 < length(planar)):
                    selected = volume
                    start_connector = self.native.last_start_connector
                    goal_connector = self.native.last_goal_connector
                    route_space = ('3d_continuous_climb' if self.phase_start_z-self.goal[2] >= .05
                                   else '3d_temporary_ascent')
                elif planar is not None:
                    selected = planar
                    start_connector = None if planar_connector is None else [[*p[:2],self.goal[2]] for p in planar_connector]
                    goal_connector = None
                    route_space = 'original_altitude'
            tangent_fallback = tangent_fallback_route is not None
            optimization = None
            if self.motion is not None and required is None:
                sources = [p for p in (planar, volume) if p is not None]
                if not sources:
                    sources = [np.asarray([center, self.goal]) if selected is None else selected]
                candidates = [(source, self.motion.optimize_route(source, self._planning_route_clear)) for source in sources]
                candidates = [(source, route) for source, route in candidates if route is not None and suffix_matches(route,required)]
                source, optimized = (min(candidates, key=lambda pair: self.motion.route_rank(pair[1]))
                                     if candidates else (sources[0], None))
                if optimized is not None:
                    optimization = {
                        'original_waypoints':len(source), 'optimized_waypoints':len(optimized),
                        'original_cost_s':self.motion.route_cost(source),
                        'optimized_cost_s':self.motion.route_cost(optimized),
                        'direct_distance_m':float(np.linalg.norm(self.goal-center)),
                        'global_optimality_claimed':False}
                    selected = optimized
                    start_connector = goal_connector = None
                    route_space = '3d_motion_optimized' if self.allow_ascent else 'motion_optimized'
            if self.motion is not None and (selected is None or not suffix_matches(selected,required) or
                    not self.motion.trajectory_clear(selected, self._planning_route_clear,
                                                     start_scale=self.route_start_scale)):
                self.stats['motion_frame_route_rejections'] = self.stats.get('motion_frame_route_rejections', 0)+1
                if not tangent_fallback_checked:
                    tangent_fallback_route = self.motion.bounded_approach(center, self.goal, self._planning_route_clear,
                        MAX_CLIMB_M if self.allow_ascent else 0.,smooth_descent=self.smooth_landmark_descent)
                    tangent_fallback_checked = True
                selected = tangent_fallback_route
                if selected is not None:
                    tangent_fallback = True
                    start_connector = goal_connector = None
                    route_space = '3d_motion_frame_approach' if self.allow_ascent else 'motion_frame_approach'
            if selected is None or not suffix_matches(selected,required):
                continue
            if self.motion is not None and not self.motion.trajectory_clear(
                    selected,self._planning_route_clear,start_scale=self.route_start_scale):
                selected = None
                continue
            if self.motion is not None:
                optimization = dict(optimization or {},
                    policy='travel_time_full_fleet_shortcuts_v3',
                    objective=ROUTE_OBJECTIVE,
                    fallback_shortcuts_checked=bool(tangent_fallback),
                    full_rotating_fleet_clearance_m=MAP_CLEARANCE_M,
                    direct_segment_safe=bool(direct_safe),
                    direct_distance_m=float(np.linalg.norm(self.goal-center)),
                    selected_length_m=self.motion.route_rank(selected)[1],
                    optimized_cost_s=self.motion.route_cost(selected),
                    global_optimality_claimed=False)
            if required is not None:
                optimization.update(selected_approach_heading_degrees=required,
                    planned_final_leg_degrees=final_course(selected))
            self._check_repeated_route(selected, stamp)
            self.path = selected
            self.index = 1 if len(self.path)>1 else 0
            self.mode = 'following'
            self.wait_since = None
            self.stats['replans'] += 1
            length = sum(float(np.linalg.norm(b-a)) for a,b in zip(self.path,self.path[1:]))
            # Real detours take longer than the original straight segment.
            # Budget follows measured elapsed time + remaining route cost,
            # with an absolute cap; never turn an incomplete task into a pass.
            self.phase_budget_s = min(MAX_ROUTE_PHASE_S, max(self.phase_budget_s,
                stamp-self.phase_started + length + 4*len(self.path) + 15 +
                (self._turn_budget(self.path)+self.motion.adjustment_seconds(self.route_start_scale,self.motion.scale)
                 +self.motion.adjustment_seconds(self.motion.scale,1.) if self.motion is not None else 0.)))
            self.stats['phase_budgets_s'][str(self.phase)] = self.phase_budget_s
            event = {'phase':self.phase, 'simulation_time_s':stamp, 'vehicle_names':self.names,
                     'center_route_world_xy_m':self.path[:,:2].tolist(),
                     'center_route_world_ned_m':self.path.tolist(), 'route_space':route_space,
                     'maximum_temporary_climb_m':MAX_CLIMB_M if self.allow_ascent else 0., 'formation_offsets_ned_m':self.slots.tolist(),
                     'goal_center_world_ned_m':self.goal.tolist(), 'map_margin_m':margin,
                     'formation_frame': 'safe_route_tangent' if self.motion is not None else 'fixed_world',
                     'native_astar':bool(not direct_safe and not tangent_fallback and (volume is None or not getattr(last_volume_grid, 'direct_segment', False))),
                     'route_source':'verified_direct' if direct_safe else (approach_source if tangent_fallback else 'grid_with_full_fleet_shortcuts' if optimization else 'grid'),
                     'bounded_tangent_approach':tangent_fallback, 'route_optimization':optimization,
                     'phase_start_altitude_ned_z_m':self.phase_start_z,
                     'phase_floor_ned_z_m':self.phase_floor_z, 'map_voxels':len(self.memory),
                     'planar_grid_step_m':None if grid is None else grid.step, 'capacity_rejections':capacity_rejections,
                     'remaining_route_length_m':length, 'phase_budget_s':self.phase_budget_s,
                     'verified_start_connector_world_xy_m':None if start_connector is None else [p[:2] for p in start_connector],
                     'verified_start_connector_world_ned_m':start_connector,
                     'verified_goal_connector_world_ned_m':goal_connector}
            if self.motion is not None:
                event['bounded_formation_adjustment'] = {
                    'start_scale':self.route_start_scale,'route_scale':self.motion.scale,'end_scale':1.,
                    'maximum_slot_displacement_m':float(np.max(np.linalg.norm(self.motion.base[:,:2],axis=1)))*(1.-self.motion.scale),
                    'original_goal_retained':True,'restoration_sweeps_verified':True,
                    'policy':self.motion.adjustment_policy}
            if route_space.startswith('3d_') and not tangent_fallback and optimization is None:
                event['endpoint_connectivity'] = dict(getattr(volume_grid, 'connector_search', {}))
            self.events.append(event)
            self.stats['routes'].append(event)
            if len(self.stats['routes']) > 200:
                raise AvoidanceError('绕行路径重规划次数超过预算，保留记录并停止')
            return
        if grid is None:
            self.stats['last_capacity_rejections'] = capacity_rejections
            if search_only:
                return
            raise GridCapacityError('原任务超出有界规划地图；未裁掉原终点，不能把搜索范围不足报成障碍无路')
        self.mode = self.stats['mode'] = 'waiting_for_route'
        self.stats['last_no_route'] = {'start_world_ned_m':center.tolist(),
            'goal_world_ned_m':self.goal.tolist(), 'start_clear':grid.clear(center,center),
            'goal_clear':grid.clear(self.goal,self.goal), 'map_margin_m':last_grid_margin,
            'simulation_time_s':stamp, 'capacity_rejections':capacity_rejections}
        if search_only:
            return
        if self.wait_since is None:
            self.wait_since = stamp
        elif stamp-self.wait_since > 5.:
            diagnostic = (last_volume_grid.no_route_diagnostic(center, self.goal)
                if self.allow_ascent and last_volume_grid is not None else
                {'reason':'no_route_within_bounded_3d_observed_map',
                 'scope':'no completed 3D grid available; not proof of global impossibility'}
                if self.allow_ascent else grid.no_route_diagnostic(center, self.goal))
            if capacity_rejections:
                # Keep a completed smaller domain's diagnosis as scoped evidence,
                # not top-level enclosure advice for domains we could not search.
                diagnostic = {'reason':'bounded_search_capacity_exhausted',
                    'scope':'some search domains exceeded fixed capacity; not proof of no route',
                    'search_domains_incomplete':True,
                    'global_impossibility_proven':False,
                    'last_completed_domain_diagnostic':diagnostic}
            self.stats['last_no_route'].update(diagnostic)
            reason = diagnostic['reason']
            explanation = {
                'bounded_search_capacity_exhausted':
                    '部分候选搜索域超出固定预算，已搜索域未找到安全通道；这不等于障碍无法绕过，未改写终点或安全间距',
                'goal_region_disconnected_in_observed_3d_map':
                    diagnostic.get('suggestion', '已观测地图中原终点区域封闭；请核对目标，未改写终点'),
                'no_verified_goal_connector_3d':
                    diagnostic.get('suggestion', '原终点没有经过安全校验的连接段'),
                'no_verified_start_connector_3d':
                    diagnostic.get('suggestion', '当前位置没有经过安全校验的起步连接段'),
                'diagnostic_capacity_exhausted':
                    '有界路径搜索未找到安全通道，辅助诊断亦达到固定容量；不能据此判断目标被封闭或全局无路',
                'no_route_within_bounded_3d_observed_map':
                    '已搜索临时升高不超过30米的三维绕行，仍无安全通道到达原高度及原终点；保持碰撞保护，未穿屋顶或改写目标',
                'goal_region_disconnected_at_requested_altitude':
                    '实测地图中，原终点所在区域与当前编队位置不连通（保持原高度和编队）；不能穿墙或自动改写终点',
                'goal_occupied_in_configuration_grid':
                    '原终点的编队安全包络被障碍占据；未自动移动终点',
                'no_verified_start_connector':
                    '当前位置没有通过安全校验的起步连接段；未清除障碍格',
            }.get(reason, '当前有界实测地图没有安全通道；不能据此断言所有高度均不可达')
            raise AvoidanceError(f'SwarmFormation 未找到可通行路径：{explanation}')

    def _check_repeated_route(self, path, stamp):
        """Check every accepted route before it can extend the phase budget."""
        repeat = self.progress_guard.observe(
            phase=self.phase, path=path, goal=self.goal,
            heading_degrees=self.motion.heading if self.motion is not None else None,
            simulation_time_s=stamp)
        if repeat is not None:
            self.stats['repeated_route_guard'] = repeat
            raise AvoidanceError('同一短路线连续重复规划且起点没有实质进展，已停止采集并保留诊断；'
                                 '未修改原终点，这不代表目标在全局不可达')

    def _try_reverse_corridor(self, center, stamp):
        def clear(a,b):
            return ((self.allow_ascent or max(abs(a[2]-self.goal[2]),abs(b[2]-self.goal[2]))<=.4)
                    and min(a[2],b[2]) >= self.goal[2]-MAX_CLIMB_M-1e-6
                    and max(a[2],b[2]) <= self.goal[2]+.4+1e-6
                    and self._route_clear(a,b,radius=MAP_CLEARANCE_M))
        path=self.flight_corridor.reverse_candidate(center,self.goal,self.names,self.slots,clear)
        if path is None:
            return False
        self._check_repeated_route(path, stamp)
        self.path=path;self.index=1;self.mode='following';self.wait_since=None
        self.stats['replans']+=1
        self.stats['verified_corridor_reuses']=self.stats.get('verified_corridor_reuses',0)+1
        length=sum(float(np.linalg.norm(b-a)) for a,b in zip(path,path[1:]))
        self.phase_budget_s=min(MAX_ROUTE_PHASE_S,max(self.phase_budget_s,
            stamp-self.phase_started+length+4*len(path)+15))
        self.stats['phase_budgets_s'][str(self.phase)]=self.phase_budget_s
        event={'phase':self.phase,'simulation_time_s':stamp,'vehicle_names':self.names,
               'center_route_world_xy_m':path[:,:2].tolist(),'center_route_world_ned_m':path.tolist(),
               'route_space':'verified_flown_corridor_retrace','native_astar':False,
               'corridor_source_completed_phase':self.flight_corridor.completed['phase'],
               'corridor_current_geometry_revalidated':True,'formation_offsets_ned_m':self.slots.tolist(),
               'goal_center_world_ned_m':self.goal.tolist(),'map_voxels':len(self.memory),
               'maximum_temporary_climb_m':MAX_CLIMB_M,'remaining_route_length_m':length,
               'phase_budget_s':self.phase_budget_s,'maximum_waypoint_leg_m':6.}
        self.events.append(event);self.stats['routes'].append(event)
        if len(self.stats['routes'])>200:
            raise AvoidanceError('绕行路径重规划次数超过预算，保留记录并停止')
        return True

    def map_motion_blocked(self, states, positions, commands):
        """Brake using the SAME map envelope as route connectors, each tick.

        The local 0.65 m guard/1 m physics sweep alone cannot keep a vehicle
        outside the shared 1.45 m planner envelope. Check fresh sweep points too, before
        dispatching velocity; never shrink the map radius to escape a deadlock.
        """
        if not self.enabled:
            return False
        radius=MAP_CLEARANCE_M
        for name,command in commands.items():
            p=np.asarray(positions[name]);v=states[name].kinematics_estimated.linear_velocity
            velocity=np.array([v.x_val,v.y_val,v.z_val]);command=np.asarray(command)
            for motion,delay in ((velocity,.7),(command,1.2)):
                end=p+motion*(delay+np.linalg.norm(motion)/2)
                points=self.memory.query(np.minimum(p,end)-radius,np.maximum(p,end)+radius)
                delta=end-p;t=np.clip(np.sum((points-p)*delta,axis=1)/max(float(delta@delta),1e-12),0,1)
                if np.any(np.linalg.norm(points-p-t[:,None]*delta,axis=1)<radius):
                    self.stats['map_envelope_holds']=self.stats.get('map_envelope_holds',0)+1
                    return True
        return False

    def _turn_budget(self, path):
        from formation_motion import wrap
        angle = self.motion.heading
        budget = 0.
        for a,b in zip(path,path[1:]):
            following = motion_heading(b-a, angle)
            budget += self.motion.turn_seconds(wrap(following-angle))
            angle = following
        return budget

    def _planning_route_clear(self, start, end, *args, **kwargs):
        if self.smooth_landmark_descent and len(start)==3 and len(end)==3:
            from formation_motion import MAX_LANDMARK_DESCENT_GRADE
            if end[2]-start[2] > math.dist(start[:2],end[:2])*MAX_LANDMARK_DESCENT_GRADE+1e-6:
                return False
        # Execution tolerates a small measured tracking error; the optimizer
        # must not spend that tolerance on a deliberately descending approach.
        return self._route_clear(start, end, *args, **kwargs, descent_tolerance_m=1e-6)

    def _route_clear(self, start, end, points=None, radius=MAP_CLEARANCE_M, slots=None,
                     descent_tolerance_m=.05):
        a,b = np.asarray(start),np.asarray(end)
        # Compatibility for existing planar callers/tests.
        if len(a)==2: a=np.r_[a,self.goal[2]]
        if len(b)==2: b=np.r_[b,self.goal[2]]
        # Reach the planned observation altitude before entering the target
        # zone. Never permit a route optimizer to postpone descent until the
        # landmark endpoint, even when that would be shorter.
        final_radius = self.final_approach_no_descent_radius_m
        # Compare the residual to the FINAL altitude, not just this subsegment.
        # Otherwise subdivision turns a forbidden 10cm descent into three
        # apparently valid 3cm descents and enters the zone at the wrong height.
        if final_radius and b[2] > a[2] + 1e-6 and max(b[2], self.goal[2]) > a[2] + descent_tolerance_m:
            closest = np.clip(np.dot(self.goal[:2]-a[:2], b[:2]-a[:2]) /
                              max(float(np.dot(b[:2]-a[:2], b[:2]-a[:2])), 1e-12), 0., 1.)
            near_goal = np.linalg.norm(a[:2] + closest*(b[:2]-a[:2]) - self.goal[:2])
            if near_goal <= final_radius + 1e-6:
                return False
        return self._geometry_route_clear(a, b, points=points, radius=radius, slots=slots)

    def _geometry_route_clear(self, start, end, points=None, radius=MAP_CLEARANCE_M, slots=None):
        """The unchanged map envelope, separate from intended-route policy."""
        a,b = np.asarray(start),np.asarray(end)
        slots = self.slots if slots is None else np.asarray(slots)
        if points is None:
            lower=np.minimum(a,b)+np.min(slots,axis=0)-radius
            upper=np.maximum(a,b)+np.max(slots,axis=0)+radius
            points=self.memory.query(lower,upper)
        delta=b-a
        for slot in slots:
            p=points[((points>=np.minimum(a,b)+slot-radius)
                       &(points<=np.maximum(a,b)+slot+radius)).all(axis=1)]-slot
            t=np.clip(np.sum((p-a)*delta,axis=1)/max(float(delta@delta),1e-12),0,1)
            if np.any(np.linalg.norm(p-a-t[:,None]*delta,axis=1)<radius):
                return False
        return True

    def _level_tracking_route_clear(self, center, positions, angle):
        """Permit bounded feedback onto an already certified final level leg.

        Horizontal acceleration can raise the real fleet a few centimetres.
        That measured residual must not become a new *planned* descending leg
        and force a reverse turn. Certify the immutable nominal route strictly,
        then check the real bodies and their correction sweeps independently.
        Each body's full 3-D error is bounded by the existing translation
        envelope (22 cm), with a separate 15 cm height bound from rigid-frame
        tracking. Neither is available to the planner, turns, or vertical legs.
        """
        if (positions is None or self.motion is None or self.index < 1
                or self.final_approach_no_descent_radius_m <= 0
                or self.aligned_leg_key != (self.stats['replans'], self.index)):
            return False
        begin = self.index-1
        b = np.asarray(self.path[self.index])
        tangent = b-self.path[begin]
        tangent_length = float(np.linalg.norm(tangent))
        if tangent_length < 1e-6:
            return False
        # A fly-through advances the waypoint up to 2 m before its plane.
        # Retain the finite, same-direction collinear prefix of the original
        # path for projection, using the same angular bound as that handoff.
        # Revalidate the entire prefix below, including newly observed geometry;
        # a corner, reversal, or the original start can never extend this tube.
        while begin > 0:
            previous = np.asarray(self.path[begin])-self.path[begin-1]
            previous_length = float(np.linalg.norm(previous))
            if (previous_length < 1e-6
                    or float(previous@tangent)/(previous_length*tangent_length) < 1.-1e-6):
                break
            begin -= 1
        nominal = np.asarray(self.path[begin:])
        if not np.all(np.abs(nominal[:,2]-self.goal[2]) <= 1e-6):
            return False
        if not self.motion.route_clear(nominal, self._planning_route_clear, initial_heading=angle):
            return False
        slots = self.motion.slots_at(angle)
        actual = np.asarray([positions[n] for n in self.names])
        if actual.shape != slots.shape or not np.isfinite(actual).all():
            return False
        a = nominal[0]
        delta = b-a
        progress = np.clip(((np.asarray(center)-a)@delta)/max(float(delta@delta),1e-12),0.,1.)
        reference = a+progress*delta
        # Use one shared point on the original segment: independent projections
        # could hide longitudinal slot shear between aircraft.
        route_error = np.linalg.norm(actual-(reference+slots),axis=1)
        slot_error = np.linalg.norm(actual-(np.asarray(center)+slots),axis=1)
        height_error = np.abs(actual[:,2]-(reference+slots)[:,2])
        bound = self.TRANSLATION_TRACKING_TOLERANCE_M
        height_bound = self.motion.TRACKING_TOLERANCE_M
        if (max(float(np.max(route_error)),float(np.max(slot_error))) > bound
                or float(np.max(height_error)) > height_bound):
            return False
        if not self._geometry_route_clear(center,b,slots=slots):
            return False
        if not all(self._geometry_route_clear(p,b+slot,slots=np.zeros((1,3)))
                   for p,slot in zip(actual,slots)):
            return False
        self.stats['final_level_tracking_corrections'] = self.stats.get('final_level_tracking_corrections',0)+1
        self.stats['last_final_level_tracking_correction'] = {
            'waypoint_index':self.index,'maximum_body_route_error_m':float(np.max(route_error)),
            'maximum_rigid_slot_error_m':float(np.max(slot_error)),
            'maximum_body_height_error_m':float(np.max(height_error)),
            'tracking_bound_m':bound,'height_tracking_bound_m':height_bound,
            'nominal_route_strictly_validated':True,
            'actual_body_sweeps_validated':True}
        return True

    def _adjustment_tracking_clear(self, positions):
        """Keep measured shape corrections inside the existing tracking tube.

        Shape changes intentionally move slots horizontally, so measure error
        against the CURRENT planned scale at the frozen centroid, not against
        the future full-size slots. The planned change itself is separately
        swept. No geometry-only check may grant unbounded vertical feedback.
        """
        if positions is None or self.motion is None or self.adjustment_stage is None:
            return False
        restoring = self.adjustment_stage == 'restoring_formation'
        pivot = self.goal if restoring else self.adjustment_center
        desired = 1. if restoring else self.planned_motion.scale
        slots = self.motion.slots
        actual = np.asarray([positions[n] for n in self.names],dtype=float)
        if actual.shape != slots.shape or not np.isfinite(actual).all():
            return False
        nominal = np.asarray(pivot)+slots
        tracking = np.linalg.norm(actual-nominal,axis=1)
        relative = np.linalg.norm(actual-actual.mean(axis=0)-slots,axis=1)
        height = np.abs(actual[:,2]-nominal[:,2])
        evidence = {'stage':self.adjustment_stage,
            'maximum_body_tracking_error_m':float(np.max(tracking)),
            'maximum_relative_slot_tracking_error_m':float(np.max(relative)),
            'maximum_body_height_error_m':float(np.max(height)),
            'tracking_bound_m':self.TRANSLATION_TRACKING_TOLERANCE_M,
            'height_tracking_bound_m':self.motion.TRACKING_TOLERANCE_M,
            'planned_scale':self.motion.scale,'desired_scale':desired,'pass':False}
        self.stats['last_bounded_adjustment_tracking'] = evidence
        if (max(evidence['maximum_body_tracking_error_m'],evidence['maximum_relative_slot_tracking_error_m'])
                > self.TRANSLATION_TRACKING_TOLERANCE_M or
                evidence['maximum_body_height_error_m'] > self.motion.TRACKING_TOLERANCE_M):
            evidence['reason'] = 'measured_tracking_envelope_exceeded'
            return False
        if not self.motion.transition_clear(pivot,self.motion.heading,self.motion.scale,desired,self._planning_route_clear):
            evidence['reason'] = 'planned_shape_transition_blocked'
            return False
        goals = np.asarray(pivot)+self.motion.slots_at(self.motion.heading,desired)
        if not all(self._geometry_route_clear(p,goals[i],slots=np.zeros((1,3)))
                   for i,p in enumerate(actual)):
            evidence['reason'] = 'measured_correction_sweep_blocked'
            return False
        evidence.update({'pass':True,'nominal_transition_strictly_validated':True,'actual_body_sweeps_validated':True})
        return True

    def _remaining_route_clear(self, center, positions=None):
        """Recheck the same fixed tangent and turn pivot used by the controller.

        A residual position error near a waypoint must not invent a new turn.
        The active translation and every future leg/rotation remain checked.
        """
        remaining = [center, *self.path[self.index:]]
        if self.motion is None:
            return all(self._route_clear(a, b) for a, b in zip(remaining, remaining[1:]))
        if self.adjustment_stage is not None:
            restoring = self.adjustment_stage == 'restoring_formation'
            if not self._adjustment_tracking_clear(positions):
                return False
            return (True if restoring else self.planned_motion.trajectory_clear(
                self.path,self._planning_route_clear,start_scale=self.motion.scale))
        final_angle = self.motion.heading
        for a,b in zip(self.path[max(0,self.index-1):],self.path[self.index:]):
            final_angle = motion_heading(b-a,final_angle)
        if abs(self.motion.scale-1.) > 1e-10 and not self.motion.transition_clear(
                self.goal,final_angle,self.motion.scale,1.,self._geometry_route_clear):
            return False
        key = (self.stats['replans'], self.index)
        waypoint = self.path[self.index]
        angle = motion_heading(waypoint-self.path[max(0, self.index-1)], self.motion.heading)
        pivot = np.asarray(center)
        if self.aligned_leg_key != key:
            if self.motion.turn_key == key:
                pivot = self.motion.turn_center
            if not self._route_clear(center, pivot, slots=self.motion.slots):
                return False
            if not self.motion.rotation_clear(pivot, self.motion.heading, angle, self._route_clear):
                return False
        if not self._route_clear(pivot, waypoint, slots=self.motion.slots_at(angle)):
            return self._level_tracking_route_clear(center, positions, angle)
        return self.motion.route_clear(self.path[self.index:], self._route_clear, initial_heading=angle)

    def _can_fly_through(self, positions):
        """Only skip a STOP on an interior, exactly collinear short leg.

        We do not skip geometry checks or turn corners. Each body must already
        track its own slot within 22 cm and be at most 2 m before the waypoint.
        The next target is therefore <8.1 m away, within the unchanged 12 m
        physical-sweep limit. MotionGuard checks that entire segment BEFORE the
        resulting velocity can reach the simulator. Final goals still settle.
        """
        if self.index < 1 or self.index >= len(self.path)-1:
            return False
        here = self.path[self.index]
        incoming, outgoing = here-self.path[self.index-1], self.path[self.index+1]-here
        before, after = float(np.linalg.norm(incoming)), float(np.linalg.norm(outgoing))
        if before < 1e-6 or not 1e-6 < after <= 6.01:
            return False
        direction = incoming/before
        if float(direction@(outgoing/after)) < 1.-1e-6:
            return False
        for i,name in enumerate(self.names):
            delta = here+self.slots[i]-positions[name]
            along = float(delta@direction)
            if not -.2 <= along <= 2. or np.linalg.norm(delta-along*direction) > self.TRANSLATION_TRACKING_TOLERANCE_M:
                return False
        return True

    def _waypoint_departure_clear(self, center):
        """Check departure from the actual stopped centroid, not the waypoint.

        Position tolerance alone cannot skip a necessary vertical/corner leg:
        its residual error may make the next translation or rotation unsafe.
        Retain the current valid leg until the real departure passes the same
        unchanged geometry and final-approach checks used during execution.
        """
        if self.index >= len(self.path)-1:
            return True
        following = self.path[self.index+1]
        if self.required_course is not None and self._starts_final_straight():
            # Do not pivot at an off-line centroid simply because all slots are
            # inside the ordinary waypoint radius. Keep tracking this waypoint
            # until departure from the *measured* center has course margin.
            actual = course(center, self.goal)
            if actual is None or course_error(actual,self.required_course) > MEASURED_TOLERANCE_DEG/2:
                return False
        if self._departure_needs_height_settling() and abs(center[2]-self.goal[2]) > .015:
            return False
        if self.motion is None:
            return self._route_clear(center, following)
        angle = motion_heading(following-self.path[self.index], self.motion.heading)
        return (self.motion.rotation_clear(center, self.motion.heading, angle, self._route_clear)
                and self._route_clear(center, following, slots=self.motion.slots_at(angle)))

    def _starts_final_straight(self):
        # Check all remaining moving chords, not just the final metre used by QA.
        angles = [course(a,b) for a,b in zip(self.path[self.index:],self.path[self.index+1:])]
        return bool(angles) and all(a is not None and course_error(a,self.required_course) <= PLAN_TOLERANCE_DEG
                                    for a in angles)

    def _departure_needs_height_settling(self):
        # The old 5cm departure test released exactly at its rejection boundary.
        # Horizontal acceleration then raised the fleet a few cm and invalidated
        # the same route. Settle the vertical leg before the final level approach.
        return (self.final_approach_no_descent_radius_m > 0
                and 0 < self.index < len(self.path)-1
                and abs(self.path[self.index][2]-self.path[self.index-1][2]) > .005
                and all(abs(p[2]-self.goal[2]) < 1e-6 for p in self.path[self.index:]))

    def update(self, states, positions, commands, targets, phase, kind):
        stamp = min(int(s.timestamp) for s in states.values())/1e9
        if phase != self.phase:
            self.polynomial = None
            self.phase = phase
            self.phase_started = stamp
            self.phase_budget_s = 100.
            self.names = list(commands)
            self.goal = np.mean([targets[n] for n in self.names],axis=0)
            self.slots = np.asarray([targets[n] for n in self.names])-self.goal
            center = np.mean([positions[n] for n in self.names],axis=0)
            self.approach_entry = None
            self.approach_measure_range = min(1.,math.dist(center[:2],self.goal[:2])*.75)
            old_slots = np.asarray([positions[n] for n in self.names])-center
            # Preserve all slots during XYZ translation. Necessary vertical liftoff,
            # re-formation, hover and separately swept landing stay independent.
            self.phase_start_z = float(center[2])
            self.phase_floor_z = float(max(center[2], self.goal[2])+.4)
            horizontal_leg = (math.dist(center[:2], self.goal[:2]) > .5 or
                              (math.dist(center[:2], self.goal[:2]) > .1 and abs(center[2]-self.goal[2]) >= .05))
            expected_slots = self.slots
            candidate_motion = None
            if self.motion_policy and phase in self.motion_policy['phase_indices'] and kind == 'move':
                candidate_motion = FormationMotion(self.slots,
                    self.motion_policy['initial_heading_degrees'],
                    None if self.motion is None else self.motion.heading,
                    self.motion_policy.get('bounded_adjustment'))
                expected_slots = candidate_motion.slots
            translating = (kind == 'move' and horizontal_leg
                           and np.max(np.linalg.norm(old_slots-expected_slots,axis=1)) < .45)
            if candidate_motion is not None and not translating:
                raise AvoidanceError('Motion-frame transit requires the complete settled rigid formation')
            if translating and candidate_motion is not None:
                self.motion = candidate_motion
                self.slots = self.motion.slots
                self.aligned_leg_key = None
            if translating and abs(center[2]-self.goal[2]) >= .05 and not self.allow_ascent:
                raise AvoidanceError('连续三维爬升未完成物理扫掠预检；禁止退回无保护直飞')
            self.enabled = bool(translating)
            self.stats['active'] = self.enabled
            if self.enabled:
                self.stats['activated_phases'].append(phase)
                self.flight_corridor.begin(self.names,self.slots,phase)
            self.path = None
            self.planned_motion = None
            self.adjustment_stage = None
            self.mode = 'braking' if self.enabled else 'inactive'
            self.wait_since = None
            self.last_plan = self.last_checked = -math.inf
        if not self.enabled:
            self.stats['mode'] = self.mode
            return commands, None
        self.flight_corridor.record(positions)
        speeds = [math.sqrt(sum(getattr(states[n].kinematics_estimated.linear_velocity,k)**2
                                for k in ('x_val','y_val','z_val'))) for n in self.names]
        center = np.mean([positions[n] for n in self.names],axis=0)
        if self.required_course is not None and math.dist(center[:2],self.goal[:2]) >= self.approach_measure_range:
            self.approach_entry = center.copy()
        self.stats['maximum_observed_climb_m'] = max(self.stats.get('maximum_observed_climb_m',0.),
                                                    float(self.goal[2]-center[2]))
        if self.trajectory_backend:
            from full_navigation import update_full
            return update_full(self, states, positions, speeds, stamp, targets)
        if self.path is not None and stamp-self.last_checked >= .25:
            self.last_checked = stamp
            remaining = [center, *self.path[self.index:]]
            # Check the entire known route, not just the next waypoint: otherwise
            # the leader reaches the inflated wall before a detour is requested.
            # Query only persistent spatial tiles intersecting each swept
            # formation envelope. Distant buildings remain stored for return.
            route_clear = self._remaining_route_clear(center, positions)
            if not route_clear:
                if self.adjustment_stage is not None:
                    return self._hold_adjustment(positions,{'mode':self.mode,'waypoint_index':self.index,
                        'replans':self.stats['replans'],'original_goal_world_ned_m':targets})
                self.request_replan()
        if self.path is None and max(speeds)<.15 and stamp-self.last_plan>=.5:
            self._plan(positions,stamp)
        self.stats['mode'] = self.mode
        info = {'mode':self.mode,'waypoint_index':self.index,'replans':self.stats['replans'],
                'original_goal_world_ned_m':targets}
        if self.path is None:
            self.stats['coordinated_holds'] += 1
            return {n:[0.,0.,0.] for n in self.names}, info
        if self.adjustment_stage is not None:
            return self._run_adjustment(states,positions,speeds,stamp,info)
        waypoint = np.array(self.path[self.index])
        if self.motion is not None:
            key = (self.stats['replans'], self.index)
            if self.aligned_leg_key != key:
                from landmark_framing import quaternion, yaw_degrees
                yaws = [yaw_degrees(quaternion(states[n].kinematics_estimated.orientation)) for n in self.names]
                tangent = waypoint-self.path[max(0,self.index-1)]
                goals_array, aligned = self.motion.align(key, center, tangent,
                    [positions[n] for n in self.names], speeds, yaws, stamp)
                self.slots = self.motion.slots
                if not aligned:
                    self.mode = self.stats['mode'] = 'aligning_formation'
                    goals = {n:goals_array[i] for i,n in enumerate(self.names)}
                    info.update(mode=self.mode, control_targets_world_ned_m={n:p.tolist() for n,p in goals.items()},
                                formation_heading_degrees=self.motion.heading,
                                route_heading_degrees=motion_heading(tangent,self.motion.heading))
                    feedforward = {n:self.motion.slot_velocities[i] for i,n in enumerate(self.names)}
                    return self._commands_to_goals(states, positions, goals, feedforward), info
                self.aligned_leg_key = key
            self.mode = 'following'
        goals = {n:waypoint+self.slots[i] for i,n in enumerate(self.names)}
        # A subdivision of one straight segment is not a new turn. Keep the
        # already-aligned frame and velocity while the physical guard verifies
        # the next <=8.1 m swept segment. Corners and final goals still stop.
        fly_through = self._can_fly_through(positions)
        waypoint_settled = all(np.linalg.norm(goals[n]-positions[n])<self.TRANSLATION_TRACKING_TOLERANCE_M
                               for n in self.names) and max(speeds)<.25
        if waypoint_settled and self._departure_needs_height_settling():
            waypoint_settled = all(abs(goals[n][2]-positions[n][2]) <= .015
                                  and abs(states[n].kinematics_estimated.linear_velocity.z_val) <= .02
                                  for n in self.names)
        if waypoint_settled and not fly_through and not self._waypoint_departure_clear(center):
            waypoint_settled = False
            self.stats['waypoint_departure_guard_holds'] = self.stats.get('waypoint_departure_guard_holds', 0)+1
            info['finishing_waypoint_before_safe_departure'] = True
        if fly_through or waypoint_settled:
            if fly_through:
                self.stats['fly_through_waypoints'] += 1
            if self.index<len(self.path)-1:
                self.index += 1
                if self.motion is not None and fly_through:
                    self.aligned_leg_key = (self.stats['replans'], self.index)
                if self.motion is not None and not fly_through:
                    # End this tick at the old waypoint. Next tick rotates at
                    # rest before any translation onto the new safe tangent.
                    info.update(mode='braking_for_turn', control_targets_world_ned_m={n:p.tolist() for n,p in goals.items()})
                    return self._commands_to_goals(states, positions, goals), info
                waypoint = np.array(self.path[self.index])
                goals = {n:waypoint+self.slots[i] for i,n in enumerate(self.names)}
            else:
                if self.motion is not None and abs(self.motion.scale-1.) > 1e-10:
                    self.adjustment_stage = 'restoring_formation'
                    return self._run_adjustment(states,positions,speeds,stamp,info)
                self.mode = 'goal_reached'
        self.stats['mode'] = self.mode
        info.update(mode=self.mode,waypoint_world_ned_m=waypoint.tolist(),waypoint_index=self.index,
                    control_targets_world_ned_m={n:p.tolist() for n,p in goals.items()})
        if self.motion is not None:
            info['formation_heading_degrees'] = self.motion.heading
            self.stats['last_motion_heading_degrees'] = self.motion.heading
            self.stats['motion_frame_turns'] = self.motion.turns
            from landmark_framing import quaternion, yaw_degrees
            observation = self.motion.observation([positions[n] for n in self.names],
                [[getattr(states[n].kinematics_estimated.linear_velocity,k) for k in ('x_val','y_val','z_val')] for n in self.names],
                [yaw_degrees(quaternion(states[n].kinematics_estimated.orientation)) for n in self.names])
            info['motion_frame_observation'] = observation
            audit = self.stats.setdefault('motion_frame_audit', {'schema':'measured-fleet-motion-frame-v1',
                'moving_samples':0, 'misaligned_samples':0, 'maximum_frame_motion_error_degrees':0.,
                'maximum_body_motion_error_degrees':0., 'speed_threshold_mps':.3, 'tolerance_degrees':15.})
            if observation['centroid_speed_xy_mps'] >= audit['speed_threshold_mps']:
                audit['moving_samples'] += 1
                audit['misaligned_samples'] += int(max(observation['frame_motion_error_degrees'],
                    observation['maximum_body_motion_error_degrees']) > audit['tolerance_degrees'])
                audit['maximum_frame_motion_error_degrees'] = max(audit['maximum_frame_motion_error_degrees'], observation['frame_motion_error_degrees'])
                audit['maximum_body_motion_error_degrees'] = max(audit['maximum_body_motion_error_degrees'], observation['maximum_body_motion_error_degrees'])
            audit['last_observation'] = observation
        return self._commands_to_goals(states, positions, goals), info

    def _record_adjustment_audit(self, positions, center):
        audit = self.stats.setdefault('bounded_formation_adjustments', {
            'schema':'measured-bounded-formation-adjustments-v1','samples':0,
            'completed_adjustments':0,'completed_restorations':0,
            'planned_max_slot_displacement_m':0.,'measured_min_peer_separation_m':None})
        audit['samples'] += 1
        audit['planned_max_slot_displacement_m'] = max(audit['planned_max_slot_displacement_m'],
            float(np.max(np.linalg.norm(self.motion.base[:,:2],axis=1)))*(1.-self.motion.scale))
        audit['last_scale'] = self.motion.scale
        actual = np.asarray([positions[n] for n in self.names])
        nominal = self.motion.nominal_slots_at(self.motion.heading)
        measured = actual-actual.mean(axis=0)
        audit['measured_max_slot_displacement_m'] = max(audit.get('measured_max_slot_displacement_m',0.),
            float(np.max(np.linalg.norm(measured-nominal,axis=1))))
        errors = actual-(np.asarray(center)+self.motion.slots)
        audit['measured_max_slot_tracking_error_m'] = max(audit.get('measured_max_slot_tracking_error_m',0.),
            float(np.max(np.linalg.norm(errors,axis=1))))
        audit['measured_max_body_height_error_m'] = max(audit.get('measured_max_body_height_error_m',0.),
            float(np.max(np.abs(errors[:,2]))))
        separation = min((float(np.linalg.norm(a-b)) for i,a in enumerate(actual) for b in actual[:i]),default=None)
        previous = audit['measured_min_peer_separation_m']
        if separation is not None:
            audit['measured_min_peer_separation_m'] = separation if previous is None else min(previous,separation)
        return audit

    def _hold_adjustment(self, positions, info):
        stage = self.adjustment_stage
        center = self.goal if stage == 'restoring_formation' else self.adjustment_center
        audit = self._record_adjustment_audit(positions,center)
        audit['restored_to_nominal'] = False
        audit['guard_holds'] = audit.get('guard_holds',0)+1
        self.motion.scale_rate = self.motion.rate = 0.
        self.request_replan()
        info.update(mode='braking',bounded_adjustment_stage=stage,bounded_adjustment_guard_hold=True,
                    formation_scale=self.motion.scale,formation_heading_degrees=self.motion.heading,
                    control_targets_world_ned_m={n:np.asarray(positions[n]).tolist() for n in self.names},
                    nominal_formation_restored=False)
        return {n:[0.,0.,0.] for n in self.names}, info

    def _run_adjustment(self, states, positions, speeds, stamp, info):
        stage = self.adjustment_stage
        restoring = stage == 'restoring_formation'
        center = self.goal if restoring else self.adjustment_center
        desired = 1. if restoring else self.planned_motion.scale
        # Check on the entry tick AND every command tick, independent of the
        # slower whole-route recheck. A frozen virtual scale alone does not
        # prevent the PD controller from issuing an out-of-envelope descent.
        if not self._adjustment_tracking_clear(positions):
            return self._hold_adjustment(positions,info)
        key = (self.stats['replans'],stage)
        goals_array, settled = self.motion.adjust_scale(key,center,desired,
            [positions[n] for n in self.names],speeds,stamp)
        self.slots = self.motion.slots
        goals = {n:goals_array[i] for i,n in enumerate(self.names)}
        self.mode = self.stats['mode'] = stage
        audit = self._record_adjustment_audit(positions,center)
        audit['restored_to_nominal'] = abs(self.motion.scale-1.) < 1e-10 and settled
        if settled:
            audit['completed_restorations' if restoring else 'completed_adjustments'] += 1
            self.adjustment_stage = None
            self.mode = self.stats['mode'] = 'goal_reached' if restoring else 'following'
        info.update(mode=self.mode,control_targets_world_ned_m={n:p.tolist() for n,p in goals.items()},
                    formation_heading_degrees=self.motion.heading,formation_scale=self.motion.scale,
                    bounded_adjustment_stage=stage,nominal_formation_restored=audit['restored_to_nominal'])
        feedforward = {n:self.motion.adjustment_velocities[i] for i,n in enumerate(self.names)}
        commands = self._commands_to_goals(states,positions,goals,feedforward)
        # Limit the actual commanded body speed, not just the virtual shape.
        limit = self.motion.adjustment_policy['maximum_slot_speed_mps']
        for n,command in commands.items():
            v = np.asarray(command)
            commands[n] = (v*min(1.,limit/max(float(np.linalg.norm(v)),1e-12))).tolist()
        return commands, info

    def _commands_to_goals(self, states, positions, goals, feedforward=None):
        result = {}
        for n in self.names:
            v = states[n].kinematics_estimated.linear_velocity
            velocity = np.array([v.x_val,v.y_val,v.z_val])
            intended_velocity = np.zeros(3) if feedforward is None else feedforward[n]
            command = intended_velocity+.9*(goals[n]-positions[n])-.5*(velocity-intended_velocity)
            distance = float(np.linalg.norm(goals[n]-positions[n]))
            # Never project the braking envelope past a turning waypoint.
            limit = min(1.5, float(np.linalg.norm(intended_velocity)) +
                        max(0., math.sqrt(1.44+2*distance)-1.2))
            # Scale the entire vector, NOT only Z: retain the 3-D path tangent.
            # A steep climb slows horizontal progress rather than overspeeding Z.
            command *= min(1., limit/max(float(np.linalg.norm(command)),1e-9),
                           .75/max(abs(float(command[2])),1e-9))
            result[n] = command.tolist()
        return result
