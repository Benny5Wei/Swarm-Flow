"""Bounded 3-D formation configuration space for temporary altitude excursions.

NED z decreases on ascent. The mission endpoint is NEVER rewritten. Observed
points are not proof that unobserved space is free: every flown leg also needs
the versioned physical motion-sweep guard (motion_guard.py).
"""
from collections import deque
import ctypes
import itertools
import math
import numpy as np
from avoidance import AvoidanceError

MAX_CLIMB_M = 30.
MAX_CELLS = 800000


class GridCapacityError(AvoidanceError):
    """A candidate grid exceeds fixed bounds; not evidence of no route."""


class VolumeGrid:
    def __init__(self, points, start, goal, slots, margin=18., radius=1.35, *, floor_z=None):
        self.step = 1.
        self.radius = radius
        self.goal = np.asarray(goal, dtype=float)
        # Include a departure BELOW the requested arrival altitude. Freeze the
        # lower bound at the initial phase via floor_z during replans; do not
        # ratchet the ceiling upward or the floor downward as the vehicle moves.
        start_z = float(np.asarray(start)[2])
        lower = max(start_z, self.goal[2])+.4 if floor_z is None else float(floor_z)
        if not math.isfinite(lower) or lower < max(start_z, self.goal[2])-1e-6:
            raise AvoidanceError('三维起点/终点超出阶段高度边界；未放宽边界')
        extra_depth = max(0., lower-(self.goal[2]+.4))
        self.zmin, self.zmax = self.goal[2]-MAX_CLIMB_M, lower
        midpoint = (np.asarray(start)[:2]+self.goal[:2])/2
        xy = np.floor(midpoint+.5)
        half = np.maximum(np.abs(np.asarray(start)[:2]-xy), np.abs(self.goal[:2]-xy))+margin
        shape = [*(2*np.ceil(half).astype(int)+5), math.ceil(MAX_CLIMB_M+extra_depth)+3]
        if max(shape[:2]) > 201 or math.prod(shape) > MAX_CELLS:
            raise GridCapacityError('三维绕障地图超过有界容量；未缩小安全间距')
        self.center = np.array([*xy, self.goal[2]-MAX_CLIMB_M/2+extra_depth/2])
        self.cells = np.zeros(shape, dtype=np.uint8)
        self.cells[[0,-1],:,:] = 1
        self.cells[:,[0,-1],:] = 1
        self.cells[:,:,[0,-1]] = 1
        points = np.asarray(points, dtype=float).reshape(-1,3)
        geometry = []
        for slot in slots:
            shifted = points-slot
            near = (shifted[:,2] >= self.zmin-radius-2) & (shifted[:,2] <= self.zmax+radius+2)
            geometry.append(shifted[near])
        self.obstacles = np.concatenate(geometry) if geometry else np.empty((0,3))
        # Continuous geometry checks below also cover voxel-centre rounding.
        indices = np.unique(self.index(self.obstacles), axis=0)
        valid = ((indices >= -3) & (indices < np.array(shape)+3)).all(axis=1)
        indices = indices[valid]
        inflate = radius+math.sqrt(3)/2
        r = math.ceil(inflate)
        for offset in itertools.product(range(-r,r+1),repeat=3):
            if np.linalg.norm(offset) > inflate:
                continue
            ijk = indices+offset
            valid = ((ijk>=0)&(ijk<shape)).all(axis=1)
            self.cells[tuple(ijk[valid].T)] = 1

    def index(self, points):
        return np.floor((np.asarray(points)-self.center)/self.step+.5).astype(int)+np.array(self.cells.shape)//2

    def geometric_clear(self, start, end, cushion=.1):
        a,b = np.asarray(start),np.asarray(end)
        if min(a[2],b[2]) < self.zmin-1e-6 or max(a[2],b[2]) > self.zmax+1e-6:
            return False
        delta = b-a
        # Axis-aligned bounds avoid costly dot products over distant geometry.
        p = self.obstacles
        pad = self.radius+cushion
        p = p[((p>=np.minimum(a,b)-pad)&(p<=np.maximum(a,b)+pad)).all(axis=1)]
        t = np.clip(np.sum((p-a)*delta,axis=1)/max(float(delta@delta),1e-12),0,1)
        return bool(np.all(np.linalg.norm(p-a-t[:,None]*delta,axis=1)>=pad))

    def clear(self, start, end):
        a,b = np.asarray(start),np.asarray(end)
        indices = self.index(np.linspace(a,b,max(2,math.ceil(math.dist(a,b)/.1)+1)))
        if not ((indices>=0)&(indices<self.cells.shape)).all():
            return False
        return not self.cells[tuple(indices.T)].any() and self.geometric_clear(a,b)

    def no_route_diagnostic(self, start, goal, *, max_visits=MAX_CELLS):
        """Bounded explanation of the measured grid; never a path or a world oracle.

        Search/geometry remain authoritative. Grid connectivity is optimistic:
        connected cells do NOT prove a continuously flyable route. Exact endpoint
        connectors must be included so voxel inflation alone cannot imply enclosure.
        """
        if type(max_visits) is not int or not 1 <= max_visits <= MAX_CELLS:
            raise ValueError('Invalid diagnostic visit budget')
        base = {'scope': 'measured 3D formation grid within existing altitude/domain bounds; not proof of global impossibility',
                'original_goal_world_ned_m': np.asarray(goal,dtype=float).tolist(),
                'maximum_temporary_climb_m': MAX_CLIMB_M,
                'global_impossibility_proven': False,
                'diagnostic_only': True}
        starts, goals = self.connectors(start), self.connectors(goal)
        if not goals:
            return {**base, 'reason': 'no_verified_goal_connector_3d',
                    'suggestion': '核对原终点位置及编队安全空间；当前网格没有经连续几何校验的终点连接段，未移动终点或清除障碍。'}
        if not starts:
            return {**base, 'reason': 'no_verified_start_connector_3d',
                    'suggestion': '当前位置没有经连续几何校验的起步连接段；保持暂停，不缩小安全间距。'}
        start_indices = {tuple(self.index(p)) for p in starts}
        visited = np.zeros(self.cells.shape,dtype=bool)
        queue = deque()
        for point in goals:
            seed = tuple(self.index(point))
            if not visited[seed]:
                visited[seed] = True
                queue.append(seed)
        count = 0
        touches_xy = False
        connected = False
        low = np.array(self.cells.shape,dtype=int)
        high = np.full(3,-1,dtype=int)
        shape = self.cells.shape
        while queue and count < max_visits:
            index = queue.popleft()
            count += 1
            low = np.minimum(low,index)
            high = np.maximum(high,index)
            connected |= index in start_indices
            touches_xy |= any(index[k] in (1,shape[k]-2) for k in (0,1))
            x,y,z = index
            # Native A* forbids diagonal corner cutting through ANY subset cell.
            # Every permitted diagonal therefore has a six-neighbour equivalent.
            # Geometry is intentionally not relaxed into a claim of flight safety.
            for neighbour in ((x-1,y,z),(x+1,y,z),(x,y-1,z),(x,y+1,z),(x,y,z-1),(x,y,z+1)):
                if (all(0 < i < size-1 for i,size in zip(neighbour,shape))
                        and not visited[neighbour] and not self.cells[neighbour]):
                    visited[neighbour] = True
                    queue.append(neighbour)
        exhausted = bool(queue)
        enclosed = not exhausted and not touches_xy and not connected
        reason = ('diagnostic_capacity_exhausted' if exhausted else
                  'goal_region_disconnected_in_observed_3d_map' if enclosed else
                  'no_route_within_bounded_3d_observed_map')
        suggestion = ('原终点在已观测三维地图中属于封闭且与当前位置分离的区域；可能位于建筑内部，或通道不足以容纳编队安全包络。请核对场景中的原终点；未改写目标，不能据此断言全局绝对无路。'
                      if enclosed else
                      '当前有界搜索未找到安全路线；连通性或有限地图不证明可飞或全局无路。保留原目标与安全约束。')
        return {**base, 'reason':reason, 'suggestion':suggestion,
                'goal_component_cells_visited':count, 'diagnostic_budget_exhausted':exhausted,
                'goal_component_touches_xy_boundary':bool(touches_xy),
                'start_connector_in_goal_component':bool(connected),
                'goal_region_enclosed_in_observed_domain':bool(enclosed),
                'visited_world_bounds':[(self.center+(p-np.array(shape)//2)*self.step).tolist() for p in (low,high)]}

    def simplify(self, path):
        result=[path[0]];i=0
        while i<len(path)-1:
            chosen=i+1
            for j in range(i+1,len(path)):
                if math.dist(path[i],path[j])>6.:
                    break
                if self.clear(path[i],path[j]):
                    chosen=j
            result.append(path[chosen]);i=chosen
        return np.asarray(result)

    def connectors(self, point):
        point=np.asarray(point)
        if not self.geometric_clear(point,point):
            return []
        if self.clear(point,point):
            return [point]
        ij=self.index(point)
        candidates=[]
        for d in itertools.product(range(-2,3),repeat=3):
            p=self.center+(ij+d-np.array(self.cells.shape)//2)*self.step
            distance=math.dist(p,point)
            if 0<distance<=2. and self.clear(p,p) and self.geometric_clear(point,p):
                candidates.append((distance,p))
        # This enumeration is already bounded: 125 lattice candidates in a
        # 2 m ball. Do not drop safe connectors before testing connectivity:
        # the nearest four can all be in the same disconnected voxel pocket.
        return [p for _,p in sorted(candidates,key=lambda item:item[0])]

    def connected_connector_pairs(self, start, goal, starts, goals, *, max_visits=MAX_CELLS):
        """Rank endpoint pairs in shared free components, not just by distance.

        Six-neighbour connectivity matches native A*'s all-subset corner rule.
        It only filters candidates; native A* plus continuous geometry checks
        still have to validate every returned segment. Never clear raster cells.
        The flood visits each cell at most once and uses the existing grid cap.
        """
        if type(max_visits) is not int or not 1 <= max_visits <= MAX_CELLS:
            raise ValueError('Invalid endpoint connectivity visit budget')
        self.connector_search = {'start_candidates':len(starts), 'goal_candidates':len(goals),
                                 'cells_visited':0, 'native_searches':0,
                                 'native_search_limit':4, 'connector_radius_m':2.}
        pairs = sorted(((a,b) for a in starts for b in goals),
                       key=lambda ab:math.dist(start,ab[0])+math.dist(ab[0],ab[1])+math.dist(ab[1],goal))
        if len(pairs) <= 1:
            self.connector_search['component_filter_used'] = False
            return pairs
        self.connector_search['component_filter_used'] = True
        shape = self.cells.shape
        if self.cells.size > MAX_CELLS:
            raise GridCapacityError('端点连通性网格超过固定容量；未扩大搜索预算')
        labels = np.zeros(shape, dtype=np.int32)
        start_indices = [tuple(self.index(p)) for p in starts]
        goal_indices = [tuple(self.index(p)) for p in goals]
        remaining = set(start_indices+goal_indices)
        component = 0
        for seed in goal_indices:
            if labels[seed]:
                continue
            component += 1
            labels[seed] = component
            remaining.discard(seed)
            queue = deque([seed])
            while queue:
                if self.connector_search['cells_visited'] >= max_visits:
                    raise GridCapacityError('端点连通性检查达到固定容量；不能据此认定没有绕行路线')
                x,y,z = queue.popleft()
                self.connector_search['cells_visited'] += 1
                for index in ((x-1,y,z),(x+1,y,z),(x,y-1,z),(x,y+1,z),(x,y,z-1),(x,y,z+1)):
                    if (0 <= index[0] < shape[0] and 0 <= index[1] < shape[1]
                            and 0 <= index[2] < shape[2] and not self.cells[index] and not labels[index]):
                        labels[index] = component
                        remaining.discard(index)
                        queue.append(index)
                # All endpoint cells have known labels: no need to enumerate
                # distant free space, even when the component is much larger.
                if not remaining:
                    break
            if not remaining:
                break
        connected = [(a,b) for a,b in pairs
                     if labels[tuple(self.index(a))] != 0
                     and labels[tuple(self.index(a))] == labels[tuple(self.index(b))]]
        self.connector_search['connected_pairs'] = len(connected)
        return connected[:4]


def search_volume(native, grid, start, goal, *, exact_direct=False):
    """Connect exact stopped start/goal by verified flown segments, no relocation."""
    native.last_start_connector=None
    native.last_goal_connector=None
    grid.direct_segment = False
    # Avoid voxel staircases on a clear XYZ leg. All sublegs are collinear,
    # <=6m for physical sweeps, and fly-through does not stop at each subleg.
    # The production planner can certify the complete chord against ALL
    # configuration-space point geometry, using the unchanged radius + .1m.
    # Voxel rounding must not invent a staircase above a perfectly flat floor.
    # This is not a clearance reduction or cell deletion: live physical sweeps
    # remain mandatory for unobserved surfaces and every executed waypoint.
    # Generic raster callers keep their explicit forbidden-cell constraints.
    if grid.clear(start, goal) or (exact_direct and grid.geometric_clear(start, goal)):
        grid.direct_segment = True
        grid.connector_search = {'direct_segment':True, 'native_searches':0,
                                 'component_filter_used':False, 'cells_visited':0,
                                 'validation':'full_formation_continuous_geometry' if exact_direct else 'raster_and_continuous_geometry'}
        return np.linspace(start, goal, max(1, math.ceil(math.dist(start, goal)/6.))+1)
    starts,goals=grid.connectors(start),grid.connectors(goal)
    if not starts or not goals:
        return None
    ptr=ctypes.POINTER(ctypes.c_double)
    cells=np.ascontiguousarray(grid.cells,dtype=np.uint8)
    center=np.ascontiguousarray(grid.center,dtype=np.float64)
    output=np.empty((4096,3),dtype=np.float64)
    # Keep the original four native searches, but do not spend them all on
    # disconnected near cells while a farther verified connector is reachable.
    pairs=grid.connected_connector_pairs(start,goal,starts,goals)
    for a,b in pairs:
        grid.connector_search['native_searches'] += 1
        a,b=np.ascontiguousarray(a,dtype=np.float64),np.ascontiguousarray(b,dtype=np.float64)
        count=native.lib.swarmformation_astar3d(cells.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            *cells.shape,grid.step,a.ctypes.data_as(ptr),b.ctypes.data_as(ptr),center.ctypes.data_as(ptr),
            output.ctypes.data_as(ptr),len(output))
        if count<0:
            raise AvoidanceError(f'SwarmFormation 三维搜索失败（状态 {count}）')
        if not count:
            continue
        middle=np.vstack((a,output[:count],b))
        if not all(grid.clear(x,y) for x,y in zip(middle,middle[1:])):
            continue
        path=np.vstack((start,grid.simplify(middle),goal))
        # Includes exact endpoint connectors, never just the rounded goal voxel.
        if not all(grid.geometric_clear(x,y) for x,y in zip(path,path[1:])):
            continue
        path=np.asarray([p for i,p in enumerate(path) if i==0 or math.dist(p,path[i-1])>1e-6])
        native.last_start_connector=[list(start),a.tolist()] if math.dist(start,a)>1e-6 else None
        native.last_goal_connector=[b.tolist(),list(goal)] if math.dist(b,goal)>1e-6 else None
        return path
    return None
