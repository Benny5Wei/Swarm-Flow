"""Synthetic 3-D search/controller and fail-closed physical guard regressions."""
import ctypes
import itertools
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError, ObstacleAvoidance
from swarm_navigation import NativeSearch, SwarmNavigation
from volume_navigation import VolumeGrid, search_volume, MAX_CLIMB_M
from motion_guard import MotionGuard


def state(t=1.,velocity=(0,0,0),position=(0,0,0)):
    vector=lambda p:NS(**dict(zip(('x_val','y_val','z_val'),p)))
    return NS(timestamp=int(t*1e9),kinematics_estimated=NS(
        linear_velocity=vector(velocity),position=vector(position)))


def wall():
    return np.array([[0.,y,z] for y in np.arange(-100,100.1,.5)
                     for z in np.arange(-8.,1.,.5)])


class VolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.native=NativeSearch()

    def test_climb_over_wall_returns_exact_height_and_goal_for_all_team_sizes(self):
        for count in (1,4,10):
            with self.subTest(count=count):
                slots=np.array([[0,(i-(count-1)/2)*3,0] for i in range(count)])
                start=np.array([-8.13,.17,-3.13]);goal=np.array([8.23,.27,-3.13])
                grid=VolumeGrid(wall(),start,goal,slots)
                path=search_volume(self.native,grid,start,goal)
                self.assertIsNotNone(path)
                np.testing.assert_allclose(path[0],start);np.testing.assert_allclose(path[-1],goal)
                self.assertLess(path[:,2].min(),-9.)
                self.assertGreaterEqual(path[:,2].min(),goal[2]-MAX_CLIMB_M)
                self.assertTrue(all(grid.geometric_clear(a,b) for a,b in zip(path,path[1:])))

    def test_ceiling_and_roof_are_not_deleted_for_ascent_or_descent(self):
        roof=np.array([[x,y,-6] for x in np.arange(-5,5.1,.3) for y in np.arange(-5,5.1,.3)])
        grid=VolumeGrid(roof,[-8,0,-3],[8,0,-3],[[0,0,0]])
        self.assertFalse(grid.geometric_clear([0,0,-3],[0,0,-9]))
        self.assertFalse(grid.geometric_clear([0,0,-9],[0,0,-3]))
        self.assertTrue(grid.geometric_clear([-8,0,-3],[-8,0,-9]))
        self.assertFalse(grid.geometric_clear([-8,0,-34],[-8,0,-35]))
        self.assertFalse(grid.geometric_clear([-8,0,-3],[-8,0,0]))

    def test_outer_vehicle_blocks_segment_even_when_center_is_clear(self):
        grid=VolumeGrid([[0,4.5,-6]],[-5,0,-3],[5,0,-3],[[0,-4.5,0],[0,4.5,0]])
        self.assertFalse(grid.geometric_clear([0,0,-3],[0,0,-9]))

    def test_sealed_goal_never_moved_or_claimed_complete(self):
        points=[]
        for axis in range(3):
            for edge in (-4,4):
                for a,b in itertools.product(np.arange(-4,4.01,.5),repeat=2):
                    p=[a,b];p.insert(axis,edge);p=np.array(p)+[5,0,-8];points.append(p)
        grid=VolumeGrid(points,[-8,0,-8],[5,0,-8],[[0,0,0]])
        self.assertIsNone(search_volume(self.native,grid,[-8,0,-8],[5,0,-8]))
        np.testing.assert_allclose(grid.goal,[5,0,-8])

    def test_bounded_grid_rejects_excessive_memory(self):
        with self.assertRaisesRegex(AvoidanceError,'有界容量'):
            VolumeGrid([],[-500,0,-3],[500,0,-3],[[0,0,0]])

    def test_three_axis_corner_checks_face_cells_not_only_axis_cells(self):
        # Only two diagonal target cells and the three axis cells are open.
        # There is NO route unless the search illegally crosses a blocked face.
        cells=np.ones((7,7,7),dtype=np.uint8)
        for p in ((2,2,2),(3,3,3),(3,2,2),(2,3,2),(2,2,3)): cells[p]=0
        start=np.array([-1.,-1.,-1.]);goal=np.zeros(3);center=np.zeros(3)
        out=np.empty((100,3));ptr=ctypes.POINTER(ctypes.c_double)
        n=self.native.lib.swarmformation_astar3d(cells.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            7,7,7,1.,start.ctypes.data_as(ptr),goal.ctypes.data_as(ptr),center.ctypes.data_as(ptr),out.ctypes.data_as(ptr),100)
        self.assertEqual(n,0)

    def test_rechecks_roof_on_remaining_3d_route(self):
        nav=SwarmNavigation();nav.goal=np.array([10,0,-3]);nav.slots=np.array([[0,0,0]])
        nav.memory={(0,0,0):(5,0,-6)}
        self.assertFalse(nav._route_clear([5,0,-9],[5,0,-3]))
        self.assertTrue(nav._route_clear([0,0,-9],[0,0,-3]))

    def test_inertial_four_drone_loop_climbs_and_finishes_original_goal(self):
        nav=SwarmNavigation();nav.allow_ascent=True
        names=[f'Drone{i+1}' for i in range(4)]
        positions={n:np.array([-8.,(i-1.5)*3,-3.]) for i,n in enumerate(names)}
        goals={n:(p+[16,0,0]).tolist() for n,p in positions.items()}
        velocities={n:np.zeros(3) for n in names}
        nav.memory={tuple(p):tuple(p) for p in wall()}
        min_z=-3.
        for tick in range(4000):
            states={n:state(1+tick*.05,velocities[n]) for n in names}
            commands,_=nav.update(states,positions,{n:[0,0,0] for n in names},goals,1,'move')
            for n in names:
                velocities[n]+=.25*(np.array(commands[n])-velocities[n]);positions[n]+=.05*velocities[n]
                min_z=min(min_z,positions[n][2])
            if max(np.linalg.norm(positions[n]-goals[n]) for n in names)<.2 and max(np.linalg.norm(v) for v in velocities.values())<.2:
                nav.complete_phase(1,positions);break
        else:self.fail('3D controller did not complete the original mission')
        self.assertLess(min_z,-9.)
        self.assertEqual(nav.stats['completed_phases'],[1])
        self.assertEqual(nav.stats['routes'][0]['route_space'],'3d_temporary_ascent')
        self.assertLess(max(abs(positions[n][2]+3) for n in names),.2)


class GuardTests(unittest.TestCase):
    def client(self,kind=0):
        c=Mock();c.client.call.side_effect=lambda method,offsets,name:[[1,kind,1,2,-3,0,0,1,.5,0,0,0,0] for _ in offsets]
        return c

    def test_preflight_requires_real_capability_schema(self):
        g=MotionGuard();c=self.client();g.preflight(c,'Drone1');self.assertEqual(g.ready,{'Drone1'})
        for bad in ([],[[2,0,0,0,0,0,0,0,1,0]],[[1,0,float('nan'),0,0,0,0,0,1,0]]):
            c.client.call.side_effect=None;c.client.call.return_value=bad
            with self.assertRaises(AvoidanceError): MotionGuard().preflight(c,'Drone1')
        c.client.call.side_effect=RuntimeError('method missing')
        with self.assertRaisesRegex(AvoidanceError,'禁止无保护'):MotionGuard().preflight(c,'Drone1')

    def test_range_count_and_missing_preflight_fail_closed(self):
        g=MotionGuard()
        for offsets in ([[13,0,0]],[[0,0,0]]*33,[[float('nan'),0,0]]):
            with self.assertRaises(AvoidanceError):g.read(self.client(),'Drone1',offsets)
        with self.assertRaisesRegex(AvoidanceError,'预检'):
            g.scan(self.client(),{}, {'Drone1':[0,0,-3]},NS(enabled=False),1.)

    def test_peer_sweep_projection_does_not_stop_or_persist_geometry(self):
        nav=Mock();nav.names=['Drone1'];nav.enabled=True;nav.path=np.array([[0,0,-3],[2,0,-3]])
        nav.index=1;nav.slots=np.array([[0,0,0]]);nav.memory={}
        nav.remember_obstacles.side_effect=lambda points: nav.memory.update((tuple(p),tuple(p)) for p in points)
        g=MotionGuard();c=self.client(2);g.preflight(c,'Drone1')
        stopped=g.check(c,{'Drone1':state()}, {'Drone1':[0,0,-3]}, {'Drone1':[1,0,0]},nav,{})
        self.assertFalse(stopped);nav.request_replan.assert_not_called();self.assertEqual(nav.memory,{})
        c=self.client(1);stopped=g.check(c,{'Drone1':state()}, {'Drone1':[0,0,-3]}, {'Drone1':[1,0,0]},nav,{})
        self.assertTrue(stopped);nav.request_replan.assert_called_once();self.assertTrue(nav.memory)

    def test_real_guard_and_controller_allow_triangle_turn_with_peer_sweep_hits(self):
        controller=ObstacleAvoidance();controller.enable_navigation()
        positions={'Drone1':np.array([-1.,-2.,-3.]),'Drone2':np.array([2.,0.,-3.]),'Drone3':np.array([-1.,2.,-3.])}
        targets={n:(p+[6,-6,0]).tolist() for n,p in positions.items()}
        c=self.client(2)
        for n in positions:controller.preflight_motion(c,n)
        with patch.object(controller,'read_points',return_value=(np.empty((0,3)),{})):
            commands,info=controller.apply(c,{n:state() for n in positions},positions,
                {n:0 for n in positions},{n:[1,-1,0] for n in positions},targets=targets,phase=1,kind='move')
        self.assertTrue(all(v[0]>.5 and v[1]<-.5 for v in commands.values()))
        self.assertFalse(any(d.get('route_replanning') for d in info.values()))
        self.assertEqual(controller.navigator.memory,{})
        self.assertGreater(controller.motion_guard.stats['peer_hits'],0)

    def test_real_guard_peer_hits_do_not_disable_actual_relative_protection(self):
        controller=ObstacleAvoidance();controller.enable_navigation();c=self.client(2)
        positions={'a':np.array([0.,0.,-3.]),'b':np.array([3.,0.,-3.])}
        for n in positions:controller.preflight_motion(c,n)
        targets={n:(p+[6,0,0]).tolist() for n,p in positions.items()}
        with patch.object(controller,'read_points',return_value=(np.empty((0,3)),{})):
            with self.assertRaisesRegex(AvoidanceError,'当前速度预测'):
                controller.apply(c,{'a':state(velocity=(1,0,0)),'b':state(velocity=(-1,0,0))},
                    positions,{'a':0,'b':0},{'a':[1,0,0],'b':[-1,0,0]},targets=targets,phase=1,kind='move')

    def test_real_guard_peer_hits_still_coordinate_candidate_convergence(self):
        controller=ObstacleAvoidance();controller.enable_navigation();c=self.client(2)
        positions={'a':np.array([0.,0.,-3.]),'b':np.array([3.,0.,-3.])}
        nav=controller.navigator;nav.names=list(positions);nav.enabled=True;nav.path=None
        for n in positions:controller.preflight_motion(c,n)
        desired={'a':[1.,0.,0.],'b':[-1.,0.,0.]}
        with patch.object(controller,'read_points',return_value=(np.empty((0,3)),{})), \
             patch.object(nav,'update',return_value=(desired,{'mode':'following'})), \
             patch.object(controller,'steer',side_effect=lambda n,d,*a:(d,{'adjusted':False})):
            commands,info=controller.apply(c,{n:state() for n in positions},positions,
                {n:0 for n in positions},desired,targets=positions,phase=1,kind='move')
        delta=positions['a']-positions['b'];relative=np.array(commands['a'])-commands['b']
        t=np.clip(-delta@relative/max(relative@relative,1e-12),0,1.5)
        self.assertGreaterEqual(np.linalg.norm(delta+t*relative),1.8)
        self.assertTrue(any(d.get('coordinated_peer_braking') for d in info.values()))

    def test_actual_actor_estimate_divergence_stops_before_motion(self):
        g=MotionGuard();rows=np.array([[1,0,0,0,0,0,0,0,1,0,0,0,1.]])
        with self.assertRaisesRegex(AvoidanceError,'实际机体'):
            g.remember(rows,'Drone1',{'Drone1':state()}, {'Drone1':[0,0,-3]},NS(memory={}))

    def test_disabled_avoidance_does_not_initialize_guard(self):
        self.assertIsNone(ObstacleAvoidance().motion_guard)


if __name__=='__main__': unittest.main()
