"""Long detours must not be confused with cropped endpoints / 3-D capacity."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError
from swarm_navigation import FormationGrid, NativeSearch, SwarmNavigation, MAP_CLEARANCE_M
from volume_navigation import GridCapacityError, VolumeGrid


class BoundedDomainTests(unittest.TestCase):
    def test_300m_exact_endpoints_use_bounded_coarse_grid(self):
        start=np.array([-.13,.17,-15.]);goal=np.array([300.23,.27,-15.])
        slots=np.array([[0.,-4.5,0],[0,-1.5,0],[0,1.5,0],[0,4.5,0]])
        grid=FormationGrid([],start,goal,slots,goal[2],margin=18.)
        self.assertEqual(grid.step,1.)
        self.assertLessEqual(max(grid.cells.shape),401)
        path=NativeSearch().search(grid,start,goal)
        self.assertIsNotNone(path)
        np.testing.assert_allclose(path[0],start[:2]);np.testing.assert_allclose(path[-1],goal[:2])
        self.assertTrue(all(grid.clear(a,b) for a,b in zip(path,path[1:])))
        simplified=grid.simplify(path)
        self.assertLessEqual(max(np.linalg.norm(b-a) for a,b in zip(simplified,simplified[1:])),6.)

    def test_short_missions_keep_fine_grid(self):
        grid=FormationGrid([],[-10,0,-15],[10,0,-15],[[0,0,0]],-15)
        self.assertEqual(grid.step,.5)

    def test_coarse_grid_keeps_outer_drone_clearance(self):
        start=np.array([0.,0.,-15.]);goal=np.array([300.,0.,-15.])
        slots=np.array([[0,-4.5,0],[0,4.5,0]])
        point=np.array([[150.,4.5+MAP_CLEARANCE_M-.01,-15.]])
        grid=FormationGrid(point,start,goal,slots,goal[2])
        self.assertEqual(grid.step,1.)
        self.assertFalse(grid.clear([145,0],[155,0]))
        self.assertFalse(grid.geometric_clear([145,0],[155,0]))
        self.assertGreater(grid.radius+grid.step/np.sqrt(2),MAP_CLEARANCE_M+.5/np.sqrt(2))

    def test_overlarge_endpoints_raise_capacity_not_silent_crop(self):
        with self.assertRaises(GridCapacityError):
            FormationGrid([],[0,0,-15],[500,0,-15],[[0,0,0]],-15)
        nav=SwarmNavigation();nav.names=['Drone1'];nav.goal=np.array([500.,0.,-15.]);nav.slots=np.zeros((1,3));nav.phase_started=0
        with self.assertRaisesRegex(GridCapacityError,'搜索范围不足'):
            nav._plan({'Drone1':np.array([0.,0.,-15.])},1.)
        self.assertEqual(len(nav.stats['last_capacity_rejections']),3)
        self.assertIsNone(nav.path)

    def test_four_drone_long_wall_keeps_valid_planar_detour_when_volume_too_large(self):
        nav=SwarmNavigation();nav.allow_ascent=True;nav.names=[f'Drone{i+1}' for i in range(4)]
        nav.slots=np.array([[0.,(i-1.5)*3,0] for i in range(4)])
        nav.goal=np.array([100.,0.,-15.]);nav.phase=3;nav.phase_started=0
        positions={n:np.array([0.,0.,-15.])+nav.slots[i] for i,n in enumerate(nav.names)}
        points=np.array([[50.,y,z] for y in np.arange(-45,45.1,.5) for z in np.arange(-60,1.,1.)])
        nav.remember_obstacles(points)
        with self.assertRaises(GridCapacityError):
            VolumeGrid(points,[0,0,-15],nav.goal,nav.slots,margin=60)
        nav._plan(positions,1.)
        self.assertIsNotNone(nav.path)
        self.assertEqual(nav.stats['routes'][-1]['route_space'],'original_altitude')
        self.assertEqual(nav.stats['routes'][-1]['map_margin_m'],60.)
        self.assertEqual(nav.stats['routes'][-1]['capacity_rejections'][-1]['space'],'volume')
        np.testing.assert_allclose(nav.path[0],[0,0,-15]);np.testing.assert_allclose(nav.path[-1],nav.goal)
        self.assertGreater(np.max(np.abs(nav.path[:,1])),45+4.5)
        self.assertTrue(all(nav._route_clear(a,b) for a,b in zip(nav.path,nav.path[1:])))
        self.assertEqual(len(nav.memory),len(points))

    def test_only_explicit_capacity_errors_are_recoverable(self):
        nav=SwarmNavigation();nav.allow_ascent=True;nav.names=['Drone1'];nav.slots=np.zeros((1,3));nav.goal=np.array([10.,0.,-15.]);nav.phase_started=0
        with patch.object(nav.native,'search',return_value=None),patch('swarm_navigation.VolumeGrid',side_effect=AvoidanceError('sensor/native safety failure')):
            with self.assertRaisesRegex(AvoidanceError,'sensor/native safety failure'):
                nav._plan({'Drone1':np.array([0.,0.,-15.])},1.)

    def test_clipped_geometric_check_matches_full_envelope(self):
        rng=np.random.default_rng(20261019)
        grid=FormationGrid([],[-150,0,-15],[150,0,-15],[[0,0,0]],-15)
        grid.obstacles_xy=rng.uniform(-200,200,(20000,2))
        for i in range(80):
            a=rng.uniform(-100,100,2);b=a if i%10==0 else a+rng.uniform(-6,6,2)
            delta=b-a;p=grid.obstacles_xy
            t=np.clip(np.sum((p-a)*delta,axis=1)/max(float(delta@delta),1e-12),0,1)
            expected=bool(np.all(np.linalg.norm(p-a-t[:,None]*delta,axis=1)>=grid.radius+.1))
            self.assertEqual(grid.geometric_clear(a,b),expected)

    def test_coarse_occupied_goal_is_never_relocated(self):
        start=np.array([0.,0.,-15.]);goal=np.array([300.,0.,-15.])
        grid=FormationGrid([goal],start,goal,[[0,0,0]],goal[2])
        self.assertIsNone(NativeSearch().search(grid,start,goal))
        np.testing.assert_allclose(goal,[300,0,-15])

    def test_capacity_exhaustion_is_not_reported_as_physical_impossibility(self):
        nav=SwarmNavigation();nav.allow_ascent=True;nav.names=['Drone1']
        nav.slots=np.zeros((1,3));nav.goal=np.array([10.,0.,-15.]);nav.phase_started=0
        positions={'Drone1':np.array([0.,0.,-15.])}
        with patch.object(nav.native,'search',return_value=None),patch('swarm_navigation.VolumeGrid',side_effect=GridCapacityError('bounded candidate')):
            nav._plan(positions,1.)
            self.assertIsNone(nav.path)
            self.assertEqual(nav.mode,'waiting_for_route')
            with self.assertRaisesRegex(AvoidanceError,'不等于障碍无法绕过'):
                nav._plan(positions,7.)
        self.assertEqual(nav.stats['last_no_route']['reason'],'bounded_search_capacity_exhausted')
        self.assertFalse(nav.stats['completed_phases'])

if __name__ == '__main__':unittest.main()
