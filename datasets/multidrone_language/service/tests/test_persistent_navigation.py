"""Cross-city observation retention and bounded shared sensor ingestion."""
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError
from swarm_navigation import SwarmNavigation, MAP_STEP_M, MAX_MAP_VOXELS
from motion_guard import MotionGuard


class PersistentMapTests(unittest.TestCase):
    def test_city_lap_retains_facade_after_120k_cells_and_60m_travel(self):
        nav=SwarmNavigation()
        original=np.array([-101.93,0.,-2.])
        nav.observe({'drone':original.reshape(1,3)}, {'drone':np.zeros(3)},1.)
        # More than the OLD cap; the old implementation erased both this far
        # facade and the observations behind it when the centroid moved east.
        x,y=np.meshgrid(np.arange(400)*.25-50,np.arange(301)*.25+70,indexing='ij')
        points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-2.)))
        position=np.array([100.,0.,-2.])
        nav.observe({'drone':points-position}, {'drone':position},2.)
        self.assertGreater(len(nav.memory),120000)
        self.assertLessEqual(len(nav.memory),MAX_MAP_VOXELS)
        self.assertIn(tuple(original),nav.memory.values())
        nav.goal=np.array([-90.,0.,-2.]);nav.slots=np.zeros((1,3))
        self.assertFalse(nav._route_clear([-105,0,-2],[-95,0,-2]))
        before=dict(nav.memory)
        nav.observe({'drone':np.empty((0,3))},{'drone':np.array([200,0,-2])},3.)
        self.assertEqual(nav.memory,before)
        self.assertEqual(nav.stats['map_eviction'],'never')

    def test_reobserving_a_cell_never_moves_its_stored_obstacle(self):
        nav=SwarmNavigation();nav.remember_obstacles([[.01,.01,-2.]])
        before=dict(nav.memory)
        nav.remember_obstacles([[.12,.12,-2.],[.01,.01,-2.]])
        self.assertEqual(nav.memory,before)
        self.assertEqual(next(iter(nav.memory.values())),(.01,.01,-2.))

    def test_capacity_is_atomic_and_does_not_erase_old_buildings(self):
        nav=SwarmNavigation()
        with patch('swarm_navigation.MAX_MAP_VOXELS',2):
            nav.remember_obstacles([[0,0,-2],[1,0,-2]])
            before=dict(nav.memory)
            nav.remember_obstacles([[0,0,-2]])
            with self.assertRaisesRegex(AvoidanceError,'保留已有障碍'):
                nav.remember_obstacles([[2,0,-2],[3,0,-2]])
            self.assertEqual(nav.memory,before)
            self.assertEqual(nav.stats['mapped_voxels'],2)

    def test_physics_sweep_cannot_bypass_capacity_or_quantisation(self):
        nav=SwarmNavigation();g=MotionGuard()
        states={'drone':NS(kinematics_estimated=NS(position=NS(x_val=0,y_val=0,z_val=0)))}
        row=np.array([[1,1,3.07,0,0,-1,0,0,.3,0,0,0,0]],dtype=float)
        g.remember(row,'drone',states,{'drone':np.array([0,0,-2])},nav)
        self.assertEqual(len(nav.memory),1)
        self.assertIn((round(3.07/MAP_STEP_M),0,-8),nav.memory)
        self.assertEqual(next(iter(nav.memory.values())),(3.07,0.,-2.))
        with patch('swarm_navigation.MAX_MAP_VOXELS',1):
            row[0,2]=4.1
            with self.assertRaises(AvoidanceError):
                g.remember(row,'drone',states,{'drone':np.array([0,0,-2])},nav)
        self.assertEqual(len(nav.memory),1)

    def test_invalid_sensor_coordinates_fail_without_poisoning_map(self):
        nav=SwarmNavigation();nav.remember_obstacles([[1,0,-2]])
        before=dict(nav.memory)
        for invalid in (float('nan'),float('inf')):
            with self.assertRaises(AvoidanceError):nav.remember_obstacles([[invalid,0,-2]])
            self.assertEqual(nav.memory,before)



class ComplexRouteTests(unittest.TestCase):
    def test_four_drone_chicane_and_return_keep_all_original_goals(self):
        nav=SwarmNavigation()
        slots=np.array([[0,y,0] for y in (-4.5,-1.5,1.5,4.5)])
        start=np.array([0.,0.,-15.]);goal=np.array([60.,0.,-15.])
        names=[f'Drone{i+1}' for i in range(4)]
        points=np.array([[x,y,-15.] for x,low,high in ((15,-40,8),(30,-8,40),(45,-40,8))
                         for y in np.arange(low,high+.1,.25)])
        nav.remember_obstacles(points)
        count=len(nav.memory)
        def sample(t):
            return NS(timestamp=int(t*1e9),kinematics_estimated=NS(linear_velocity=NS(x_val=0,y_val=0,z_val=0)))
        for phase,a,b in ((1,start,goal),(2,goal,start)):
            positions={n:a+slots[i] for i,n in enumerate(names)}
            targets={n:b+slots[i] for i,n in enumerate(names)}
            nav.update({n:sample(phase) for n in names},positions,{n:[0,0,0] for n in names},targets,phase,'move')
            self.assertIsNotNone(nav.path)
            np.testing.assert_allclose(nav.path[0],a)
            np.testing.assert_allclose(nav.path[-1],b)
            self.assertGreater(nav.path[:,1].max(),14.)
            self.assertLess(nav.path[:,1].min(),-14.)
            self.assertTrue(all(nav._route_clear(x,y) for x,y in zip(nav.path,nav.path[1:])))
            self.assertEqual(len(nav.stats['routes'][-1]['formation_offsets_ned_m']),4)
            self.assertEqual(len(nav.memory),count)
            self.assertLessEqual(nav.phase_budget_s,360)
            # Merely planning a route must not mark an airborne phase complete.
            self.assertNotIn(phase,nav.stats['completed_phases'])

class FlyThroughTests(unittest.TestCase):
    def setup_nav(self):
        nav=SwarmNavigation();names=[f'Drone{i+1}' for i in range(4)]
        slots=np.array([[0,y,0] for y in (-4.5,-1.5,1.5,4.5)])
        start=np.array([0.,0.,-2.]);end=np.array([18.,0.,-2.])
        states={n:NS(timestamp=1_000_000_000,kinematics_estimated=NS(
            linear_velocity=NS(x_val=0.,y_val=0.,z_val=0.))) for n in names}
        targets={n:end+slots[i] for i,n in enumerate(names)}
        nav.update(states,{n:start+slots[i] for i,n in enumerate(names)},
                   {n:[1,0,0] for n in names},targets,1,'move')
        nav.path=np.array([[0,0,-2],[6,0,-2],[12,0,-2],[18,0,-2]],dtype=float);nav.index=1
        positions={n:np.array([4.1,0,-2])+slots[i] for i,n in enumerate(names)}
        return nav,names,positions,targets

    def test_straight_waypoint_keeps_velocity_and_guard_target_in_range(self):
        nav,names,p,t=self.setup_nav()
        s={n:NS(timestamp=2_000_000_000,kinematics_estimated=NS(
            linear_velocity=NS(x_val=1.2,y_val=0.,z_val=0.))) for n in names}
        commands,_=nav.update(s,p,{n:[1,0,0] for n in names},t,1,'move')
        self.assertEqual(nav.index,2)
        self.assertTrue(all(v[0]>1.4 for v in commands.values()))
        self.assertEqual(nav.stats['fly_through_waypoints'],1)
        self.assertFalse(nav.stats['completed_phases'])
        for i,n in enumerate(names):
            self.assertLess(np.linalg.norm(nav.path[nav.index]+nav.slots[i]-p[n]),12.)

    def test_corners_reversals_long_legs_and_final_goal_never_fly_through(self):
        nav,names,p,t=self.setup_nav()
        for next_point in ([6,6,-2],[0,0,-2],[20,0,-2],[12,.1,-2]):
            nav.path[2]=next_point
            self.assertFalse(nav._can_fly_through(p))
        nav.path[2]=[12,0,-2];nav.index=3
        self.assertFalse(nav._can_fly_through(p))
        with self.assertRaises(AvoidanceError):nav.complete_phase(1,p)

    def test_all_four_bodies_must_be_near_and_on_the_straight_leg(self):
        nav,names,p,t=self.setup_nav()
        self.assertTrue(nav._can_fly_through(p))
        p[names[-1]][0]-=.2
        self.assertFalse(nav._can_fly_through(p))
        p[names[-1]][0]+=.2;p[names[-1]][1]+=.3
        self.assertFalse(nav._can_fly_through(p))

    def test_collinear_advance_does_not_bypass_physical_wall_hold(self):
        nav,names,p,t=self.setup_nav()
        nav.index=2
        g=MotionGuard();g.ready=set(names)
        states={n:NS(kinematics_estimated=NS(position=NS(x_val=0,y_val=0,z_val=0),
                   linear_velocity=NS(x_val=1.2,y_val=0,z_val=0))) for n in names}
        # Wall hit is relative to each real actor, not a remote route oracle.
        row=np.array([[1,1,7,0,0,-1,0,0,.9,0,0,0,0]],dtype=float)
        with patch.object(g,'read',return_value=row):
            self.assertTrue(g.check(None,states,p,{n:[1.5,0,0] for n in names},nav,{}))
        self.assertIsNone(nav.path)
        self.assertEqual(nav.mode,'braking')
        self.assertTrue(nav.memory)


class RouteCheckRegressionTests(unittest.TestCase):
    def test_clipped_check_matches_full_map_for_arbitrary_slots_and_3d_legs(self):
        from swarm_navigation import MAP_CLEARANCE_M
        rng=np.random.default_rng(20261019)
        nav=SwarmNavigation();nav.goal=np.array([1.,2.,-15.])
        nav.slots=rng.uniform([-9,-9,-1],[9,9,1],(10,3))
        points=rng.uniform([-40,-40,-40],[40,40,0],(10000,3))
        nav.remember_obstacles(points)
        points=np.array(list(nav.memory.values()))
        def reference(a,b):
            delta=b-a
            for slot in nav.slots:
                p=points-slot
                t=np.clip(np.sum((p-a)*delta,axis=1)/max(float(delta@delta),1e-12),0,1)
                if np.any(np.linalg.norm(p-a-t[:,None]*delta,axis=1)<MAP_CLEARANCE_M):return False
            return True
        for i in range(60):
            a=rng.uniform([-30,-30,-30],[30,30,-5]);b=a if i%10==0 else a+rng.uniform(-6,6,3)
            with self.subTest(segment=i):
                self.assertEqual(nav._route_clear(a,b,points),reference(a,b))
                self.assertEqual(nav._route_clear(a,b),reference(a,b))

    def test_envelope_boundary_and_outer_drone_are_preserved(self):
        from swarm_navigation import MAP_CLEARANCE_M
        nav=SwarmNavigation();nav.goal=np.array([10.,0.,-15.])
        nav.slots=np.array([[0.,-4.5,-.2],[0.,4.5,.2]])
        a=np.array([0.,0.,-15.]);b=np.array([6.,0.,-15.])
        for endpoint in (a,b,(a+b)/2):
            for axis in range(3):
                # Includes endpoint caps, vertical climb envelopes and outer slots.
                for sign in (-1,1):
                    p=endpoint+nav.slots[1];p[axis]+=sign*(MAP_CLEARANCE_M-1e-6)
                    self.assertFalse(nav._route_clear(a,b,np.array([p])))
        self.assertTrue(nav._route_clear(a,b,np.empty((0,3))))
        # Two-dimensional callers continue to use the original goal altitude.
        self.assertFalse(nav._route_clear(a[:2],b[:2],np.array([[3,4.5,-14.8]])))


class SensorConfigurationTests(unittest.TestCase):
    def test_long_route_lookahead_keeps_ray_density_and_physical_guard(self):
        from avoidance import LIDAR_SETTINGS
        self.assertEqual(LIDAR_SETTINGS['Range'],30)
        self.assertEqual(LIDAR_SETTINGS['NumberOfChannels'],13)
        self.assertEqual(LIDAR_SETTINGS['MeasurementsPerCycle'],180)
        self.assertEqual(LIDAR_SETTINGS['NumberOfChannels']*LIDAR_SETTINGS['MeasurementsPerCycle'],2340)
        self.assertFalse(LIDAR_SETTINGS['GenerateNoise'])


if __name__ == '__main__':
    unittest.main()
