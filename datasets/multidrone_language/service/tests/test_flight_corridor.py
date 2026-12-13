from pathlib import Path
import sys,unittest
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flight_corridor import FlightCorridor,MAX_TRACE_POINTS
from swarm_navigation import SwarmNavigation

class CorridorTests(unittest.TestCase):
    def make(self,count=5):
        c=FlightCorridor();names=[f'Drone{i+1}' for i in range(count)]
        slots=np.array([[0,3*i,0] for i in range(count)],dtype=float);slots-=slots.mean(axis=0)
        c.begin(names,slots,3)
        for x in np.arange(0,20.01,.5):
            positions={n:slot+[x,0,-10] for n,slot in zip(names,slots)};c.record(positions)
        c.finish(positions);return c,names,slots
    def test_one_to_ten_reverse_exact_goals_bounded_legs(self):
        for count in range(1,11):
            c,n,s=self.make(count);p=c.reverse_candidate([20,0,-10],[0,0,-10],n,s,lambda a,b:True)
            np.testing.assert_array_equal(p[0],[20,0,-10]);np.testing.assert_array_equal(p[-1],[0,0,-10])
            self.assertLessEqual(np.linalg.norm(np.diff(p,axis=0),axis=1).max(),6.)
    def test_new_obstacle_invalidates_previous_success(self):
        c,n,s=self.make();self.assertIsNone(c.reverse_candidate([20,0,-10],[0,0,-10],n,s,lambda a,b:not min(a[0],b[0])<=10<=max(a[0],b[0])))
    def test_no_endpoint_or_formation_rewriting(self):
        c,n,s=self.make()
        self.assertIsNone(c.reverse_candidate([20,0,-10],[1,0,-10],n,s,lambda a,b:True))
        self.assertIsNone(c.reverse_candidate([20,0,-10],[0,0,-10],n,s*2,lambda a,b:True))
        self.assertIsNone(c.reverse_candidate([20,3,-10],[0,0,-10],n,s,lambda a,b:True))
    def test_incomplete_or_deformed_flight_is_not_a_corridor(self):
        c=FlightCorridor();c.begin(['a','b'],np.array([[0,0,0],[0,3,0]])-np.array([0,1.5,0]),0)
        c.record({'a':[0,0,-10],'b':[0,3,-10]});self.assertIsNone(c.completed)
        c.record({'a':[1,0,-10],'b':[1,5,-10]});c.finish({'a':[2,0,-10],'b':[2,3,-10]});self.assertIsNone(c.completed)
    def test_trace_budget_is_not_extended(self):
        c=FlightCorridor();c.begin(['a'],np.zeros((1,3)),0)
        for i in range(MAX_TRACE_POINTS+1):c.record({'a':[float(i),0,-10]})
        c.finish({'a':[float(MAX_TRACE_POINTS),0,-10]});self.assertIsNone(c.completed)
    def test_replan_can_connect_to_nearby_flown_corridor(self):
        c,n,s=self.make();p=c.reverse_candidate([12,.5,-10],[0,0,-10],n,s,lambda a,b:True)
        np.testing.assert_array_equal(p[0],[12,.5,-10]);np.testing.assert_array_equal(p[-1],[0,0,-10])

class MapMotionTests(unittest.TestCase):
    def setup_nav(self):
        nav=SwarmNavigation();nav.enabled=True
        states={'a':NS(kinematics_estimated=NS(linear_velocity=NS(x_val=1.,y_val=0.,z_val=0.)))}
        return nav,states,{'a':[0.,0.,-10.]}
    def test_brakes_before_entering_planner_envelope(self):
        n,s,p=self.setup_nav();n.remember_obstacles([[1.5,1.4,-10.]])
        self.assertTrue(n.map_motion_blocked(s,p,{'a':[1.,0.,0.]}))
    def test_checks_actual_velocity_even_when_command_is_zero(self):
        n,s,p=self.setup_nav();n.remember_obstacles([[2.,0.,-10.]])
        self.assertTrue(n.map_motion_blocked(s,p,{'a':[0.,0.,0.]}))
    def test_no_false_hold_for_distant_obstacles_or_disabled_navigation(self):
        n,s,p=self.setup_nav();n.remember_obstacles([[5.,0.,-10.]])
        self.assertFalse(n.map_motion_blocked(s,p,{'a':[1.,0.,0.]}));n.enabled=False
        n.remember_obstacles([[0.,0.,-10.]]);self.assertFalse(n.map_motion_blocked(s,p,{'a':[1.,0.,0.]}))
if __name__=='__main__':unittest.main()
