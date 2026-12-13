"""Diagnostic-only regressions: no route claims, weakened geometry, or goal rewrites."""
from pathlib import Path
import sys,unittest
from unittest.mock import Mock,patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError
from volume_navigation import VolumeGrid,GridCapacityError,MAX_CELLS
from swarm_navigation import SwarmNavigation

class RouteDiagnosticTests(unittest.TestCase):
    start=np.array([-6.,0.,-3.]);goal=np.array([0.,0.,-3.])
    def grid(self, enclosed=False):
        grid=VolumeGrid([],self.start,self.goal,[[0,0,0]],margin=10.)
        if enclosed:
            x,y,_=grid.index(self.goal)
            grid.cells[x-3:x+4,y-3,:]=1;grid.cells[x-3:x+4,y+3,:]=1
            grid.cells[x-3,y-3:y+4,:]=1;grid.cells[x+3,y-3:y+4,:]=1
        return grid
    def test_closed_goal_is_reported_only_as_measured_domain(self):
        grid=self.grid(True);before=grid.cells.copy();goal=self.goal.copy()
        d=grid.no_route_diagnostic(self.start,self.goal)
        self.assertEqual(d['reason'],'goal_region_disconnected_in_observed_3d_map')
        self.assertTrue(d['goal_region_enclosed_in_observed_domain']);self.assertFalse(d['global_impossibility_proven'])
        self.assertFalse(d['diagnostic_budget_exhausted']);self.assertIn('可能',d['suggestion'])
        np.testing.assert_array_equal(before,grid.cells);np.testing.assert_array_equal(goal,self.goal)
    def test_connected_grid_is_not_flight_success(self):
        d=self.grid().no_route_diagnostic(self.start,self.goal)
        self.assertTrue(d['start_connector_in_goal_component']);self.assertFalse(d['goal_region_enclosed_in_observed_domain'])
        self.assertEqual(d['reason'],'no_route_within_bounded_3d_observed_map');self.assertNotIn('pass',d)
    def test_open_boundary_is_not_enclosure(self):
        grid=self.grid();x=grid.index([-3,0,-3])[0];grid.cells[x,:,:]=1
        d=grid.no_route_diagnostic(self.start,self.goal)
        self.assertFalse(d['start_connector_in_goal_component']);self.assertTrue(d['goal_component_touches_xy_boundary'])
        self.assertFalse(d['goal_region_enclosed_in_observed_domain'])
    def test_diagnostic_capacity_cannot_prove_enclosure(self):
        d=self.grid(True).no_route_diagnostic(self.start,self.goal,max_visits=1)
        self.assertEqual(d['reason'],'diagnostic_capacity_exhausted');self.assertFalse(d['goal_region_enclosed_in_observed_domain'])
        self.assertEqual(d['goal_component_cells_visited'],1)
    def test_budget_values_are_bounded_and_strict(self):
        grid=self.grid()
        for n in (0,-1,MAX_CELLS+1,True,1.5):
            with self.subTest(n=n),self.assertRaises(ValueError):grid.no_route_diagnostic(self.start,self.goal,max_visits=n)
    def test_missing_goal_connector_not_claimed_physically_occupied(self):
        grid=self.grid()
        with patch.object(grid,'connectors',side_effect=[[self.start],[]]):d=grid.no_route_diagnostic(self.start,self.goal)
        self.assertEqual(d['reason'],'no_verified_goal_connector_3d');self.assertFalse(d['global_impossibility_proven'])
    def test_missing_start_connector_not_claimed_goal_enclosed(self):
        grid=self.grid()
        with patch.object(grid,'connectors',side_effect=[[],[self.goal]]):d=grid.no_route_diagnostic(self.start,self.goal)
        self.assertEqual(d['reason'],'no_verified_start_connector_3d')
    def test_verified_exact_endpoint_connector_survives_rounding(self):
        grid=self.grid();grid.cells[tuple(grid.index(self.goal))]=1
        self.assertFalse(grid.clear(self.goal,self.goal));self.assertTrue(grid.connectors(self.goal))
        d=grid.no_route_diagnostic(self.start,self.goal)
        self.assertNotEqual(d['reason'],'no_verified_goal_connector_3d');self.assertTrue(d['start_connector_in_goal_component'])
    def nav(self):
        nav=SwarmNavigation();nav.allow_ascent=True;nav.names=['Drone1'];nav.slots=np.zeros((1,3));nav.goal=self.goal.copy()
        nav.phase=3;nav.phase_started=0;nav.native.search=Mock(return_value=None)
        nav._grid=Mock(return_value=Mock(step=.5,clear=Mock(return_value=True)))
        return nav
    def test_only_terminal_failure_gets_diagnostic(self):
        nav=self.nav();grid=self.grid(True)
        with patch('swarm_navigation.VolumeGrid',return_value=grid),patch('swarm_navigation.search_volume',return_value=None),patch.object(grid,'no_route_diagnostic',wraps=grid.no_route_diagnostic) as diagnostic:
            nav._plan({'Drone1':self.start},0);nav._plan({'Drone1':self.start},4);diagnostic.assert_not_called()
            with self.assertRaisesRegex(AvoidanceError,'请核对场景中的原终点'):nav._plan({'Drone1':self.start},6)
            diagnostic.assert_called_once();self.assertEqual(nav.stats['last_no_route']['reason'],'goal_region_disconnected_in_observed_3d_map')
        np.testing.assert_array_equal(nav.goal,self.goal);self.assertEqual(nav.wait_since,0)
    def test_search_capacity_takes_precedence_over_enclosure(self):
        nav=self.nav();nav.wait_since=0;grid=self.grid(True)
        with patch('swarm_navigation.VolumeGrid',side_effect=[grid,grid,GridCapacityError('capacity')]),patch('swarm_navigation.search_volume',return_value=None):
            with self.assertRaisesRegex(AvoidanceError,'部分候选搜索域超出固定预算'):nav._plan({'Drone1':self.start},6)
        self.assertEqual(nav.stats['last_no_route']['reason'],'bounded_search_capacity_exhausted')
        d=nav.stats['last_no_route']
        self.assertTrue(d['search_domains_incomplete']);self.assertFalse(d['global_impossibility_proven'])
        self.assertNotIn('goal_region_enclosed_in_observed_domain',d);self.assertNotIn('suggestion',d)
        self.assertTrue(d['last_completed_domain_diagnostic']['goal_region_enclosed_in_observed_domain'])

if __name__=='__main__':unittest.main()
