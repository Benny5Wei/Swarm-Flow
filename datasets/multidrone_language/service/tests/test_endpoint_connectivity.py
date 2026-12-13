"""Native planner regression: nearest endpoint cells can be dead-end pockets."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_navigation import NativeSearch
from volume_navigation import VolumeGrid, search_volume

class EndpointConnectivityTests(unittest.TestCase):
    def test_fifth_connector_reaches_goal_without_changing_endpoints(self):
        start = np.array([0., 0., -3.])
        goal = np.array([8., 0., -3.])
        grid = VolumeGrid([], start, goal, np.zeros((1, 3)), margin=3.)
        # Conservative rasterization can isolate the nearest endpoint cells.
        # Geometry remains clear; these occupied cells may not be erased.
        grid.cells[:] = 1
        candidates = [np.array([-1.,0.,-3.]), np.array([0.,-1.,-3.]),
                      np.array([0.,0.,-4.]), np.array([0.,1.,-3.])]
        for p in candidates:
            grid.cells[tuple(grid.index(p))] = 0
        for x in range(2,9):
            grid.cells[tuple(grid.index([x,0.,-3.]))] = 0
        before = grid.cells.copy()
        path = search_volume(NativeSearch(), grid, start, goal)
        self.assertIsNotNone(path, 'Do not discard the farther verified connector')
        np.testing.assert_array_equal(path[0],start)
        np.testing.assert_array_equal(path[-1],goal)
        np.testing.assert_array_equal(grid.cells,before)
        self.assertTrue(all(grid.geometric_clear(a,b) for a,b in zip(path,path[1:])))


class GeometryEndpointTests(unittest.TestCase):
    def doorway(self, count=1, half_gap=None):
        slots=np.array([[0.,(i-(count-1)/2)*3.,0.] for i in range(count)])
        half_gap=(count-1)*1.5+1.6 if half_gap is None else half_gap
        points=np.array([[0.,y,z] for y in np.r_[np.arange(-half_gap-12.,-half_gap+.01,.2),np.arange(half_gap,half_gap+12.01,.2)] for z in np.arange(-35.,2.,.5)])
        start=np.array([-.5,0.,-6.]);goal=np.array([8.,0.,-3.])
        return VolumeGrid(points,start,goal,slots,margin=3.),start,goal

    def test_real_point_cloud_doorway_all_one_to_ten_teams(self):
        native=NativeSearch()
        for count in range(1,11):
            with self.subTest(count=count):
                grid,start,goal=self.doorway(count);before=grid.cells.copy()
                path=search_volume(native,grid,start,goal)
                self.assertIsNotNone(path)
                np.testing.assert_array_equal(path[0],start);np.testing.assert_array_equal(path[-1],goal)
                np.testing.assert_array_equal(grid.cells,before)
                self.assertTrue(all(grid.geometric_clear(a,b) for a,b in zip(path,path[1:])))
                self.assertTrue(all(grid.clear(a,b) for a,b in zip(path[1:],path[2:])))
                self.assertGreater(grid.connector_search['start_candidates'],4)
                self.assertLessEqual(grid.connector_search['native_searches'],4)
                self.assertLessEqual(grid.connector_search['cells_visited'],grid.cells.size)
                self.assertEqual(grid.radius,1.35)

    def test_narrow_unsafe_doorway_stays_blocked(self):
        grid,start,goal=self.doorway(half_gap=1.2);before=grid.cells.copy()
        self.assertIsNone(search_volume(NativeSearch(),grid,start,goal))
        np.testing.assert_array_equal(grid.cells,before)

    def test_connectors_remain_bounded_and_continuously_clear(self):
        grid,start,goal=self.doorway()
        candidates=grid.connectors(start)
        self.assertGreater(len(candidates),4);self.assertLessEqual(len(candidates),125)
        for p in candidates:
            self.assertLessEqual(float(np.linalg.norm(p-start)),2.)
            self.assertTrue(grid.geometric_clear(start,p));self.assertTrue(grid.clear(p,p))

    def test_no_extra_flood_for_unambiguous_endpoints(self):
        grid=VolumeGrid([],[-8.,0.,-3.],[8.,0.,-3.],np.zeros((1,3)),margin=3.)
        path=search_volume(NativeSearch(),grid,[-8.,0.,-3.],[8.,0.,-3.])
        self.assertIsNotNone(path);self.assertFalse(grid.connector_search['component_filter_used'])
        self.assertEqual(grid.connector_search['cells_visited'],0)

    def test_true_disconnection_does_not_consume_native_search_budget(self):
        grid,start,goal=self.doorway();wall=grid.index([2.,0.,-3.])[0];grid.cells[wall,:,:]=1
        from unittest.mock import patch
        native=NativeSearch()
        with patch.object(native.lib,'swarmformation_astar3d',wraps=native.lib.swarmformation_astar3d) as call:
            self.assertIsNone(search_volume(native,grid,start,goal));call.assert_not_called()

    def test_component_budget_fails_closed_instead_of_proving_no_route(self):
        from volume_navigation import GridCapacityError,MAX_CELLS
        grid,start,goal=self.doorway();starts=grid.connectors(start);goals=grid.connectors(goal)
        with self.assertRaises(GridCapacityError):
            grid.connected_connector_pairs(start,goal,starts,goals,max_visits=1)
        for value in (0,-1,True,1.5,MAX_CELLS+1):
            with self.subTest(value=value),self.assertRaises(ValueError):
                grid.connected_connector_pairs(start,goal,starts,goals,max_visits=value)

    def test_corner_only_contact_is_not_connected(self):
        a=np.array([0.,0.,-3.]);b=np.array([1.,1.,-4.]);other=np.array([-1.,-1.,-4.])
        grid=VolumeGrid([],a,b,np.zeros((1,3)));grid.cells[:]=1
        for p in (a,b,other):grid.cells[tuple(grid.index(p))]=0
        self.assertEqual(grid.connected_connector_pairs(a,b,[a,other],[b]),[])

    def test_goal_connector_candidates_are_not_truncated_either(self):
        # Symmetric conservative pocket example; the actual goal is untouched.
        a=np.array([8.,0.,-3.]);b=np.array([0.,0.,-3.])
        grid=VolumeGrid([],a,b,np.zeros((1,3)),margin=3.);grid.cells[:]=1
        for p in ([-1,0,-3],[0,-1,-3],[0,0,-4],[0,1,-3]):grid.cells[tuple(grid.index(p))]=0
        for x in range(2,9):grid.cells[tuple(grid.index([x,0,-3]))]=0
        path=search_volume(NativeSearch(),grid,a,b)
        self.assertIsNotNone(path);np.testing.assert_array_equal(path[-1],b)
        self.assertTrue(all(grid.geometric_clear(x,y) for x,y in zip(path,path[1:])))

if __name__ == '__main__': unittest.main()
