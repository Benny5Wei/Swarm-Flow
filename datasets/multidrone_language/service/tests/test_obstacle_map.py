"""Spatial indexing must never change the measured obstacle set or clearance."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle_map import SpatialObstacleMap
from swarm_navigation import SwarmNavigation


class SpatialMapTests(unittest.TestCase):
    def test_queries_equal_full_map_including_negative_tile_edges(self):
        rng=np.random.default_rng(19)
        points=np.vstack((rng.uniform(-50,50,(3000,3)),[[4,0,-4],[-4,0,4],[0,0,0]]))
        m=SpatialObstacleMap(enumerate(points))
        for _ in range(70):
            a=rng.uniform(-50,40,3);b=a+rng.uniform(0,20,3)
            expected=points[((points>=a)&(points<=b)).all(axis=1)]
            self.assertEqual(set(map(tuple,m.query(a,b))),set(map(tuple,expected)))
        for p in points[-3:]:
            self.assertEqual(m.query(p,p).tolist(),[p.tolist()])
        self.assertEqual(len(m),len(points))

    def test_cache_tracks_insert_overwrite_delete_and_replacement(self):
        m=SpatialObstacleMap({'a':(0,0,-2)})
        self.assertEqual(len(m.query([-1,-1,-3],[1,1,-1])),1)
        m['a']=(100,0,-2)
        self.assertFalse(len(m.query([-1,-1,-3],[1,1,-1])))
        self.assertEqual(m.query([99,-1,-3],[101,1,-1]).tolist(),[[100,0,-2]])
        m.update({'b':(100.1,0,-2)})
        self.assertEqual(len(m.query([99,-1,-3],[101,1,-1])),2)
        del m['a'];self.assertEqual(len(m),1)
        m.clear();self.assertEqual(m.query([-200]*3,[200]*3).shape,(0,3))
        nav=SwarmNavigation();nav.memory={(0,0,0):(10,0,-2)}
        nav.goal=np.array([20,0,-2]);nav.slots=np.zeros((1,3))
        self.assertFalse(nav._route_clear([5,0,-2],[15,0,-2]))
        nav.memory[(0,0,0)]=(100,0,-2)
        self.assertTrue(nav._route_clear([5,0,-2],[15,0,-2]))

    def test_bad_update_does_not_remove_old_observation(self):
        m=SpatialObstacleMap({'a':(1,2,3)})
        for bad in ((1,2),(1,2,float('nan')),(1,2,float('inf'))):
            with self.assertRaises(ValueError):m['a']=bad
            self.assertEqual(m['a'],(1,2,3))
        for a,b in (([0,0],[1,1]),([0,0,0],[-1,1,1]),([0,0,0],[1,1,float('inf')])):
            with self.assertRaises(ValueError):m.query(a,b)

    def test_more_than_previous_city_capacity_retains_near_and_far_facades(self):
        nav=SwarmNavigation()
        x,y=np.meshgrid(np.arange(600)*.25-100,np.arange(501)*.25+70,indexing='ij')
        points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-2.)))
        nav.remember_obstacles([[-102,0,-2],[102,0,-2]])
        nav.remember_obstacles(points)
        self.assertGreater(len(nav.memory),300000)
        nav.goal=np.array([110,0,-2]);nav.slots=np.zeros((1,3))
        for x in (-102,102):self.assertFalse(nav._route_clear([x-2,0,-2],[x+2,0,-2]))
        before=len(nav.memory)
        nav.observe({'n':np.empty((0,3))},{'n':np.array([300,0,-2])},1)
        self.assertEqual(len(nav.memory),before)
        self.assertEqual(nav.stats['map_query'],'persistent_spatial_tiles')


if __name__ == '__main__':unittest.main()
