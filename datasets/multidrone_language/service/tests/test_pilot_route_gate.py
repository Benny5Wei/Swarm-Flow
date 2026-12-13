import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from airborne_start import verify_atomic_corridors


class LiveRouteGateTests(unittest.TestCase):
    def setUp(self):
        self.c = MagicMock()
        self.origins = {'Drone1':[0,0,-5],'Drone2':[3,0,-5],'Drone3':[6,0,-5]}
        self.c.listVehicles.return_value=list(self.origins)
        self.c.getMultirotorState.return_value=NS(kinematics_estimated=NS(position=NS(x_val=0,y_val=0,z_val=0)))
        self.row=[1,0,0,0,0,0,0,0,1,0,0,0,0]
        self.c.client.call.return_value=[self.row[:],self.row[:]]
        self.plan={'request':{'scene_id':'citysample','atomic_spec':{'spawn_ref':{'id':'fixture'}},'capture':{'obstacle_avoidance_enabled':True}},
                   'collection_type':'type1','phases':[{'targets':self.origins.copy()}]}

    def check(self):
        evidence={}
        verify_atomic_corridors(self.c,self.plan,self.origins,evidence)
        self.assertTrue(evidence['pass'])
        self.assertEqual(set(evidence['vehicles']),set(self.origins))

    def test_measures_entire_fleet(self):self.check()

    def test_static_hit_blocks(self):
        self.c.client.call.return_value[1][1]=1
        with self.assertRaises(RuntimeError):self.check()

    def test_crossing_blocks(self):
        targets=self.plan['phases'][0]['targets']
        targets['Drone1'],targets['Drone2']=targets['Drone2'],targets['Drone1']
        with self.assertRaises(ValueError):self.check()

    def test_invalid_actor_or_long_sweep_blocks(self):
        self.c.client.call.return_value[0][10]=3
        with self.assertRaises(RuntimeError):self.check()
        self.c.client.call.return_value[0][10]=0
        self.plan['phases'][0]['targets']['Drone1']=[13,0,-5]
        with self.assertRaises(RuntimeError):self.check()
