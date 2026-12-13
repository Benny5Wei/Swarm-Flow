"""Synthetic-only environment tests: no RPC and no flight commands."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'landmark_environment.py'
spec = importlib.util.spec_from_file_location('landmark_environment_under_test', PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def vector(x=0,y=0,z=0):
    return NS(x_val=x,y_val=y,z_val=z)
def quaternion(x=0,y=0,z=0,w=1):
    return NS(x_val=x,y_val=y,z_val=z,w_val=w)
def pose(p=None,q=None):
    return NS(position=p or vector(),orientation=q or quaternion())
API = NS(Vector3r=vector, Quaternionr=quaternion, Pose=pose)

class FakeClient:
    def __init__(self):
        self.paused=True
        self.objects={}
        self.assets=['TestMesh']
        self.spawn_calls=[]
        self.set_calls=[]
    def simIsPause(self): return self.paused
    def simListSceneObjects(self, pattern):
        return [n for n in self.objects if n.startswith(m.PREFIX)]
    def simListAssets(self): return self.assets
    def simGetObjectPose(self,name): return self.objects[name][0]
    def simGetObjectScale(self,name): return self.objects[name][1]
    def simSpawnObject(self,name,asset,p,s,physics,blueprint):
        assert name not in self.objects
        self.spawn_calls.append((name,asset,physics,blueprint))
        self.objects[name]=[p,s]
        return name
    def simSetObjectPose(self,name,p,teleport):
        self.objects[name][0]=p
        self.set_calls.append(('pose',name))
        return True
    def simSetObjectScale(self,name,s):
        self.objects[name][1]=s
        self.set_calls.append(('scale',name))
        return True
    def simDestroyObject(self,name):
        del self.objects[name]
        return True

class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.layout={'schema':'coordinate-landmark-environment-v1','enabled':True,
            'scene_id':'citysample','map_asset':'/Game/Map/Big_City_LVL',
            'environment_id':'synthetic','spawn':{'world_ned_m':[-118.,-6.,4.5]},
            'landmarks':[{'id':'test','actor_name':'LMHubV1_test','asset':'TestMesh',
                'position':[1.,2.,3.],'scale':[1.,1.,1.],'yaw_degrees':193.09,
                'approach_world_ned_m':[-3.,2.,-1.]}]}
        self.request={'scene_id':'citysample','drone_count':1,
            'spawn_positions_ned_m':[{'vehicle_name':'Drone1','x':-118.,'y':-6.,'z':4.5}]}
        self.c=FakeClient()
    def apply(self): return m.apply_layout(self.c,self.layout,API)
    def test_validates(self): self.assertIs(m.validate(self.layout),self.layout)
    def test_creates_physics_disabled_and_reads_back(self):
        result=self.apply()
        self.assertTrue(result['all_match'])
        self.assertEqual(self.c.spawn_calls,[('LMHubV1_test','TestMesh',False,False)])
        self.assertFalse(result['visual_processing_enabled'])
    def test_repeat_is_noop(self):
        self.apply(); result=self.apply()
        self.assertFalse(result['changed']); self.assertEqual(len(self.c.spawn_calls),1)
        self.assertEqual(self.c.set_calls,[])
    def test_repositions_only_reserved_actor(self):
        self.apply(); self.c.objects['OriginalBuilding']=[pose(),vector(1,1,1)]
        self.c.objects['LMHubV1_test'][0].position.x_val=10
        self.assertTrue(self.apply()['all_match'])
        self.assertEqual(self.c.objects['OriginalBuilding'][0].position.x_val,0)
    def test_missing_asset_fails_before_spawn(self):
        self.c.assets=[]
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
        self.assertEqual(self.c.spawn_calls,[])
    def test_not_paused_fails(self):
        self.c.paused=False
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
    def test_ownership_rejects_original_actor_names(self):
        self.layout['landmarks'][0]['actor_name']='OriginalBuilding'
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
    def test_duplicate_actor_rejected(self):
        self.layout['landmarks']*=2
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
    def test_nonfinite_coordinates_rejected(self):
        self.layout['landmarks'][0]['position'][0]=float('nan')
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
    def test_negative_scale_rejected(self):
        self.layout['landmarks'][0]['scale'][0]=-1
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
    def test_opposite_quaternion_equivalent(self):
        self.apply()
        q=self.c.objects['LMHubV1_test'][0].orientation
        for field in ('x_val','y_val','z_val','w_val'): setattr(q,field,-getattr(q,field))
        self.assertFalse(self.apply()['changed'])
    def test_unexpected_owned_suffix_fails(self):
        self.c.objects['LMHubV1_test_1']=[pose(),vector(1,1,1)]
        with self.assertRaises(m.LandmarkEnvironmentError): self.apply()
    def test_remove_only_exact_owned_names(self):
        self.apply(); self.c.objects['OriginalBuilding']=[pose(),vector(1,1,1)]
        self.assertEqual(m.remove_layout(self.c,self.layout)['removed'],['LMHubV1_test'])
        self.assertIn('OriginalBuilding',self.c.objects)
    def test_spawn_scope(self):
        self.assertTrue(m.matches_request(self.layout,self.request))
        for key,val in [('drone_count',3),('scene_id','soulcity')]:
            req={**self.request,key:val}
            self.assertFalse(m.matches_request(self.layout,req))
        req=copy.deepcopy(self.request); req['spawn_positions_ned_m'][0]['x']=-100
        self.assertFalse(m.matches_request(self.layout,req))
    def test_disabled_or_absent_config_noop(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(m.ensure_environment(self.c,d,self.request))
            p=Path(d)/m.CONFIG; p.parent.mkdir(parents=True)
            p.write_text(json.dumps({**self.layout,'enabled':False}))
            self.assertIsNone(m.ensure_environment(self.c,d,self.request))
    def test_other_spawn_does_not_touch_simulator(self):
        with patch.object(m,'load_layout',return_value=self.layout):
            self.assertIsNone(m.ensure_environment(None,'unused',{**self.request,'drone_count':3}))
    def test_recreates_after_scene_reload(self):
        self.apply(); self.c.objects.clear()
        result=self.apply()
        self.assertTrue(result['all_match']); self.assertEqual(result['created'],['LMHubV1_test'])

if __name__=='__main__': unittest.main()
