import copy, json, math, os, sys, unittest
from pathlib import Path
ROOT=Path(os.environ.get('LANDMARK_TEST_ROOT',Path(__file__).resolve().parents[2]));sys.path.insert(0,str(ROOT/'service'))
from planner import compile_plan,InputError
from landmark_environment import load_layout,matches_request,validate,LandmarkEnvironmentError

def request(n=3,target='长椅',formation='V字'):
 return {'scene_id':'citysample','instruction_class':'F','instruction':f'{n}架无人机{formation}编队起飞4米，飞向{target}，悬停3秒，返回出生点，然后落地。','drone_count':n,'spawn_positions_ned_m':[{'vehicle_name':f'Drone{i+1}','x':-118.,'y':-6.+3*i,'z':4.5} for i in range(n)],'safety_confirmed':True,'capture':{'third_person_native_resolution':'1920×1080','fpv_native_resolution':'1920×1080','obstacle_avoidance_enabled':True}}
class MultiDroneLandmarkTests(unittest.TestCase):
 def test_two_and_three_drone_all_targets(self):
  for n in (3,):
   for name in ('长椅','圆顶报刊亭','邮箱','公交候车亭'):
    with self.subTest(n=n,target=name):
     raw=request(n,name);original=copy.deepcopy(raw);p=compile_plan(raw);r=p['instruction_resolution'];self.assertEqual(raw,original);self.assertEqual(p['request']['instruction'],raw['instruction']);self.assertFalse(r['visual_processing_enabled']);self.assertEqual(r['goal_reference'],'formation_centroid_xy');self.assertGreaterEqual(r['minimum_planned_horizontal_separation_m'],3)
     goals=p['phases'][r['arrival_hover_phase_index']]['targets'];self.assertEqual(len(goals),n)
     for axis in (0,1):self.assertAlmostEqual(sum(g[axis] for g in goals.values())/n,r['goal_world_ned_xy_m'][axis])
     for i,spawn in enumerate(raw['spawn_positions_ned_m']):
      v=spawn['vehicle_name'];self.assertEqual(goals[v][:2],r['per_vehicle_goal_world_ned_xy_m'][v]);self.assertEqual(p['phases'][-1]['targets'][v][:2],[spawn['x'],spawn['y']])
     numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction'];self.assertEqual(p['phases'],compile_plan(numeric)['phases'])
 def test_count_mismatch_rejected(self):
  raw=request(3);raw['instruction']=raw['instruction'].replace('3架','2架');raw['drone_count']=2;raw['spawn_positions_ned_m']=raw['spawn_positions_ned_m'][:2]
  with self.assertRaises(InputError):compile_plan(raw)
 def test_chinese_counts(self):
  for n,ch in [(3,'三')]:
   raw=request(n);raw['instruction']=raw['instruction'].replace(f'{n}架',ch+'架');self.assertEqual(compile_plan(raw)['instruction_resolution']['drone_count'],n)
 def test_registered_four_drone_accepted(self):
  raw=request(3);raw['instruction']=raw['instruction'].replace('3架','4架');raw['drone_count']=4;raw['spawn_positions_ned_m'].append({'vehicle_name':'Drone4','x':-118.,'y':3.,'z':4.5})
  self.assertEqual(compile_plan(raw)['instruction_resolution']['drone_count'],4)
 def test_unregistered_spawn_rejected(self):
  raw=request(3);raw['spawn_positions_ned_m'][1]['y']+=.25
  with self.assertRaises(InputError):compile_plan(raw)
 def test_stale_fingerprint_rejected(self):
  raw=request(3);raw['landmark_resolution_sha256']=compile_plan(raw)['instruction_resolution']['resolution_sha256'];raw['instruction']=raw['instruction'].replace('长椅','邮箱')
  with self.assertRaises(InputError):compile_plan(raw)
 def test_visual_context_rejected(self):
  raw=request(3);raw['visual_context']={}
  with self.assertRaises(InputError):compile_plan(raw)
 def test_unknown_actions_rejected(self):
  raw=request(3);raw['instruction']=raw['instruction'].replace('悬停3秒','绕地标飞行一圈，悬停3秒')
  with self.assertRaises(InputError):compile_plan(raw)
 def test_environment_matches_registered_profiles_only(self):
  layout=load_layout(ROOT)
  self.assertTrue(matches_request(layout,request(3)))
  self.assertTrue(matches_request(layout,request(4)));self.assertFalse(matches_request(layout,request(7)))
 def test_environment_rejects_close_spawns(self):
  layout=copy.deepcopy(load_layout(ROOT));layout['spawn_profiles'][0]['spawn_positions_ned_m'][1]['y']=-5
  with self.assertRaises(LandmarkEnvironmentError):validate(layout)
 def test_environment_rejects_invalid_reference(self):
  layout=copy.deepcopy(load_layout(ROOT));layout['spawn_profiles'][0]['reference']='common_point'
  with self.assertRaises(LandmarkEnvironmentError):validate(layout)
if __name__=='__main__':unittest.main()
