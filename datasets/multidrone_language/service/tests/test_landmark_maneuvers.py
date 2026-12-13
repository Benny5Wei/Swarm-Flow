import copy,json,math,os,sys,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(os.environ.get('LANDMARK_TEST_ROOT',Path(__file__).resolve().parents[2]));sys.path.insert(0,str(ROOT/'service'))
from planner import compile_plan,InputError
from landmark_environment import load_layout
from single_target_test_helpers import numeric_phases

def request(n=4,formation='横向一字',target='长椅',action='near_land',side='右'):
 text=f'{n}架无人机{formation}编队起飞4米，'
 text+=(f'飞向{target}，悬停3秒，然后在该地标附近着陆。' if action=='near_land' else f'从{side}侧绕过{target}，悬停3秒，返回出生点，然后落地。')
 return {'scene_id':'citysample','instruction_class':'F','instruction':text,'drone_count':n,'spawn_positions_ned_m':copy.deepcopy(next(x['spawn_positions_ned_m'] for x in load_layout(ROOT)['spawn_profiles'] if x['drone_count']==n)),'safety_confirmed':True,'capture':{'third_person_native_resolution':'1920×1080','fpv_native_resolution':'1920×1080','obstacle_avoidance_enabled':True}}

class ManeuverTests(unittest.TestCase):
 def test_matrix_original_label_and_numeric_equivalence(self):
  for n,f in [(4,'横向一字'),(4,'纵队'),(5,'V字'),(6,'圆形')]:
   for target in ['长椅','邮箱','圆顶报刊亭','公交候车亭']:
    for action in ['near_land','bypass']:
     with self.subTest(n=n,f=f,target=target,action=action):
      raw=request(n,f,target,action);before=copy.deepcopy(raw);p=compile_plan(raw);r=p['instruction_resolution'];self.assertEqual(raw,before);self.assertEqual(p['request']['instruction'],raw['instruction']);self.assertEqual(r['task_kind'],action)
      numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction'];self.assertEqual(numeric_phases(p),compile_plan(numeric)['phases'])
      self.assertEqual(r['target_framing']['active_phase_indices'],[i for i,p0 in enumerate(p['phases']) if p0.get('camera_mode')=='target'] if action=='near_land' else r['outbound_phase_indices']+[r['arrival_hover_phase_index']]);self.assertEqual(p['phases'][r['arrival_hover_phase_index']]['kind'],'hover')
      self.assertTrue(all(p['phases'][i]['kind']=='move' for i in r['outbound_phase_indices']));self.assertFalse(r['visual_processing_enabled']);self.assertTrue(r['obstacle_avoidance_required'])
 def test_explicit_height_preserves_label_and_numeric_equivalence(self):
  for height in [6,8]:
   with self.subTest(height=height):
    raw=request(4,'横向一字','圆顶报刊亭','bypass');low=compile_plan(raw)
    raw['instruction']=raw['instruction'].replace('起飞4米',f'起飞{height}米');high=compile_plan(raw)
    r=high['instruction_resolution'];self.assertEqual(high['request']['instruction'],raw['instruction'])
    self.assertIn(f'起飞{height}米',r['numeric_instruction']);self.assertFalse(r['visual_processing_enabled'])
    self.assertTrue(r['obstacle_avoidance_required']);self.assertEqual(r['task_kind'],'bypass')
    numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction'];self.assertEqual(high['phases'],compile_plan(numeric)['phases'])
    for a,b in zip(low['phases'],high['phases']):
     for name,t in a['targets'].items():
      self.assertEqual(t[:2],b['targets'][name][:2])
      if a['kind']!='land':self.assertAlmostEqual(t[2]-b['targets'][name][2],height-4)
    self.assertNotEqual(low['instruction_resolution']['resolution_sha256'],r['resolution_sha256'])
    raw['landmark_resolution_sha256']=low['instruction_resolution']['resolution_sha256']
    with self.assertRaises(InputError):compile_plan(raw)
 def test_near_land_does_not_return_or_reform(self):
  p=compile_plan(request());r=p['instruction_resolution'];self.assertFalse(r['return_to_spawn']);self.assertIsNone(r['reformation_before_landing']);self.assertFalse(r['near_landing_site_verified'])
  # Near-land is bounded around the registered per-vehicle endpoint, not an
  # unrelated 8m Actor radius that predates bounded staging offsets.
  for n,t in p['phases'][-1]['targets'].items():
   self.assertEqual(t[:2],p['phases'][-2]['targets'][n][:2])
   for actual,expected in zip(t[:2],r['per_vehicle_landing_staging_world_ned_xy_m'][n]):self.assertAlmostEqual(actual,expected,places=10)
   self.assertEqual(p['phases'][r['arrival_hover_phase_index']]['targets'][n][:2],r['per_vehicle_goal_world_ned_xy_m'][n])
  self.assertEqual(r['landing_policy'],'whole_fleet_nearby_landing_with_centroid_gate');self.assertEqual(p['terminal_contract']['landing_centroid_tolerance_m'],.5)
 def test_bypass_reaches_far_side_and_preserves_clearance_for_each_vehicle(self):
  for side in ['左','右']:
   p=compile_plan(request(4,'纵队','圆顶报刊亭','bypass',side));r=p['instruction_resolution'];cat=json.loads((ROOT/'config/landmarks/citysample.json').read_text());b=next(x for x in cat['landmarks'] if x['landmark_id']==r['landmark_id'])['teacher_metadata']['measured_bounds'];c,e=b['center_world_ned_m'],b['extent_m'];last=p['phases'][r['arrival_hover_phase_index']]['targets'];self.assertTrue(all(t[0]>c[0]+e[0] for t in last.values()))
   for i in r['outbound_phase_indices']:
    start=p['phases'][i-1]['targets'];end=p['phases'][i]['targets']
    for n in start:
     for j in range(51):
      q=[start[n][k]+(end[n][k]-start[n][k])*j/50 for k in range(2)];d=math.hypot(max(abs(q[0]-c[0])-e[0],0),max(abs(q[1]-c[1])-e[1],0));self.assertGreaterEqual(d,2-1e-6)
   for spawn in p['request']['spawn_positions_ned_m']:
    for actual,expected in zip(p['phases'][-1]['targets'][spawn['vehicle_name']][:2],[spawn['x'],spawn['y']]):self.assertAlmostEqual(actual,expected,places=9)
 def catalog_with_extra(self,extra,omit=False):
  cat=json.loads((ROOT/'config/landmarks/citysample.json').read_text())
  record=next(x for x in cat['landmarks'] if x['landmark_id']=='citysample.landmark_hub_v1.newsstand')
  if omit:record['teacher_metadata'].pop('bypass_standoff_extra_m',None)
  else:record['teacher_metadata']['bypass_standoff_extra_m']=extra
  return cat
 def plan_with_extra(self,raw,extra,omit=False):
  with patch('map_landmark_instruction.load_catalog',return_value=self.catalog_with_extra(extra,omit)):
   return compile_plan(raw)
 def test_bypass_extra_only_extends_far_side(self):
  for side in ['左','右']:
   raw=request(3,'三角','圆顶报刊亭','bypass',side)
   a=self.plan_with_extra(raw,0)['instruction_resolution'];b=self.plan_with_extra(raw,3)['instruction_resolution']
   self.assertEqual(a['original_instruction'],b['original_instruction'])
   self.assertEqual(a['actor_world_ned_m'],b['actor_world_ned_m'])
   self.assertEqual(a['target_framing'],b['target_framing'])
   self.assertAlmostEqual(b['goal_world_ned_xy_m'][0]-a['goal_world_ned_xy_m'][0],3)
   self.assertEqual(a['goal_world_ned_xy_m'][1],b['goal_world_ned_xy_m'][1])
   self.assertEqual(b['bypass_standoff_extra_m'],3)
   self.assertNotEqual(a['resolution_sha256'],b['resolution_sha256'])
   self.assertEqual(self.plan_with_extra(raw,0)['phases'],self.plan_with_extra(raw,0,omit=True)['phases'])
 def test_bypass_extra_rejects_invalid_metadata(self):
  for value in [True,False,'3',None,[],{},-0.1,20.01,float('nan'),float('inf'),-float('inf')]:
   with self.subTest(value=repr(value)):
    with self.assertRaisesRegex(InputError,'绕行安全停靠增量'):
     self.plan_with_extra(request(3,'三角','圆顶报刊亭','bypass'),value)
  for value in [0,3.0,20]:
   self.plan_with_extra(request(3,'三角','圆顶报刊亭','bypass'),value)
 def test_extra_does_not_change_near_land_or_roundtrip_phases(self):
  raw=request(3,'三角','圆顶报刊亭','near_land')
  for text in [raw['instruction'], '3架无人机三角编队起飞4米，飞向圆顶报刊亭，悬停3秒，返回出生点，然后落地。']:
   raw['instruction']=text
   a=self.plan_with_extra(raw,0);b=self.plan_with_extra(raw,3)
   self.assertEqual(a['phases'],b['phases'])
   self.assertIsNone(b['instruction_resolution']['bypass_standoff_extra_m'])
 def test_extra_change_rejects_stale_preview(self):
  raw=request(3,'三角','圆顶报刊亭','bypass')
  raw['landmark_resolution_sha256']=self.plan_with_extra(raw,0)['instruction_resolution']['resolution_sha256']
  with self.assertRaises(InputError):self.plan_with_extra(raw,3)
 def plan_with_landing_offset(self,raw,offset,key='4:line'):
  cat=json.loads((ROOT/'config/landmarks/citysample.json').read_text())
  record=next(x for x in cat['landmarks'] if x['landmark_id']=='citysample.landmark_hub_v1.bench')
  record['teacher_metadata']['near_landing_staging_offsets_m']={key:offset}
  with patch('map_landmark_instruction.load_catalog',return_value=cat):return compile_plan(raw)
 def test_near_landing_staging_keeps_task_label_and_runtime_guards(self):
  raw=request();a=self.plan_with_landing_offset(raw,[0,0]);b=self.plan_with_landing_offset(raw,[0,4]);ar=a['instruction_resolution'];br=b['instruction_resolution']
  self.assertEqual(b['request']['instruction'],raw['instruction']);self.assertEqual(br['task_kind'],'near_land')
  self.assertFalse(br['return_to_spawn']);self.assertFalse(br['near_landing_site_verified']);self.assertEqual(br['landing_policy'],ar['landing_policy'])
  self.assertEqual(br['actor_world_ned_m'],ar['actor_world_ned_m']);self.assertEqual(br['target_framing']['look_at_world_ned_m'],ar['target_framing']['look_at_world_ned_m'])
  self.assertEqual(br['near_landing_staging_offset_xy_m'],[0,4])
  for name,a_goal in a['phases'][-1]['targets'].items():
   b_goal=b['phases'][-1]['targets'][name]
   self.assertAlmostEqual(b_goal[0],a_goal[0]);self.assertAlmostEqual(b_goal[1]-a_goal[1],4)
   self.assertEqual(b_goal[:2],b['phases'][-2]['targets'][name][:2])
  numeric=copy.deepcopy(raw);numeric['instruction']=br['numeric_instruction'];self.assertEqual(numeric_phases(b),compile_plan(numeric)['phases'])
 def test_near_landing_staging_invalid_values_rejected(self):
  for v in [None,True,{},'0,4',[],[0],[0,0,0],[True,0],['0',4],[0,float('nan')],[0,float('inf')],[.01,0],[0,4.01],[-3,3]]:
   with self.subTest(value=repr(v)):
    with self.assertRaisesRegex(InputError,'附近着陆集结偏移'):self.plan_with_landing_offset(request(),v)
 def test_near_landing_staging_is_per_count_formation_and_task(self):
  raw=request(3,'三角');a=self.plan_with_landing_offset(raw,[0,0]);b=self.plan_with_landing_offset(raw,[0,4]);self.assertEqual(a['phases'],b['phases'])
  for text in ['4架无人机横向一字编队起飞4米，飞向长椅，悬停3秒，返回出生点，然后落地。','4架无人机横向一字编队起飞4米，从右侧绕过长椅，悬停3秒，返回出生点，然后落地。']:
   raw=request();raw['instruction']=text;a=self.plan_with_landing_offset(raw,[0,0]);b=self.plan_with_landing_offset(raw,[0,4]);self.assertEqual(a['phases'],b['phases']);self.assertIsNone(b['instruction_resolution']['near_landing_staging_offset_xy_m'])
 def test_near_landing_staging_rejects_stale_preview(self):
  raw=request();raw['landmark_resolution_sha256']=self.plan_with_landing_offset(raw,[0,0])['instruction_resolution']['resolution_sha256']
  with self.assertRaises(InputError):self.plan_with_landing_offset(raw,[0,4])
 def test_four_v_staging_numeric_equivalence_and_known_endpoints(self):
  raw=request(4,'V字');p=self.plan_with_landing_offset(raw,[0,4],key='4:v');r=p['instruction_resolution']
  self.assertEqual(p['request']['instruction'],raw['instruction']);self.assertEqual(r['formation_kind'],'v')
  self.assertEqual(r['near_landing_staging_offset_xy_m'],[0,4]);self.assertFalse(r['return_to_spawn'])
  self.assertFalse(r['near_landing_site_verified']);self.assertFalse(r['visual_processing_enabled']);self.assertTrue(r['obstacle_avoidance_required'])
  endpoints=p['phases'][-1]['targets'];center=[sum(t[k] for t in endpoints.values())/4 for k in (0,1)]
  self.assertAlmostEqual(center[0],r['landing_staging_centroid_world_ned_xy_m'][0])
  self.assertAlmostEqual(center[1],r['landing_staging_centroid_world_ned_xy_m'][1])
  distances=sorted(round(math.dist(a[:2],b[:2]),6) for i,a in enumerate(endpoints.values()) for b in list(endpoints.values())[i+1:])
  self.assertEqual(distances,sorted(round(math.dist(a[:2],b[:2]),6) for i,a in enumerate(p['phases'][r['arrival_hover_phase_index']]['targets'].values()) for b in list(p['phases'][r['arrival_hover_phase_index']]['targets'].values())[i+1:]))
  numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction'];self.assertEqual(numeric_phases(p),compile_plan(numeric)['phases'])
 def test_four_column_retry_keeps_semantic_label_and_bounded_endpoints(self):
  raw=request(4,'纵队');p=self.plan_with_landing_offset(raw,[0,4],key='4:column');r=p['instruction_resolution']
  self.assertEqual(p['request']['instruction'],raw['instruction']);self.assertEqual(r['formation_kind'],'column')
  self.assertEqual(r['near_landing_staging_offset_xy_m'],[0,4]);self.assertFalse(r['return_to_spawn'])
  self.assertFalse(r['visual_processing_enabled']);self.assertTrue(r['obstacle_avoidance_required'])
  endpoints=p['phases'][-1]['targets'];center=[sum(t[k] for t in endpoints.values())/4 for k in (0,1)]
  self.assertAlmostEqual(center[0],r['landing_staging_centroid_world_ned_xy_m'][0])
  self.assertAlmostEqual(center[1],r['landing_staging_centroid_world_ned_xy_m'][1])
  self.assertAlmostEqual(center[1],-2.)
  numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction'];self.assertEqual(numeric_phases(p),compile_plan(numeric)['phases'])
 def test_four_v_profile_is_additive_and_keeps_other_tasks_unchanged(self):
  cat=json.loads((ROOT/'config/landmarks/citysample.json').read_text());record=next(x for x in cat['landmarks'] if x['landmark_id']=='citysample.landmark_hub_v1.bench')
  record['teacher_metadata'].setdefault('near_landing_staging_offsets_m',{}).pop('4:v',None)
  requests=[request(),request(3,'V字'),request(4,'V字',action='bypass'),request(4,'V字','邮箱')]
  with patch('map_landmark_instruction.load_catalog',return_value=cat):before=[compile_plan(raw) for raw in requests]
  old=copy.deepcopy(cat);record['teacher_metadata'].setdefault('near_landing_staging_offsets_m',{})['4:v']=[0,4]
  with patch('map_landmark_instruction.load_catalog',return_value=cat):after=[compile_plan(raw) for raw in requests]
  for a,b in zip(before,after):self.assertEqual(a['phases'],b['phases'])
  other=copy.deepcopy(cat);next(x for x in other['landmarks'] if x['landmark_id']=='citysample.landmark_hub_v1.bench')['teacher_metadata']['near_landing_staging_offsets_m'].pop('4:v')
  self.assertEqual(other,old)
 def test_disabled_avoidance_rejected(self):
  r=request();r['capture']['obstacle_avoidance_enabled']=False
  with self.assertRaises(InputError):compile_plan(r)
 def test_unknown_or_ambiguous_actions_rejected(self):
  for old,new in [('从右侧绕过','绕过'),('从右侧绕过','环绕'),('悬停3秒','悬停3秒，穿过拱门')]:
   r=request(action='bypass');r['instruction']=r['instruction'].replace(old,new)
   with self.assertRaises(InputError):compile_plan(r)
 def test_stale_fingerprint_rejected(self):
  r=request();r['landmark_resolution_sha256']=compile_plan(r)['instruction_resolution']['resolution_sha256'];r['instruction']=r['instruction'].replace('长椅','邮箱')
  with self.assertRaises(InputError):compile_plan(r)
 def test_unregistered_spawn_and_incompatible_formation_rejected(self):
  r=request();r['spawn_positions_ned_m'][0]['x']+=1
  with self.assertRaises(InputError):compile_plan(r)
  with self.assertRaises(InputError):compile_plan(request(4,'三角'))
if __name__=='__main__':unittest.main()
