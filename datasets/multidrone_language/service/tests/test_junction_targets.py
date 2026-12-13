"""New junction targets: no network, no flight, no fabricated mesh origins."""
import copy,json,sys,unittest,ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'service'))
from planner import compile_plan,InputError
from native_surface_target_ue import compare_hit
from initial_visibility import assess_geometry, make_policy
from test_landmark_framing import qyaw
CAT=json.loads((ROOT/'config/landmarks/citysample.json').read_text())
ROWS=[r for r in CAT['landmarks'] if r['landmark_id'].startswith('citysample.junction_v1.')]
def request(row,count=3):
 return {'scene_id':'citysample','instruction_class':'A' if count==1 else 'F',
  'instruction':f"{count}架无人机"+('' if count==1 else '一字编队')+f"起飞4米，飞到{row['name_zh']}前方，悬停3秒，"+'返回出生点，然后落地。',
  'drone_count':count,'spawn_positions_ned_m':[{'vehicle_name':f'Drone{i+1}','x':-76.,'y':28.5+(i-(count-1)/2)*3,'z':4.5} for i in range(count)],'safety_confirmed':True,
  'capture':{'fpv_native_resolution':'1920×1080','third_person_native_resolution':'1920×1080','obstacle_avoidance_enabled':True}}
def arrival_request(row,count=3):
 raw=request(row,count)
 raw['instruction']=raw['instruction'].replace('返回出生点，然后落地。','结束任务。')
 return raw
class JunctionTests(unittest.TestCase):
 def test_all_targets_and_supported_fleets_compile(self):
  self.assertEqual(len(ROWS),3)
  for row in ROWS:
   for count in [1,3,4,5,6]:
    with self.subTest(row=row['name_zh'],count=count):
     raw=request(row,count);p=compile_plan(raw);r=p['instruction_resolution']
     self.assertEqual(p['request']['instruction'],raw['instruction']);self.assertTrue(r['native_map'])
     self.assertEqual(r['goal_world_ned_xy_m'],row['teacher_metadata']['target_world_ned_m'][:2])
     self.assertEqual(r['native_surface_registration'],row['teacher_metadata']['native_surface_registration'])
     self.assertEqual(r['landmark_anchor_role'],'surveyed_visible_surface_not_actor_origin')
 def test_wrong_spawn_and_unregistered_maneuver_rejected(self):
  for row in ROWS:
   r=request(row);r['spawn_positions_ned_m'][0]['x']+=1
   with self.assertRaises(InputError):compile_plan(r)
   r=request(row);r['instruction']=r['instruction'].replace('前方','')
   with self.assertRaises(InputError):compile_plan(r)
 def test_native_terminal_visibility_not_silently_bypassed(self):
  for row in ROWS:
   p=compile_plan(arrival_request(row));self.assertEqual(p['instruction_resolution']['task_kind'],'arrival_end')
   self.assertEqual(p['terminal_contract']['terminal_mode'],'arrive_hold')
   self.assertFalse(p['instruction_resolution']['return_to_spawn'])
 def test_surface_gate_rejects_changed_identity_or_geometry(self):
  r=ROWS[0]['teacher_metadata']['native_surface_registration']
  observed={'blocking_hit':True,**{k:copy.deepcopy(r[k]) for k in ['impact_world_ned_m','component_path','hit_item']}}
  self.assertTrue(compare_hit(r,observed)['pass'])
  for key,value in [('blocking_hit',False),('component_path','wrong'),('hit_item',-1),('impact_world_ned_m',[0,0,0]),('impact_world_ned_m',[float('nan'),0,0])]:
   x=copy.deepcopy(observed);x[key]=value;self.assertFalse(compare_hit(r,x)['pass'])
 def test_arrival_end_surface_visibility_requires_registered_hit(self):
  p=compile_plan(arrival_request(ROWS[0]));r=p['instruction_resolution'];policy=make_policy(p)
  anchor=r['native_surface_registration']['impact_world_ned_m']
  cameras={n:{'position_world_ned_m':[anchor[0]-15,anchor[1],anchor[2]],'quaternion_xyzw':qyaw(0),
      'horizontal_fov_degrees':90.,'width':1920,'height':1080} for n in policy['headings_degrees']}
  traces=[{'complex':c,'blocking_hit':True,'component_path':r['native_surface_registration']['component_path'],
           'hit_item':r['native_surface_registration']['hit_item'],'impact_world_ned_m':anchor[:],
           'start_penetrating':False} for c in (False,True)]
  evidence={'nonce':'fresh','resolution_sha256':r['resolution_sha256'],
            'target':{'name':r['target_actor_name'],'geometry_mode':'surface',
                      'component_path':r['native_surface_registration']['component_path'],
                      'hit_item':r['native_surface_registration']['hit_item'],
                      'impact_world_ned_m':anchor[:],'hidden':False},'vehicles':{}}
  for n in policy['headings_degrees']:
   evidence['vehicles'][n]={'body_registration_error_m':0.,'rays':[
    {'index':i,'sample_world_ned_m':point[:],'traces':[dict(t,impact_world_ned_m=point[:]) for t in traces]}
    for i,point in enumerate(policy['surface_samples']['points_world_ned_m'])]}
  self.assertTrue(assess_geometry(p,cameras,evidence,'fresh')['pass'])
  duplicated=copy.deepcopy(evidence)
  for ray in duplicated['vehicles']['Drone1']['rays']:
   ray['sample_world_ned_m']=anchor[:]
  self.assertFalse(assess_geometry(p,cameras,duplicated,'fresh')['pass'])
  for field,value in [('hit_item',-1),('component_path','wrong'),('blocking_hit',False),
                      ('start_penetrating',True),('impact_world_ned_m',[anchor[0]+.051,*anchor[1:]])]:
   bad=copy.deepcopy(evidence)
   for ray in bad['vehicles']['Drone1']['rays'][:5]:ray['traces'][1][field]=value
   self.assertFalse(assess_geometry(p,cameras,bad,'fresh')['pass'],field)
 def test_surface_trace_crosses_anchor_by_one_centimeter(self):
  import math
  from initial_visibility_ue import surface_trace_endpoint
  start=[-78.,30.959999978542328,5.118852615356445]
  point=[-72.33141726477581,74.23816289795067,4.889690093991231]
  endpoint=surface_trace_endpoint(start,point)
  self.assertAlmostEqual(math.dist(endpoint,point),.01,places=10)
  self.assertAlmostEqual(math.dist(start,endpoint),math.dist(start,point)+.01,places=10)
  for invalid in (point,[float('nan'),0,0]):
   with self.assertRaises(ValueError):surface_trace_endpoint(invalid,point)
 def test_yaw_scoped_to_new_junction(self):
  from capture_quality import capture_dimensions
  module=ast.parse((ROOT/'service/runtime.py').read_text());fn=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='settings_for')
  ns={'copy':copy,'math':__import__('math'),'SCENES':{'citysample':{'default_yaw_degrees':90,'default_spawn':[-76.,28.5,4.5]}},'PORT':41461,
      'FIXED_DAYLIGHT':{},'DAYLIGHT_EXPOSURE_COMPENSATION':0.5,'capture_dimensions':capture_dimensions,
      'LIDAR_NAME':'LidarSensor1','LIDAR_SETTINGS':{},'LANDING_SENSOR':'LandingSensor',
      'LANDING_SETTINGS':{}}
  exec(compile(ast.Module(body=[fn],type_ignores=[]),'settings_for','exec'),ns)
  r=request(ROWS[0],1);r['capture']['obstacle_avoidance_enabled']=False
  self.assertEqual(ns['settings_for'](r)['Vehicles']['Drone1']['Yaw'],90)
  r=request(ROWS[0],5);r['capture']['obstacle_avoidance_enabled']=False
  r['spawn_positions_ned_m']=[{'vehicle_name':f'Drone{i+1}','x':x,'y':28.5,'z':4.5}
                              for i,x in enumerate([-82.,-79.,-76.,-73.,-70.])]
  self.assertEqual([v['Yaw'] for v in ns['settings_for'](r)['Vehicles'].values()],[90]*5)
  r['spawn_positions_ned_m'][0].update(x=-118,y=-6)
  self.assertNotIn('Yaw',ns['settings_for'](r)['Vehicles']['Drone1'])
if __name__=='__main__':unittest.main()
