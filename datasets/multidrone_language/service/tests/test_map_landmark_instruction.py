"""Semantic labels compile through the normal numerical planner; no simulator."""
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(os.environ.get('LANDMARK_TEST_ROOT',Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(ROOT/'service'))
import map_landmark_instruction as lm
from planner import compile_plan, InputError
import planner
HAS_ROUTER=hasattr(planner,"script_lex") and hasattr(planner,"reject_semantic_payload")
if HAS_ROUTER:
 from instruction_plan import resolve_plan_request

TEXT='1架无人机起飞4米，飞向长椅，悬停3秒，返回出生点，然后落地。'
NUMERIC='1架无人机起飞4米，向前飞行12米，悬停3秒，向后飞行12米，然后落地。'
def request(text=TEXT):
 return {'scene_id':'citysample','instruction_class':'A','instruction':text,'drone_count':1,'spawn_positions_ned_m':[{'vehicle_name':'Drone1','x':-118.,'y':-6.,'z':4.5}], 'safety_confirmed':True,'capture':{'third_person_native_resolution':'1920×1080','fpv_native_resolution':'1920×1080','min_fps':30,'retain_raw_frames':False,'review_required':True,'obstacle_avoidance_enabled':True}}

class MapLandmarkTests(unittest.TestCase):
 def test_original_semantic_instruction_preserved(self):
  raw=request();saved=copy.deepcopy(raw);plan=compile_plan(raw)
  self.assertEqual(raw,saved);self.assertEqual(plan['request']['instruction'],TEXT)
  self.assertEqual(plan['instruction_resolution']['numeric_instruction'],NUMERIC.removeprefix('1架无人机'))
  self.assertFalse(plan['instruction_resolution']['visual_processing_enabled'])
  self.assertFalse(plan['instruction_resolution']['arrival_verified'])
  self.assertEqual(plan['phases'],compile_plan(request(NUMERIC))['phases'])
 @unittest.skipUnless(HAS_ROUTER,"Workspace v13 lacks the pre-existing router API; deployment v18 is tested separately")
 def test_known_map_uses_script_route(self):
  route,raw=resolve_plan_request(request());self.assertEqual(route,'script');self.assertEqual(raw['instruction'],TEXT)
 def test_all_registered_targets_and_aliases(self):
  count=0
  for row in lm.load_catalog()['landmarks']:
   if row.get('environment_id')!=lm.ENVIRONMENT_ID:continue
   for name in lm.aliases(row):
    for suffix in ('','前方'):
     with self.subTest(name=name,suffix=suffix):
      plan=compile_plan(request(TEXT.replace('长椅',name+suffix)));r=plan['instruction_resolution'];phase=plan['phases'][r['arrival_hover_phase_index']]
      self.assertEqual(r['landmark_id'],row['landmark_id']);self.assertEqual(phase['targets']['Drone1'][:2],row['teacher_metadata']['target_world_ned_m'][:2]);count+=1
  self.assertGreater(count,10)
 def test_numeric_legacy_has_no_resolution(self):
  plan=compile_plan(request(NUMERIC));self.assertNotIn('instruction_resolution',plan)
 def test_verbs_and_one_character_count(self):
  for verb in ('飞向','飞到','前往'):
   self.assertEqual(compile_plan(request(TEXT.replace('飞向',verb).replace('1架','一架')))['instruction_resolution']['goal_world_ned_xy_m'],[-106,-6])
 def test_bad_target_rejected(self):
  for target in ('不存在的喷泉','大拱门'):
   with self.subTest(target=target),self.assertRaises(InputError):compile_plan(request(TEXT.replace('长椅',target)))
 def test_ambiguous_alias_rejected(self):
  data=lm.load_catalog();data['landmarks'].append(copy.deepcopy(next(r for r in data['landmarks'] if r.get('environment_id')==lm.ENVIRONMENT_ID and '长椅' in lm.aliases(r))))
  with patch.object(lm,'load_catalog',return_value=data),self.assertRaises(InputError):compile_plan(request())
 def test_wrong_environment_rejected(self):
  for key,value in [('scene_id','soulcity'),('instruction_class','F'),('drone_count',2)]:
   raw=request();raw[key]=value
   with self.subTest(key=key),self.assertRaises(InputError):compile_plan(raw)
  raw=request();raw['spawn_positions_ned_m'][0]['x']+=1
  with self.assertRaises(InputError):compile_plan(raw)
 def test_catalog_layout_mismatch_rejected(self):
  data=lm.load_catalog();row=next(r for r in data['landmarks'] if '长椅' in lm.aliases(r));row['teacher_metadata']['target_world_ned_m'][0]+=1
  with patch.object(lm,'load_catalog',return_value=data),self.assertRaises(InputError):compile_plan(request())
 def test_partial_or_extra_actions_never_silently_dropped(self):
  for text in ['飞向长椅',TEXT.replace('返回出生点，',''),TEXT.replace('悬停3秒','悬停'),TEXT.replace('然后落地','右转90度，然后落地'),TEXT+'再飞向邮箱。']:
   with self.subTest(text=text),self.assertRaises(InputError):compile_plan(request(text))
 def test_no_visual_context_or_task(self):
  for key in ('visual_context','visual_task'):
   raw=request();raw[key]={}
   with self.subTest(key=key),self.assertRaises((InputError,ValueError)):compile_plan(raw)
 @unittest.skipUnless(HAS_ROUTER,"Workspace v13 lacks the pre-existing router API; deployment v18 is tested separately")
 def test_router_rejects_visual_context(self):
  raw=request();raw['visual_context']={}
  with self.assertRaises(InputError):resolve_plan_request(raw)
 def test_no_visual_capture(self):
  for settings in ({'visual':True},{'profile':'rgbd'}):
   raw=request();raw['capture'].update(settings)
   with self.subTest(settings=settings),self.assertRaises((InputError,ValueError)):compile_plan(raw)
 def test_client_cannot_supply_execution(self):
  for key in ('instruction_resolution','execution_request','resolved_instruction','resolved_plan'):
   raw=request();raw[key]={}
   with self.subTest(key=key),self.assertRaises(InputError):compile_plan(raw)
 def test_preview_fingerprint_round_trip_and_staleness(self):
  raw=request();plan=compile_plan(raw);raw['landmark_resolution_sha256']=plan['instruction_resolution']['resolution_sha256']
  self.assertEqual(compile_plan(raw),plan)
  raw['instruction']=TEXT.replace('3秒','4秒')
  with self.assertRaises(InputError):compile_plan(raw)
 def test_fingerprint_cannot_be_used_for_ordinary_instruction(self):
  raw=request(NUMERIC);raw['landmark_resolution_sha256']='0'*64
  with self.assertRaises(InputError):compile_plan(raw)
 def test_safety_confirmation_still_required(self):
  raw=request();raw['safety_confirmed']=False
  with self.assertRaises(InputError):compile_plan(raw)
 def test_layout_hash_matches_environment_inspector(self):
  from landmark_environment import load_layout
  import hashlib
  layout=load_layout(ROOT)
  self.assertEqual(compile_plan(request())['instruction_resolution']['layout_sha256'],hashlib.sha256(json.dumps(layout,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
 def test_invalid_limits_still_rejected(self):
  for text in (TEXT.replace('4米','400米'),TEXT.replace('3秒','90000秒')):
   with self.subTest(text=text),self.assertRaises(InputError):compile_plan(request(text))
if __name__=='__main__':unittest.main()
