"""Registered native pilot contracts; no simulator or network calls."""
import copy,json,math,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'service'))
from planner import compile_plan,InputError

def catalog_record(ident):
    return next(r for r in json.loads((ROOT/'config/landmarks/citysample.json').read_text())['landmarks'] if r['landmark_id']==ident)
def request():
    return {'scene_id':'citysample','instruction_class':'F','instruction':'3架无人机三角编队起飞16米，飞向SFE高楼开阔观察点，悬停5秒，返回出生点，然后落地。',
        'drone_count':3,'spawn_positions_ned_m':[{'vehicle_name':f'Drone{i+1}','x':-140.,'y':37.+3*i,'z':4.5} for i in range(3)],'safety_confirmed':True,
        'capture':{'fpv_native_resolution':'1920×1080','third_person_native_resolution':'3840×2160','obstacle_avoidance_enabled':True}}

class NativeLandmarkPilotTests(unittest.TestCase):
    def test_semantic_label_and_numeric_equivalence(self):
        raw=request();original=copy.deepcopy(raw);plan=compile_plan(raw);r=plan['instruction_resolution']
        self.assertEqual(raw,original);self.assertEqual(plan['request']['instruction'],raw['instruction']);self.assertTrue(r['native_map']);self.assertFalse(r['visual_processing_enabled'])
        self.assertEqual(r['route_centroid_world_ned_xy_m'],[[-140.,40.],[-75.,40.],[-75.,100.]])
        self.assertEqual(r['outbound_phase_indices'],[2,3]);self.assertEqual(r['arrival_hover_phase_index'],4)
        self.assertAlmostEqual(sum(math.dist(a,b) for a,b in zip(r['route_centroid_world_ned_xy_m'],r['route_centroid_world_ned_xy_m'][1:])),125.)
        numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction'];self.assertEqual(plan['phases'],compile_plan(numeric)['phases'])
    def test_look_at_is_measured_above_ground_and_not_flight_target(self):
        rec=catalog_record('citysample.native_sfe_tower_open_002');m=rec['teacher_metadata'];r=compile_plan(request())['instruction_resolution']
        self.assertNotEqual(m['target_world_ned_m'][:2],m['actor_world_ned_m'][:2]);self.assertNotEqual(m['look_at_world_ned_m'],m['actor_world_ned_m'])
        self.assertLess(m['look_at_world_ned_m'][2],0);self.assertLess(m['target_world_ned_m'][0],m['measured_bounds']['center_world_ned_m'][0]-m['measured_bounds']['extent_m'][0]-2.)
        self.assertFalse(r['target_framing']['occlusion_verified']);self.assertFalse(m['visibility']['rgb_visibility_verified']);self.assertFalse(r['arrival_verified'])
    def test_explicit_height_is_preserved_not_silently_overridden(self):
        for height in [12,14,16,18,20]:
            with self.subTest(height=height):
                raw=request();raw['instruction']=raw['instruction'].replace('起飞16米',f'起飞{height}米')
                plan=compile_plan(raw);r=plan['instruction_resolution']
                self.assertEqual(plan['request']['instruction'],raw['instruction'])
                self.assertEqual(r['takeoff_height_m'],height)
                self.assertIn(f'起飞{height}米',r['numeric_instruction'])
                self.assertEqual(r['target_framing']['look_at_world_ned_m'],catalog_record('citysample.native_sfe_tower_open_002')['teacher_metadata']['look_at_world_ned_m'])

    def test_spawn_must_match_registered_profile(self):
        for key in ['x','y','z','vehicle_name']:
            with self.subTest(key=key):
                raw=request();raw['spawn_positions_ned_m'][1][key]='Other' if key=='vehicle_name' else raw['spawn_positions_ned_m'][1][key]+.25
                with self.assertRaises(InputError):compile_plan(raw)
    def test_four_drone_native_request_not_silently_accepted(self):
        raw=request();raw['drone_count']=4;raw['instruction']=raw['instruction'].replace('3架','4架');raw['spawn_positions_ned_m'].append({'vehicle_name':'Drone4','x':-140.,'y':46.,'z':4.5})
        with self.assertRaises(InputError):compile_plan(raw)
    def test_no_vision_or_unprotected_execution(self):
        for key in ['visual','obstacle_avoidance']:
            raw=request()
            if key=='visual':raw['visual_context']={}
            else:raw['capture']['obstacle_avoidance_enabled']=False
            with self.subTest(key=key),self.assertRaises(InputError):compile_plan(raw)
    def test_preview_hash_binds_original_instruction(self):
        raw=request();raw['landmark_resolution_sha256']=compile_plan(raw)['instruction_resolution']['resolution_sha256'];raw['instruction']=raw['instruction'].replace('悬停5秒','悬停6秒')
        with self.assertRaises(InputError):compile_plan(raw)
    def test_failed_sfe_approach_stays_disabled_not_silently_retargeted(self):
        rec=catalog_record('citysample.native_sfe_tower_001');raw=request()
        raw['instruction']=raw['instruction'].replace('SFE高楼开阔观察点',rec['semantic_destination_zh'])
        self.assertEqual(rec['teacher_metadata']['target_world_ned_m'][:2],[-75.,80.])
        self.assertFalse(rec['collection_policy']['flight_authorized'])
        self.assertEqual(rec['teacher_metadata']['failed_validation']['episode_id'],'UI_5698e575bccb45ab')
        with self.assertRaises(InputError):compile_plan(raw)

    def test_invalidated_clock_approach_fails_closed(self):
        rec=catalog_record('citysample.native_clocktower_001');raw=request();raw['instruction']=raw['instruction'].replace('SFE高楼开阔观察点',rec['semantic_destination_zh']);raw['spawn_positions_ned_m']=copy.deepcopy(rec['teacher_metadata']['spawn_profile']['spawn_positions_ned_m'])
        self.assertFalse(rec['collection_policy']['flight_authorized'])
        with self.assertRaises(InputError):compile_plan(raw)

if __name__=='__main__':unittest.main()
