import copy, unittest
from native_spawn_registration import validate_request
from map_landmark_instruction import load_catalog
class NativeSpawnVariants(unittest.TestCase):
    def setUp(self):
        self.meta=copy.deepcopy(next(r['teacher_metadata'] for r in load_catalog()['landmarks'] if r['landmark_id']=='citysample.native_parked_van_001'))
    def test_original_and_variant_exact_match(self):
        for p in [self.meta['spawn_profile']]+self.meta['spawn_profile_variants']:
            self.assertEqual(validate_request(self.meta,p['spawn_positions_ned_m'],4),p['id'])
    def test_unknown_point_and_count_rejected(self):
        p=copy.deepcopy(self.meta['spawn_profile']['spawn_positions_ned_m']);p[0]['x']+=.01
        with self.assertRaises(ValueError):validate_request(self.meta,p,4)
        with self.assertRaises(ValueError):validate_request(self.meta,p[:3],3)
    def test_duplicate_id_rejected(self):
        self.meta['spawn_profile_variants'].append(copy.deepcopy(self.meta['spawn_profile']))
        with self.assertRaises(ValueError):validate_request(self.meta,self.meta['spawn_profile']['spawn_positions_ned_m'],4)
    def test_nonfinite_and_spacing_rejected(self):
        for value in (float('nan'),self.meta['spawn_profile']['spawn_positions_ned_m'][1]['y']):
            m=copy.deepcopy(self.meta);m['spawn_profile']['spawn_positions_ned_m'][0]['y']=value
            with self.assertRaises(ValueError):validate_request(m,m['spawn_profile']['spawn_positions_ned_m'],4)
    def test_ambiguous_same_coordinates_rejected(self):
        x=copy.deepcopy(self.meta['spawn_profile']);x['id']='same_coords_different_id';self.meta['spawn_profile_variants'].append(x)
        with self.assertRaises(ValueError):validate_request(self.meta,x['spawn_positions_ned_m'],4)
