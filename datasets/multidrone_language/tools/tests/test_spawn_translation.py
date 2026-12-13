import copy
from pathlib import Path
import sys
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import auto_collect as ac

class TranslationTests(unittest.TestCase):
    def test_all_drones_share_horizontal_translation(self):
        original=ac.prepare_manifest(['F001','F200'],'citysample','S00')
        shifted=ac.prepare_translated_manifest(['F001','F200'],'citysample',[-6,8,0])
        ac.validate_manifest(shifted,2)
        for old,new in zip(original['items'],shifted['items']):
            self.assertNotEqual(old['case_id'],new['case_id'])
            for key in ('semantic_id','semantic_sha256','pair_id','base_scene_family_id','split'):
                self.assertEqual(old[key],new[key])
            self.assertEqual(old['request']['instruction'],new['request']['instruction'])
            self.assertFalse(new['request']['safety_confirmed'])
            for a,b in zip(old['request']['spawn_positions_ned_m'],new['request']['spawn_positions_ned_m']):
                self.assertEqual([b[k]-a[k] for k in ('x','y','z')],[-6,8,0])

    def test_route_semantics_and_relative_geometry_unchanged(self):
        h=ac.catalog_module()
        a=ac.prepare_manifest(['F181'],'citysample','S00')['items'][0]['request']
        b=ac.prepare_translated_manifest(['F181'],'citysample',[-6,8,0])['items'][0]['request']
        a['safety_confirmed']=b['safety_confirmed']=True
        pa,pb=h.compile_plan(a),h.compile_plan(b)
        self.assertEqual(len(pa['phases']),len(pb['phases']))
        for x,y in zip(pa['phases'],pb['phases']):
            self.assertEqual(x['kind'],y['kind'])
            for n in x['targets']:
                for i,d in enumerate((-6,8,0)):self.assertAlmostEqual(y['targets'][n][i]-x['targets'][n][i],d)

    def test_unsafe_or_unbounded_translation_rejected(self):
        for delta in ([0,0,0],[0,0,1],[31,0,0],[25,25,0],[float('nan'),0,0],[True,2,0],[1,2]):
            with self.subTest(delta=delta),self.assertRaises(ac.BatchError):
                ac.prepare_translated_manifest(['F001'],'citysample',delta)

    def test_tampered_coordinates_or_metadata_rejected(self):
        m=ac.prepare_translated_manifest(['F001'],'citysample',[-6,8,0])
        for change in ('coordinate','delta','id','hash'):
            bad=copy.deepcopy(m);row=bad['items'][0]
            if change=='coordinate':row['request']['spawn_positions_ned_m'][0]['x']+=1
            if change=='delta':row['spawn_translation_ned_m'][0]+=1
            if change=='id':row['spawn_profile_id']='T000'
            if change=='hash':row['compiled_plan_sha256']='0'*64
            with self.subTest(change=change),self.assertRaises(ac.BatchError):ac.validate_manifest(bad,1)

if __name__=='__main__':unittest.main()
