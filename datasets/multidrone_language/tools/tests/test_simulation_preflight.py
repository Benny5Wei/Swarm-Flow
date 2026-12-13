"""Offline gates only; never launch UE or contact AirSim."""
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import auto_collect as ac
import simulation_preflight as sp

class SimulationPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=ac.prepare_manifest(['F001','F002'],'citysample','S00')

    def setUp(self):
        self.ground={'pass':True,'vehicles':{f'Drone{i+1}':{'position_world_ned_m':[0,i*3,0]} for i in range(3)}}
        self.samples={n:{'landed_state':0,'api_control_enabled':False,'estimated_local_ned_m':[0,0,0],
             'motion_sweep':[1,1,0,0,0,0,0,-1,0,1,0,0,0],
             'collision':{'has_collided':True,'time_stamp':123,'normal_ned':[0,0,-1],'penetration_depth_m':.001},
             'nearest_obstacle_m':2.8,'lidar_valid':True,'landing_grid_valid':True} for n in self.ground['vehicles']}

    def review(self):
        report={'pass':True,'manifest_sha256':ac.digest(self.manifest),
                'configuration_sha256':ac.digest(sp.configuration(self.manifest['items'][0]['request'])),
                'safety_source_sha256':sp.source_hashes(),'ground':self.ground,'vehicles':self.samples,
                'assessment':sp.assess_samples(self.ground,self.samples),'rpc_endpoint':'127.0.0.1:41461',
                'service_url':'http://127.0.0.1:8765','collector_version':15,'scene_pid':123,'measured_at':ac.now()}
        review=ac.make_review_template(self.manifest)
        review.update(mode=sp.MODE,confirmed=True,reviewer='unit-test automation only',reviewed_at=ac.now(),evidence='unit fixture, not real flight',
            authorization={'mode':'user_authorized_ue_simulation','human_site_survey_claimed':False,
                           'user_request':'Explicit test-only simulation authorization','authorized_at':ac.now()},
            preflight=report,preflight_sha256=ac.digest(report))
        return review

    def test_scene_start_wait_does_not_preempt_collection(self):
        loading={'collection_busy':True,'active_id':None,'scene':{'status':'starting'}}
        self.assertTrue(sp.safe_to_wait_for_scene(loading))
        self.assertFalse(sp.safe_to_wait_for_scene({**loading,'active_id':'UI_owned_by_other'}))
        self.assertFalse(sp.safe_to_wait_for_scene({**loading,'scene':{'status':'ready'}}))
        self.assertFalse(sp.safe_to_wait_for_scene({**loading,'swarm_expert':{'busy':True}}))

    def test_stable_ground_contact_passes(self):
        self.assertTrue(sp.assess_samples(self.ground,self.samples)['pass'])
        ac.validate_review(self.review(),self.manifest)

    def test_ground_not_stable(self):
        self.ground['pass']=False
        self.assertFalse(sp.assess_samples(self.ground,self.samples)['pass'])

    def test_wall_and_deep_penetration_rejected(self):
        for patch in ({'normal_ned':[1,0,0]},{'penetration_depth_m':.051},{'has_collided':False},{'time_stamp':0},{'penetration_depth_m':float('nan')}):
            with self.subTest(patch=patch):
                samples=copy.deepcopy(self.samples);samples['Drone1']['collision'].update(patch)
                self.assertFalse(sp.assess_samples(self.ground,samples)['pass'])

    def test_foreign_control_or_airborne_rejected(self):
        for patch in ({'api_control_enabled':True},{'landed_state':1}):
            samples=copy.deepcopy(self.samples);samples['Drone1'].update(patch)
            self.assertFalse(sp.assess_samples(self.ground,samples)['pass'])

    def test_obstacle_clearance_rejected(self):
        self.samples['Drone1']['nearest_obstacle_m']=1.44
        self.assertFalse(sp.assess_samples(self.ground,self.samples)['pass'])

    def test_peer_overlap_rejected(self):
        self.ground['vehicles']['Drone2']['position_world_ned_m']=[0,0,0]
        self.assertFalse(sp.assess_samples(self.ground,self.samples)['pass'])

    def test_sweep_wall_or_actor_mismatch_rejected(self):
        for column,value in ((7,0),(10,.251)):
            samples=copy.deepcopy(self.samples);samples['Drone1']['motion_sweep'][column]=value
            self.assertFalse(sp.assess_samples(self.ground,samples)['pass'])

    def test_missing_sensor_rejected(self):
        for key in ('lidar_valid','landing_grid_valid'):
            samples=copy.deepcopy(self.samples);samples['Drone1'][key]=False
            self.assertFalse(sp.assess_samples(self.ground,samples)['pass'])

    def test_report_edits_hash_and_source_drift_rejected(self):
        for field,value in (('pass',False),('configuration_sha256','wrong'),('safety_source_sha256',{}),('rpc_endpoint','127.0.0.1:41471')):
            review=self.review();review['preflight'][field]=value;review['preflight_sha256']=ac.digest(review['preflight'])
            with self.assertRaises(ac.BatchError):ac.validate_review(review,self.manifest)
        review=self.review();review['preflight']['scene_pid']=999
        with self.assertRaises(ac.BatchError):ac.validate_review(review,self.manifest)

    def test_missing_vehicle_rejected(self):
        review=self.review();report=review['preflight'];del report['vehicles']['Drone3'];del report['ground']['vehicles']['Drone3']
        report['assessment']=sp.assess_samples(report['ground'],report['vehicles']);review['preflight_sha256']=ac.digest(report)
        with self.assertRaises(ac.BatchError):ac.validate_review(review,self.manifest)

    def test_stale_future_preflight_rejected(self):
        for hours in (-7,1):
            review=self.review();review['preflight']['measured_at']=(datetime.now(timezone.utc)+timedelta(hours=hours)).isoformat()
            review['preflight_sha256']=ac.digest(review['preflight'])
            with self.assertRaises(ac.BatchError):ac.validate_review(review,self.manifest)

    def test_unknown_mode_or_fake_human_claim_rejected(self):
        review=self.review();review['mode']='unchecked'
        with self.assertRaises(ac.BatchError):ac.validate_review(review,self.manifest)
        review=self.review();review['authorization']['human_site_survey_claimed']=True
        with self.assertRaises(ac.BatchError):ac.validate_review(review,self.manifest)

if __name__=='__main__':unittest.main()
