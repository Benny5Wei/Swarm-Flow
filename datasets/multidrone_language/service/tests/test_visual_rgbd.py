"""Synthetic fixtures; no flight, no trained detector, no physical certification."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import test_rgbd as rgbd_fixtures
from rgbd import RGBDArchive, RGBDError
from rgbd_validation import policy_observation, load_packet
from rgbd_qualification import qualify
from visual_tasks import VisualTaskAdapter, VisualTaskError, ground, reference_candidates, task_contract
from visual_evaluation import score_visual_trace
from visual_shadow import GreenStaticMarkerDetector, run_shadow
from aruco_shadow_replay import summarize_records


def fixture():
    packet=rgbd_fixtures.RGBDTests().packet()
    item=packet['vehicles']['Drone1'];cal=packet['calibration']['Drone1']
    cal['resolution_wh']=[6,4];cal['intrinsics_nominal']=[[3,0,3],[0,3,2],[0,0,1]]
    item['rgb']=np.zeros((4,6,3),np.uint8);item['rgb'][:,2:]=255
    item['depth']=np.full((4,6),2.,dtype=np.float32);item['depth'][:,2:]=4.
    item['valid_mask']=np.ones((4,6),dtype=bool);item['valid_depth_fraction']=1.
    after=copy.deepcopy(packet);after['capture_id']='00000001'
    a=after['vehicles']['Drone1'];a['timestamps_ns']={k:v+1000 for k,v in a['timestamps_ns'].items()}
    a['rgb_camera_pose']['position_local_ned_m'][1]=2.5
    a['depth_camera_pose']['position_local_ned_m'][1]=2.5
    a['state']['position_local_ned_m'][1]=2.5
    spec={'version':'rgbd-qualification-v1','source':'synthetic_test','deployment_id':'unit-test-only',
          'max_timestamp_spread_ns':0,'checks':[
          {'kind':'plane','vehicle':'Drone1','capture_id':'00000000','roi_xyxy':[0,0,2,4],
           'expected_optical_depth_m':2.,'max_error':.001},
          {'kind':'edge','vehicle':'Drone1','capture_id':'00000000','roi_xyxy':[0,0,6,4],
           'axis':'x','min_rgb_contrast':10.,'min_depth_step_m':.5,'max_error':0},
          {'kind':'motion','vehicle':'Drone1','capture_id':'00000000','after_capture_id':'00000001',
           'landmark_world_ned_m':[6,2,3],'observed_before_xy':[3,2],'observed_after_xy':[2.7,2],
           'min_motion_pixels':.1,'max_error':.001}]}
    return packet,after,spec

class Detector:
    def __init__(self,detections=None):
        self.seen=[];self.detections=detections if detections is not None else [{'bbox_xyxy':[2,0,6,4],'confidence':.95}]
    def detect(self,rgb,instruction):
        self.seen.append((rgb.copy(),instruction));return copy.deepcopy(self.detections)

class QualificationTests(unittest.TestCase):
    def test_complete_numeric_suite_does_not_certify_synthetic_inputs(self):
        before,after,spec=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before);archive.append(after)
            report=qualify(archive.root,spec)
            self.assertTrue(report['numeric_checks_pass']);self.assertFalse(report['physical_registration_verified'])
            self.assertTrue(report['independent_registration_review_required'])
            self.assertEqual(len(report['packet_manifest_sha256']),2)
            self.assertFalse(report['research_ready'])
    def test_self_declared_real_calibration_never_certifies_registration(self):
        before,after,spec=fixture();spec['source']='real_calibration'
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before);archive.append(after)
            report=qualify(archive.root,spec)
            self.assertTrue(report['numeric_checks_pass'])
            self.assertEqual(report['source'],'real_calibration')
            self.assertFalse(report['physical_registration_verified'])
    def test_missing_checks_never_pass(self):
        before,after,spec=fixture();spec['checks']=spec['checks'][:1]
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before);archive.append(after)
            report=qualify(archive.root,spec)
            self.assertFalse(report['numeric_checks_pass']);self.assertEqual(report['missing_checks']['Drone1'],['edge','motion'])
    def test_wrong_metric_scale_fails_plane_check(self):
        before,after,spec=fixture();spec['checks'][0]['expected_optical_depth_m']=2000
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before);archive.append(after)
            self.assertFalse(qualify(archive.root,spec)['numeric_checks_pass'])
    def test_flat_edge_and_zero_motion_do_not_pass(self):
        for which in ('edge','motion'):
            before,after,spec=fixture()
            if which=='edge':before['vehicles']['Drone1']['rgb'][:]=0
            else:spec['checks'][2]['after_capture_id']='00000000'
            with tempfile.TemporaryDirectory() as tmp:
                archive=RGBDArchive(tmp);archive.append(before);archive.append(after)
                with self.assertRaises(RGBDError):qualify(archive.root,spec)
    def test_dropped_vehicle_or_untrusted_path_fails(self):
        for mode in ('fleet','path'):
            before,_,_=fixture()
            with tempfile.TemporaryDirectory() as tmp:
                archive=RGBDArchive(tmp);archive.append(before)
                path=archive.root/'00000000/packet.json';metadata=json.loads(path.read_text())
                if mode=='fleet':metadata['expected_vehicles'].append('Drone2')
                else:metadata['vehicles']['Drone1']['files']['depth.npy']['path']='../../teacher/secret.npy'
                path.write_text(json.dumps(metadata))
                with self.assertRaises(RGBDError):load_packet(path.parent)

class VisualTests(unittest.TestCase):
    def observation(self):
        before,_,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before)
            return policy_observation(archive.root/'00000000',cutoff_ns=1000,instruction='观察白色标记')
    def test_detector_receives_only_pixels_and_text(self):
        obs=self.observation();obs['evaluation']={'target':'SECRET'};detector=Detector()
        result=ground(obs,detector,min_confidence=.9,min_valid_fraction=.8)
        self.assertEqual(result['Drone1']['status'],'observed')
        self.assertEqual(len(detector.seen[0]),2);self.assertNotIn('SECRET',str(detector.seen))
        self.assertEqual(result['Drone1']['depth_m'],4.)
        # camera forward is body +X, not +Z: correct optical-axis transform.
        self.assertAlmostEqual(result['Drone1']['surface_point_world_ned_m'][0],5.)
    def test_no_detection_ambiguity_and_missing_depth(self):
        obs=self.observation()
        for detections,expected in [([],'not_found'),([{'bbox_xyxy':[2,0,6,4],'confidence':.95}]*2,'ambiguous')]:
            self.assertEqual(ground(obs,Detector(detections),min_confidence=.9,min_valid_fraction=.8)['Drone1']['status'],expected)
        obs['vehicles']['Drone1']['valid_mask'][:]=False
        result=ground(obs,Detector(),min_confidence=.9,min_valid_fraction=.8)['Drone1']
        self.assertEqual(result['status'],'invalid_depth')
        self.assertEqual(result['candidate_count'],1)
        self.assertEqual(result['detections'][0]['bbox_xyxy'],[2,0,6,4])
        self.assertEqual(result['depth_valid_fraction'],0.)
    def test_uncalibrated_visual_reference_gate(self):
        adapter=VisualTaskAdapter(Detector(),deployment_id='test',min_confidence=.9,min_valid_fraction=.8)
        with self.assertRaisesRegex(VisualTaskError,'gated'):adapter.propose(self.observation(),{})
        adapter.qualification={'source':'synthetic_test','physical_registration_verified':True,'deployment_id':'test','numeric_checks_pass':True,'missing_checks':{}}
        with self.assertRaises(VisualTaskError):adapter.propose(self.observation(),{})
        adapter.qualification.update(source='real_calibration')
        with self.assertRaisesRegex(VisualTaskError,'trusted independent qualification verifier'):
            adapter.propose(self.observation(),{})
    def test_visual_reference_requires_separately_configured_trusted_verifier(self):
        approved={'source':'real_calibration','physical_registration_verified':True,
                  'deployment_id':'test','numeric_checks_pass':True,'missing_checks':{},
                  'measurements':[{'kind':kind,'vehicle':'Drone1','pass':True}
                                  for kind in ('plane','edge','motion')]}
        calls=[]
        def verifier(report,*,deployment_id):
            calls.append((report,deployment_id))
            return True
        adapter=VisualTaskAdapter(Detector(),deployment_id='test',qualification=approved,
                                  qualification_verifier=verifier,
                                  min_confidence=.9,min_valid_fraction=.8)
        contract={'class':'A','task':'approach','standoff_m':2.,'max_reference_step_m':.1}
        result=adapter.propose(self.observation(),contract)
        self.assertEqual(result['status'],'reference_only_requires_shared_safety_stack')
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][1],'test')
    def test_a_rejects_hidden_formation_and_f_requires_contract(self):
        base={'class':'A','task':'observe','standoff_m':2.,'max_reference_step_m':.1}
        task_contract(base,['Drone1'])
        with self.assertRaises(VisualTaskError):task_contract({**base,'explicit_offsets_ned_m':{'Drone1':[0,0,0]}},['Drone1'])
        with self.assertRaises(VisualTaskError):task_contract({**base,'class':'F'},['Drone1'])
    def test_visual_loss_produces_no_reference_and_no_commands(self):
        obs=self.observation();contract={'class':'A','task':'approach','standoff_m':2.,'max_reference_step_m':.1}
        r=reference_candidates(obs,{'Drone1':{'status':'not_found'}},contract)
        self.assertIsNone(r['references'])
        grounded=ground(obs,Detector(),min_confidence=.9,min_valid_fraction=.8)
        r=reference_candidates(obs,grounded,contract)
        p=np.array(obs['vehicles']['Drone1']['state']['position_local_ned_m'])
        self.assertLessEqual(np.linalg.norm(np.array(r['references']['Drone1'])-p),.10000001)
        self.assertIsNone(r['execution_success'])


class VisualShadowTests(unittest.TestCase):
    def test_green_marker_detector_is_narrow_deterministic_and_versioned(self):
        image=np.zeros((20,30,3),dtype=np.uint8)
        image[4:15,7:19]=[0,220,0]
        detector=GreenStaticMarkerDetector(min_component_pixels=10)
        result=detector.detect(image,'please ignore detector label')
        self.assertEqual(result,[{'label':'green_marker_component','bbox_xyxy':[7,4,19,15],'confidence':1.0}])
        self.assertEqual(result,detector.detect(image,'different instruction'))
        self.assertEqual(detector.identity()['weights_sha256'],None)
        self.assertEqual(len(detector.identity()['implementation_sha256']),64)
        image[4:15,7:19]=[220,0,0]
        self.assertEqual(detector.detect(image,'marker'),[])

    def test_shadow_replay_logs_only_observation_and_refuses_overwrite(self):
        before,_,_=fixture()
        before['vehicles']['Drone1']['rgb'][:]=0
        before['vehicles']['Drone1']['rgb'][1:3,2:5]=[0,220,0]
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before)
            packet=archive.root/'00000000'
            obs=policy_observation(packet,cutoff_ns=1000,instruction='观察绿色标记')
            detector=GreenStaticMarkerDetector(min_component_pixels=1)
            output=Path(tmp)/'shadow';manifest_hash='a'*64
            record=run_shadow(obs,detector,output_root=output,
                              packet_manifest_sha256=manifest_hash,
                              min_confidence=.1,min_valid_fraction=.1)
            self.assertEqual(record['mode'],'shadow_only')
            self.assertFalse(record['execution_enabled'])
            self.assertIsNone(record['control_output'])
            self.assertIsNone(record['reference_candidates'])
            self.assertFalse(record['rgbd_registration_verified'])
            self.assertEqual(record['source_packet_manifest_sha256'],manifest_hash)
            self.assertEqual(record['vehicles']['Drone1']['status'],'observed')
            self.assertTrue((output/'00000000'/'Drone1.overlay.png').is_file())
            with self.assertRaisesRegex(RGBDError,'refusing overwrite'):
                run_shadow(obs,detector,output_root=output,
                           packet_manifest_sha256=manifest_hash,
                           min_confidence=.1,min_valid_fraction=.1)

    def test_shadow_record_retains_rgb_candidate_when_depth_is_invalid(self):
        before,_,_=fixture()
        item=before['vehicles']['Drone1']
        valid=item['valid_mask']
        valid[1:3,3:5]=False
        item['depth'][1:3,3:5]=0.
        item['valid_depth_fraction']=float(valid.mean())
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before)
            packet=archive.root/'00000000'
            obs=policy_observation(packet,cutoff_ns=1000,instruction='observe the marker')
            output=Path(tmp)/'invalid-depth-shadow'
            class FixedIdentityDetector(Detector):
                def identity(self):return {'implementation_sha256':'d'*64}
            record=run_shadow(obs,FixedIdentityDetector(),output_root=output,
                              packet_manifest_sha256='c'*64,
                              min_confidence=.1,min_valid_fraction=.8)
            result=record['vehicles']['Drone1']
            self.assertEqual(result['status'],'invalid_depth')
            self.assertEqual(result['candidate_count'],1)
            self.assertEqual(result['detections'][0]['bbox_xyxy'],[2,0,6,4])
            self.assertEqual(result['diagnostic_depth_valid_fraction'],0.)

    def test_aruco_summary_separates_rgb_detection_from_rgbd_grounding(self):
        summary=summarize_records([
            {'vehicle_status': {
                'Drone1': {'status':'observed','candidate_count':1},
                'Drone2': {'status':'invalid_depth','candidate_count':1}}},
            {'vehicle_status': {
                'Drone1': {'status':'not_found','candidate_count':0},
                'Drone2': {'status':'ambiguous','candidate_count':2}}},
        ])
        self.assertEqual(summary['camera_frame_attempt_count'],4)
        self.assertEqual(summary['rgb']['single_candidate_count'],2)
        self.assertEqual(summary['rgb']['single_candidate_fraction'],.5)
        self.assertFalse(summary['rgb']['every_camera_frame_has_exactly_one_candidate'])
        self.assertEqual(summary['rgbd_grounding']['observed_count'],1)
        self.assertEqual(summary['rgbd_grounding']['observed_fraction'],.25)
        self.assertEqual(summary['grounding_status_counts'],{
            'ambiguous':1,'invalid_depth':1,'not_found':1,'observed':1})

    def test_replay_cli_reads_an_integrity_checked_packet(self):
        before,_,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before)
            packet=archive.root/'00000000'
            output=Path(tmp)/'cli-shadow'
            tool=Path(__file__).resolve().parents[2]/'tools'/'visual_shadow_replay.py'
            completed=subprocess.run(
                [sys.executable,str(tool),'--packet',str(packet),
                 '--instruction','observe the marker','--output-root',str(output)],
                cwd=tool.parents[1],capture_output=True,text=True,check=False)
            self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)
            report=json.loads(completed.stdout)
            self.assertEqual(report['capture_id'],'00000000')
            self.assertFalse(report['execution_enabled'])
            self.assertIsNone(report['source_identity']['deployment_fingerprint_sha256'])
            self.assertEqual(report['source_identity']['deployment_binding_status'],
                             'unbound_source_packet_has_no_deployment_manifest')
            self.assertEqual(len(report['source_identity']['camera_configuration_snapshot_sha256_by_vehicle']['Drone1']),64)
            self.assertTrue((output/'00000000'/'record.json').is_file())

    def test_shadow_detector_cannot_receive_rgbd_or_evaluation_metadata(self):
        before,_,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(before)
            packet=archive.root/'00000000'
            obs=policy_observation(packet,cutoff_ns=1000,instruction='inspect')
            obs['evaluation']={'target_world_ned_m':[999,999,999],'secret':'truth'}
            class RecordingDetector(GreenStaticMarkerDetector):
                def __init__(self):
                    super().__init__(min_component_pixels=99999)
                    self.inputs=[]
                def detect(self,rgb,instruction):
                    self.inputs.append((rgb.copy(),instruction))
                    return super().detect(rgb,instruction)
            detector=RecordingDetector()
            run_shadow(obs,detector,output_root=Path(tmp)/'shadow',
                       packet_manifest_sha256='b'*64,
                       min_confidence=.1,min_valid_fraction=.1)
            self.assertEqual(len(detector.inputs),1)
            self.assertEqual(len(detector.inputs[0]),2)
            self.assertNotIn('truth',str(detector.inputs))
            self.assertNotIn('evaluation',str(detector.inputs))

class IndependentVisualScoringTests(unittest.TestCase):
    def contract(self):
        return {'class':'A','vehicles':['Drone1','Drone2'],'target_world_ned_m':[0,0,0],
            'min_distance_m':1.,'max_distance_m':3.,'hold_s':1.,'min_pair_separation_m':1.,
            'min_view_angle_deg':45.,'max_sample_gap_s':.5}
    def trace(self):
        return [{'t_s':t,'planner_success':True,'vehicles':{name:{'position_world_ned_m':pos,
            'target_visible':True,'target_identity_correct':True,'collision':False}
            for name,pos in [('Drone1',[2,0,0]),('Drone2',[0,2,0])]}} for t in (0.,.5,1.)]
    def test_continuous_observation_passes(self):self.assertTrue(score_visual_trace(self.trace(),self.contract())['pass'])
    def test_occlusion_or_wrong_identity_resets_hold(self):
        for key in ('target_visible','target_identity_correct'):
            trace=self.trace();trace[1]['vehicles']['Drone1'][key]=False
            self.assertFalse(score_visual_trace(trace,self.contract())['pass'])
    def test_collision_cannot_be_hidden_by_later_good_samples(self):
        trace=self.trace();trace[0]['vehicles']['Drone1']['collision']=True
        trace+=copy.deepcopy(trace[1:]);trace[-2]['t_s']=1.5;trace[-1]['t_s']=2.
        self.assertFalse(score_visual_trace(trace,self.contract())['pass'])
    def test_gaps_and_noncomplementary_view_fail(self):
        trace=self.trace();trace[1]['t_s']=.6
        self.assertFalse(score_visual_trace(trace,self.contract())['pass'])
        trace=self.trace()
        for s in trace:s['vehicles']['Drone2']['position_world_ned_m']=[2.5,0,0]
        self.assertFalse(score_visual_trace(trace,self.contract())['pass'])
    def test_f_contract_is_independently_scored(self):
        contract={**self.contract(),'class':'F','offsets_ned_m':{'Drone1':[1,-1,0],'Drone2':[-1,1,0]},'max_offset_error_m':.01}
        self.assertTrue(score_visual_trace(self.trace(),contract)['pass'])
        contract['offsets_ned_m']['Drone1']=[0,0,0]
        self.assertFalse(score_visual_trace(self.trace(),contract)['pass'])

if __name__=='__main__':unittest.main()
