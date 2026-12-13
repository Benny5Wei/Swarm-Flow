"""Static RGB pilot contract, compiler, and independent measured-trace tests."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import test_visual_collection as visual
from planner import compile_plan, InputError
from rgb_visual_task import SCHEMA, task_instruction, validate_task, score_trace, evaluate_episode, full_flight_safety_pass
from visual_rgb import _canonical_hash, sha256, write_json


def task(category='A', n=2):
    value={'schema':SCHEMA,'target_id':0,'takeoff_height_m':3.,'hold_s':.2,'max_sample_gap_s':.1,
           'min_box_area_fraction':.0001,'max_center_error_fraction':.5,
           'max_image_state_delta_ns':0,'max_fleet_timestamp_spread_ns':0,'min_pair_separation_m':2.}
    if category=='F':
        value['formation']={'frame':'world_NED','scope':'observation_phase_only','deformation':'forbidden',
                             'offsets_m':{f'Drone{i+1}':[0.,3.*(i-(n-1)/2),0.] for i in range(n)},'max_error_m':.2}
    return value


def request(category='A', n=2):
    value=visual.service_fixtures.request(n=n,category=category)
    value['capture']={'profile':visual.PROFILE,'visual':dict(visual.CONFIG)}
    value['visual_task']=task(category,n)
    value['instruction']=task_instruction(value['visual_task'],category)
    return value


def trace():
    return [{'t_s':i/10.,'image_state_delta_ns':0,'fleet_timestamp_spread_ns':0,
             'vehicles':{f'Drone{j+1}':{'position_world_ned_m':[0.,3.*(j-.5),-3.],
                         'status':'detected','marker_id':0,'area_fraction':.1,'center_error_fraction':0.,'collision':False}
                         for j in range(2)}} for i in range(3)]


class TaskTests(unittest.TestCase):
    def test_a_has_no_formation_template_and_keeps_each_initial_viewpoint(self):
        raw=request();plan=compile_plan(raw)
        self.assertEqual(plan['request']['visual_task'],raw['visual_task'])
        self.assertEqual(len(plan['phases']),3)
        self.assertTrue(plan['phases'][1]['rgb_observation_window'])
        self.assertEqual(plan['visual_task']['teacher'],'hold_initial_viewpoints_no_formation_cost')
        for row in raw['spawn_positions_ned_m']:
            self.assertEqual(plan['phases'][1]['targets'][row['vehicle_name']][:2],[row['x'],row['y']])
    def test_f_has_explicit_named_slots_and_separate_plan(self):
        raw=request('F');plan=compile_plan(raw)
        self.assertEqual(len(plan['phases']),4)
        self.assertEqual(plan['phases'][1]['targets'],{'Drone1':[0.,0.,-3.],'Drone2':[0.,3.,-3.]})
        self.assertTrue(plan['phases'][2]['rgb_observation_window'])
        self.assertNotEqual(plan['visual_task']['teacher'],compile_plan(request())['visual_task']['teacher'])
    def test_text_target_or_depth_mismatch_rejected(self):
        for mutation in ['text','target','depth','no_visual','sampling']:
            raw=request()
            if mutation=='text':raw['instruction']='飞到一个建筑'
            if mutation=='target':raw['visual_task']['target_id']=1
            if mutation=='depth':raw['visual_task']['depth']=1
            if mutation=='no_visual':raw['capture']={}
            if mutation=='sampling':raw['capture']['visual']['sample_every_n_packets']=2
            with self.subTest(mutation=mutation),self.assertRaises(InputError):compile_plan(raw)
    def test_a_cannot_hide_f_slots(self):
        raw=request();raw['visual_task']['formation']=task('F')['formation']
        with self.assertRaises(InputError):compile_plan(raw)
    def test_f_contract_missing_roles_invalid_frame_and_collision_margin_rejected(self):
        for mutation in ['roles','frame','margin']:
            raw=request('F');f=raw['visual_task']['formation']
            if mutation=='roles':f['offsets_m'].pop('Drone2')
            if mutation=='frame':f['frame']='rotatable'
            if mutation=='margin':f['offsets_m']={'Drone1':[0,-1,0],'Drone2':[0,1,0]}
            with self.assertRaises(InputError):compile_plan(raw)
    def test_actual_evidence_success_and_a_formation_not_applicable(self):
        score=score_trace(trace(),task(),'A',['Drone1','Drone2'])
        self.assertTrue(score['task_success']);self.assertIsNone(score['formation_compliant'])
        self.assertFalse(score['research_accepted'])
    def test_wrong_target_missing_ambiguous_small_and_offcenter_fail(self):
        for changes in [{'marker_id':2},{'status':'not_found'},{'status':'ambiguous'},
                        {'area_fraction':0.},{'center_error_fraction':1.}]:
            samples=trace()
            for s in samples:s['vehicles']['Drone1'].update(changes)
            self.assertFalse(score_trace(samples,task(),'A',['Drone1','Drone2'])['task_success'])
    def test_gaps_skew_missing_fleet_and_collision_cannot_pass(self):
        for label in ['gap','image_skew','fleet_skew','collision','separation']:
            samples=trace()
            if label=='gap':samples[1]['t_s']=.11
            if label=='image_skew':samples[1]['image_state_delta_ns']=1
            if label=='fleet_skew':samples[1]['fleet_timestamp_spread_ns']=1
            if label=='collision':samples[1]['vehicles']['Drone1']['collision']=True
            if label=='separation':samples[1]['vehicles']['Drone1']['position_world_ned_m']=[0,1.5,-3]
            with self.subTest(label=label):self.assertFalse(score_trace(samples,task(),'A',['Drone1','Drone2'])['task_success'])
        samples=trace();samples[1]['vehicles'].pop('Drone1')
        with self.assertRaises(ValueError):score_trace(samples,task(),'A',['Drone1','Drone2'])
    def test_named_role_swap_fails_f_not_hidden_a_cost(self):
        samples=trace()
        for s in samples:
            for name in s['vehicles']:s['vehicles'][name]['position_world_ned_m'][1]*=-1
        self.assertFalse(score_trace(samples,task('F'),'F',['Drone1','Drone2'])['task_success'])
        self.assertTrue(score_trace(samples,task(),'A',['Drone1','Drone2'])['task_success'])
    def test_plan_finished_without_visible_target_fails(self):
        samples=trace()
        for s in samples:
            for v in s['vehicles'].values():v['status']='not_found'
        self.assertFalse(score_trace(samples,task(),'A',['Drone1','Drone2'])['task_success'])


class IndependentEpisodeTests(unittest.TestCase):
    def fixture(self, root):
        raw=request(n=1);plan=compile_plan(raw);req=plan['request']
        detector=visual.Detector()
        detector.detect=lambda *a:[{'label':'fiducial_marker_id_0','marker_id':0,
                                   'bbox_xyxy':[800,440,1120,640],'confidence':1.}]
        worker=visual.VisualCollection(root,req['capture']['visual'],scene_id='soulcity',
               settings=visual.runtime.settings_for(req),scene_config={},
               detector_factory=lambda:detector,task_request=req)
        for i in range(3):
            snapshots=visual.frames(i)
            snapshots['Drone1'].update(timestamp_ns=1000000000+i*100000000,
                                       state_timestamp_ns=1000000000+i*100000000)
            worker.submit_rgb(f'{i:08d}',snapshots);worker._queue.join()
        worker.close()
        from visual_collection import ARUCO_BINARY
        shutil.copy2(ARUCO_BINARY,root/'config/visual/aruco_marker_detector')
        path=root/'trajectory/all_drones.csv';path.parent.mkdir()
        with path.open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['drone_id','simulation_timestamp_ns',
                'simulation_elapsed_s','phase','x_ned_m','y_ned_m','z_ned_m'])
            writer.writeheader()
            for i in range(3):
                writer.writerow(dict(drone_id='Drone1',simulation_timestamp_ns=1000000000+i*100000000,
                    simulation_elapsed_s=i/10,phase=1,x_ned_m=0,y_ned_m=0,z_ned_m=-3))
        checks={key:True for key in ('execution_completed','all_streams','landed_and_disarmed',
            'rgb_5hz_schedule_complete','rgb_5hz_timestamps_valid','rgb_streams_synchronized',
            'on_demand_rendering_verified','encoded_all_frames',
            'visual_shadow_healthy','rgb_visual_artifacts_valid','rgb_visual_task_success')}
        write_json(root/'instruction.json',req)
        write_json(root/'config/resolved-execution-plan.json',plan)
        write_json(root/'quality_report.json',{'pass':True,'checks':checks})
        return req,plan,detector

    def test_checker_redetects_rgb_not_cached_success_and_requires_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);req,plan,detector=self.fixture(root)
            with patch('visual_rgb.ArucoStaticMarkerDetector',return_value=detector):
                score=evaluate_episode(root,req,plan,safety_pass=True)
                self.assertTrue(score['task_success']);self.assertFalse(score['research_accepted'])
                self.assertFalse(evaluate_episode(root,req,plan,safety_pass=False)['task_success'])
                detector.detect=lambda *args:[]
                self.assertFalse(evaluate_episode(root,req,plan,safety_pass=True)['task_success'])
            self.assertTrue((root/'evaluation/rgb-visual-task.json').is_file())

    def test_contract_and_observation_window_cannot_be_changed_at_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);req,plan,detector=self.fixture(root)
            changed=copy.deepcopy(req);changed['visual_task']['hold_s']=.3
            with self.assertRaisesRegex(ValueError,'frozen contract'):
                evaluate_episode(root,changed,plan,safety_pass=True)
            changed=copy.deepcopy(plan);changed['phases'][0]['rgb_observation_window']=True
            with self.assertRaisesRegex(ValueError,'phase signature'):
                evaluate_episode(root,req,changed,safety_pass=True)
            saved=json.loads((root/'config/visual/task-request.json').read_text())
            saved['visual_task']['hold_s']=.3
            write_json(root/'config/visual/task-request.json',saved)
            self.assertFalse(visual.audit_rgb_artifacts(root)['pass'])

    def test_unknown_replay_binary_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);req,plan,detector=self.fixture(root)
            (root/'config/visual/aruco_marker_detector').write_text('not the trusted binary')
            with patch('visual_rgb.ArucoStaticMarkerDetector') as constructor:
                with self.assertRaisesRegex(ValueError,'trusted pinned binary'):
                    evaluate_episode(root,req,plan,safety_pass=True)
                constructor.assert_not_called()

    def test_mandatory_safety_gates_cannot_be_missing_or_truthy_values(self):
        req=compile_plan(request())['request']
        self.assertFalse(full_flight_safety_pass({},req))
        self.assertFalse(full_flight_safety_pass(None,req))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);req,_,_=self.fixture(root)
            checks=json.loads((root/'quality_report.json').read_text())['checks']
            self.assertTrue(full_flight_safety_pass(checks,req))
            checks['rgb_visual_task_success']=False  # re-evaluate, do not trust this flag
            self.assertTrue(full_flight_safety_pass(checks,req))
            checks['execution_completed']=1
            self.assertFalse(full_flight_safety_pass(checks,req))
            checks['execution_completed']=True
            req['capture']['obstacle_avoidance_enabled']=True
            self.assertFalse(full_flight_safety_pass(checks,req))

    def test_cli_redetects_blank_rgb_instead_of_trusting_cached_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'episode';root.mkdir()
            self.fixture(root)
            cli=Path(__file__).resolve().parents[2]/'tools/verify_rgb_visual_episode.py'
            out=base/'independent'
            completed=subprocess.run([sys.executable,str(cli),'--episode',str(root),'--output',str(out)],
                                     capture_output=True,text=True,timeout=30)
            self.assertEqual(completed.returncode,1,completed.stderr)
            result=json.loads((out/'report.json').read_text())
            self.assertTrue(result['artifact_audit']['pass'])
            self.assertFalse(result['task']['task_success'])
            self.assertIn('TARGET_MISSING_WRONG_OR_AMBIGUOUS',result['task']['failure_reasons'])
            self.assertFalse(result['research_accepted'])
            self.assertFalse((root/'evaluation').exists())
            retry=subprocess.run([sys.executable,str(cli),'--episode',str(root),'--output',str(out)],
                                 capture_output=True,text=True,timeout=30)
            self.assertEqual(retry.returncode,2)

    def test_cli_missing_instruction_cannot_downgrade_task_to_artifact_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'episode';root.mkdir();self.fixture(root)
            (root/'instruction.json').rename(root/'removed-instruction.json')
            cli=Path(__file__).resolve().parents[2]/'tools/verify_rgb_visual_episode.py'
            out=base/'independent'
            completed=subprocess.run([sys.executable,str(cli),'--episode',str(root),'--output',str(out)],
                                     capture_output=True,text=True,timeout=30)
            self.assertEqual(completed.returncode,1,completed.stderr)
            result=json.loads((out/'report.json').read_text())
            self.assertFalse(result['pass']);self.assertIn('missing',result['errors'][0])


if __name__=='__main__':unittest.main()
