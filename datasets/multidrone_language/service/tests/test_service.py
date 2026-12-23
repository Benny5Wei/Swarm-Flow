"""Deterministic offline tests. Real UE is never launched by this suite."""
import copy
import fcntl
import os
import http.client
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import av
import episode_index
from PIL import Image
from planner import compile_plan, InputError, path_clear
from runtime import (FIXED_DAYLIGHT, VideoSink, settings_for, CameraRig, EncoderPipeline,
                     airsim, raw_scene_image, preview_jpeg)
from server import Store, Conflict, App, Server, Handler, dataset_lock
from release_fixture import write_timelines


def request(n=3,category='F',text=None):
    return {'scene_id':'soulcity','instruction_class':category,
            'instruction':text or f'{n}架无人机一字起飞1米，向前飞行2米，然后落地。',
            'drone_count':n,'spawn_positions_ned_m':[{'vehicle_name':f'Drone{i+1}','x':0,'y':3*i,'z':-.3} for i in range(n)],
            'safety_confirmed':True}


class PlannerTests(unittest.TestCase):
    def test_all_node_counts_and_camera_settings(self):
        for n in range(1,11):
            p=compile_plan(request(n))
            config=settings_for(p['request'])
            self.assertEqual(len(config['Vehicles']),n)
            self.assertEqual(config['CameraDefaults']['CaptureSettings'][0]['Height'],720)
            self.assertEqual(config['Vehicles']['Drone1']['Cameras']['overview']['CaptureSettings'][0]['Height'],720)
            self.assertEqual(config['CameraDefaults']['CaptureSettings'][0]['Width'],1280)
            self.assertEqual(config['Vehicles']['Drone1']['Cameras']['overview']['CaptureSettings'][0]['Width'],1280)
            self.assertEqual(config['TimeOfDay'],FIXED_DAYLIGHT)
            self.assertFalse(config['TimeOfDay']['Enabled'])
            self.assertEqual(config['TimeOfDay']['CelestialClockSpeed'],0.0)
            self.assertEqual(len(p['phases'][-1]['targets']),n)
    def test_a_and_f(self):
        p=compile_plan(request(category='A',text='三架无人机起飞3米，向前飞行2米，悬停1秒，然后落地。'))
        self.assertEqual(len(p['phases']),4)
        with self.assertRaises(InputError): compile_plan(request(category='A'))
        with self.assertRaises(InputError): compile_plan(request(text='起飞1米，然后落地。'))
    def test_unknown_semantics_never_ignored(self):
        for text in ['一字起飞后绕大楼一圈落地','一字起飞后寻找行人再落地','一字起飞向前飞行然后落地','一字起飞后向前飞行-2米再落地','一字起飞20米不要落地','一字起飞后落地再起飞']:
            with self.subTest(text=text), self.assertRaises(InputError): compile_plan(request(text=text))
    def test_invalid_fields(self):
        for field,value in [('drone_count',0),('drone_count',11),('drone_count',3.1),('drone_count',True),('scene_id','../../x'),('safety_confirmed',False),('capture',[]),('instruction','四架无人机一字起飞后落地')]:
            p=request();p[field]=value
            with self.subTest(field=field,value=value), self.assertRaises(InputError): compile_plan(p)
        for v in [float('nan'),float('inf'),'invalid',True]:
            p=request();p['spawn_positions_ned_m'][0]['x']=v
            with self.assertRaises(InputError): compile_plan(p)
    def test_spawn_overlap_and_height(self):
        p=request();p['spawn_positions_ned_m'][1]['y']=.1
        with self.assertRaises(InputError): compile_plan(p)
        p=request();p['spawn_positions_ned_m'][1]['z']=-2
        with self.assertRaises(InputError): compile_plan(p)
    def test_crossing_guard(self):
        with self.assertRaises(InputError): path_clear([[0,-3,0],[0,3,0]],[[0,3,0],[0,-3,0]])
    def test_multi_formation(self):
        p=compile_plan(request(text='三架无人机一字起飞3米，形成三角编队，向前飞行3米，恢复一字落地。'))
        self.assertGreaterEqual(len(p['phases']),6)
        compile_plan(request(text='三架无人机V 字起飞3米然后落地。'))


class CameraTests(unittest.TestCase):
    def rig(self):
        c=MagicMock()
        c.simGetCameraInfo.return_value.pose.position=airsim.Vector3r(0,0,0)
        return CameraRig(c,{'Drone1':[0,0,0]})
    def test_single_node_close_overhead(self):
        result=self.rig().track([[2,3,-1]])
        self.assertEqual(result['camera_world_ned_m'],[1.75,3,-3.5])
        self.assertFalse(result['occlusion_checked'])
    def test_multi_node_camera_scales_without_static_viewpoint(self):
        previous=0
        for n in range(2,11):
            positions=[[5,i*3,-2] for i in range(n)]
            result=self.rig().track(positions)
            camera=result['camera_world_ned_m']
            self.assertEqual(camera[0],4)
            self.assertAlmostEqual(camera[1],(n-1)*1.5)
            height=-2-camera[2]
            self.assertGreaterEqual(height,previous)
            previous=height

    def test_overview_fov_is_set_once_not_per_frame(self):
        c=MagicMock()
        c.simGetCameraInfo.return_value.pose.position=airsim.Vector3r(0,0,0)
        rig=CameraRig(c,{'Drone1':[0,0,0]})
        rig.track([[0,0,-1]])
        rig.track([[1,0,-1]])
        self.assertEqual(c.simSetCameraFov.call_count,1)


class PipelineTests(unittest.TestCase):
    def test_encoder_pipeline_keeps_every_source_frame_and_publishes_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sinks={'Drone1':VideoSink(root/'drone',64,48),'overview':VideoSink(root/'overview',64,48)}
            published=[]
            timings={'image_rpc_s':0.,'video_encode_s':0.,'preview_encode_s':0.}
            pipeline=EncoderPipeline(sinks,lambda name,data,metrics:published.append((name,data,metrics)),timings,pending_per_stream=1)
            try:
                raw=bytes([20,40,60])*64*48
                for frame in range(3):
                    for name in sinks:
                        response=MagicMock(width=64,height=48,image_data_uint8=raw,time_stamp=1_000_000_000+frame*20_000_000)
                        pipeline.submit(name,response,1_000_000_000,time.monotonic())
                pipeline.close()
            finally:
                for sink in sinks.values():
                    sink.close()
            self.assertEqual({name:sink.metrics()['frames'] for name,sink in sinks.items()},{'Drone1':3,'overview':3})
            self.assertEqual(len(published),6)
            self.assertGreater(timings['video_encode_s'],0)
            self.assertGreater(timings['preview_encode_s'],0)


class SinkTests(unittest.TestCase):
    def test_real_vfr_encoding_and_timestamp_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'video';sink=VideoSink(p,64,48)
            try:
                for i in range(8):
                    out=io.BytesIO();Image.new('RGB',(64,48),(i*25,20,40)).save(out,'PNG')
                    sink.add(out.getvalue(),1_000_000_000+i*20_000_000,1_000_000_000)
                with self.assertRaises(RuntimeError): sink.add(out.getvalue(),1_140_000_000,1_000_000_000)
            finally: sink.close()
            with av.open(str(p/'video.mp4')) as v:
                frames=list(v.decode(video=0))
                self.assertEqual(len(frames),8)
                self.assertEqual([round(float(f.pts*f.time_base),2) for f in frames],[i*.02 for i in range(8)])
            self.assertAlmostEqual(sink.metrics()['source_simulation_fps'],50)
            self.assertFalse(list(p.glob('*.png')))
    def test_wall_fps_separate_from_simulation_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink=VideoSink(Path(tmp)/'video',64,48)
            image=Image.new('RGB',(64,48),(230,40,10));raw=image.tobytes()
            try:
                for i in range(3):
                    sink.add(raw,1_000_000_000+i*20_000_000,1_000_000_000,
                             image=image,captured_at=100+i*2.)
                m=sink.metrics()
                self.assertEqual(m['source_simulation_fps'],50)
                self.assertEqual(m['wall_capture_fps'],.5)
                self.assertEqual(m['simulation_speed_ratio'],.01)
            finally:sink.close()
            with av.open(str(sink.path)) as video:self.assertEqual(len(list(video.decode(video=0))),3)
    def test_raw_rgb_and_preview_remain_native(self):
        for size in [(1920,1080),(3840,2160)]:
            image=Image.new('RGB',size,(240,30,10));raw=image.tobytes()
            response=MagicMock(width=size[0],height=size[1],image_data_uint8=raw)
            data,decoded=raw_scene_image(response,size)
            self.assertEqual(data,raw);self.assertEqual(decoded.getpixel((0,0)),(240,30,10))
            with Image.open(io.BytesIO(preview_jpeg(decoded))) as preview:
                self.assertEqual(preview.size,size)
                r,g,b=preview.getpixel((0,0));self.assertGreater(r,230);self.assertLess(b,20)
            with self.assertRaises(RuntimeError):raw_scene_image(response,(64,48))
            response.image_data_uint8=raw[:-1]
            with self.assertRaises(RuntimeError):raw_scene_image(response,size)
    def test_native_size_not_upscaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink=VideoSink(Path(tmp)/'v',64,48)
            out=io.BytesIO();Image.new('RGB',(32,24)).save(out,'PNG')
            try:
                with self.assertRaises(RuntimeError): sink.add(out.getvalue(),1000,0)
            finally:sink.close()


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.store=Store(self.root)
        self.ident,self.path=self.store.create(compile_plan(request()))
    def tearDown(self): self.tmp.cleanup()
    def stage(self,qa=True):
        encoded = {}
        for name in ['Drone1','Drone2','Drone3','overview']:
            from capture_quality import capture_dimensions
            width,height = capture_dimensions(self.store.get(self.ident)[1]['request'],name)
            sink=VideoSink(self.path/'video'/name,width,height)
            out=io.BytesIO();Image.new('RGB',(width,height)).save(out,'PNG')
            try:
                for i in range(2): sink.add(out.getvalue(),1_000_000_000+i*200_000_000,1_000_000_000)
            finally: sink.close()
            encoded[name]={'frames':2}
        write_timelines(self.path, ['Drone1','Drone2','Drone3'])
        (self.path/'config/resolved-execution-plan.json').write_bytes((self.path/'config/execution-plan.json').read_bytes())
        quality={'pass':qa,'encoded':encoded}
        (self.path/'quality_report.json').write_text(json.dumps(quality))
        self.store.update(self.ident,status='pending_review',quality=quality)
    def test_pass_moves_files_and_persists(self):
        self.stage();result=self.store.approve(self.ident)
        self.assertEqual(result['status'],'saved');self.assertFalse(self.path.exists())
        public=Path(result['path']); evidence=self.store.evidence_directory(self.ident)
        self.assertEqual({p.name for p in public.iterdir()},{'episode.json','video'})
        self.assertEqual(sorted(p.name for p in (public/'video').iterdir()),['Drone1.mp4','Drone2.mp4','Drone3.mp4','overview.mp4'])
        self.assertTrue((public/'video/Drone1.mp4').samefile(evidence/'video/Drone1/video.mp4'))
        episode=json.loads((public/'episode.json').read_text())
        self.assertEqual(episode['frames']['streams']['overview']['role'],'review')
        self.assertEqual(episode['frames']['streams']['Drone1']['t_ns'],[0,200000000])
        self.assertEqual([len(episode['states']['by_agent']['Drone1']),len(episode['actions'])],[4,3])
        self.assertNotIn('obstacle_avoidance',episode['actions'][0])
        self.assertEqual(Store(self.root).list()[0]['status'],'saved')
        with self.assertRaises(Conflict):self.store.discard(self.ident)
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_catalog_schema_and_repeatable_full_check(self):
        self.stage(); saved=self.store.approve(self.ident, {'notes':'private_fixture'})
        index=self.root/'episodes.jsonl'; row=json.loads(index.read_bytes())
        self.assertEqual(saved['index_status'],'ready')
        self.assertEqual(self.root/row['episode_dir'],Path(saved['path']))
        self.assertEqual((row['episode_id'],row['layout'],row['split'],row['scenario_family_id']),
                         (self.ident,'episode-v1','unassigned',None))
        self.assertEqual(row['joint_state_span_ns'],220_000_000)
        self.assertEqual(row['fpv_frames_per_agent'],{'Drone1':2,'Drone2':2,'Drone3':2})
        self.assertEqual(row['command_ticks_with_velocity'],3); self.assertTrue(row['has_recorded_rgb_schedule'])
        self.assertNotIn(b'private_fixture',index.read_bytes()); self.assertNotIn(str(self.root),index.read_text())
        inode=index.stat().st_ino
        self.assertEqual(episode_index.refresh(self.root, full=True),(1,False))
        with patch.object(episode_index, 'catalog_row', side_effect=AssertionError('cache missed')):
            self.assertEqual(episode_index.refresh(self.root),(1,False))
        self.assertEqual(index.stat().st_ino,inode)

    def test_index_contention_cannot_undo_pass_and_restart_repairs_missing_row(self):
        self.stage(); (self.root/'runs').mkdir()
        fd=os.open(self.root/'runs',os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX)
            with self.assertLogs(level='ERROR'):
                saved=self.store.approve(self.ident)
        finally:
            os.close(fd)
        self.assertEqual((saved['status'],saved['index_status']),('saved','repair_required'))
        self.assertTrue((Path(saved['path'])/'episode.json').is_file())
        self.assertFalse((self.root/'episodes.jsonl').exists())
        restored=Store(self.root)
        self.assertEqual(json.loads((self.root/'episodes.jsonl').read_bytes())['episode_id'],self.ident)
        with self.assertRaises(Conflict): restored.approve(self.ident)

    def test_mixed_layout_cli_check_and_no_partial_rebuild(self):
        # Old collector layout: the original review, QA and media are kept in runs/.
        self.stage(); self.store.update(self.ident,status='saved')
        (self.path/'review.json').write_text('{"decision":"pass"}')
        legacy=self.root/'runs/2026-01-01'/self.ident; legacy.parent.mkdir(parents=True); self.path.rename(legacy)
        self.ident,self.path=self.store.create(compile_plan(request())); self.stage()
        self.assertEqual(self.store.approve(self.ident)['index_status'],'ready')
        index=self.root/'episodes.jsonl'; before=index.read_bytes()
        self.assertEqual([json.loads(l)['layout'] for l in before.splitlines()],['legacy-manifest','episode-v1'])
        cli=[sys.executable,'-B',str(Path(__file__).resolve().parents[2]/'tools/rebuild_episode_index.py'),'--root',str(self.root)]
        def run(*args): return subprocess.run(cli+list(args),capture_output=True,text=True)
        self.assertEqual(run('--check').returncode,0)
        index.write_bytes(b'broken cache'); self.assertEqual(run('--check').returncode,1)
        self.assertEqual(index.read_bytes(),b'broken cache')
        with patch.object(os,'replace',side_effect=OSError('injected index write failure')):
            with self.assertRaisesRegex(OSError,'injected'): episode_index.refresh(self.root,full=True)
        self.assertEqual(index.read_bytes(),b'broken cache'); self.assertFalse(list(self.root.glob('.episodes-*.tmp')))
        self.assertEqual(run().returncode,0); self.assertEqual(index.read_bytes(),before)
        (legacy/'review.json').write_text('{"decision":"fail"}')
        bad=run(); self.assertEqual(bad.returncode,2); self.assertIn(legacy.name,bad.stderr)
        self.assertEqual(index.read_bytes(),before)

    def test_fail_deletes_only_staged_and_keeps_audit(self):
        old=self.root/'runs/2026-01-01/M01/keep.txt';old.parent.mkdir(parents=True);old.write_text('legacy')
        self.stage(False);self.store.discard(self.ident)
        self.assertFalse(self.path.exists());self.assertEqual(old.read_text(),'legacy')
        self.assertTrue((self.root/'system/console/reviews'/f'{self.ident}.json').exists())
    def test_partial_timing_evidence_is_never_published(self):
        self.stage(); timeline=self.path/'video/Drone1/timestamps.csv'
        original=timeline.read_bytes();timeline.write_bytes(original[:original.index(b'\n')+1])
        with self.assertRaisesRegex(Conflict,'timestamp count'):self.store.approve(self.ident)
        self.assertEqual(self.store.get(self.ident)[1]['status'],'pending_review')
        self.assertFalse(list(self.root.glob('runs/*/UI_*')))
        self.assertFalse((self.root/'episodes.jsonl').exists())
        self.assertFalse((self.path/'review.json').exists())
        timeline.write_bytes(original)
        self.assertEqual(self.store.approve(self.ident)['status'],'saved')

    def test_nonlinear_formation_reference_is_exported_with_stable_slot_ids(self):
        from atomic_pilot import bind
        spec = {'case_id':'fixture_v3','scene_id':'citysample','formation':'v','drone_count':3,
                'template_id':'SFAT-M01-default','parameters':{'duration_s':2},
                'center_world_ned_m':[0,0,-5],'heading_degrees':32}
        plan = bind({'atomic_spec':spec,'safety_confirmed':True})
        self.ident,self.path = self.store.create(plan)
        self.stage()
        directory = Path(self.store.approve(self.ident)['path'])
        episode = json.loads((directory/'episode.json').read_bytes())
        contract = plan['atomic_contract']
        self.assertEqual(episode['result']['reference']['formation_template'],
                         {**contract['formation_template'], 'slot_order':contract['slot_order']})
        self.assertEqual(episode['task']['completion']['neighbor_edges'], [[0,1],[0,2]])
        self.assertEqual({a['id']:a['slot'] for a in episode['agents']}, {'Drone1':0,'Drone2':1,'Drone3':2})

    def test_landmark_release_preserves_measured_vs_commanded_and_stop_semantics(self):
        self.stage(); cfg=self.path/'config'; p=cfg/'resolved-execution-plan.json'
        plan=json.loads(p.read_bytes());plan['instruction_resolution']={'landmark_id':'fixture','arrival_contract':True,
              'selected_approach_heading_degrees':35};p.write_text(json.dumps(plan))
        slots={f'Drone{i}':[0,3*i,-1] for i in range(1,4)}
        (cfg/'terminal-report.json').write_text(json.dumps({'contract':{'stop_confirmation_s':0.25},'terminal':{
            'pass':True,'mode':'arrive_hold','effective_slot_targets_world_ned_m':slots}}))
        (cfg/'landmark-arrival-report.json').write_text(json.dumps({'pass':True,'contract':{'required_stable_s':0},
            'last_observation':{'centroid_world_ned_m':[0,6,-1],'centroid_xy_error_m':0.1}}))
        (cfg/'target-framing-report.json').write_text(json.dumps({'mount_calibration':{'Drone1':{'physical_body_offset_m':[0.46,0,0]}}}))
        source=self.path/'actions.jsonl'; rows=[json.loads(s) for s in source.read_text().splitlines()]
        rows[0].update(overview={'horizontal_fov_degrees':75,'private_debug':'not-public'},landmark_framing={'Drone1':{
            'actual_camera_quaternion_xyzw':[0,0,0,1],'desired_camera_world_quaternion_xyzw':[0,0,1,0]}})
        rows[1]['velocity_commands_dispatched']=False
        source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        directory=Path(self.store.approve(self.ident)['path']);e=json.loads((directory/'episode.json').read_bytes())
        self.assertEqual(e['task']['completion']['stop_confirmation_s'],0.25)
        self.assertEqual(e['result']['terminal']['effective_slot_targets_world_ned_m'],slots)
        self.assertEqual(e['result']['arrival']['centroid_xy_error_m'],0.1)
        self.assertEqual(e['result']['reference']['landmark']['selected_approach_heading_degrees'],35)
        self.assertEqual(e['frames']['streams']['overview']['command_track'],[{'t_ns':0,'horizontal_fov_degrees':75}])
        self.assertEqual(e['agents'][0]['measured_camera_offset_body_m'],[0.46,0,0])
        self.assertEqual(e['actions'][0]['commanded_camera_quaternion_xyzw']['Drone1'],[0,0,1,0])
        self.assertEqual(e['actions'][0]['measured_cameras']['Drone1']['actual_camera_quaternion_xyzw'],[0,0,0,1])
        self.assertEqual(e['actions'][1]['velocity_ned_mps'],{})

    def test_release_commit_failure_rolls_back_and_can_retry(self):
        self.stage(); rename=Path.rename
        def fail_commit(path, dest):
            if path.name=='sample':raise OSError('injected publication error')
            return rename(path, dest)
        with patch.object(Path,'rename',fail_commit),self.assertRaisesRegex(OSError,'injected'):
            self.store.approve(self.ident)
        self.assertTrue((self.path/'video/Drone1/video.mp4').is_file())
        self.assertFalse(list(self.root.glob('runs/*/UI_*')))
        restored=Store(self.root)
        self.assertEqual(restored.get(self.ident)[1]['status'],'pending_review')
        self.assertEqual(restored.approve(self.ident)['status'],'saved')

    def test_restart_before_and_after_release_commit(self):
        self.stage(); saved=self.store.approve(self.ident);dest=Path(saved['path'])
        evidence=self.store.evidence_directory(self.ident)
        # Simulate the boundary after publication but before persisting the saved manifest.
        m=json.loads((evidence/'manifest.json').read_bytes());m.update(status='pending_review',path=str(self.path))
        m.pop('release_format');(evidence/'manifest.json').write_text(json.dumps(m))
        self.assertEqual(Store(self.root).get(self.ident)[1]['release_format'], saved['release_format'])
        # Simulate a crash on the other side of the same commit boundary.
        dest.rename(self.root/'not_committed'); recovered=Store(self.root)
        self.assertEqual(recovered.get(self.ident)[0],self.path)
        self.assertEqual(recovered.get(self.ident)[1]['status'],'pending_review')
        self.assertTrue((self.path/'trajectory/all_drones.csv').exists())
    def test_failed_or_incomplete_cannot_pass(self):
        with self.assertRaises(Conflict):self.store.approve(self.ident)
        self.stage(False)
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_restart_marks_orphan_incomplete(self):
        s=Store(self.root)
        self.assertEqual(s.list()[0]['status'],'pending_review');self.assertFalse(s.list()[0]['quality']['pass'])
        report=json.loads((self.path/'quality_report.json').read_text())
        self.assertEqual(report['error'],'service_interrupted')
        self.assertEqual(report['previous_status'],'starting')
        with self.assertRaises(Conflict):s.approve(self.ident)
    def test_missing_channel_cannot_pass(self):
        self.stage();(self.path/'video/Drone2/video.mp4').unlink()
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_corrupt_video_cannot_pass(self):
        self.stage();(self.path/'video/Drone1/video.mp4').write_bytes(b'power-loss-truncated')
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_missing_trajectory_cannot_pass(self):
        self.stage();(self.path/'trajectory/all_drones.csv').unlink()
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_raw_frames_cannot_pass(self):
        self.stage();(self.path/'frame.PNG').write_bytes(b'unwanted')
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_tampered_frame_count_cannot_pass(self):
        self.stage();self.store.get(self.ident)[1]['quality']['encoded']['Drone3']['frames']=999
        with self.assertRaises(Conflict):self.store.approve(self.ident)
    def test_dataset_lock_prevents_second_service_and_releases(self):
        with dataset_lock(self.root):
            with self.assertRaises(Conflict):
                with dataset_lock(self.root): pass
        with dataset_lock(self.root): pass
    def test_restart_recovers_committed_pass_move(self):
        self.stage()
        (self.path/'review.json').write_text(json.dumps({'decision':'pass','reviewed_at':'2026-10-13T00:00:00Z'}))
        dest=self.root/'runs/2026-10-13'/self.ident;dest.parent.mkdir(parents=True)
        self.path.rename(dest)
        restored=Store(self.root).get(self.ident)[1]
        self.assertEqual(restored['status'],'saved');self.assertEqual(restored['path'],str(dest))
    def test_no_inferred_review_from_qa(self):
        self.stage()
        self.assertEqual(Store(self.root).get(self.ident)[1]['status'],'pending_review')
    def test_unsafe_id(self):
        with self.assertRaises(KeyError):self.store.get('../../M01')


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.app=App(Path(self.tmp.name))
        self.server=Server(('127.0.0.1',0),Handler);self.server.app=self.app
        self.port=self.server.server_address[1];self.host=f'127.0.0.1:{self.port}'
        self.server.allowed_hosts={self.host}
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def tearDown(self):self.server.shutdown();self.server.server_close();self.tmp.cleanup()
    def req(self,path,method='GET',body=None,headers=None):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        h={'Host':self.host,'Content-Type':'application/json'};h.update(headers or {})
        c.request(method,path,body=json.dumps(body).encode() if body is not None else None,headers=h)
        r=c.getresponse();result=(r.status,dict(r.getheaders()),r.read());c.close();return result
    def test_health_and_static(self):
        self.assertEqual(json.loads(self.req('/api/health')[2])['mode'],'real')
        status, _, home = self.req('/')
        self.assertEqual(status, 200)
        self.assertIn('Swarm-Flow 主看板'.encode(), home)
        self.assertIn(b'id="consoleLanguage"', home)
        self.assertIn(b'src="/shared/preferences.js" data-language-only', home)
        self.assertIn(b'initLanguage', self.req('/bench/i18n.js')[2])
        status, headers, font = self.req('/bench/fonts/FuturaRenner-Regular.woff2')
        self.assertEqual(status, 200)
        self.assertEqual(headers['Content-Type'], 'font/woff2')
        self.assertEqual(font[:4], b'wOF2')
        self.assertIn(b'SIL OPEN FONT LICENSE', self.req('/bench/fonts/FuturaRenner-LICENSE.txt')[2])
        self.assertNotIn(b'id="fieldTrial"', home)
        self.assertNotIn(b'id="fieldResult"', home)
        self.assertIn(b'id="siteScene"', home)
        self.assertNotIn(b'/api/scene/trial', self.req('/bench/scenes.js')[2])
        self.assertIn(b'id="fieldGroups"', home)
        scenes = json.loads(self.req('/api/scenes')[2])
        covers = [scene['id'] for scene in scenes if scene.get('field_preview')]
        self.assertIn('cargo_port', covers)
        self.assertIn('citysample', covers)
        self.assertIn('soulcity', covers)
        self.assertEqual({s['id'] for s in scenes if s['frozen']}, {'canyon', 'coast', 'forest'})
        self.assertTrue(all(not s['available'] for s in scenes if s['frozen']))
        for key in [*covers, 'three_scenes', 'zoo_field_views']:
            status, headers, _ = self.req(f'/bench/{key}.jpg')
            self.assertEqual(status, 200, key)
            self.assertEqual(headers['Content-Type'], 'image/jpeg')
        self.assertEqual(self.req('/api/scene/trial', 'POST', {'preview_id':'stale'})[0], 404)
        self.assertEqual(self.req('/api/scene/trial', 'POST', {'preview_id':'stale','safety_confirmed':True})[0], 404)

    def test_dashboard_uses_local_futura_and_bundled_renner(self):
        css = self.req('/bench/styles.css')[2].decode()
        for face in ('Futura-Medium', 'Futura-Bold'):
            self.assertIn(f"local('{face}')", css)
            url = f'/bench/fonts/{face}.woff2'
            self.assertNotIn(url, css)
            self.assertEqual(self.req(url)[0], 404)
        self.assertEqual(self.req('/bench/fonts/Futura.ttc')[0], 404)
        self.assertIn('/bench/fonts/FuturaRenner-Regular.woff2', css)

    def test_frozen_scene_cannot_be_started_by_old_clients_or_saved_requests(self):
        with patch.object(self.app.scenes, 'ensure') as launch, patch('server.Collector') as collect:
            for key in ('canyon','coast','forest'):
                raw = dict(request(), scene_id=key)
                for path, payload in [('/api/scene/start', {'preview_scene':key}),
                                      ('/api/scene/start', raw), ('/api/plan', raw), ('/api/collections', raw)]:
                    status, _, body = self.req(path, 'POST', payload)
                    self.assertEqual(status, 400)
                    self.assertIn('已冻结', json.loads(body)['error'])
                self.assertEqual(self.req('/api/plan','POST',dict(raw,user_requested_scene=key))[0], 200)
            launch.assert_not_called()
            collect.assert_not_called()
            self.assertEqual(self.app.store.list(), [])
    def test_live_metrics_and_conditional_requests(self):
        self.app.active_id='UI_'+'b'*16
        image=preview_jpeg(Image.new('RGB',(64,48)))
        metrics={'width':64,'height':48,'frames':1,'source_simulation_fps':50,
                 'wall_capture_fps':.5,'preview_content_type':'image/jpeg'}
        self.app.publish('Drone1',image,metrics)
        path=f'/api/live/{self.app.active_id}/Drone1'
        status,h,body=self.req(path)
        self.assertEqual(status,200);self.assertEqual(body,image)
        self.assertEqual(h['Content-Type'],'image/jpeg')
        self.assertEqual(float(h['X-Simulation-FPS']),50)
        self.assertEqual(float(h['X-Wall-Capture-FPS']),.5)
        self.assertGreaterEqual(float(h['X-Frame-Age-MS']),0)
        status,h2,body=self.req(path,headers={'If-None-Match':h['ETag']})
        self.assertEqual(status,304);self.assertEqual(body,b'')
        self.assertIn('X-Frame-Age-MS',h2)
        # Independent stationary captures must not be suppressed as duplicate HTTP frames.
        self.app.publish('Drone1',image,{**metrics,'frames':2})
        status,h2,_=self.req(path,headers={'If-None-Match':h['ETag']})
        self.assertEqual(status,200);self.assertNotEqual(h['ETag'],h2['ETag'])
        self.assertEqual(h2['X-Frame-Sequence'],'2')
        self.assertEqual(self.req('/api/live/UI_wrong/Drone1')[0],404)
    def test_origin_and_host(self):
        self.assertEqual(self.req('/api/health',headers={'Host':'evil.invalid'})[0],403)
        self.assertEqual(self.req('/api/plan','POST',request(),{'Origin':'https://evil.invalid'})[0],403)
    def test_plan_and_busy_no_launch(self):
        self.assertEqual(self.req('/api/plan','POST',request())[0],200)
        with patch.object(self.app,'busy',return_value=True):
            self.assertEqual(self.req('/api/collections','POST',request())[0],409)
    def test_swarm_health_validation_and_mutual_exclusion(self):
        health=json.loads(self.req('/api/health')[2])
        self.assertIn('swarm_expert',health);self.assertEqual(health['swarm_expert']['endpoint'],'127.0.0.1:41471')
        self.assertEqual(self.req('/api/swarm-expert/start','POST',{'preset':'three_uav_pillar_avoidance_v1','safety_confirmed':False})[0],400)
        self.assertEqual(self.req('/api/swarm-expert/start','POST',{'preset':'other','safety_confirmed':True})[0],400)
        with patch.object(self.app,'busy',return_value=True):
            self.assertEqual(self.req('/api/swarm-expert/start','POST',{'preset':'three_uav_pillar_avoidance_v1','safety_confirmed':True})[0],409)
        with patch.object(self.app.swarm,'busy',return_value=True):
            self.assertEqual(self.req('/api/collections','POST',request())[0],409)

    def test_swarm_start_and_stop_routes_use_manager(self):
        job={'id':'SWARM_JOB_test','stage':'queued'}
        with patch.object(self.app.swarm,'start',return_value=job) as start:
            status,_,body=self.req('/api/swarm-expert/start','POST',{'preset':'three_uav_pillar_avoidance_v1','safety_confirmed':True})
            self.assertEqual(status,202);self.assertEqual(json.loads(body),job);start.assert_called_once()
        with patch.object(self.app.swarm,'stop',return_value={'stage':'stopping'}) as stop:
            self.assertEqual(self.req('/api/swarm-expert/stop','POST',{})[0],202);stop.assert_called_once()

    def test_swarm_episode_artifact_and_traversal(self):
        ident='EXPERT_SWARM_D3_20261018T120000Z';directory=self.app.swarm.output_root/ident;directory.mkdir(parents=True)
        (directory/'manifest.json').write_text(json.dumps({'id':ident,'status':'completed','quality_pass':True}))
        (directory/'quality_report.json').write_text('{}\n')
        episodes=json.loads(self.req('/api/swarm-expert/episodes')[2]);self.assertEqual(episodes[0]['id'],ident)
        base=f'/api/swarm-expert/artifacts/{ident}/'
        self.assertEqual(self.req(base+'quality_report.json')[0],200)
        self.assertEqual(self.req(base+'%2e%2e/secret.json')[0],403)
        self.assertEqual(self.req(base+'video.mp4')[0],403)
    def test_video_range_and_path_traversal(self):
        ident,p=self.app.store.create(compile_plan(request()))
        self.app.store.update(ident,status='pending_review',quality={'pass':False})
        f=p/'video/overview/video.mp4';f.parent.mkdir(parents=True);f.write_bytes(b'0123456789')
        base=f'/api/artifacts/{ident}/'
        status,h,body=self.req(base+'video/overview/video.mp4',headers={'Range':'bytes=2-5'})
        self.assertEqual((status,body),(206,b'2345'));self.assertEqual(h['Content-Range'],'bytes 2-5/10')
        self.assertEqual(self.req(base+'video/overview/video.mp4',headers={'Range':'bytes=99-'})[0],416)
        self.assertEqual(self.req(base+'%2e%2e/secret.json')[0],403)
    def test_open_ended_video_range_is_bounded(self):
        ident,p=self.app.store.create(compile_plan(request()))
        self.app.store.update(ident,status='pending_review',quality={'pass':False})
        f=p/'video/overview/video.mp4';f.parent.mkdir(parents=True);f.write_bytes(b'0'*(3*1024*1024))
        status,headers,body=self.req(f'/api/artifacts/{ident}/video/overview/video.mp4',headers={'Range':'bytes=0-'})
        self.assertEqual(status,206);self.assertEqual(len(body),2*1024*1024)
        self.assertEqual(headers['Content-Range'],f'bytes 0-{2*1024*1024-1}/{3*1024*1024}')
        self.assertEqual(self.req('/api/health')[0],200)
    def test_cancel_scene_load_does_not_stop_collection(self):
        self.assertEqual(self.req('/api/scene/stop','POST',{})[0],409)
        with patch.object(self.app,'busy',return_value=True):
            self.assertEqual(self.req('/api/scene/stop','POST',{})[0],202)
            self.assertTrue(self.app.cancel.is_set())
            self.app.cancel.clear();self.app.active_id='UI_'+'a'*16
            self.assertEqual(self.req('/api/scene/stop','POST',{})[0],409)
            self.assertFalse(self.app.cancel.is_set())
    def test_review_api_requires_explicit_no_frames(self):
        ident,p=self.app.store.create(compile_plan(request()))
        self.assertEqual(self.req(f'/api/staged/{ident}/approve','POST',{'reviewer_decision':'pass'})[0],400)
        self.assertEqual(self.req(f'/api/staged/{ident}','DELETE')[0],409)

if __name__=='__main__':unittest.main()
