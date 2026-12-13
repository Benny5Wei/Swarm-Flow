"""Native resolution regressions using synthetic RGB and temporary samples only."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av
from capture_quality import capture_dimensions, normalize_resolutions, RESOLUTION_SIZES
from planner import compile_plan, InputError
from runtime import settings_for, launch_args_for, SCENES, SceneManager, VideoSink
from server import Store, Conflict
from airborne_start import verify_rgb
from test_service import request
from release_fixture import write_timelines
import test_airborne_start


def raw(resolution=None, n=3):
    result=request(n)
    if resolution is not None:
        result['capture']={'fpv_native_resolution':resolution,'third_person_native_resolution':resolution}
    return result


class CaptureQualityTests(unittest.TestCase):
    def test_default_is_native_720p_for_every_camera(self):
        for n in (1,3,10):
            plan=compile_plan(raw(n=n))
            config=settings_for(plan['request'])
            cameras=[config['CameraDefaults']['CaptureSettings'][0],
                     config['Vehicles']['Drone1']['Cameras']['overview']['CaptureSettings'][0]]
            self.assertEqual([(c['Width'],c['Height']) for c in cameras],[(1280,720)]*2)
            self.assertEqual(plan['request']['capture']['rgb_hz'],5)

    def test_supported_sizes_reach_camera_settings_and_offscreen_viewport(self):
        for resolution,(width,height) in RESOLUTION_SIZES.items():
            with self.subTest(resolution=resolution):
                plan=compile_plan(raw(resolution))
                config=settings_for(plan['request'])
                for camera in [config['CameraDefaults']['CaptureSettings'][0],
                               config['Vehicles']['Drone1']['Cameras']['overview']['CaptureSettings'][0]]:
                    self.assertEqual((camera['Width'],camera['Height']),(width,height))
                    self.assertFalse(camera['ForceUpdate'])
                args=launch_args_for(SCENES['soulcity'],Path('/tmp/unused-settings'),Path('/tmp/unused-log'),capture=plan['request']['capture'])
                self.assertIn(f'-ResX={width}',args)
                self.assertIn(f'-ResY={height}',args)
                self.assertIn('-RenderOffscreen',args)
                self.assertEqual(plan['request']['capture']['rgb_hz'],5)

    def test_interactive_picker_keeps_its_readable_viewport(self):
        args=launch_args_for(SCENES['citysample'],Path('/tmp/settings'),Path('/tmp/log'),
            selection_request=Path('/tmp/picker'),capture=raw('640×360')['capture'])
        self.assertIn('-windowed',args)
        self.assertIn('-ResX=1920',args)
        self.assertIn('-ResY=1080',args)

    def test_invalid_dimensions_are_rejected_before_launch(self):
        for field in ('fpv_native_resolution','third_person_native_resolution'):
            for value in (None,True,[],{},720,'720p','1280x720','1281×720','99999×99999',''):
                data=raw('1280×720');data['capture'][field]=value
                with self.subTest(field=field,value=value),self.assertRaises(InputError):compile_plan(data)

    def test_explicit_legacy_dimensions_are_preserved(self):
        for overview in ('1920×1080','3840×2160'):
            data=raw();data['capture']={'third_person_native_resolution':overview}
            plan=compile_plan(data)
            self.assertEqual(capture_dimensions(plan['request'],'Drone1'),(1920,1080))
            self.assertEqual(capture_dimensions(plan['request'],'overview'),RESOLUTION_SIZES[overview])
        data=raw('1280×720');data['capture']['third_person_native_resolution']='3840×2160'
        self.assertEqual(compile_plan(data)['request']['capture']['fpv_native_resolution'],'1280×720')

    def test_scene_reuse_requires_matching_native_dimensions(self):
        req=compile_plan(raw('1280×720'))['request']
        manager=SceneManager();manager.state={'status':'ready'};manager.process=Mock()
        manager.process.poll.return_value=None
        manager.signature=json.dumps([req['scene_id'],settings_for(req),None,req.get('selection_ref')],sort_keys=True)
        with patch.object(manager,'prepare_environment'),patch('runtime.client'),patch.object(manager,'stop') as stop:
            manager.ensure(req)
            stop.assert_not_called()
        changed=compile_plan(raw('640×360'))['request']
        with patch.object(manager,'stop',side_effect=RuntimeError('restart required')) as stop:
            with self.assertRaisesRegex(RuntimeError,'restart required'):manager.ensure(changed)
            stop.assert_called_once()

    def test_initial_rgb_checks_selected_size_and_still_rejects_mismatch(self):
        for resolution in ('640×360','1280×720'):
            req=compile_plan(raw(resolution))['request'];width,height=RESOLUTION_SIZES[resolution]
            names=['Drone1','Drone2','Drone3'];stamp=100_000_000
            responses=[NS(width=width,height=height,time_stamp=stamp,image_data_uint8=bytes(width*height*3)) for _ in range(4)]
            groups=[('batch',[(n,'0') for n in [*names,'overview']],responses,0,0)]
            self.assertEqual(len(verify_rgb(groups,names,req,stamp)),4)
            responses[0].width+=2
            with self.assertRaises(RuntimeError):verify_rgb(groups,names,req,stamp)

    def test_low_resolution_runs_through_airborne_collector_and_qa(self):
        fixture=test_airborne_start.CollectorIntegrationTests()
        for resolution in ('640×360','1280×720'):
            with self.subTest(resolution=resolution),tempfile.TemporaryDirectory() as tmp:
                client,collector,quality=fixture.run_fake(tmp,resolution=resolution)
                self.assertTrue(quality['pass'],quality.get('error'))
                self.assertTrue(quality['checks']['encoded_native_dimensions'])
                self.assertEqual(len(collector.sinks),4)
                for sink in collector.sinks.values():
                    self.assertEqual((sink.width,sink.height),RESOLUTION_SIZES[resolution])
                    self.assertGreaterEqual(sink.count,2)


class NativeVideoReviewTests(unittest.TestCase):
    def stage(self,root,resolution,encoded_resolution=None,legacy=False):
        data=raw(resolution,n=1)
        if legacy:data['capture']={'fpv_native_resolution':'1920×1080','third_person_native_resolution':'3840×2160'}
        plan=compile_plan(data);store=Store(root);ident,directory=store.create(plan)
        encoded={}
        for name in ('Drone1','overview'):
            width,height=RESOLUTION_SIZES[encoded_resolution] if encoded_resolution else capture_dimensions(plan['request'],name)
            sink=VideoSink(directory/'video'/name,width,height,nominal_hz=5)
            try:
                for index in range(2):
                    sink.add(bytes([index*30,40,50])*(width*height),1_000_000_000+index*200_000_000,1_000_000_000,raw_rgb=True)
            finally:sink.close()
            with av.open(str(directory/'video'/name/'video.mp4')) as movie:
                frames=list(movie.decode(video=0))
                self.assertEqual(len(frames),2)
                self.assertEqual((frames[0].width,frames[0].height),(width,height))
                self.assertAlmostEqual(float(frames[1].pts*frames[1].time_base-frames[0].pts*frames[0].time_base),.2,places=5)
            encoded[name]={'frames':2,'width':width,'height':height}
        write_timelines(directory, ['Drone1'])
        (directory/'config/resolved-execution-plan.json').write_text(json.dumps(plan))
        quality={'pass':True,'synthetic':True,'encoded':encoded}
        (directory/'quality_report.json').write_text(json.dumps(quality))
        store.update(ident,status='pending_review',quality=quality)
        return store,ident,directory

    def test_each_native_size_encodes_and_passes_review(self):
        for resolution in RESOLUTION_SIZES:
            with self.subTest(resolution=resolution),tempfile.TemporaryDirectory() as tmp:
                store,ident,directory=self.stage(Path(tmp),resolution)
                saved=store.approve(ident,review={'reviewer':'isolated-quality-test'})
                self.assertEqual(saved['status'],'saved')
                self.assertFalse(directory.exists())
                self.assertEqual(saved['request']['capture']['fpv_native_resolution'],resolution)

    def test_mismatched_native_video_is_not_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            store,ident,directory=self.stage(Path(tmp),'1280×720',encoded_resolution='640×360')
            with self.assertRaisesRegex(Conflict,'尺寸错误'):store.approve(ident)
            self.assertTrue(directory.exists())

    def test_existing_mixed_1080p_4k_sample_still_passes_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            store,ident,_=self.stage(Path(tmp),'1280×720',legacy=True)
            self.assertEqual(store.approve(ident)['status'],'saved')


if __name__=='__main__':unittest.main()
