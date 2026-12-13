"""Lossless pipeline regressions. No UE launched, no accepted samples produced."""
import csv
import io
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av
from PIL import Image
from runtime import EncoderPipeline, VideoSink, packed_rgb_frame, raw_scene_bytes


class NoTraversalList(list):
    def __iter__(self):
        raise AssertionError('metrics must not traverse history')
    def __getitem__(self, key):
        if isinstance(key, slice):
            raise AssertionError('metrics must not copy history')
        return super().__getitem__(key)


def response(index, width=64, height=48):
    return SimpleNamespace(width=width, height=height,
        image_data_uint8=bytes([index % 256, 40, 160])*width*height,
        time_stamp=1_000_000_000+index*20_000_000)


class CapturePipelineTests(unittest.TestCase):
    def test_raw_copy_preserves_rgb_and_padded_strides(self):
        for width, height in [(1,1), (17,13), (64,48), (1920,1080), (3840,2160)]:
            data=(bytes(range(256))*((width*height*3+255)//256))[:width*height*3]
            frame=packed_rgb_frame(data,width,height)
            self.assertEqual(frame.to_image().tobytes(),data)
            self.assertEqual((frame.width,frame.height),(width,height))
        with self.assertRaises(RuntimeError): packed_rgb_frame(b'x',2,2)

    def test_incremental_metrics_never_walk_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink=VideoSink(Path(tmp)/'video',64,48)
            try:
                self.assertEqual(sink.metrics()['max_source_gap_s'],0)
                for i,stamp in enumerate([1_000_000_000,1_020_000_000,1_050_000_000,1_060_000_000]):
                    sink.add(response(i).image_data_uint8,stamp,1_000_000_000,raw_rgb=True,captured_at=100+i)
                sink.times=NoTraversalList(sink.times)
                sink.wall_times=NoTraversalList(sink.wall_times)
                m=sink.metrics()
                self.assertEqual(m['frames'],4)
                self.assertEqual(m['max_source_gap_s'],.03)
                self.assertEqual(m['source_simulation_fps'],50)
                self.assertEqual(m['wall_capture_fps'],1)
                with self.assertRaises(RuntimeError):
                    sink.add(response(5).image_data_uint8,1_060_000_000,1_000_000_000,raw_rgb=True)
                self.assertEqual(sink.metrics(),m)
            finally: sink.close()

    def test_direct_rgb_matches_legacy_decoded_video_and_pts(self):
        with tempfile.TemporaryDirectory() as tmp:
            sinks=[VideoSink(Path(tmp)/name,64,48) for name in ['pil','raw']]
            try:
                for i in range(8):
                    data=bytes((k*17+i*31)%256 for k in range(64*48*3))
                    stamp=1_000_000_000+i*21_000_000
                    sinks[0].add(data,stamp,1_000_000_000,image=Image.frombytes('RGB',(64,48),data))
                    sinks[1].add(data,stamp,1_000_000_000,raw_rgb=True)
            finally:
                for sink in sinks: sink.close()
            decoded=[]
            for sink in sinks:
                with av.open(str(sink.path)) as video:
                    decoded.append([(float(f.pts*f.time_base),f.to_image().tobytes()) for f in video.decode(video=0)])
            self.assertEqual(decoded[0],decoded[1])
            self.assertEqual(len(decoded[1]),8)
            rows=list(csv.DictReader((sinks[1].path.parent/'timestamps.csv').open()))
            self.assertEqual(len(rows),8)
            self.assertEqual([int(row['frame']) for row in rows],list(range(8)))

    def test_preview_is_separate_bounded_and_preserves_every_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink=VideoSink(Path(tmp)/'video',64,48)
            entered,release,done=threading.Event(),threading.Event(),threading.Event()
            published=[]; errors=[]; timings={}
            def publish(name,data,metrics):
                entered.set()
                if not release.wait(5): raise RuntimeError('test release timeout')
                with Image.open(io.BytesIO(data)) as image: self.assertEqual(image.size,(64,48))
                published.append(metrics)
            pipe=EncoderPipeline({'Drone1':sink},publish,timings,pending_per_stream=1)
            def produce():
                try:
                    for i in range(12):pipe.submit('Drone1',response(i),1_000_000_000,100+i)
                except Exception as exc:errors.append(exc)
                finally:done.set()
            producer=threading.Thread(target=produce,daemon=True)
            producer.start()
            try:
                self.assertTrue(entered.wait(2))
                deadline=time.monotonic()+2
                while sink.count<3 and time.monotonic()<deadline:time.sleep(.01)
                self.assertGreaterEqual(sink.count,3,'archive encoding should advance while publication waits')
                self.assertFalse(done.is_set(),'bounded queues must backpressure the producer')
                self.assertEqual(pipe._previews['Drone1'].maxsize,1)
                self.assertEqual(pipe._queues['Drone1'].maxsize,1)
            finally:
                release.set();producer.join(5);pipe.close();sink.close()
            self.assertFalse(errors)
            self.assertFalse(producer.is_alive())
            self.assertEqual([m['frames'] for m in published],list(range(1,13)))
            self.assertEqual([m['captured_monotonic_s'] for m in published],list(range(100,112)))
            with av.open(str(sink.path)) as video:self.assertEqual(len(list(video.decode(video=0))),12)
            for key in ['archive_queue_wait_s','preview_queue_wait_s','metrics_s','preview_publish_s','raw_validation_s']:
                self.assertIn(key,timings)
            pipe.close()
            with self.assertRaises(RuntimeError):pipe.submit('Drone1',response(12),0,0)
            self.assertTrue(all(not t.is_alive() for t in pipe._threads+pipe._preview_threads))

    def test_failure_joins_both_stages_before_sink_close(self):
        for failure in ['raw','preview']:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                sink=VideoSink(Path(tmp)/'video',64,48)
                def publish(*args):raise RuntimeError('deliberate publish failure')
                pipe=EncoderPipeline({'Drone1':sink},publish,{},pending_per_stream=1)
                r=response(0)
                if failure=='raw':r.image_data_uint8=b'invalid'
                pipe.submit('Drone1',r,1_000_000_000,0)
                try:
                    with self.assertRaisesRegex(RuntimeError,'异步图像编码失败'):pipe.close()
                    self.assertTrue(all(not t.is_alive() for t in pipe._threads+pipe._preview_threads))
                    self.assertEqual(pipe._queues['Drone1'].unfinished_tasks,0)
                    self.assertEqual(pipe._previews['Drone1'].unfinished_tasks,0)
                finally:sink.close()

    def test_reject_unbounded_or_invalid_capacity(self):
        for value in [0,-1,True,1.5]:
            with self.subTest(value=value),self.assertRaises(ValueError):EncoderPipeline({},lambda *a:None,{},value)

    def test_wrong_native_size_rejected(self):
        with self.assertRaises(RuntimeError):raw_scene_bytes(response(0),(1920,1080))

if __name__=='__main__':unittest.main()
