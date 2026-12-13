import sys
from pathlib import Path
import unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from image_capture import ImageCapture


def response(camera='0'):
    return dict(camera_name=camera,message='',pixels_as_float=False,compress=False,image_type=0,
                width=1920,height=1080,time_stamp=1,image_data_uint8=b'')


class ImageCaptureTests(unittest.TestCase):
    def client(self,responses):
        c=Mock()
        c.client.call.side_effect=[{'protocol':1,'maximum_cameras':11,'paused_only':1},responses]
        return c
    def test_all_configured_fleets_single_rpc_preserves_camera_order(self):
        for n in range(1,11):
            with self.subTest(n=n):
                names=[f'Drone{i+1}' for i in range(n)]
                replies=[response(),response('overview')]+[response() for _ in range(n-1)]
                c=self.client(replies);capture=ImageCapture(c,names,mode='batch')
                groups=list(capture.groups());self.assertEqual(len(groups),1)
                key,channels,images,_,elapsed=groups[0]
                self.assertEqual(key,'batch_all_vehicles');self.assertGreaterEqual(elapsed,0)
                self.assertEqual([v[0] for v in channels],['Drone1','overview',*names[1:]])
                self.assertEqual(len(images),n+1)
                args=c.client.call.call_args.args
                self.assertEqual(args[0],'simGetCollectionImages')
                self.assertEqual(args[2],['Drone1','Drone1',*names[1:]])
                c.simGetImages.assert_not_called()
    def test_serial_unchanged_and_no_capability_rpc(self):
        c=Mock();c.simGetImages.side_effect=[[response(),response('overview')],[response()]]
        groups=list(ImageCapture(c,['Drone1','Drone2']).groups())
        self.assertEqual([g[0] for g in groups],['Drone1','Drone2'])
        self.assertEqual(c.simGetImages.call_count,2);c.client.call.assert_not_called()
    def test_missing_response_never_falls_back(self):
        c=self.client([response()]);capture=ImageCapture(c,['Drone1'],mode='batch')
        with self.assertRaisesRegex(RuntimeError,'数量'):list(capture.groups())
        c.simGetImages.assert_not_called()
    def test_wrong_camera_or_image_metadata_rejected(self):
        for field,value in [('camera_name','wrong'),('message','render failed'),('image_type',1),('compress',True),('pixels_as_float',True)]:
            with self.subTest(field=field):
                r=response();r[field]=value
                c=self.client([r,response('overview')]);capture=ImageCapture(c,['Drone1'],mode='batch')
                with self.assertRaisesRegex(RuntimeError,'元数据'):list(capture.groups())
                c.simGetImages.assert_not_called()
    def test_protocol_failure_is_not_silently_downgraded(self):
        for caps in [None,{}, {'protocol':2,'maximum_cameras':11,'paused_only':1},
                     {'protocol':1,'maximum_cameras':1,'paused_only':1},
                     {'protocol':1,'maximum_cameras':11,'paused_only':0}]:
            c=Mock();c.client.call.return_value=caps
            with self.assertRaisesRegex(RuntimeError,'协议'):ImageCapture(c,['Drone1'],mode='batch')
            c.simGetImages.assert_not_called()
    def test_transport_failure_propagates_without_retry(self):
        c=Mock();c.client.call.side_effect=TimeoutError('no response')
        with self.assertRaises(TimeoutError):ImageCapture(c,['Drone1'],mode='batch')
        self.assertEqual(c.client.call.call_count,1)
    def test_invalid_fleet_or_mode_rejected(self):
        for names in [[],['Drone2'],['Drone1','Drone1'],['Drone1']+[f'Drone{i}' for i in range(2,12)]]:
            with self.assertRaises(ValueError):ImageCapture(Mock(),names)
        with self.assertRaises(ValueError):ImageCapture(Mock(),['Drone1'],mode='parallel')

if __name__=='__main__':unittest.main()
