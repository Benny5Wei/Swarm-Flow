"""Optical gate regressions; no live UE, simulation control or production store."""
import copy
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

import site_landmark_live as live
import site_view_depth as depth
from airborne_start import MeasuredGeometryRejection
from runtime import settings_for
from test_site_landmark import bound, measured_hit, sample

STAMP=123456789
ORIGIN=[100.,30.,-1.]
W,H=160,100
def vec(p): return NS(**dict(zip(('x_val','y_val','z_val'),p)))
Q=NS(x_val=0.,y_val=0.,z_val=0.,w_val=1.)


class ViewDepthTests(unittest.TestCase):
    def setUp(self):
        self.ref={'component_path':'/FastGeo/fixture','hit_item':13}
        self.pts=[[120.,30.+y,-1.+z] for y in (-1.,0.,1.) for z in (-1.,0.,1.)]
        self.contract={'reference_hit':self.ref,'surface_points':self.pts}
        self.cam=dict(body=ORIGIN,position=ORIGIN,quaternion=[0.,0.,0.,1.],width=W,height=H,image_stamp_ns=STAMP,fov=90.)
        self.camera={'Drone1':self.cam}
        self.rays=[]
        for p in self.pts:
            m=measured_hit(self.ref,p)
            q=[a+.98*(b-a) for a,b in zip(ORIGIN,p)]
            self.rays.append({'p':p,'hits':[{**m,'hit_item':14,'impact_world_ned_m':q},m]})
        self.obs={'Drone1':dict(camera=ORIGIN,actor_world_ned_m=ORIGIN,rays=self.rays)}
        self.frame=np.full((H,W),20.,dtype=np.float32)
        self.response=NS(camera_name='0',message='',image_type=1,pixels_as_float=True,compress=False,
                         width=W,height=H,time_stamp=STAMP,camera_position=vec([0.,0.,0.]),
                         camera_orientation=Q,image_data_float=self.frame.ravel())
        self.client=Mock()
        self.client.simGetCameraInfo.return_value.fov=90.
        self.client.simIsPause.return_value=True
        self.client.simGetImages.return_value=[self.response]

    def evaluate(self,frame=None,legacy=False):
        return live.assess_views(self.contract,self.camera,self.obs,legacy=legacy,
                                 frames={'Drone1':frame})['Drone1']

    def test_disagreement_is_neither_occlusion_nor_a_single_ray_pass(self):
        self.assertEqual(self.evaluate(legacy=True)['status'],'not_visible')
        self.assertEqual(self.evaluate()['status'],'inconclusive')
        row=self.evaluate(self.frame)
        self.assertEqual(row['render_confirmed_indices'],list(range(9)))
        self.assertTrue(row['pass'])
        for z,want in ((19.6,'not_visible'),(25.,'inconclusive'),(np.nan,'inconclusive'),(0.,'inconclusive')):
            self.assertEqual(self.evaluate(np.full_like(self.frame,z))['status'],want)
        for r in self.rays:r['hits'].reverse()
        self.assertEqual(self.evaluate(self.frame)['status'],'inconclusive')  # simple-only target
        self.assertEqual(self.evaluate(np.full_like(self.frame,19.6))['status'],'not_visible')

    def test_no_aliasing_at_edges_or_coincident_instances(self):
        self.frame[:,::2]=10.
        self.assertEqual(self.evaluate(self.frame)['status'],'inconclusive')
        for r in self.rays:r['hits'][0]['impact_world_ned_m']=r['p']
        self.assertEqual(self.evaluate(np.full_like(self.frame,20.))['status'],'inconclusive')

    def test_paused_measurement_through_persisted_replay_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);evidence={'pass':False}
            rgb=NS(width=W,height=H,time_stamp=STAMP,image_data_uint8=bytes(H*W*3),
                   camera_position=vec([0.,0.,0.]),camera_orientation=Q)
            def native(*args):
                args[-1].update(observations={'vehicles':self.obs});return self.obs
            with patch.object(live,'probe',native):
                live.measure_views(self.client,{'atomic_contract':{'site_landmark':self.contract}},
                                   {'Drone1':ORIGIN},{},threading.Event(),[('fpv',[('Drone1','0')],[rgb],0,0)],
                                   {'Drone1':{'position_world_ned_m':ORIGIN}},STAMP,directory,evidence)
            self.assertTrue(evidence['pass']);self.assertTrue(evidence['conclusive'])
            self.assertEqual(evidence['visible_members'],['Drone1'])
            self.assertEqual(live.replay_views(self.contract,evidence,directory),evidence['views'])
            old=copy.deepcopy(evidence);old.pop('render_depth');old.pop('visibility_policy')
            self.assertEqual(live.replay_views(self.contract,old,directory)['Drone1']['status'],'not_visible')
            empty={**evidence,'render_depth':{}}
            with self.assertRaisesRegex(RuntimeError,'归档'):live.replay_views(self.contract,empty,directory)
            meta=evidence['render_depth']['Drone1']
            with self.assertRaisesRegex(ValueError,'时刻或位姿'):
                depth.load('Drone1',{**meta,'vehicle':'Drone2'},self.cam,STAMP,directory)
            with self.assertRaisesRegex(ValueError,'时刻或位姿'):
                depth.load('Drone1',{**meta,'file':'../another.npy'},self.cam,STAMP,directory)
            with (directory/meta['file']).open('ab') as fp:fp.write(b'!')
            with self.assertRaisesRegex(ValueError,'哈希'):live.replay_views(self.contract,evidence,directory)

    def test_invalid_render_transport_is_not_a_geometry_rejection(self):
        for change in (dict(camera_name='overview'),dict(image_type=0),dict(time_stamp=STAMP+1),dict(height=H-1),
                       dict(camera_position=vec([1.,0.,0.])),dict(image_data_float=[20.]),dict(message='no frame')):
            with self.subTest(change=tuple(change)),tempfile.TemporaryDirectory() as tmp:
                self.client.simGetImages.return_value=[NS(**{**vars(self.response),**change})]
                with self.assertRaises(ValueError) as err:
                    depth.capture(self.client,'Drone1',ORIGIN,self.cam,STAMP,Path(tmp))
                self.assertNotIsInstance(err.exception,MeasuredGeometryRejection)
                self.assertFalse(list(Path(tmp).glob('*')))

    def test_equal_intrinsics_only_for_site_type2(self):
        for t in ('E01','E02','E03'):
            req=bound(sample(),t)['request']; fpv=settings_for(req)['CameraDefaults']['CaptureSettings']
            self.assertEqual([i['ImageType'] for i in fpv],[0,1])
            for k in ('Width','Height','FOV_Degrees'):self.assertEqual(fpv[0][k],fpv[1][k])
            self.assertFalse(fpv[1]['ForceUpdate'])
        no_site={**req,'atomic_spec':{}}
        self.assertEqual([i['ImageType'] for i in settings_for(no_site)['CameraDefaults']['CaptureSettings']],[0])

    def test_one_already_visible_never_triggers_depth_capture(self):
        ambiguous=self.evaluate()
        self.assertEqual(live.render_candidates({'Drone1':ambiguous,'Drone2':{'pass':True}}),[])
