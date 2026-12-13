"""Physical mount measurement and missing-offset regression, no simulator writes."""
import math
import unittest
from types import SimpleNamespace as NS
from landmark_altitude import measure_camera_offsets
from landmark_framing import rotate
from automatic_altitude import resolve, require_resolved
from planner import compile_plan
from test_automatic_altitude import request, observations


def vector(values):
    return NS(**dict(zip(('x_val','y_val','z_val'),values)))


class CameraReadOnly:
    def __init__(self, names, paused=True):
        self.names=names;self.paused=paused;self.reads=[]
        self.offsets={n:[.46, .05*i, -.1*i] for i,n in enumerate(names)}
        # Yaw, pitch and roll must all be undone when measuring a body-frame mount.
        self.q=[.2,-.1,.3,math.sqrt(.86)]
    def simIsPause(self):return self.paused
    def simGetVehiclePose(self,vehicle_name):
        self.reads.append(('pose',vehicle_name))
        return NS(position=vector([2.,3.,4.]),
            orientation=NS(**dict(zip(('x_val','y_val','z_val','w_val'),self.q))))
    def getMultirotorState(self,vehicle_name):
        raise AssertionError('Physics estimate must not be mixed with rendered camera coordinates')
    def simGetCameraInfo(self,camera,vehicle_name):
        self.reads.append(('camera',vehicle_name))
        return NS(pose=NS(position=vector([p+d for p,d in zip([2.,3.,4.],rotate(self.q,self.offsets[vehicle_name]))])))


class CameraAltitudeMeasurementTests(unittest.TestCase):
    def test_measures_complete_fleet_in_body_frame(self):
        names=['Drone1','Drone2','Drone3'];client=CameraReadOnly(names)
        actual=measure_camera_offsets(client,names)
        self.assertEqual(set(actual),set(names))
        for n in names:
            for a,b in zip(actual[n],client.offsets[n]):self.assertAlmostEqual(a,b)
        self.assertEqual(client.reads,[item for n in names for item in [('pose',n),('camera',n),('pose',n)]])

    def test_changed_body_transform_rejects_measurement(self):
        client=CameraReadOnly(['Drone1'])
        original=client.simGetVehiclePose
        def moving(vehicle_name):
            pose=original(vehicle_name)
            if len(client.reads)>1: pose.position.z_val+=.01
            return pose
        client.simGetVehiclePose=moving
        with self.assertRaisesRegex(ValueError,'位姿发生变化'):
            measure_camera_offsets(client,client.names)

    def test_unpaused_scene_rejected_before_measurement(self):
        client=CameraReadOnly(['Drone1'],paused=False)
        with self.assertRaisesRegex(ValueError,'暂停'):measure_camera_offsets(client,client.names)
        self.assertEqual(client.reads,[])

    def test_nonfinite_measurement_rejected(self):
        client=CameraReadOnly(['Drone1']);client.offsets['Drone1'][2]=float('nan')
        # The coordinate transform also rejects non-finite inputs before the adapter returns.
        with self.assertRaises(ValueError):measure_camera_offsets(client,client.names)

    def test_missing_mount_reproduces_failure_and_measured_mount_resolves(self):
        req=request('junction_tree','三角')
        req['instruction']='三角编队起飞，飞到广场圆形树池前方，停止。'
        plan=compile_plan(req);obs=observations(req);names=list(obs[0])
        self.assertEqual(plan['instruction_resolution']['automatic_altitude']['mode'],'registered_middle_world_altitude')
        for offsets in (None,{}, {names[0]:[0.,0.,0.]}):
            with self.assertRaisesRegex(ValueError,'缺少全机相机安装位置测量'):
                resolve(plan,*obs,{},camera_offsets=offsets)
        offsets=measure_camera_offsets(CameraReadOnly(names),names);report={}
        result=resolve(plan,*obs,report,camera_offsets=offsets);require_resolved(result)
        self.assertEqual(report['status'],'resolved')
        self.assertEqual(report['measured_camera_body_offsets_m'],offsets)
        self.assertEqual(result['request']['instruction'],req['instruction'])
        self.assertEqual(result['instruction_resolution']['goal_world_ned_xy_m'],plan['instruction_resolution']['goal_world_ned_xy_m'])
        self.assertFalse(result['terminal_contract']['return_to_spawn'])
        self.assertTrue(result['instruction_resolution']['arrival_stop'])
        self.assertTrue(all(p['kind']!='land' and p['hold_s']==0 for p in result['phases']))
        # Compare all final camera Z coordinates; mount offsets are not guessed.
        for n,target in result['phases'][-1]['targets'].items():
            self.assertAlmostEqual(target[2]+offsets[n][2],report['selected_camera_world_ned_z_m'])

if __name__=='__main__':unittest.main()
