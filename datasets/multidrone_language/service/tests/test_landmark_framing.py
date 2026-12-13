import copy, math, os, sys, unittest
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path(os.environ.get('LANDMARK_TEST_ROOT',Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(ROOT/'service'))
from landmark_framing import LandmarkFraming, LandmarkCameraRig, rotate, projection, multiply, wrap, yaw_degrees
from planner import compile_plan

def qyaw(deg):
 r=math.radians(deg)/2
 return [0,0,math.sin(r),math.cos(r)]
def req(target='邮箱'):
 return {'scene_id':'citysample','instruction_class':'F','instruction':f'3架无人机V字编队起飞4米，飞向{target}，悬停3秒，返回出生点，然后落地。','drone_count':3,'spawn_positions_ned_m':[{'vehicle_name':f'Drone{i+1}','x':-118.,'y':-6.+3*i,'z':4.5} for i in range(3)],'safety_confirmed':True,'capture':{'third_person_native_resolution':'1920×1080','fpv_native_resolution':'1920×1080','obstacle_avoidance_enabled':True}}
class FakeSocketCamera:
 def __init__(self, body_q=None, command=None):
  self.bq=body_q or qyaw(0);self.bp=[0.,0.,0.];self.command=command or [0.,0.,0.];self.cq=[0,0,0,1];self.paused=True
  self.api=NS(Pose=lambda p,o:NS(position=p,orientation=o),Vector3r=lambda x,y,z:NS(x_val=x,y_val=y,z_val=z),Quaternionr=lambda x,y,z,w:NS(x_val=x,y_val=y,z_val=z,w_val=w))
 def simIsPause(self):return self.paused
 def getMultirotorState(self,**kw):return NS(kinematics_estimated=NS(position=self.api.Vector3r(*self.bp),orientation=self.api.Quaternionr(*self.bq)))
 def simGetCameraInfo(self,*args,**kw):
  local=[self.command[0]+.46,self.command[1],self.command[2]]
  pos=[a+b for a,b in zip(self.bp,rotate(self.bq,local))]
  return NS(pose=self.api.Pose(self.api.Vector3r(*pos),self.api.Quaternionr(*multiply(self.bq,self.cq))),fov=90.)
 def simSetCameraPose(self,name,pose,**kw):
  self.command=[pose.position.x_val,pose.position.y_val,pose.position.z_val]
  self.cq=[pose.orientation.x_val,pose.orientation.y_val,pose.orientation.z_val,pose.orientation.w_val]
 def response(self,width=1920,height=1080):
  i=self.simGetCameraInfo('0');return NS(camera_position=i.pose.position,camera_orientation=i.pose.orientation,width=width,height=height,time_stamp=1_000_000_000)

class FramingTests(unittest.TestCase):
 def setUp(self):
  self.plan=compile_plan(req());self.c=LandmarkFraming(self.plan);self.p=self.plan['instruction_resolution']['outbound_phase_indices'][0]
 def test_preserves_original_label_and_numerical_path(self):
  for target in ('长椅','圆顶报刊亭','邮箱','公交候车亭'):
   raw=req(target);plan=compile_plan(raw);numeric=copy.deepcopy(raw);numeric['instruction']=plan['instruction_resolution']['numeric_instruction']
   self.assertEqual(plan['request']['instruction'],raw['instruction']);self.assertEqual(plan['phases'],compile_plan(numeric)['phases'])
 def test_gaze_not_arrival_waypoint(self):
  r=self.plan['instruction_resolution'];self.assertEqual(self.c.policy['anchor_source'],'registered_look_at_point');self.assertNotEqual(self.c.target,r['actor_world_ned_m']);self.assertNotEqual(self.c.target[:2],r['goal_world_ned_xy_m'])
 def test_outbound_and_hold_only(self):
  r=self.plan['instruction_resolution'];expected=set(r['outbound_phase_indices']+[r['arrival_hover_phase_index']])
  self.assertEqual(self.c.phases,expected);self.assertFalse(self.c.active(0));self.assertFalse(self.c.active(len(self.plan['phases'])-1))
 def test_no_tracking_for_legacy_plan(self):
  self.assertIsNone(LandmarkFraming({}).command('Drone1',[0,0,0],qyaw(0),0,0))
 def test_yaw_from_each_vehicle(self):
  a=self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,0)
  b=self.c.command('Drone2',[-110,0,1],qyaw(0),self.p,0)
  self.assertNotEqual(a['desired_yaw_degrees'],b['desired_yaw_degrees'])
 def test_yaw_zero_initial_rate(self):
  self.assertEqual(self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,0)['yaw_rate_deg_s'],0)
 def test_yaw_acceleration_and_rate_limits(self):
  self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,0)
  r=self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,.02)
  self.assertAlmostEqual(r['yaw_rate_deg_s'],1.2)
  for i in range(2,80):r=self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,.02*i)
  self.assertLessEqual(abs(r['yaw_rate_deg_s']),30)
 def test_turn_shortest_path_across_wrap(self):
  self.c.target=[-10,-.1,0];r=self.c.command('Drone1',[0,0,0],qyaw(179),self.p,0)
  self.assertGreater(r['yaw_error_degrees'],0);self.assertLess(r['yaw_error_degrees'],3)
 def test_stale_time_rejected(self):
  self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,2)
  with self.assertRaises(ValueError):self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,1)
 def test_bad_coordinates_rejected(self):
  for pos in ([float('nan'),0,0],[0,float('inf'),0]):
   with self.assertRaises(ValueError):self.c.command('Drone1',pos,qyaw(0),self.p,0)
 def test_degenerate_bearing_rejected(self):
  with self.assertRaises(ValueError):self.c.command('Drone1',self.c.target,qyaw(0),self.p,0)
 def test_pitch_down_in_ned(self):
  self.c.target=[10,0,10];self.assertAlmostEqual(self.c.camera_pitch([0,0,0],qyaw(0)),-math.pi/4)
 def test_forward_center_projection(self):
  p=projection([10,0,0],[0,0,0],qyaw(0),90);self.assertTrue(p['centered']);self.assertEqual((p['u'],p['v']),(.5,.5))
 def test_pitch_compensated_projection(self):
  p=projection([10,0,10],[0,0,0],[0,math.sin(-math.pi/8),0,math.cos(-math.pi/8)],90)
  self.assertAlmostEqual(p['v'],.5);self.assertTrue(p['centered'])
 def test_behind_target_not_visible(self):self.assertFalse(projection([-10,0,0],[0,0,0],qyaw(0),90)['in_frame'])
 def test_vertical_fov_not_horizontal(self):
  self.assertFalse(projection([1,0,.8],[0,0,0],qyaw(0),90)['in_frame'])
 def test_rotation_roundtrip(self):
  v=[1,2,3];self.assertTrue(all(abs(a-b)<1e-9 for a,b in zip(rotate(qyaw(71),rotate(qyaw(71),v),True),v)))
 def test_quaternion_zero_rejected(self):
  with self.assertRaises(ValueError):rotate([0,0,0,0],[1,0,0])
 def test_plan_metadata_is_no_vision(self):
  p=self.c.policy;self.assertFalse(p['visual_processing_enabled']);self.assertFalse(p['occlusion_verified']);self.assertEqual(p['camera_mode'],'forward_camera_pitch_only_no_pan')
 def test_yaw_controller_converges(self):
  self.c.target=[10,10,0];yaw=-20.
  for i in range(300):
   r=self.c.command('Drone1',[0,0,0],qyaw(yaw),self.p,.02*i);yaw+=r['yaw_rate_deg_s']*.02
  self.assertLess(abs(wrap(yaw-45)),.1)
 def test_rig_is_noop_for_legacy_numeric_flight(self):
  from unittest.mock import Mock
  client=Mock();rig=LandmarkCameraRig(client,None,{},['Drone1'],{'Drone1':[0,0,0]})
  rig.prepare(0,0,{'Drone1':[0,0,0]},{});rig.restore()
  self.assertEqual(rig.records,{});self.assertEqual(rig.report(),{'enabled':False});self.assertEqual(client.mock_calls,[])
 def test_rig_captures_pitch_only_and_actual_projection(self):
  client=FakeSocketCamera();body=client.getMultirotorState()
  plan=copy.deepcopy(self.plan);plan['instruction_resolution']['target_framing']['look_at_world_ned_m']=[10,0,4]
  rig=LandmarkCameraRig(client,client.api,plan,['Drone1'],{'Drone1':[0,0,0]})
  self.assertEqual(rig.mounts['Drone1'][0],[.46,0,0]);self.assertEqual(rig.command_offsets['Drone1'],[0,0,0])
  for i in range(200):
   rig.prepare(self.p,.02*i,{'Drone1':[0,0,0]},{'Drone1':body})
   self.assertEqual(client.command,[0,0,0]);self.assertEqual(client.cq[2],0)
   rig.observe('Drone1',client.response(),self.p)
  self.assertTrue(rig.aligned());self.assertTrue(rig.records['Drone1']['projection']['centered'])
  self.assertEqual(rig.records['Drone1']['horizontal_fov_degrees'],90)
  self.assertEqual(rig.stats['Drone1']['max_camera_position_error_m'],0)
  rig.prepare(0,5,{'Drone1':[0,0,0]},{'Drone1':body})
  self.assertEqual(client.cq,[0,0,0,1]);self.assertEqual(client.command,[0,0,0]);self.assertTrue(rig.restore_verified)
  self.assertFalse(rig.report()['pass'])
 def test_existing_nonzero_parent_command_is_preserved(self):
  client=FakeSocketCamera(qyaw(53),[.1,-.2,.05]);before=client.response()
  rig=LandmarkCameraRig(client,client.api,self.plan,['Drone1'],{'Drone1':[0,0,0]})
  for a,b in zip(client.command,[.1,-.2,.05]):self.assertAlmostEqual(a,b)
  rig.prepare(self.p,0,{'Drone1':[0,0,0]},{'Drone1':client.getMultirotorState()})
  rig.observe('Drone1',client.response(),self.p);rig.restore()
  for a,b in zip(client.command,[.1,-.2,.05]):self.assertAlmostEqual(a,b)
  self.assertTrue(rig.restore_verified)
 def test_camera_mount_mismatch_freezes_instead_of_silent_pass(self):
  client=FakeSocketCamera();rig=LandmarkCameraRig(client,client.api,self.plan,['Drone1'],{'Drone1':[0,0,0]})
  rig.prepare(self.p,0,{'Drone1':[0,0,0]},{'Drone1':client.getMultirotorState()})
  client.command=[.46,0,0]
  with self.assertRaisesRegex(RuntimeError,'mounting mismatch'):rig.observe('Drone1',client.response(),self.p)
  self.assertEqual(rig.stats['Drone1']['mount_mismatch_samples'],1);self.assertFalse(rig.aligned());self.assertFalse(rig.report()['pass'])
 def test_calibration_requires_pause(self):
  client=FakeSocketCamera();client.paused=False
  with self.assertRaisesRegex(RuntimeError,'paused simulation'):LandmarkCameraRig(client,client.api,self.plan,['Drone1'],{})
 def test_actual_dimensions_used_for_projection(self):
  client=FakeSocketCamera();rig=LandmarkCameraRig(client,client.api,self.plan,['Drone1'],{'Drone1':[0,0,0]})
  rig.prepare(self.p,0,{'Drone1':[0,0,0]},{'Drone1':client.getMultirotorState()})
  rig.observe('Drone1',client.response(640,480),self.p)
  r=rig.records['Drone1'];self.assertEqual(r['image_aspect_ratio'],4/3)
  self.assertEqual(r['projection'],projection(r['look_at_world_ned_m'],r['actual_camera_world_ned_m'],r['actual_camera_quaternion_xyzw'],90,4/3))
 def test_missing_dimensions_rejected(self):
  client=FakeSocketCamera();rig=LandmarkCameraRig(client,client.api,self.plan,['Drone1'],{'Drone1':[0,0,0]})
  rig.prepare(self.p,0,{'Drone1':[0,0,0]},{'Drone1':client.getMultirotorState()})
  with self.assertRaises(ValueError):rig.observe('Drone1',client.response(0,0),self.p)
 def test_report_requires_every_vehicle_not_only_leader(self):
  from unittest.mock import Mock
  rig=LandmarkCameraRig(Mock(),None,{},['Drone1','Drone2'],{})
  rig.controller=self.c
  rig.stats['Drone1'].update(samples=100,tracking_samples=100,tracking_centered=100,arrival_samples=10,arrival_centered=10)
  self.assertFalse(rig.report()['pass'])
 def test_restore_attempts_every_camera_and_fails_closed(self):
  from unittest.mock import Mock
  client=Mock();rig=LandmarkCameraRig(client,None,{},['Drone1','Drone2'],{})
  rig.mounts={'Drone1':([0,0,0],[0,0,0,1],90),'Drone2':([0,0,0],[0,0,0,1],90)}
  rig.api=NS(Pose=lambda a,b:None,Vector3r=lambda *x:x,Quaternionr=lambda *x:x)
  rig.command_offsets={'Drone1':[0,0,0],'Drone2':[0,0,0]}
  client.simSetCameraPose.side_effect=[RuntimeError('RPC fail'),None]
  with self.assertRaisesRegex(RuntimeError,'restore failed'):rig.restore()
  self.assertEqual(client.simSetCameraPose.call_count,2)
 def test_pitch_limit_and_yaw_rate_stop_on_exit(self):
  self.c.target=[.11,0,100]
  self.assertAlmostEqual(math.degrees(self.c.camera_pitch([0,0,0],qyaw(0))),-80.)
  self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,0)
  self.c.command('Drone1',[-110,-6,1],qyaw(0),self.p,.1)
  self.assertIn('Drone1',self.c.last_rate)
  self.assertIsNone(self.c.command('Drone1',[-110,-6,1],qyaw(0),0,.2));self.assertNotIn('Drone1',self.c.last_rate)
if __name__=='__main__':unittest.main()
