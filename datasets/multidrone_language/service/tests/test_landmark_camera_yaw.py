import math
import unittest

from landmark_camera_yaw import advance, MODE, TURN_POLICY, guarded_headings, fleet_forward, guarded_pitch
from landmark_framing import wrap, yaw_degrees, quaternion
from planner import compile_plan
from single_target_camera import SingleTargetCameraRig
import test_arrival_stop
from test_landmark_framing import FakeSocketCamera, qyaw


class LandmarkCameraTurns(unittest.TestCase):
    def test_short_arc_repeat_time_gap_and_hover(self):
        def step(h, t, desired):
            return advance(h, t, desired, TURN_POLICY)
        self.assertAlmostEqual(wrap(step(179,.02,-179)-179), .6)
        self.assertEqual(step(17,0,90), 17)
        self.assertEqual(step(17,20,90), 20)
        self.assertEqual(step(17,1,None), 17)
        self.assertAlmostEqual(step(17,.02,17.3), 17.3)  # ordinary motion: no added lag
        with self.assertRaises(ValueError): step(17,-.02,None)

    def test_opposite_slot_velocities_never_steer_individual_cameras(self):
        velocities = [[0.,1.,0.],[0.,-1.,0.],[0.,0.,0.]]
        forward, _ = fleet_forward(velocities,.05,'aligning_formation',80.)
        self.assertEqual(forward,80.)
        cams={'left':([0,-2,0],90.),'right':([0,2,0],90.)}; prev=dict.fromkeys(cams,0.)
        frames=guarded_headings(forward,prev,cams,[[10,0,0]],16/9,TURN_POLICY)
        self.assertEqual(frames['left'], frames['right'])
        self.assertTrue(10 < frames['left'] < 40)  # nearest shared heading, neither lost nor centered
        self.assertEqual(guarded_headings(0.,prev,cams,[[10,0,0]],16/9,TURN_POLICY),prev)
        self.assertIsNone(fleet_forward(velocities,.05,'following',80.)[0])

    def test_wraparound_and_nonoverlapping_fovs(self):
        prev={'a':179., 'b':179.}; target=[[0,0,0]]
        cams={'a':([10,1,0],80.),'b':([10,-1,0],80.)}
        self.assertEqual(guarded_headings(179.,prev,cams,target,16/9,TURN_POLICY),prev)
        cams['b']=([-10,0,0],80.)
        heads=guarded_headings(90.,prev,cams,target,16/9,TURN_POLICY)
        self.assertLess(abs(wrap(heads['a']-(-174.3))),40.)
        self.assertLess(abs(wrap(heads['b'])),40.)

    def test_vertical_guard_is_level_by_default_and_cannot_snap(self):
        def pitch(z, t): return guarded_pitch(0.,t,0.,[0,0,0],[[1,0,z]],90.,16/9,TURN_POLICY)
        self.assertEqual(pitch(.1,.02),0.)
        self.assertAlmostEqual(pitch(1,.02),-.3)
        self.assertEqual(pitch(1,0),0.)

    def test_motion_forward_turn_phase_change_hover_and_terminal_restore(self):
        plan = compile_plan(test_arrival_stop.ArrivalStopTests().task())
        self.assertEqual(plan['terminal_contract']['camera_policy'], MODE)
        fake = FakeSocketCamera()
        rig = SingleTargetCameraRig(fake,fake.api,plan,['Drone1'],{'Drone1':[0,0,0]})
        rig.formation_motion_heading = 100.
        seed = plan['terminal_contract']['initial_visibility']['headings_degrees']['Drone1']
        # Anchor is initially inside the FOV, but not at the optical center.
        a = math.radians(seed+20)
        fake.bp = [rig.controller.target[0]-10*math.cos(a),rig.controller.target[1]-10*math.sin(a),rig.controller.target[2]]
        pos = {'Drone1':fake.bp}
        def state(v):
            s = fake.getMultirotorState(); s.kinematics_estimated.linear_velocity=fake.api.Vector3r(*v)
            return {'Drone1':s}
        rig.initialize_before_arming(state([0,.08,0]),pos)
        previous=seed
        for i in range(111):
            phase = 0 if i<32 else len(plan['phases'])-1
            fake.bq=qyaw(100 if i>20 else 10)
            # Straight, a sudden 35-degree turn, a pause mid-turn, then resume.
            moving = not (35 <= i < 45)
            course = seed + (0 if i < 25 else 35)
            a = math.radians(course)
            v = [math.cos(a), math.sin(a), 0] if moving else [0,0,1]
            rig.prepare(phase,i*.02,pos,state(v))
            rig.observe('Drone1',fake.response(),phase)
            row=rig.records['Drone1']; h=yaw_degrees(row['actual_camera_quaternion_xyzw'])
            self.assertAlmostEqual(row['body_heading_target_degrees'],100.)
            self.assertLessEqual(abs(wrap(h-previous)),.60001)
            self.assertTrue(row['landmark_projection']['in_frame']); self.assertTrue(row['camera_slew_verified'])
            if i < 25: self.assertAlmostEqual(wrap(h-seed), 0)  # off-center anchor never steers the camera
            if not moving: self.assertAlmostEqual(wrap(h-previous), 0)
            self.assertIsNone(row['look_at_world_ned_m'])
            previous=h
        self.assertAlmostEqual(wrap(previous-course),0.)
        rig.phase_completed(phase)
        get=fake.getMultirotorState
        def terminal_state(**kw):
            s=get(); s.kinematics_estimated.linear_velocity=fake.api.Vector3r(-.1,0,0); return s
        fake.getMultirotorState=terminal_state
        rig.restore()
        self.assertAlmostEqual(wrap(previous-yaw_degrees(quaternion(fake.simGetCameraInfo('0').pose.orientation))),0.)
        self.assertTrue(rig.report()['pass'])
        # Wrong readback must not be certified, even if the command was smooth.
        fake.cq=qyaw(previous+120-100)
        rig.observe('Drone1',fake.response(),phase)
        self.assertFalse(rig.report()['pass'])
        self.assertEqual(rig.report()['vehicles']['Drone1']['slew_violations'],1)
