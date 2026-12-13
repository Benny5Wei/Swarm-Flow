"""Coordinate-only landmark framing; never reads image pixels or changes velocity."""
from __future__ import annotations
import math
from capture_quality import capture_dimensions

SCHEMA = 'known-coordinate-target-framing-v1'

def wrap(degrees):
    return (degrees + 180.) % 360. - 180.

def vector(value, length=3):
    if len(value) != length or any(not math.isfinite(float(x)) for x in value):
        raise ValueError('Landmark framing requires finite coordinates/orientation')
    return [float(x) for x in value]

def rotate(q, v, inverse=False):
    x, y, z, w = vector(q, 4)
    norm = math.sqrt(x*x+y*y+z*z+w*w)
    if norm < 1e-9:
        raise ValueError('Invalid zero quaternion')
    x, y, z, w = [a/norm for a in (x,y,z,w)]
    if inverse: x,y,z = -x,-y,-z
    vx,vy,vz = vector(v)
    tx,ty,tz = 2*(y*vz-z*vy),2*(z*vx-x*vz),2*(x*vy-y*vx)
    return [vx+w*tx+y*tz-z*ty,vy+w*ty+z*tx-x*tz,vz+w*tz+x*ty-y*tx]

def yaw_degrees(q):
    forward = rotate(q, [1.,0.,0.])
    return math.degrees(math.atan2(forward[1], forward[0]))

def projection(target, camera_position, camera_q, hfov_degrees, aspect=16/9):
    """Analytic pinhole projection of a known anchor; NOT an occlusion test."""
    delta = [a-b for a,b in zip(vector(target), vector(camera_position))]
    forward,right,down = rotate(camera_q, delta, inverse=True)
    if not 0. < hfov_degrees < 180.: raise ValueError('Invalid horizontal FOV')
    if forward <= 1e-6:
        return {'in_front':False,'in_frame':False,'centered':False,'u':None,'v':None}
    tangent = math.tan(math.radians(hfov_degrees)/2)
    u = .5 + right/(2*forward*tangent)
    v = .5 + down*aspect/(2*forward*tangent)
    return {'in_front':True,'in_frame':0<=u<=1 and 0<=v<=1,
            'centered':abs(u-.5)<=.1 and abs(v-.5)<=.1,'u':u,'v':v}

class LandmarkFraming:
    def __init__(self, plan):
        resolution = plan.get('instruction_resolution', {})
        self.policy = resolution.get('target_framing')
        self.last_time = {}
        self.last_rate = {}
        if self.policy:
            if self.policy.get('schema') != SCHEMA: raise ValueError('Invalid target framing schema')
            self.target = vector(self.policy['look_at_world_ned_m'])
            self.phases = set(self.policy['active_phase_indices'])
            self.max_rate = float(self.policy['max_yaw_rate_deg_s'])
            if not 0 < self.max_rate <= 90: raise ValueError('Invalid yaw slew limit')

    def active(self, phase):
        return bool(self.policy and phase in self.phases)

    def command(self, name, position, orientation, phase, simulated):
        if not self.active(phase):
            self.last_time.pop(name, None)
            self.last_rate.pop(name, None)
            return None
        position = vector(position)
        current = yaw_degrees(orientation)
        dx,dy = self.target[0]-position[0], self.target[1]-position[1]
        if math.hypot(dx,dy) < .1:
            raise ValueError('Target bearing is undefined directly above the landmark')
        desired = math.degrees(math.atan2(dy,dx))
        error = wrap(desired-current)
        previous = self.last_time.get(name, simulated)
        dt = simulated-previous
        if not math.isfinite(dt) or dt < 0: raise ValueError('Non-monotonic framing timestamp')
        self.last_time[name] = simulated
        step = self.max_rate * min(dt, .1)
        commanded = wrap(current + max(-step,min(step,error)))
        return {'yaw_degrees':commanded,'yaw_rate_deg_s':self._rate(name,error,dt),'desired_yaw_degrees':desired,
                'actual_yaw_degrees':current,'yaw_error_degrees':error,
                'yaw_aligned':abs(error)<=self.policy['yaw_tolerance_degrees'],
                'look_at_world_ned_m':self.target,'visual_processing_enabled':False}

    def _rate(self, name, error, dt):
        desired = max(-self.max_rate,min(self.max_rate,2.0*error))
        previous = self.last_rate.get(name,0.)
        step = self.policy['max_yaw_acceleration_deg_s2'] * min(dt,.1)
        rate = previous + max(-step,min(step,desired-previous))
        self.last_rate[name]=rate
        return rate

    def camera_pitch(self, camera_position, body_orientation):
        # Camera yaw remains body-forward: only the aircraft turns horizontally.
        delta = [a-b for a,b in zip(self.target,vector(camera_position))]
        forward,right,down = rotate(body_orientation, delta, inverse=True)
        pitch = -math.atan2(down, max(forward, 1e-6))
        limit = math.radians(self.policy['max_camera_pitch_degrees'])
        return max(-limit,min(limit,pitch))

def multiply(a, b):
    x,y,z,w = vector(a,4); X,Y,Z,W = vector(b,4)
    return [w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z]

def quaternion(q):
    return [float(q.x_val),float(q.y_val),float(q.z_val),float(q.w_val)]

def xyz(v):
    return [float(v.x_val),float(v.y_val),float(v.z_val)]

class LandmarkCameraRig:
    """Forward FPV pitch only; aircraft yaw, not camera pan, tracks azimuth."""
    def __init__(self, client, api, plan, names, origins, *, require_body_forward=True):
        self.client,self.api,self.origins = client,api,origins
        self.controller = LandmarkFraming(plan)
        self.mounts,self.last_pitch,self.last_time = {},{},{}
        self.measurement_counts = {'rgb_frames':0, 'camera_state_readbacks':0}
        self.command_offsets = {}
        self.calibration = {}
        self.restore_verified = False
        self.records = {}
        self.stats = {n:{'samples':0,'tracking_samples':0,'tracking_centered':0,
                         'arrival_samples':0,'arrival_centered':0,'max_camera_position_error_m':0.,'mount_mismatch_samples':0} for n in names}
        self.active_since = None
        if not self.controller.policy: return
        self.fpv_dimensions = capture_dimensions(plan['request'], 'Drone1')
        if not client.simIsPause():
            raise RuntimeError('Camera mount calibration requires paused simulation before arming')
        for name in names:
            state = client.getMultirotorState(vehicle_name=name)
            info = client.simGetCameraInfo('0',vehicle_name=name)
            bq = quaternion(state.kinematics_estimated.orientation)
            inverse = [-bq[0],-bq[1],-bq[2],bq[3]]
            offset = rotate(bq,[a-b for a,b in zip(xyz(info.pose.position),xyz(state.kinematics_estimated.position))],inverse=True)
            mount_q = multiply(inverse,quaternion(info.pose.orientation))
            forward = rotate(mount_q,[1.,0.,0.])
            if require_body_forward and abs(math.degrees(math.atan2(forward[1],forward[0])))>1.:
                raise ValueError('Target framing requires a body-forward camera; refusing implicit pan')
            # simSetCameraPose is relative to the attachment parent, not the
            # measured body-to-camera offset. A socket may already supply .46 m.
            # Probe only while paused, restore immediately, and verify both poses.
            client.simSetCameraPose('0', api.Pose(api.Vector3r(0.,0.,0.),api.Quaternionr(*mount_q)),vehicle_name=name)
            zero = client.simGetCameraInfo('0',vehicle_name=name)
            parent_offset = rotate(bq,[a-b for a,b in zip(xyz(zero.pose.position),xyz(state.kinematics_estimated.position))],inverse=True)
            command_offset = [a-b for a,b in zip(offset,parent_offset)]
            self.command_offsets[name] = command_offset
            self.mounts[name]=(offset,mount_q,float(info.fov))
            client.simSetCameraPose('0',api.Pose(api.Vector3r(*command_offset),api.Quaternionr(*mount_q)),vehicle_name=name)
            restored = client.simGetCameraInfo('0',vehicle_name=name)
            position_error = math.dist(xyz(restored.pose.position),xyz(info.pose.position))
            rotation_error = max(math.dist(rotate(quaternion(restored.pose.orientation),axis),rotate(quaternion(info.pose.orientation),axis)) for axis in ([1,0,0],[0,1,0],[0,0,1]))
            self.calibration[name] = {'physical_body_offset_m':offset,'parent_body_offset_m':parent_offset,
                                     'camera_pose_command_offset_m':command_offset,'restored_position_error_m':position_error,
                                     'restored_rotation_error':rotation_error,'paused':True}
            if position_error > .002 or rotation_error > 1e-4:
                raise RuntimeError(f'{name}: camera mount calibration failed; simulation remains paused')
            self.last_pitch[name] = -math.atan2(forward[2],math.hypot(forward[0],forward[1]))

    def prepare(self, phase, simulated, positions, states):
        self.records={}
        if not self.controller.active(phase):
            if self.active_since is not None:
                self.restore()
            self.active_since=None
            self.controller.last_time.clear()
            self.controller.last_rate.clear()
            return
        if self.active_since is None:
            self.active_since=simulated
            self.last_time.clear()
        for name,position in positions.items():
            q=quaternion(states[name].kinematics_estimated.orientation)
            offset,_,fov=self.mounts[name]
            camera_position=[a+b for a,b in zip(position,rotate(q,offset))]
            row=self.controller.command(name,camera_position,q,phase,simulated)
            desired=self.controller.camera_pitch(camera_position,q)
            dt=simulated-self.last_time.get(name,simulated)
            step=math.radians(self.controller.policy['max_camera_pitch_rate_deg_s'])*min(max(dt,0.),.1)
            pitch=self.last_pitch[name]+max(-step,min(step,desired-self.last_pitch[name]))
            self.last_pitch[name]=pitch;self.last_time[name]=simulated
            # Same camera mount position; no teleport, no yaw camera pan, no zoom.
            pose=self.api.Pose(self.api.Vector3r(*self.command_offsets[name]),self.api.Quaternionr(0.,math.sin(pitch/2),0.,math.cos(pitch/2)))
            self.client.simSetCameraPose('0',pose,vehicle_name=name)
            row.update({'camera_pitch_degrees':math.degrees(pitch),'camera_world_ned_m':camera_position,
                        'phase_elapsed_s':simulated-self.active_since,'camera_yaw_degrees':0.,
                        'horizontal_fov_degrees':fov,'body_world_ned_m':vector(position),'body_quaternion_xyzw':q,
                        'physical_body_camera_offset_m':offset,'camera_pose_command_offset_m':self.command_offsets[name],
                        'occlusion_checked':False,'geometric_projection_only':True})
            self.records[name]=row

    def observe(self, name, response, phase):
        if name not in self.records: return
        self.measurement_counts['rgb_frames'] += 1
        self._observe_pose(name, response.camera_position, response.camera_orientation,
                           int(response.width), int(response.height), phase,
                           image_stamp=int(response.time_stamp))

    def observe_state(self, name, phase):
        if name not in self.records: return
        info = self.client.simGetCameraInfo('0', vehicle_name=name)
        self.measurement_counts['camera_state_readbacks'] += 1
        # Use the same native dimensions as settings_for; rendered frames still
        # verify their actual dimensions. This is metadata, never a fake image.
        self._observe_pose(name, info.pose.position, info.pose.orientation, *self.fpv_dimensions, phase)

    def _observe_pose(self, name, position, orientation, width, height, phase, image_stamp=None):
        row=self.records[name]
        row['measurement_source'] = 'image_metadata' if image_stamp is not None else 'camera_state'
        cp=[a+b for a,b in zip(xyz(position),self.origins[name])]
        cq=quaternion(orientation)
        if width<=0 or height<=0: raise ValueError('Missing capture dimensions for target framing audit')
        aspect=width/height
        mount_error=math.dist(cp,row['camera_world_ned_m'])
        tolerance=float(self.controller.policy.get('max_camera_position_error_m',.01))
        mount_ok=mount_error<=tolerance
        p=projection(self.controller.target,cp,cq,self.mounts[name][2],aspect)
        row.update({'image_width':width,'image_height':height,'image_aspect_ratio':aspect,
                    'camera_position_error_m':mount_error,'camera_mount_consistent':mount_ok})
        row.update({'projection':p,'actual_camera_world_ned_m':cp,'actual_camera_quaternion_xyzw':cq})
        stat=self.stats[name];stat['samples']+=1
        stat['max_camera_position_error_m']=max(stat['max_camera_position_error_m'],mount_error)
        stat['mount_mismatch_samples']+=int(not mount_ok)
        if row['phase_elapsed_s']>=self.controller.policy['settling_grace_s']:
            stat['tracking_samples']+=1;stat['tracking_centered']+=int(p['centered'])
        if phase==self.controller.policy['arrival_phase_index']:
            stat['arrival_samples']+=1;stat['arrival_centered']+=int(p['centered'])
        if not mount_ok:
            raise RuntimeError(f'{name}: camera mounting mismatch {mount_error:.6f} m; freeze collection')

    def aligned(self):
        return len(self.records)==len(self.mounts) and bool(self.records) and all(r.get('camera_mount_consistent',False) and r['yaw_aligned'] and r.get('projection',{}).get('centered',False) for r in self.records.values())

    def restore(self):
        errors=[]
        for name,(offset,q,_) in self.mounts.items():
            try:
                self.client.simSetCameraPose('0',self.api.Pose(self.api.Vector3r(*self.command_offsets[name]),self.api.Quaternionr(*q)),vehicle_name=name)
                state=self.client.getMultirotorState(vehicle_name=name)
                info=self.client.simGetCameraInfo('0',vehicle_name=name)
                bq=quaternion(state.kinematics_estimated.orientation)
                measured=rotate(bq,[a-b for a,b in zip(xyz(info.pose.position),xyz(state.kinematics_estimated.position))],inverse=True)
                actual_q=multiply([-bq[0],-bq[1],-bq[2],bq[3]],quaternion(info.pose.orientation))
                if math.dist(measured,offset)>.002 or max(math.dist(rotate(actual_q,axis),rotate(q,axis)) for axis in ([1,0,0],[0,1,0],[0,0,1]))>1e-4:
                    raise RuntimeError('camera pose restoration mismatch')
                forward=rotate(q,[1,0,0])
                self.last_pitch[name]=-math.atan2(forward[2],math.hypot(forward[0],forward[1]))
            except Exception as exc: errors.append(f'{name}: {exc}')
        self.restore_verified = not errors
        if errors: raise RuntimeError('FPV camera restore failed: '+'; '.join(errors))

    def report(self):
        if not self.controller.policy: return {'enabled':False}
        rows={}
        for name,s in self.stats.items():
            tracking=s['tracking_centered']/s['tracking_samples'] if s['tracking_samples'] else 0.
            arrival=s['arrival_centered']/s['arrival_samples'] if s['arrival_samples'] else 0.
            rows[name]={**s,'tracking_centered_ratio':tracking,'arrival_centered_ratio':arrival,
                        'pass':tracking>=.9 and arrival>=.95 and s['arrival_samples']>0 and s['tracking_samples']>0 and s['mount_mismatch_samples']==0}
        return {'enabled':True,'schema':SCHEMA,'pass':bool(rows) and self.restore_verified and all(s['pass'] for s in rows.values()),
                'measurement_counts':dict(self.measurement_counts),'mount_calibration':self.calibration,'camera_restoration_verified':self.restore_verified,
                'vehicles':rows,'visual_processing_enabled':False,'occlusion_verified':False,
                'center_region_normalized':[.4,.6,.4,.6],'policy':self.controller.policy}
