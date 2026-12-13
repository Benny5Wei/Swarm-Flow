"""World-level landmark and motion-forward FPV policies. Never uses pixels or overrides avoidance."""
import math
from landmark_framing import (LandmarkCameraRig, quaternion, xyz, rotate, multiply,
                             yaw_degrees, wrap, projection)
from landmark_camera_yaw import MODE as SMOOTH_FORWARD, advance, fleet_forward, guarded_headings, guarded_pitch


def direction(v, fallback, minimum=.3):
    if len(v)<2 or not all(math.isfinite(float(x)) for x in v):
        raise ValueError('Non-finite motion direction')
    return math.degrees(math.atan2(v[1],v[0])) if math.hypot(v[0],v[1])>=minimum else fallback


def level_orientation(body_q, heading, pitch_degrees=0.):
    yaw=math.radians(heading)/2
    world=[0.,0.,math.sin(yaw),math.cos(yaw)]
    if pitch_degrees:
        pitch=math.radians(pitch_degrees)/2
        world=multiply(world,[0.,math.sin(pitch),0.,math.cos(pitch)])
    relative=multiply([-body_q[0],-body_q[1],-body_q[2],body_q[3]],world)
    return world,relative


def orientation_error(a,b):
    norm=math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    if not math.isfinite(norm) or norm<=0:
        raise ValueError('Invalid camera quaternion')
    dot=abs(sum(x*y for x,y in zip(a,b)))/norm
    return math.degrees(2*math.acos(min(1.,max(0.,dot))))


class SingleTargetCameraRig(LandmarkCameraRig):
    """Camera yaw is independent of the body/formation controller. No vision."""
    def __init__(self, client, api, plan, names, origins):
        super().__init__(client, api, plan, names, origins, require_body_forward=False)
        self.plan=plan
        self.smooth_camera = self.controller.policy['camera_mode'] == SMOOTH_FORWARD
        self.camera_yaw = {}  # (world yaw, simulation time); never reset at phase boundaries
        self.observed_yaw = {}; self.camera_tilt = {}
        samples = plan.get('terminal_contract',{}).get('initial_visibility',{}).get('surface_samples',{})
        self.framing_points = [self.controller.target, *samples.get('points_world_ned_m',[])]
        self.controller.phases=set(range(len(plan['phases'])))
        self.phase=None;self.phase_since=None
        self.navigation_mode=None
        self.formation_motion_heading=None
        self.last_motion={};self.safe_intent={};self.completed_phases=set()
        self.initial_heading_pending=set();self.initial_visibility_verified=False
        self.initial_observations={};self.first_frame_verified=set()
        self.mode_stats={n:{'samples':0,'level_forward_samples':0,'motion_samples':0,
            'motion_aligned_samples':0,'mount_mismatch_samples':0,
            'max_motion_error_degrees':0.,'max_level_error_degrees':0.,
            'max_heading_policy_error_degrees':0.} for n in names}

    def initialize_before_arming(self, states, positions):
        from initial_visibility import validate_policy
        policy=validate_policy(self.plan)
        if not self.client.simIsPause() or set(states)!=set(self.mounts) or set(positions)!=set(self.mounts):
            raise RuntimeError('Initial camera setup requires the complete paused fleet')
        if self.last_motion:
            raise RuntimeError('Refusing to overwrite an existing motion heading with a new target hint')
        self.last_motion={n:policy['headings_degrees'][n] for n in self.mounts}
        if self.smooth_camera:
            self.camera_yaw = {n: (h, 0.) for n, h in self.last_motion.items()}
        self.initial_heading_pending=set(self.mounts)
        self.prepare(0,0.,positions,states)

    def prepare(self, phase, simulated, positions, states):
        p=self.plan['phases'][phase]
        if p['camera_mode'] != (SMOOTH_FORWARD if self.smooth_camera else 'level_motion_forward'):
            raise ValueError('Single-target camera must remain level forward')
        if phase!=self.phase:
            self.phase,self.phase_since=phase,simulated
            self.controller.last_time.clear();self.controller.last_rate.clear()
            self.last_time.clear();self.safe_intent.clear()
        self.records={}
        if self.smooth_camera:
            cameras, previous, velocities = {}, {}, []
            for name, position in positions.items():
                kin = states[name].kinematics_estimated
                q = quaternion(kin.orientation)
                offset, _, fov = self.mounts[name]
                cameras[name] = ([a+b for a,b in zip(position,rotate(q,offset))], fov)
                previous[name] = self.camera_yaw.get(name, (yaw_degrees(q), simulated))[0]
                velocities.append(xyz(kin.linear_velocity))
            forward, forward_source = fleet_forward(velocities, self.controller.policy['minimum_heading_speed_mps'],
                                                    self.navigation_mode, self.formation_motion_heading)
            width, height = self.fpv_dimensions
            guarded = guarded_headings(forward, previous, cameras, self.framing_points, width/height,
                                       self.controller.policy['camera_turn'])
        for name,position in positions.items():
            q=quaternion(states[name].kinematics_estimated.orientation)
            current=yaw_degrees(q);vel=xyz(states[name].kinematics_estimated.linear_velocity)
            speed=math.hypot(*vel[:2]);minimum=self.controller.policy['minimum_heading_speed_mps']
            if speed>=minimum:
                self.last_motion[name]=direction(vel,current,minimum)
                self.initial_heading_pending.discard(name)
            self.last_motion.setdefault(name,current)
            hint=p.get('heading_hint_xy',{}).get(name,[0.,0.])
            intended=self.safe_intent.get(name,hint)
            body_hint=p.get('body_heading_hint_xy',{}).get(name)
            if self.formation_motion_heading is not None:
                desired = self.formation_motion_heading
                body_heading_source = 'safe_route_tangent_formation_frame'
            elif body_hint is not None:
                # Formation slot motion may be lateral or backward relative to
                # the route. Body yaw follows the common route vector instead
                # of each vehicle's individual slot displacement.
                desired=direction(body_hint,self.last_motion[name],.01)
                body_heading_source='formation_target_vector'
            else:
                desired=direction(vel,direction(intended,self.last_motion[name],.01),minimum)
                body_heading_source='measured_velocity_or_phase_hint'
            dt=simulated-self.last_time.get(name,simulated)
            if not math.isfinite(dt) or dt<0:raise ValueError('Non-monotonic camera timestamp')
            self.last_time[name]=simulated
            error=wrap(desired-current);rate=self.controller._rate(name,error,dt)
            offset,_,fov=self.mounts[name]
            cp=[a+b for a,b in zip(position,rotate(q,offset))]
            heading = self.last_motion[name]
            source = ('measured_velocity' if speed >= minimum else 'verified_initial_navigation_heading'
                      if name in self.initial_heading_pending else 'last_motion_or_initial_body')
            if self.smooth_camera:
                prior, before = self.camera_yaw.get(name, (current, simulated))
                motion_heading = heading if speed >= minimum else None
                heading = advance(prior, simulated-before, guarded[name], self.controller.policy['camera_turn'])
                self.camera_tilt[name] = guarded_pitch(self.camera_tilt.get(name,0.), simulated-before, heading,
                    cp, self.framing_points, fov, width/height, self.controller.policy['camera_turn'])
                self.camera_yaw[name] = heading, simulated
                source = forward_source
            world,relative=level_orientation(q,heading,self.camera_tilt.get(name,0.))
            self.client.simSetCameraPose('0',self.api.Pose(self.api.Vector3r(*self.command_offsets[name]),self.api.Quaternionr(*relative)),vehicle_name=name)
            self.records[name]={'camera_mode':p['camera_mode'],'single_target_role':p['single_target_role'],
                'desired_yaw_degrees':desired,'actual_yaw_degrees':current,'yaw_error_degrees':error,
                'yaw_rate_deg_s':rate,'yaw_aligned':abs(error)<=self.controller.policy['yaw_tolerance_degrees'],
                'body_heading_source':body_heading_source,
                'body_heading_target_degrees':desired,
                'camera_reference_heading_degrees':heading,
                'camera_heading_source':source,
                'desired_camera_world_quaternion_xyzw':world,'camera_pitch_degrees':self.camera_tilt.get(name,0.),'camera_roll_degrees':0.,
                'camera_world_ned_m':cp,'body_world_ned_m':list(position),'body_quaternion_xyzw':q,
                'velocity_world_ned_mps':vel,'speed_xy_mps':speed,'phase_elapsed_s':simulated-self.phase_since,
                'horizontal_fov_degrees':fov,'physical_body_camera_offset_m':offset,
                'camera_pose_command_offset_m':self.command_offsets[name],
                'visual_processing_enabled':False,'target_centering_required':False,'look_at_world_ned_m':None}
            if self.smooth_camera:
                self.records[name].update(measured_motion_heading_degrees=motion_heading,
                    fleet_forward_heading_degrees=forward, guarded_camera_heading_degrees=guarded[name],
                    camera_frame_guard_active=abs(self.camera_tilt[name]) > .01 or abs(wrap(guarded[name]-(prior if forward is None else forward))) > .01)

    def limit_translation(self, commands):
        # Camera yaw is independent of aircraft yaw. Never brake or overwrite
        # navigation/avoidance output merely to align the aircraft with a view.
        return commands

    def note_safe_commands(self, commands):
        for n,v in commands.items():
            if n in self.records:
                self.records[n]['safe_velocity_command_ned_mps']=list(v)
                if math.hypot(*v[:2])>=.3:self.safe_intent[n]=list(v)

    def _observe_pose(self, name, position, orientation, width, height, phase, image_stamp=None):
        row=self.records[name]
        row['measurement_source'] = 'image_metadata' if image_stamp is not None else 'camera_state'
        cp=[a+b for a,b in zip(xyz(position),self.origins[name])]
        cq=quaternion(orientation)
        if width<=0 or height<=0:raise ValueError('Missing FPV capture dimensions')
        if image_stamp is not None and self.initial_visibility_verified and name not in self.first_frame_verified:
            initial=self.initial_observations[name]
            if (image_stamp!=initial['simulation_timestamp_ns']
                    or math.dist(cp,initial['position_world_ned_m'])>.01
                    or orientation_error(cq,initial['quaternion_xyzw'])>.1):
                raise RuntimeError(f'{name}: first flight-video frame no longer matches the unarmed visibility evidence')
            self.first_frame_verified.add(name)

        mount_error=math.dist(cp,row['camera_world_ned_m'])
        mount_ok=mount_error<=self.controller.policy['max_camera_position_error_m']
        # Measure actual captured world orientation, not the requested command.
        horizontal=[0.,0.,math.sin(math.radians(yaw_degrees(cq))/2),math.cos(math.radians(yaw_degrees(cq))/2)]
        level_error=orientation_error(cq,horizontal)
        yaw_error=abs(wrap(yaw_degrees(cq)-row['camera_reference_heading_degrees']))
        tolerance = self.controller.policy['reference_yaw_tolerance_degrees' if self.smooth_camera else 'motion_yaw_tolerance_degrees']
        ok=level_error<=self.controller.policy['level_tolerance_degrees'] and yaw_error<=tolerance
        if self.smooth_camera:
            pose_error = orientation_error(cq, row['desired_camera_world_quaternion_xyzw'])
            ok = pose_error <= tolerance and yaw_error <= tolerance
            row['guarded_pose_error_degrees'] = pose_error
        row.update(actual_camera_world_ned_m=cp,actual_camera_quaternion_xyzw=cq,
            camera_position_error_m=mount_error,camera_mount_consistent=mount_ok,
            level_error_degrees=level_error,heading_policy_error_degrees=yaw_error,body_yaw_offset_degrees=wrap(yaw_degrees(cq)-row['actual_yaw_degrees']),**{('guarded_forward_verified' if self.smooth_camera else 'level_forward_verified'):ok})
        stats=self.mode_stats[name];stats['samples']+=1
        stats['level_forward_samples']+=int(ok);stats['mount_mismatch_samples']+=int(not mount_ok)
        stats['max_level_error_degrees']=max(stats['max_level_error_degrees'],level_error)
        stats['max_heading_policy_error_degrees']=max(stats['max_heading_policy_error_degrees'],yaw_error)
        if not mount_ok:raise RuntimeError(f'{name}: FPV mount mismatch {mount_error:.6f} m; freeze')
        if self.smooth_camera:
            heading, now = yaw_degrees(cq), self.camera_yaw[name][1]
            pitch = math.degrees(math.asin(max(-1., min(1., -rotate(cq, [1.,0.,0.])[2]))))
            before, last_pitch, then = self.observed_yaw.get(name, (heading, pitch, now))
            step = abs(wrap(heading - before))
            # Quaternion readback has finite precision; allow 0.01 degree of noise.
            continuous = step <= self.controller.policy['camera_turn']['max_rate_deg_s'] * (now-then) + .01
            pitch_step = abs(pitch-last_pitch)
            continuous = continuous and pitch_step <= self.controller.policy['camera_turn']['max_pitch_rate_deg_s'] * (now-then) + .01
            self.observed_yaw[name] = heading, pitch, now
            frame = projection(self.controller.target, cp, cq, row['horizontal_fov_degrees'], width/height)
            horizontal = frame['in_front'] and 0 <= frame['u'] <= 1
            if len(self.framing_points) > 1:
                count = sum(projection(point, cp, cq, row['horizontal_fov_degrees'], width/height)['in_frame']
                            for point in self.framing_points[1:])
                row['surface_points_in_frame'] = count
                stats['min_surface_points_in_frame'] = min(stats.get('min_surface_points_in_frame', count), count)
            row.update(camera_yaw_step_degrees=step, camera_pitch_step_degrees=pitch_step, camera_slew_verified=continuous,
                       landmark_projection=frame, landmark_in_horizontal_fov=horizontal)
            stats['max_yaw_step_degrees'] = max(stats.get('max_yaw_step_degrees', 0.), step)
            for key, value in [('slew_violations', not continuous), ('horizontal_fov_misses', not horizontal),
                               ('anchor_in_frame_samples', frame['in_frame'])]:
                stats[key] = stats.get(key, 0) + int(value)
            return
        if row['speed_xy_mps']>=self.controller.policy['minimum_heading_speed_mps']:
            error=abs(wrap(yaw_degrees(cq)-direction(row['velocity_world_ned_mps'],0.,self.controller.policy['minimum_heading_speed_mps'])))
            aligned=ok and error<=self.controller.policy['motion_yaw_tolerance_degrees']
            row.update(motion_heading_error_degrees=error,motion_forward_aligned=aligned)
            stats['motion_samples']+=1;stats['motion_aligned_samples']+=int(aligned)
            stats['max_motion_error_degrees']=max(stats['max_motion_error_degrees'],error)

    def check_fleet_frame(self, phase, names):
        """Use the synchronized RGB camera metadata, not commanded poses or stale state reads."""
        r = self.plan.get('instruction_resolution',{})
        if not self.smooth_camera or r.get('source')!='frozen_manual_scene_selection' or phase not in r['outbound_phase_indices']:
            return
        minimum=self.plan['terminal_contract']['initial_visibility']['minimum_visible_rays']
        counts={n:self.records[n].get('surface_points_in_frame',0) for n in names
                if self.records.get(n,{}).get('measurement_source')=='image_metadata'}
        if len(counts)!=len(names) or not any(k>=minimum for k in counts.values()):
            raise RuntimeError(f'实测同步 FPV 地标投影不足：各机画内表面点 {counts}；停止采集，不标为成功')

    def aligned(self):
        return bool(self.records) and set(self.records)==set(self.mounts) and all(
            r.get('camera_mount_consistent',False) and r.get('guarded_forward_verified' if self.smooth_camera else 'level_forward_verified',False)
            and (not self.smooth_camera or r.get('camera_slew_verified', False))
            and (self.formation_motion_heading is None or r.get('yaw_aligned',False))
            for r in self.records.values())

    def phase_completed(self, phase):
        if not self.aligned():raise RuntimeError('Cannot complete a phase with unverified camera orientation')
        self.completed_phases.add(phase)

    def restore(self):
        # Keep world-level forward at the terminal pose, not the old tilted mount.
        self.restore_verified=False
        for name,(offset,_,_) in self.mounts.items():
            state=self.client.getMultirotorState(vehicle_name=name)
            q=quaternion(state.kinematics_estimated.orientation)
            if self.smooth_camera:
                heading = self.camera_yaw.get(name, (yaw_degrees(q), None))[0]
            else:
                vel = xyz(state.kinematics_estimated.linear_velocity)
                heading = direction(vel, self.last_motion.get(name, yaw_degrees(q)),
                                    self.controller.policy['minimum_heading_speed_mps'])
            world,relative=level_orientation(q,heading,self.camera_tilt.get(name,0.))
            self.client.simSetCameraPose('0',self.api.Pose(self.api.Vector3r(*self.command_offsets[name]),self.api.Quaternionr(*relative)),vehicle_name=name)
            info=self.client.simGetCameraInfo('0',vehicle_name=name)
            measured=rotate(q,[a-b for a,b in zip(xyz(info.pose.position),xyz(state.kinematics_estimated.position))],inverse=True)
            if math.dist(measured,offset)>.002 or orientation_error(quaternion(info.pose.orientation),world)>.01:
                raise RuntimeError(f'{name}: final level-forward pose verification failed')
        self.restore_verified=bool(self.mounts)

    def report(self):
        rows={}
        for name,s in self.mode_stats.items():
            forward=s['motion_aligned_samples']/s['motion_samples'] if s['motion_samples'] else None
            if self.smooth_camera:
                rows[name] = {k:v for k,v in s.items() if 'motion' not in k}
                rows[name]['guarded_pose_samples'] = rows[name].pop('level_forward_samples')
                rows[name]['max_tilt_from_level_degrees'] = rows[name].pop('max_level_error_degrees')
                rows[name]['pass'] = (s['samples'] > 0 and s['level_forward_samples'] == s['samples']
                                      and not s['mount_mismatch_samples'] and not s.get('slew_violations')
                                      and s.get('anchor_in_frame_samples') == s['samples'])
                continue
            rows[name]={**s,'motion_forward_ratio':forward,
                'pass':s['samples']>0 and s['level_forward_samples']==s['samples'] and s['mount_mismatch_samples']==0 and (forward is None or s['motion_aligned_samples']==s['motion_samples'])}
        verified=self.plan['terminal_contract']['camera_verification_phase_index'] in self.completed_phases
        return {'schema':'single-target-camera-report-v6' if self.smooth_camera else 'single-target-camera-report-v3','enabled':True,
            'camera_policy':self.controller.policy['camera_mode'],'pass':bool(rows) and self.restore_verified and verified and all(s['pass'] for s in rows.values()),
            'vehicles':rows,('final_guarded_forward_verified' if self.smooth_camera else 'final_level_forward_verified'):self.restore_verified,'verification_phase_completed':verified,
            'completed_phases':sorted(self.completed_phases),'measurement_counts':dict(self.measurement_counts),'mount_calibration':self.calibration,'policy':self.controller.policy,
            'visual_processing_enabled':False,'target_centering_required':False,'target_visibility_certified':False,
            'initial_geometric_visibility_verified':self.initial_visibility_verified,
            'initial_video_frames_verified':sorted(self.first_frame_verified),
            'initial_video_matches_prearm':self.initial_visibility_verified and self.first_frame_verified==set(self.mounts),
            'orientation_measurement':'measured versus commanded world quaternion; level by default, guarded yaw and edge-only pitch' if self.smooth_camera else 'actual captured world quaternion: level pitch/roll and actual-velocity yaw; hover retains last motion heading',
            'motion_measurement':'measured yaw step per simulation interval; pinhole projection is not an occlusion test' if self.smooth_camera else 'actual captured camera yaw versus measured horizontal velocity; speed>=0.05m/s'}
