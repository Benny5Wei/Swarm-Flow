"""Normal collector adapter for full upstream polynomial optimization.

No RPC, return, landing, teleportation, goal relocation, or safety bypass here.
The existing ObstacleAvoidance/MotionGuard run AFTER every returned command.
"""
import math
import time
import numpy as np
from avoidance import AvoidanceError
from approach_course import UnverifiedApproachCourse
from formation_motion import heading, wrap
from full_trajectory import (BACKEND, TrajectoryRejected, optimize_isolated,
                             validate_trajectory, frame_angles)


def route_seeds(nav, start, approach, goal):
    """Unsafe initializers only. Final optimizer acceptance certifies fleet curves."""
    direct=np.array([start,approach,goal])
    if np.linalg.norm(approach-start)>.1 and np.linalg.norm(goal-approach)>.1:
        yield 'direct_approach_initializer',direct
    # A seed-only center grid does not claim rigid-formation clearance.
    from swarm_navigation import FormationGrid
    from volume_navigation import VolumeGrid, search_volume, GridCapacityError
    zero=np.zeros((1,3))
    points=list(nav.memory.values())
    for margin in (18.,35.):
        route=None
        try:
            if abs(start[2]-approach[2])<.05:
                grid=FormationGrid(points,start,approach,zero,approach[2],margin=margin,radius=1.45)
                raw=nav.native.search(grid,start,approach)
                if raw is not None:
                    route=np.column_stack((grid.simplify(raw)[:,:2],np.full(len(grid.simplify(raw)),approach[2])))
            if route is None and nav.allow_ascent:
                grid=VolumeGrid(points,start,approach,zero,margin=margin,radius=1.45,
                    floor_z=max(start[2],goal[2])+.4)
                route=search_volume(nav.native,grid,start,approach,exact_direct=True)
        except GridCapacityError:
            continue
        if route is not None:
            route=np.asarray(route);route[0]=start;route[-1]=approach
            yield 'centroid_astar_initializer_only',np.vstack((route,goal))
            return


def fleet_seed(route, starts, motion, final_heading):
    # Remove duplicate waypoints and split long legs without inventing turns.
    result=[np.asarray(route[0])]
    for p in route[1:]:
        distance=np.linalg.norm(p-result[-1])
        if distance<1e-6:continue
        result.extend(np.linspace(result[-1],p,max(1,int(math.ceil(distance/6.)))+1)[1:])
    if len(result)==2:result.insert(1,(result[0]+result[1])/2)
    if not 3<=len(result)<=65:
        raise TrajectoryRejected('Seed piece budget exhausted')
    route=np.array(result)
    seeds=np.empty((len(starts),len(route),3))
    for j,center in enumerate(route):
        angle=heading(route[min(j+1,len(route)-1)]-route[max(0,j-1)],final_heading)
        if j==len(route)-1:angle=final_heading
        seeds[:,j]=center+motion.nominal_slots_at(angle)
    seeds[:,0]=starts
    times=np.maximum(1.,np.linalg.norm(np.diff(seeds,axis=1),axis=2).max(axis=0)/.5)
    return seeds,times


def polynomial_route_seeds(nav, center, approach, goal):
    for source, route in route_seeds(nav,center,approach,goal):
        yield source, route
        # A level final seed can make MINCO overshoot a climbing altitude
        # profile and descend back to the goal. Try a continuous climb seed;
        # the polynomial itself still has to pass the no-descent test.
        if source == 'direct_approach_initializer' and center[2] > goal[2]+.05:
            seed = route.copy()
            legs = np.linalg.norm(np.diff(route[:,:2],axis=0),axis=1)
            if sum(legs) > .01:
                seed[1,2] = goal[2]+(center[2]-goal[2])*legs[-1]/sum(legs)
                yield 'continuous_climb_initializer',seed


def plan_full(nav,positions,stamp):
    if nav.motion is None or not 3<=len(nav.names)<=5:
        raise AvoidanceError('完整轨迹优化需要已建立的3–5机标号编队')
    if abs(nav.motion.scale-1)>1e-10:
        raise AvoidanceError('完整轨迹优化尚不接受压缩态初值；未静默修改编队')
    starts=np.array([positions[n] for n in nav.names]);center=starts.mean(axis=0)
    bearing=heading(nav.goal-center,nav.motion.heading)
    angles=list(dict.fromkeys(round(wrap(a),6) for a in
        (bearing,nav.motion.heading,bearing+30,bearing-30,bearing+60,bearing-60,bearing+90,bearing-90)))
    if nav.required_course is not None:
        angles = [nav.required_course]
    attempts=[];deadline=time.monotonic()+120.
    nav.last_plan=stamp
    nav.stats['polynomial_attempts']=attempts
    for angle in angles:
        end=nav.goal+nav.motion.nominal_slots_at(angle)
        if not all(nav._geometry_route_clear(p,p,slots=np.zeros((1,3))) for p in end):
            attempts.append({'heading':angle,'rejected':'nominal_goal_slots_blocked'});continue
        unit=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle)),0.])
        approach=nav.goal-unit*min(6.,max(.5,np.linalg.norm(nav.goal-center)/2))
        for source,route in polynomial_route_seeds(nav,center,approach,nav.goal):
            if time.monotonic()>=deadline or len(attempts)>=16:break
            audit={'heading':angle,'source':source};attempts.append(audit)
            try:
                seeds,durations=fleet_seed(route,starts,nav.motion,angle)
                traj=optimize_isolated(seeds,durations,np.asarray(list(nav.memory.values())).reshape(-1,3),angle,
                                       timeout=max(.1,min(25.,deadline-time.monotonic())))
                check=validate_trajectory(traj,starts,nav.goal,nav.motion,nav._geometry_route_clear,
                    final_radius=nav.final_approach_no_descent_radius_m,required_course=nav.required_course,smooth_descent=nav.smooth_landmark_descent,max_climb=30. if nav.allow_ascent else 0.)
            except TrajectoryRejected as exc:
                audit['rejected']=str(exc);continue
            audit['accepted']=True;audit['validation']=check
            nav.polynomial=traj;nav.polynomial_time=0.;nav.polynomial_last_stamp=stamp
            nav.polynomial_stalled_since=None;nav.polynomial_checked_stamp=stamp
            nav.polynomial_starts=starts.copy()
            sample_t=np.linspace(0,traj.duration,max(2,math.ceil(traj.duration/.5)+1))
            nav.path=traj.evaluate(sample_t).mean(axis=1);nav.index=1
            nav._check_repeated_route(nav.path,stamp)
            nav.stats['replans']+=1
            nav.mode=nav.stats['mode']='following_polynomial'
            nav.phase_budget_s=min(360.,max(nav.phase_budget_s,stamp-nav.phase_started+traj.duration+30.))
            nav.stats['phase_budgets_s'][str(nav.phase)]=nav.phase_budget_s
            event={'phase':nav.phase,'simulation_time_s':stamp,'vehicle_names':nav.names,
                'route_source':BACKEND,'native_polynomial':True,'native_astar':source.startswith('centroid_astar'),
                'goal_center_world_ned_m':nav.goal.tolist(),'center_route_world_ned_m':nav.path.tolist(),
                'formation_offsets_ned_m':nav.motion.base.tolist(),'validation':check,
                'trajectory':traj.wire(),'seed_source':source,'global_optimality_claimed':False}
            nav.events.append(event);nav.stats['routes'].append(event)
            nav.stats['polynomial_backend']=BACKEND
            if len(nav.stats['routes'])>200:raise AvoidanceError('完整轨迹重规划次数超过预算')
            if nav.flight_corridor.current is not None:
                # A centroid-only return trace cannot represent independent polynomial curves.
                nav.flight_corridor.current['valid']=False
            return
        if time.monotonic()>=deadline or len(attempts)>=16:break
    nav.stats['last_no_route']={'reason':'full_optimizer_candidates_unverified',
        'global_impossibility_proven':False,'attempts':len(attempts)}
    if nav.required_course is not None:
        raise UnverifiedApproachCourse('完整轨迹优化未验证所选朝向的安全进场路线')
    raise AvoidanceError('完整轨迹优化未通过全程整队检查；已保留候选诊断，未降级为旧规划器或修改终点')


def update_full(nav,states,positions,speeds,stamp,targets):
    info={'mode':nav.mode,'replans':nav.stats['replans'],'original_goal_world_ned_m':targets,
          'trajectory_backend':BACKEND}
    if nav.polynomial is None:
        if max(speeds)<.05 and stamp-nav.last_plan>=.5:
            plan_full(nav,positions,stamp)
        else:
            return {n:[0.,0.,0.] for n in nav.names},info
    traj=nav.polynomial
    # Revalidate the full immutable polynomial against every new observation.
    if stamp-nav.polynomial_checked_stamp>=.25:
        nav.polynomial_checked_stamp=stamp
        try:
            validate_trajectory(traj,nav.polynomial_starts,nav.goal,nav.motion,nav._geometry_route_clear,
                final_radius=nav.final_approach_no_descent_radius_m,required_course=nav.required_course,smooth_descent=nav.smooth_landmark_descent,max_climb=30. if nav.allow_ascent else 0.,
                geometry_from_s=nav.polynomial_time)
        except TrajectoryRejected as exc:
            nav.stats['polynomial_revalidation_failure']=str(exc)
            nav.request_replan();info['mode']='braking'
            return {n:[0.,0.,0.] for n in nav.names},info
    expected=traj.evaluate([nav.polynomial_time])[0]
    actual=np.array([positions[n] for n in nav.names])
    error=float(np.linalg.norm(actual-expected,axis=1).max())
    dt=stamp-nav.polynomial_last_stamp;nav.polynomial_last_stamp=stamp
    if dt<0 or dt>.5:
        nav.request_replan();info['mode']='braking'
        return {n:[0.,0.,0.] for n in nav.names},info
    if error>.3:
        nav.request_replan();info['mode']='braking'
        return {n:[0.,0.,0.] for n in nav.names},info
    from landmark_framing import quaternion, yaw_degrees
    expected_heading=float(frame_angles(expected[None],nav.motion.base,nav.motion.reference)[0])
    body_error=max(abs(wrap(yaw_degrees(quaternion(states[n].kinematics_estimated.orientation))
                            -expected_heading)) for n in nav.names)
    # The outer camera/body limiter runs before navigation; do not overwrite it
    # with feed-forward motion while the real aircraft still face the wrong way.
    advance=error<=.15 and body_error<=5.
    if advance:
        nav.polynomial_time=min(traj.duration,nav.polynomial_time+dt)
        nav.polynomial_stalled_since=None
    elif nav.polynomial_stalled_since is None:nav.polynomial_stalled_since=stamp
    elif stamp-nav.polynomial_stalled_since>5.:
        raise AvoidanceError('完整轨迹同步跟踪持续偏离；停止而非让虚拟时钟继续推进')
    expected=traj.evaluate([nav.polynomial_time])[0]
    velocity=traj.evaluate([nav.polynomial_time],1)[0] if advance else np.zeros_like(expected)
    angle=float(frame_angles(expected[None],nav.motion.base,nav.motion.reference)[0])
    nav.motion.heading=angle;nav.slots=nav.motion.nominal_slots_at(angle)
    nav.index=min(len(nav.path)-1,max(1,int(nav.polynomial_time/traj.duration*(len(nav.path)-1))))
    ended=nav.polynomial_time>=traj.duration
    arrived=(ended and np.linalg.norm(actual.mean(axis=0)-nav.goal)<.05
             and np.linalg.norm(actual-expected,axis=1).max()<.15 and max(speeds)<.08 and body_error<=5.)
    nav.mode=nav.stats['mode']='goal_reached' if arrived else 'following_polynomial'
    info.update(mode=nav.mode,waypoint_index=nav.index,formation_heading_degrees=angle,
        control_targets_world_ned_m={n:expected[i].tolist() for i,n in enumerate(nav.names)},
        trajectory_time_s=nav.polynomial_time,trajectory_duration_s=traj.duration,
        trajectory_clock_held=not advance,maximum_trajectory_tracking_error_m=error,
        maximum_body_heading_error_degrees=body_error)
    goals={n:expected[i] for i,n in enumerate(nav.names)}
    commands=nav._commands_to_goals(states,positions,goals,{n:velocity[i] for i,n in enumerate(nav.names)})
    return commands,info
