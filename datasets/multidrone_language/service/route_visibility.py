"""Static rehearsal of landmark FPV at sampled positions; never commands a camera."""
import math
import numpy as np
from capture_quality import capture_dimensions
from formation_motion import wrap
from full_trajectory import frame_angles
from landmark_camera_yaw import advance, guarded_headings, guarded_pitch
from landmark_framing import rotate, projection
from single_target_camera import level_orientation


def terminal_anchor_envelope(plan, positions, heading, fovs):
    """Check the best possible vertical framing at the nominal, level terminal slots."""
    resolution = plan['instruction_resolution']
    framing = resolution['target_framing']
    anchor = framing['look_at_world_ned_m']
    max_pitch = framing['camera_turn']['max_edge_pitch_deg']
    offsets = resolution['automatic_altitude']['measured_camera_body_offsets_m']
    body_orientation, _ = level_orientation([0., 0., 0., 1.], heading)
    vehicles, outside = {}, []
    for name, body in positions.items():
        camera = [float(p) + d for p, d in zip(body, rotate(body_orientation, offsets[name]))]
        width, height = capture_dimensions(plan['request'], name)
        hfov = fovs[name]
        if not 0 < hfov < 180:
            raise ValueError(f'{name} 缺少有效的 FPV 水平视场角')
        half_vfov = math.degrees(math.atan(math.tan(math.radians(hfov) / 2) * height / width))
        # Point the yaw directly at the anchor and use the full image, including
        # the border. If even this fails, forward tracking cannot keep it in frame.
        limit = min(90., max_pitch + half_vfov)
        depression = math.degrees(math.atan2(anchor[2] - camera[2], math.dist(anchor[:2], camera[:2])))
        coincident = math.dist(anchor, camera) <= 1e-6
        exceeds = coincident or abs(depression) > limit + 1e-6
        vehicles[name] = {'camera_world_ned_m': camera, 'depression_degrees': depression,
                          'max_view_elevation_degrees': limit, 'outside_envelope': exceeds}
        if exceeds:
            detail = ('相机与锚点重合' if coincident else
                      f"需{'俯视' if depression > 0 else '仰视'} {abs(depression):.1f}°，镜头最多覆盖 {limit:.1f}°")
            outside.append(f'{name}（{detail}）')
    return {'scope': 'planned_terminal_slots_vertical_fov_only', 'vehicles': vehicles,
            'status': 'risk' if outside else 'within_vertical_envelope',
            'warning': '终点构图风险，预计地标锚点出画的机位为 ' + '、'.join(outside) + '。' if outside else ''}


def stations(paths, names, motion):
    bodies = np.stack([paths[n] for n in names],axis=1)
    angles = frame_angles(bodies,motion.base,motion.reference)
    yield bodies[0], angles[0]
    # Include every turn/scale/segment endpoint, and intermediate translation.
    for a,b,yaw,end_yaw in zip(bodies,bodies[1:],angles,angles[1:]):
        steps = max(1, math.ceil(np.linalg.norm(b-a,axis=1).max()/2.))
        for k in range(1,steps+1):
            yield a+(b-a)*(k/steps), yaw+(end_yaw-yaw)*(k/steps)


def assess(plan, paths, motion, names, bridge, camera_state, *, trace_static=True):
    """Predicted forward-with-frame-guard view + identity-matched live UE Visibility hits.

    A sampled geometric proxy, not continuous visibility or recognition in RGB.
    The temporary parked observation fleet is ignored by UE; dynamic peer occlusion is not tested.
    """
    r=plan['instruction_resolution']; rule=plan['terminal_contract']['initial_visibility']
    samples=rule['surface_samples']['points_world_ned_m']; reg=r['native_surface_registration']
    offsets=r['automatic_altitude']['measured_camera_body_offsets_m']
    points=[r['target_framing']['look_at_world_ned_m'],*samples]; policy=r['target_framing']['camera_turn']
    width,height=capture_dimensions(plan['request'],names[0]); aspect=width/height
    yaws=camera_state.setdefault('yaws',dict(rule['headings_degrees'])); pitches=camera_state.setdefault('pitches',dict.fromkeys(names,0.))
    views=[]; rays=[]; mapping=[]; previous=None; last_kept=None
    poses=list(stations(paths,names,motion))
    for index,(body,angle) in enumerate(poses):
        yaw_q=level_orientation([0,0,0,1],angle)[0]
        cameras={n:(np.asarray(body[i])+rotate(yaw_q,offsets[n]),bridge.camera_fovs[n]) for i,n in enumerate(names)}
        desired=guarded_headings(angle,yaws,cameras,points,aspect,policy)
        dt=(max(np.linalg.norm(body-previous[0],axis=1).max(),abs(wrap(angle-previous[1]))/motion.MAX_RATE_DEG_S) if previous is not None else 0.)
        previous=body,angle
        ticks=max(1,math.ceil(dt/policy['max_step_time_s']))
        for n,(cam,hfov) in cameras.items():
            for _ in range(ticks):
                yaws[n]=advance(yaws[n],dt/ticks,desired[n],policy)
                pitches[n]=guarded_pitch(pitches[n],dt/ticks,yaws[n],cam,points,hfov,aspect,policy)
        if (last_kept is not None and index!=len(poses)-1 and np.linalg.norm(body-last_kept[0],axis=1).max()<.75
                and abs(wrap(angle-last_kept[1]))<6.): continue
        last_kept=body,angle
        vi=len(views); views.append({'center':body.mean(axis=0).tolist(),'hits':dict.fromkeys(names,0)})
        for n,(cam,hfov) in cameras.items():
            q=level_orientation([0,0,0,1],yaws[n],pitches[n])[0]
            for pt in samples:
                if not projection(pt,cam,q,hfov,aspect)['in_frame']: continue
                delta=np.asarray(pt)-cam
                rays.append({'start_world_ned_m':cam.tolist(),'end_world_ned_m':(pt+.15*delta/np.linalg.norm(delta)).tolist(),
                             'radius_m':0.,'purpose':'landmark_view'})
                mapping.append((vi,n,pt))
    from selection_preview import PreviewError, PreviewUnverified
    if len(rays)>12000: raise PreviewUnverified('地标可视采样超出预算；尚未确认',reason='view_ray_budget_exhausted')
    if not trace_static:
        for vi,n,_ in mapping: views[vi]['hits'][n]+=1
    rows=bridge.query(rays) if trace_static else []
    if trace_static and len(rows)!=len(mapping): raise PreviewError('地标可视射线回复不完整')
    for row,(vi,n,pt) in zip(rows,mapping):
        if row.get('channel')!='Visibility': raise PreviewError('场景未返回地标 Visibility 通道测量')
        if (row['blocked'] and not row['start_penetrating'] and row.get('component_path')==reg['component_path']
                and row.get('hit_item')==reg['hit_item'] and math.dist(row['hit_position_world_ned_m'],pt)<=rule['surface_impact_tolerance_m']):
            views[vi]['hits'][n]+=1
    counts=[sum(k>=rule['minimum_visible_rays'] for k in row['hits'].values()) for row in views]
    worst=int(np.argmin(counts))
    report={'scope':'sampled_predicted_guarded_fpv_static_scene_not_rgb' if trace_static else 'sampled_fov_projection_only_no_occlusion_check',('minimum_visible_vehicles' if trace_static else 'minimum_in_frame_vehicles'):min(counts),
            'fleet_size':len(names),'stations':len(views),'rays':len(rays),'worst_station':views[worst],
            ('visible_vehicle_count_by_station' if trace_static else 'in_frame_vehicle_count_by_station'):counts,'minimum_visible_surface_points':rule['minimum_visible_rays']}
    if not min(counts): raise PreviewUnverified('候选路径有采样点整队前视均看不清所选地标，不能通过预览',
        reason='sampled_fleet_view_lost',diagnostics=report)
    return report
