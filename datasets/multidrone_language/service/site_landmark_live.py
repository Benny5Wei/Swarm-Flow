"""Paused CitySample-only site probes; never steer cameras, move actors or change simulation time."""
import json
import math
import time
import uuid
from pathlib import Path

from airborne_start import MeasuredGeometryRejection, POLICY
from landmark_framing import projection, xyz, quaternion
from selection_contract import vector
from site_landmark import body_bounds, same_instance, VERSION
import site_view_depth as depth

SCHEMA = 'site-type2-probe-v1'


def require(ok, why):
    if not ok:
        raise RuntimeError('点位实测复核失败：'+why)


def checked_hit(hit):
    require(isinstance(hit,dict) and type(hit.get('blocking_hit')) is bool and
            type(hit.get('start_penetrating')) is bool,'缺少实际射线/扫掠响应')
    if hit['blocking_hit']:
        require(isinstance(hit.get('component_path'),str) and hit['component_path'] and type(hit.get('hit_item')) is int and
                type(hit.get('static')) is bool,'命中实体缺少身份')
        vector(hit.get('impact_world_ned_m'),'实测命中点')
    return hit['blocking_hit']


def matching_hit(hit, ref, point):
    return (checked_hit(hit) and not hit['start_penetrating'] and hit['static'] and same_instance(hit,ref)
            and math.dist(hit['impact_world_ned_m'],point)<=.05)


def check_probe(r, q, contract):
    require(r.get('schema')==SCHEMA and r.get('measured') is True and
            all(r.get(k)==q[k] for k in ('nonce','stream_nonce','mode')) and
            isinstance(r.get('vehicles'),dict) and set(r['vehicles'])==set(q['vehicles']), '过期、未完成或错配的 UE 测量')
    ref=contract['reference_hit']
    require(matching_hit(r.get('observed'),ref,ref['impact_world_ned_m']), '选中的地标实例或表面命中点已改变')
    if 'instance_bounds' in contract:
        actual,_=body_bounds({'hit_record':r['observed'],'instance_bounds':r.get('instance_bounds')})
        require(all(math.dist(actual[k],contract['instance_bounds'][k])<=.05 for k in ('min_world_ned_m','max_world_ned_m')),
                '所选实例边界已改变')


def check_rotation_probe(r,q):
    from site_motion import ROTATION_PROBE
    require(q.get('mode')=='rotation_route' and r.get('schema')==ROTATION_PROBE and r.get('measured') is True and
            all(r.get(k)==q[k] for k in ('nonce','stream_nonce','mode')) and
            isinstance(r.get('vehicles'),dict) and set(r['vehicles'])==set(q['vehicles']),'旋转通道测量与本次请求不一致')


def probe(client, plan, streaming, mode, vehicles, cancel, evidence):
    from manual_selection import write_json
    from site_collection import SITE_GATE
    from site_motion import ROTATION_PROBE, VERSION as MOTION_VERSION
    rotation=mode=='rotation_route'; spec=plan['request']['atomic_spec']
    contract=plan['atomic_contract']['site_motion' if rotation else 'site_landmark']
    task_ok=(contract['version']==MOTION_VERSION and plan['task_id']=='M03' and plan['collection_type']=='type1' if rotation else
             contract['version']==VERSION and plan['collection_type']=='type2' and mode in ('views','route'))
    require(plan.get('live_route_gate')==SITE_GATE and task_ok and spec['scene_id']=='citysample' and streaming and client.simIsPause(), '需要已授权的暂停点位仿真')
    stream_file=Path(streaming['request']); stream=json.loads(stream_file.read_text())
    require(stream['site_ref']==spec['site_ref'] and streaming['streaming_complete'] is True and
            streaming['coordinate_frame']==stream['coordinate_frame'] and streaming['nonce']==stream['nonce'], '非本次点位或区域未加载')
    q={'nonce':uuid.uuid4().hex,'stream_nonce':stream['nonce'],'mode':mode,'vehicles':vehicles}
    if not rotation:q.update(surface_points=[{'p':p} for p in contract['surface_points']],reference_hit=contract['reference_hit'])
    evidence.update(schema=ROTATION_PROBE if rotation else SCHEMA,case_id=spec['case_id'],site_ref=spec['site_ref'],request=q)
    write_json(stream_file.with_name('type2-probe.json'),q)
    deadline=time.monotonic()+15.; out=stream_file.with_name('type2-response.json')
    while time.monotonic()<deadline:
        if cancel.is_set(): raise RuntimeError('操作者取消点位测量')
        if out.exists():
            r=json.loads(out.read_text())  # Native side atomically publishes the complete file.
            if r.get('nonce')==q['nonce']:
                evidence['observations']=r; require(client.simIsPause(), '测量期间仿真未保持暂停')
                if rotation:
                    check_rotation_probe(r,q)
                else:
                    check_probe(r,q,contract); evidence['target_verified']=True
                return r['vehicles']
        time.sleep(.05)
    raise RuntimeError('等待本次 UE 点位实测超时；禁止飞行')


def measure_route(client,plan,origins,streaming,cancel,evidence):
    from motion_guard import MotionGuard
    require(client.simIsPause() and set(client.listVehicles())==set(origins), '机群或暂停状态不匹配')
    guard=MotionGuard(); requests={}; starts={}; evidence['spawn_sweeps']={}
    for n,home in origins.items():
        state=client.getMultirotorState(vehicle_name=n); local=xyz(state.kinematics_estimated.position)
        require(math.hypot(*local)<=POLICY['position_tolerance_m'],'未在登记出生槽位')
        rows=guard.read(client,n,[[0.,0.,0.]])
        evidence['spawn_sweeps'][n]=rows.tolist()
        require(math.dist(rows[0,10:13],local)<=POLICY['actor_tolerance_m'],'扫掠原点与机体不符')
        if rows[0,1]!=0 or rows[0,9]!=0:
            evidence['status']='geometry_blocked'
            raise MeasuredGeometryRejection('precontrol','swept_volume_blocked',n,'出生体积被阻挡')
        starts[n]=[a+b for a,b in zip(home,local)]
        requests[n]={'goals':[{'p':p['targets'][n]} for p in plan['phases']]}
    measured=probe(client,plan,streaming,'rotation_route' if plan.get('task_id')=='M03' else 'route',requests,cancel,evidence)
    evidence['paused_starts_world_ned_m']=starts
    blocked=check_swept_legs(requests,measured,starts,plan['phases'])
    if blocked:
        evidence['status']='geometry_blocked'
        raise MeasuredGeometryRejection('precontrol','swept_volume_blocked',blocked,'UE 实测逐机航段被阻挡')
    evidence['pass']=True


def check_swept_legs(requests,measured,starts,phases):
    from planner import path_clear
    # Validate every leg before classifying a blocked candidate. A truncated or
    # malformed probe must halt rather than authorize the next item.
    blocked=None; actual={}
    for n,goals in requests.items():
        row=measured[n]; start=actual[n]=vector(row.get('actor_world_ned_m'),'机体原点')
        require(math.dist(start,starts[n])<=POLICY['actor_tolerance_m'] and len(row['legs'])==len(goals['goals']), '机体或航段缺失')
        for leg,g in zip(row['legs'],goals['goals']):
            end=g['p']; measured_start=vector(leg.get('from'),'扫掠起点'); measured_end=vector(leg.get('to'),'扫掠终点')
            require(math.dist(measured_start,start)<.002 and math.dist(measured_end,end)<.002 and
                    len(leg['segments'])==max(1,math.ceil(math.dist(measured_start,measured_end)/10)), '未覆盖完整航段')
            for pair in leg['segments']:
                require(isinstance(pair,list) and len(pair)==2,'缺少简单/复杂物理扫掠')
                hits=[checked_hit(h) or h['start_penetrating'] for h in pair]
                if any(hits): blocked=n
            start=end
    for p in phases:
        path_clear([actual[n] for n in starts],[p['targets'][n] for n in starts]); actual=p['targets']
    return blocked


def assess_views(contract,cameras,measured,*,frames=None,legacy=False):
    ref=contract['reference_hit']; points=contract['surface_points']; result={}
    require(cameras and set(cameras)==set(measured) and len(points)==len({tuple(p) for p in points})==9,'视角或地标测点不完整')
    for n,cam in cameras.items():
        row=measured[n]; rays=row.get('rays')
        require(isinstance(rays,list) and len(rays)==9 and math.dist(vector(row['actor_world_ned_m'],'实测机体'),cam['body'])<=POLICY['actor_tolerance_m'] and
                math.dist(vector(row['camera'],'射线起点'),cam['position'])<.002, '视角与测量坐标不一致')
        visible=[]; uv=[]; uncertain=[]; disputed=[]; rendered=[]; depth_blocked=[]
        def span(pixels):
            return [max(v)-min(v) for v in zip(*pixels)] if pixels else [0.,0.]
        for i,(p,ray) in enumerate(zip(points,rays)):
            require(math.dist(p,vector(ray['p'],'可见性测点'))<.002 and len(ray['hits'])==2, '可见性射线缺失或错配')
            hits=[matching_hit(h,ref,p) for h in ray['hits']]
            pr=projection(p,cam['position'],cam['quaternion'],cam['fov'],cam['width']/cam['height'])
            if not pr['in_frame'] or not all(.04<=pr[k]<=.96 for k in ('u','v')): continue
            pixel=(pr['u']*cam['width'],pr['v']*cam['height'])
            if all(hits):
                visible.append(i); uv.append(pixel)
            else:
                # A miss or a hit beyond the registered point is not a measured occluder.
                d=math.dist(cam['position'],p)
                nearer=[h['blocking_hit'] and not h['start_penetrating'] and
                        math.dist(cam['position'],h['impact_world_ned_m'])+.05<d for h in ray['hits']]
                if legacy:  # Immutable v1 archives only, never used in the live gate.
                    if not all(match or near for match,near in zip(hits,nearer)):
                        uncertain.append(pixel)
                elif any(hits):
                    # Native probe order is [simple hull, complex mesh]. One vote is not an occlusion.
                    disputed.append(i)
                    other=ray['hits'][0 if hits[1] else 1]
                    vote=depth.resolve_pixel((frames or {}).get(n),cam,pixel,p,hits[1],other)
                    if vote=='visible':
                        visible.append(i); uv.append(pixel); rendered.append(i)
                    elif vote=='blocked':
                        depth_blocked.append(i)
                    else:
                        uncertain.append(pixel)
                elif not all(nearer):
                    uncertain.append(pixel)
        passed=len(visible)>=5 and min(span(uv))>=2.
        possible=len(uv+uncertain)>=5 and min(span(uv+uncertain))>=2.
        result[n]={'visible_indices':visible,'visible_span_px':span(uv),'uncertain_ray_count':len(uncertain),
                   'status':'visible' if passed else 'inconclusive' if possible else 'not_visible','pass':passed}
        if not legacy:
            result[n].update(disputed_indices=disputed,render_confirmed_indices=rendered,render_blocked_indices=depth_blocked)
    return result


def render_candidates(rows):
    # One verified onboard view already satisfies the fleet contract. Do not
    # query images for an out-of-frame target, a conclusive blocker, or a cold camera unnecessarily.
    if any(v['pass'] for v in rows.values()):
        return []
    return sorted(n for n,v in rows.items() if v['status']=='inconclusive' and v['disputed_indices'])


def replay_views(contract,evidence,directory):
    cams=evidence['cameras']; obs=evidence['observations']['vehicles']; policy=evidence.get('visibility_policy')
    if 'visibility_policy' not in evidence:
        require('render_depth' not in evidence,'无版本的渲染深度归档')
        return assess_views(contract,cams,obs,legacy=True)
    require(policy==depth.POLICY_ID,'未知的机载视野规则版本')
    preliminary=assess_views(contract,cams,obs); records=evidence['render_depth']
    require(isinstance(records,dict) and set(records)==set(render_candidates(preliminary)),'渲染深度归档与分歧视角不一致')
    result=preliminary
    for n,meta in records.items():
        frame=depth.load(n,meta,cams[n],evidence['stamp_ns'],directory)
        result[n]=assess_views(contract,{n:cams[n]},{n:obs[n]},frames={n:frame})[n]
    return result


def measure_views(client,plan,origins,streaming,cancel,groups,sample,stamp,directory,evidence):
    from initial_visibility import _archive_frame
    cams={}; contract=plan['atomic_contract']['site_landmark']
    # groups is the SAME complete, causal RGB batch accepted by verify_rgb at t0.
    # Never borrow the overview, rotate toward the target, or inspect image content.
    for _,channels,responses,_,_ in groups:
        for (n,camera),im in zip(channels,responses):
            if n=='overview': continue
            require(camera=='0' and n in origins and n not in cams and 0<int(im.time_stamp)<=stamp and
                    stamp-int(im.time_stamp)<=33_333_334,'机载相机缺失或时间戳无效')
            pos=[a+b for a,b in zip(xyz(im.camera_position),origins[n])]; quat=quaternion(im.camera_orientation)
            fov=float(client.simGetCameraInfo('0',vehicle_name=n).fov)
            require(0<fov<180 and abs(math.hypot(*quat)-1)<.005 and all(math.isfinite(x) for x in pos), '机载视角标定无效')
            cams[n]={'position':pos,'quaternion':quat,'body':sample[n]['position_world_ned_m'],'fov':fov,
                     'width':int(im.width),'height':int(im.height),'image_stamp_ns':int(im.time_stamp),
                     'frame':{**_archive_frame(im,directory/(n+'-type2-initial.mp4')),
                              'role':'paused_airborne_initial_observation_outside_task_recording'}}
    require(set(cams)==set(origins), '必须测量完整机群的机载初始视角')
    evidence.update(cameras=cams,stamp_ns=stamp,visibility_policy=depth.POLICY_ID,render_depth={},
                    scope='onboard_initial_mesh_and_rendered_depth_not_rgb_recognition')
    measured=probe(client,plan,streaming,'views',{n:{'camera':c['position']} for n,c in cams.items()},cancel,evidence)
    result=assess_views(contract,cams,measured)
    evidence['views']=result
    for n in render_candidates(result):
        require(not cancel.is_set(),'操作者取消了初始视野复核')
        meta,frame=depth.capture(client,n,origins[n],cams[n],stamp,directory)
        evidence['render_depth'][n]=meta
        result[n]=assess_views(contract,{n:cams[n]},{n:measured[n]},frames={n:frame})[n]
        del frame
    require(not cancel.is_set(),'操作者取消了初始视野复核')
    visible=sorted(n for n,row in result.items() if row['pass'])
    conclusive=bool(visible) or all(v['status']=='not_visible' for v in result.values())
    evidence.update(views=result,measured_all=True,conclusive=conclusive,visible_members=visible)
    require(conclusive,'初始视角射线或渲染证据不足；既不放行也不当作几何负例')
    if not visible:
        raise MeasuredGeometryRejection('initial_visibility','target_not_in_initial_views','fleet','复测的全部机载初始视角均未得到足够的同实例可见证据')
    evidence['pass']=True
