"""Deterministic CitySample slot motion and measured QA, independent of UE transport."""
import math
from planner import path_clear

VERSION = 'site-slot-motion-v1'
ROTATION_PROBE = 'site-rotation-probe-v1'
DEFAULT_ANGLE = 30
ROTATION_TEMPLATES = {'SFAT-M03-left', 'SFAT-M03-right'}
LAND_TEMPLATE = 'SFAT-M06-default'
GAP_TEMPLATES = ROTATION_TEMPLATES | {LAND_TEMPLATE, 'SFAT-F01-expand'}
HOLD_SLACK_M = .02


def number(v):
    return type(v) in (int,float) and math.isfinite(v)


def contact_geometry(impact, body, slot, ground):
    return (all(isinstance(p,list) and len(p)==3 and all(number(v) for v in p) for p in (impact,body)) and
            abs(impact[2]-ground)<=.15 and math.dist(impact[:2],slot[:2])<=.8 and
            abs(body[2]-ground)<.5 and math.dist(body[:2],slot[:2])<=.15)


def contact_verified(row, t0, t1, start, ground):
    if not isinstance(row,dict):return False
    p=row.get('position'); ts=row.get('ground_contact_timestamp_ns')
    return (row.get('disarm_acknowledged') is True and type(ts) is int and t0<=ts<=t1 and
            isinstance(p,list) and len(p)==3 and all(number(x) for x in p) and
            math.dist(p[:2],start[:2])<=.15 and abs(p[2]-ground)<.5 and
            contact_geometry(row.get('contact_impact_world_ned_m'),row.get('contact_body_world_ned_m'),start,ground) and
            math.dist(p,row['contact_body_world_ned_m'])<=.15 and
            all(number(row.get(k)) for k in ('speed_mps','body_tilt_deg','post_disarm_stable_s','post_disarm_drift_m','contact_normal_z')) and
            0<=row['speed_mps']<.08 and 0<=row['body_tilt_deg']<=5 and -1.001<=row['contact_normal_z']<-.9 and
            .5<=row['post_disarm_stable_s']<=(t1-t0)/1e9 and 0<=row['post_disarm_drift_m']<.03)


def task_of(request):
    spec = request.get('atomic_spec') or {}
    if spec.get('site_ref'):
        t = spec.get('template_id')
        if t in ROTATION_TEMPLATES: return 'M03'
        if t == LAND_TEMPLATE: return 'M06'
    return None


def rotate(p, center, degrees):
    a = math.radians(degrees); x,y = p[0]-center[0],p[1]-center[1]
    return [center[0]+x*math.cos(a)-y*math.sin(a), center[1]+x*math.sin(a)+y*math.cos(a), p[2]]


def compile_motion(req, task, fixed, parameters):
    starts = {r['vehicle_name']:[r[k] for k in 'xyz'] for r in req['spawn_positions_ned_m']}
    center = req['initial_state']['center_world_ned_m']
    contract = {'version':VERSION,'task_id':task,'fixed_initial_slots':starts}
    if task=='M06':
        # Z is resolved separately for each member by the paused, measured landing grid.
        return ([dict(name=req['instruction'],kind='land',targets={n:p.copy() for n,p in starts.items()},
                      hold_s=.5,altitude_reference='runtime_measured_surface')],
                dict(contract,terminal='vertical_contact_and_disarm',xy_tolerance_m=.15))
    degrees = parameters['angle_deg']*(1 if fixed['left_or_right']=='right' else -1)
    count = math.ceil(abs(degrees)/10); phases = []; previous = starts
    for index in range(1,count+1):
        targets={n:rotate(p,center,degrees*index/count) for n,p in starts.items()}
        path_clear(list(previous.values()),list(targets.values()))
        phases.append(dict(name=req['instruction'],kind='move',targets=targets,hold_s=.5 if index==count else .25))
        previous=targets
    return phases,dict(contract,signed_angle_deg=degrees,center_world_ned_m=center,angle_tolerance_deg=2.)


def synchronized_commands(starts, goals, elapsed, positions, velocities):
    """One smoothstep for all slots; no per-agent saturation race. Avoidance runs afterwards."""
    length=max(math.dist(starts[n],g) for n,g in goals.items())
    duration=max(1.,1.5*length/.55, math.sqrt(6*length/.5))
    t=min(1.,max(0.,elapsed/duration)); fraction=t*t*(3-2*t); derivative=6*t*(1-t)/duration
    commands={}
    for n,g in goals.items():
        delta=[b-a for a,b in zip(starts[n],g)]; ref=[a+fraction*d for a,d in zip(starts[n],delta)]
        commands[n]=[derivative*d+.9*(r-p)-.5*(v-derivative*d)
                     for d,r,p,v in zip(delta,ref,positions[n],velocities[n])]
    # Common cap retains relative progress even when a member needs feedback correction.
    cap=max(1.,max(math.hypot(*v) for v in commands.values())/.85)
    return {n:[x/cap for x in v] for n,v in commands.items()}, t==1.


def tilt_deg(q):
    v=[q.x_val,q.y_val,q.z_val,q.w_val]
    if not all(math.isfinite(x) for x in v) or abs(sum(x*x for x in v)-1)>.01:
        raise RuntimeError('降落姿态四元数缺失或无效')
    return math.degrees(math.acos(max(-1.,min(1.,1-2*(v[0]**2+v[1]**2)))))


class MotionAudit:
    def __init__(self,plan):
        self.plan=plan; self.c=plan['atomic_contract']['site_motion']; self.task=self.c['task_id']
        self.starts=self.c['fixed_initial_slots']; self.ground={}; self.low={n:p[2] for n,p in self.starts.items()}
        self.errors=set(); self.phase=-1; self.last=self.since=self.first_stamp=None; self.prev=None
        self.samples=0; self.angle=self.furthest=self.max_error=0.; self.at_goal=self.at_waypoint=False
        self.hold_motion={}; self.initial_z={}

    def observe(self, stamp, pos, speeds, phase, stamps, tilts=None):
        names=set(self.starts); z0=self.last is None
        if (set(pos)!=names or set(speeds)!=names or not stamps or set(stamps)!=names or type(stamp)!=int or stamp<=0 or
            type(phase)!=int or not 0<=phase<len(self.plan['phases']) or not all(type(s)==int and s>0 for s in stamps.values()) or
            max((*stamps.values(),stamp))-min((*stamps.values(),stamp))>1_000_000 or
            any(len(pos[n])!=3 or not all(number(v) for v in pos[n]) or not number(speeds[n]) or speeds[n]<0 for n in names)):
            raise RuntimeError('点位动作缺少完整、同步的实测槽位')
        if z0:
            self.first_stamp=stamp
            self.initial_z={n:p[2] for n,p in pos.items()}
            if phase!=0 or max(math.dist(pos[n],self.starts[n]) for n in names)>.25:self.errors.add('initial_slots')
        else:
            if not all(0<stamps[n]-self.prev_stamps[n]<=50_000_000 for n in names) or not 0<stamp-self.last<=50_000_000:
                raise RuntimeError('点位动作实测时钟不连续')
            if any(math.dist(pos[n],self.prev[n])>(stamps[n]-self.prev_stamps[n])/1e9*max(speeds[n],self.speeds[n])+.03 for n in names):
                raise RuntimeError('点位动作位移与速度不一致')
        if phase not in (self.phase,self.phase+1):self.errors.add('phase_order')
        if min(math.dist(pos[a],pos[b]) for a in names for b in names if a!=b)<1.8:self.errors.add('separation')
        if self.task=='M03':
            center=self.c['center_world_ned_m']; target=self.c['signed_angle_deg']; sign=1 if target>0 else -1
            cross=dot=0.
            for n,p in pos.items():
                a,b=[self.starts[n][i]-center[i] for i in (0,1)]; x,y=[p[i]-center[i] for i in (0,1)]
                cross+=a*y-b*x;dot+=a*x+b*y
            self.angle=math.degrees(math.atan2(cross,dot)); progress=sign*self.angle
            if progress < -self.c['angle_tolerance_deg'] or self.furthest-progress>2 or progress>abs(target)+2:self.errors.add('signed_direction')
            step=abs(target)/len(self.plan['phases'])
            if not phase*step-2<=progress<=(phase+1)*step+2 or not z0 and phase!=self.phase and not self.at_waypoint:
                self.errors.add('wrong_rotation_leg')
            self.furthest=max(self.furthest,progress)
            error=max(math.dist(pos[n],rotate(self.starts[n],center,self.angle)) for n in names)
            if error>.25:self.errors.add('fixed_center_or_shape')
            goals=self.plan['phases'][phase]['targets'];edges=self.plan['atomic_contract']['neighbor_edges'];order=self.plan['atomic_contract']['slot_order']
            self.at_waypoint=(abs(progress-(phase+1)*step)<=2 and all(math.dist(pos[n],goals[n])<=.25 and speeds[n]<=.2 for n in names))
            self.at_goal=(phase==len(self.plan['phases'])-1 and self.at_waypoint and
                          all(abs(math.dist(pos[order[i]],pos[order[j]])-math.dist(goals[order[i]],goals[order[j]]))<=.25 for i,j in edges))
        else:
            if (set(self.ground)!=names or not tilts or set(tilts)!=names or
                    not all(number(self.ground[n]) and self.ground[n]-self.initial_z[n]>=2 and number(tilts[n]) and 0<=tilts[n]<=180 for n in names)):
                raise RuntimeError('垂直落地缺少逐机实测支撑面或姿态')
            error=max(math.dist(pos[n][:2],self.starts[n][:2]) for n in names)
            if error>.15:self.errors.add('left_vertical_column')
            for n in names:
                if pos[n][2]<self.low[n]-.15:self.errors.add('ascent_during_descent')
                self.low[n]=max(self.low[n],pos[n][2])
            self.at_goal=all(abs(pos[n][2]-self.ground[n])<.5 and pos[n][2]-self.starts[n][2]>=1.
                             and speeds[n]<.08 and 0<=tilts[n]<=5 for n in names)
        if self.at_goal:
            if self.since is None:
                self.since=stamp;self.hold_motion={n:{'path_m':0.,'speed_bound_m':0.} for n in names}
            else:
                for n,m in self.hold_motion.items():
                    dt=(stamps[n]-self.prev_stamps[n])/1e9
                    m['path_m']+=math.dist(pos[n],self.prev[n]);m['speed_bound_m']+=dt*max(speeds[n],self.speeds[n])
                    if m['path_m']>m['speed_bound_m']+HOLD_SLACK_M:raise RuntimeError(f'{n} 停稳期间累计位移与速度不符')
        else:
            self.since=None;self.hold_motion={}
        self.max_error=max(self.max_error,error);self.last=stamp;self.phase=phase;self.samples+=1
        self.prev={n:p.copy() for n,p in pos.items()};self.speeds=dict(speeds);self.prev_stamps=dict(stamps)

    def report(self, landing=None):
        held=(self.last-self.since)/1e9 if self.since is not None else 0.
        r=dict(version=VERSION,task_id=self.task,case_id=self.plan['request']['atomic_spec']['case_id'],samples=self.samples,
               errors=sorted(self.errors),max_path_error_m=self.max_error,terminal_stable_s=held,required_stable_s=.5,terminal_motion=self.hold_motion)
        complete=self.phase==len(self.plan['phases'])-1 and not self.errors and held>=.5
        if self.task=='M03':r.update(signed_angle_deg=self.angle,target_angle_deg=self.c['signed_angle_deg'])
        else:
            contacts=landing or {}; r['touchdown_verified']=bool(self.samples and isinstance(contacts,dict) and set(contacts)==set(self.starts)==set(self.ground) and all(
                contact_verified(v,self.first_stamp,self.last,self.starts[n],self.ground[n]) and
                math.dist(v['position'],self.prev[n])<.001 for n,v in contacts.items()))
            complete=complete and r['touchdown_verified']; r['support_world_ned_z_m']=dict(self.ground); r['initial_world_ned_z_m']=dict(self.initial_z)
        return {**r,'first_stamp_ns':self.first_stamp,'last_stamp_ns':self.last,'pass':complete}


def consistent_report(q, request):
    task=task_of(request)
    if not task:return True
    r=q.get('site_motion'); spec=request['atomic_spec']; checks=q.get('checks') or {}
    if not (isinstance(r,dict) and r.get('version')==VERSION and r.get('task_id')==task and
            r.get('case_id')==spec['case_id'] and type(r.get('pass')) is bool and
            r['pass'] is checks.get('pilot_task_semantics_verified') and type(r.get('samples')) is int and r['samples']>=0):return False
    if not r['pass']:
        if q.get('error'):return True  # Caller additionally requires a documented, measured geometric rejection.
        held=r.get('terminal_stable_s'); errors=r.get('errors')
        return bool(r['samples']>=2 and isinstance(errors,list) and number(held) and held>=0 and
                    (errors or held<.5 or task=='M06' and r.get('touchdown_verified') is False))
    starts={v['vehicle_name']:[v[k] for k in 'xyz'] for v in request['spawn_positions_ned_m']}
    t0=r.get('first_stamp_ns');t1=r.get('last_stamp_ns'); held=r.get('terminal_stable_s'); hm=r.get('terminal_motion')
    if not (r['samples']>=2 and r.get('errors')==[] and type(t0) is int and type(t1) is int and 0<t0<t1 and
            t1-t0<=50_000_000*(r['samples']-1) and r.get('required_stable_s')==.5 and number(held) and .5<=held<=(t1-t0)/1e9 and
            number(r.get('max_path_error_m')) and 0<=r['max_path_error_m']<=(.15 if task=='M06' else .25) and isinstance(hm,dict) and set(hm)==set(starts)):return False
    for m in hm.values():
        if not (isinstance(m,dict) and number(m.get('path_m')) and number(m.get('speed_bound_m')) and
                0<=m['path_m']<=m['speed_bound_m']+HOLD_SLACK_M and 0<=m['speed_bound_m']<=(.08 if task=='M06' else .2)*(held+.002)):return False
    if task=='M03':
        target=spec['parameters']['angle_deg']*(-1 if spec['template_id']=='SFAT-M03-left' else 1)
        return r.get('target_angle_deg')==target and number(r.get('signed_angle_deg')) and abs(r['signed_angle_deg']-target)<=2
    ground=r.get('support_world_ned_z_m'); initial=r.get('initial_world_ned_z_m'); land=q.get('final_landing')
    return (r.get('touchdown_verified') is True and all(isinstance(v,dict) and set(v)==set(starts) for v in (ground,initial,land)) and
            all(number(initial[n]) and abs(initial[n]-starts[n][2])<=.25 and number(ground[n]) and ground[n]-initial[n]>=2 and
                contact_verified(land[n],t0,t1,starts[n],ground[n]) for n in starts))
