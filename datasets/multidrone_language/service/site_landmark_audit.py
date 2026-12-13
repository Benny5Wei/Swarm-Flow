"""QA of measured state, not of the controller's requested waypoints."""
import math
from site_landmark import NO_PREFLIGHT_COLLECTOR, NO_PREFLIGHT_POLICY, centroid, dot, sub, e01_contact_policy

HOLD_MOTION_SLACK_M = .02  # A single integration tolerance over the entire hold.
E03_HEIGHT_PATH_POLICY = 'e03-height-align-path-v2'
E03_ALIGN_PATH_TOL_M = .50


def height_adjusted_pass(plan, first):
    """Only a real, two-leg E03 height adjustment qualifies; never a level pass."""
    contract=plan['atomic_contract']; c=contract['site_landmark']; phases=plan['phases']
    alignment=c.get('height_alignment'); names=contract['slot_order']
    if c['task_id']!='E03' or len(phases)!=2 or not names or len(names)!=len(first) or not isinstance(alignment,dict): return False
    dz=alignment.get('shift_ned_z_m')
    if (alignment.get('policy')!='before_pass_v1' or
            type(dz) not in (int,float) or not math.isfinite(dz) or dz==0): return False
    return all(math.isclose(phases[0]['targets'][n][2]-p[2],dz,rel_tol=0,abs_tol=1e-8) and
               phases[0]['targets'][n][2]==phases[1]['targets'][n][2] for n,p in zip(names,first))


class LandmarkAudit:
    def __init__(self, plan, first, *, legacy_height_path=False):
        contract = plan['atomic_contract']
        self.c, self.names = contract['site_landmark'], contract['slot_order']
        self.contact_policy = e01_contact_policy(plan)
        self.edges = contract['neighbor_edges']
        self.task = self.c['task_id']; self.tol = contract['position_tol_m']; self.speed_tol = contract['speed_tol_mps']
        self.legs = [first]+[[p['targets'][n] for n in self.names] for p in plan['phases']]
        # Not a planner/controller setting. The legacy switch only tightens this
        # test and lets offline replay reproduce the original signed-off report.
        self.height_path = not legacy_height_path and height_adjusted_pass(plan,first)
        self.phase_max = [0.,0.] if self.height_path else None
        self.hold = max(.25,plan['phases'][-1]['hold_s']); self.samples=0
        self.last = self.since = self.first_distance = self.distance = None
        self.prev = self.stamps = self.speeds = None
        self.hold_motion={}
        self.phase=0; self.furthest=0.; self.max_error=0.; self.errors=set()
        self.entered=set(); self.passed=set(); self.min_clearance=None

    def observe(self, stamp, positions, speeds, phase, stamps):
        # Sensor/clock faults are not ordinary task negatives suitable for auto-continuation.
        if (type(stamp) is not int or stamp<=0 or not isinstance(stamps,dict) or
            any(set(m)!=set(self.names) for m in (positions,speeds,stamps)) or
            any(type(t) is not int or abs(t-stamp)>1_000_000 or t<=0 or
                self.stamps and not 0<t-self.stamps[n]<=50_000_000 for n,t in stamps.items()) or
            any(not isinstance(p,(list,tuple)) or len(p)!=3 or not all(math.isfinite(v) for v in p) for p in positions.values()) or
            any(not math.isfinite(v) or v<0 for v in speeds.values()) or not 0<=phase<len(self.legs)-1 or
            (self.last is not None and not 0<stamp-self.last<=50_000_000)):
            raise RuntimeError('Type 02 缺少完整、同步、连续的实测机群轨迹')
        pts=[positions[n] for n in self.names]; start,end=self.legs[phase:phase+2]; c=self.c
        if self.prev is None:
            if phase!=0 or any(math.dist(a,b)>.25 for a,b in zip(pts,start)):
                self.errors.add('not_started_at_initial_slots')
        else:
            for i,n in enumerate(self.names):
                dt=(stamps[n]-self.stamps[n])/1e9
                if math.dist(pts[i],self.prev[i])>dt*max(speeds[n],self.speeds[n])+.08:
                    raise RuntimeError('Type 02 实测轨迹不连续或速度与位移不一致')
        if phase!=self.phase:
            if phase!=self.phase+1 or any(math.dist(p,g)>self.tol for p,g in zip(self.prev or [],start)):
                self.errors.add('phase_discontinuity')
            self.phase=phase; self.furthest=0.
        d=sub(end[0],start[0]); length=math.hypot(*d)
        center=centroid(pts); t=min(1.,max(0.,dot(sub(center,centroid(start)),d)/(length*length)))
        err=max(math.dist(p,[s+t*v for s,v in zip(a,d)]) for p,a in zip(pts,start))
        self.max_error=max(self.max_error,err)
        path_tol = E03_ALIGN_PATH_TOL_M if self.height_path and phase==0 else self.tol
        if self.height_path: self.phase_max[phase]=max(self.phase_max[phase],err)
        if err>path_tol or self.furthest-length*t>self.tol: self.errors.add('path_slots_or_reversal')
        self.furthest=max(self.furthest,length*t)
        if any(abs(math.dist(pts[i],pts[j])-math.dist(start[i],start[j]))>self.tol for i,j in self.edges):
            self.errors.add('formation_spacing')
        if any(math.dist(a,b)<1.8 for i,a in enumerate(pts) for b in pts[:i]): self.errors.add('pairwise_clearance')
        anchor=c['reference_hit']['impact_world_ned_m']; self.distance=math.dist(anchor,center)
        if self.first_distance is None: self.first_distance=self.distance
        clearance=min(math.dist(p,anchor) for p in pts)
        self.min_clearance=min(self.min_clearance,clearance) if self.min_clearance is not None else clearance
        if clearance<1. and not self.contact_policy: self.errors.add('selected_surface_clearance')
        if self.task=='E03':
            bounds=c['instance_bounds']; top=bounds['min_world_ned_m'][2]; bottom=bounds['max_world_ned_m'][2]
            for i,(n,p) in enumerate(zip(self.names,pts)):
                f=lambda a:dot(sub(a,c['center']),c['forward'])
                side=lambda a:c['side_sign']*(dot(sub(a,c['center']),c['right'])-c['side_edge'])
                fp=f(p); near,far=c['near'],c['far']
                if not self.samples and fp>=near: self.errors.add('not_before_landmark')
                if near<=fp<=far:
                    self.entered.add(n)
                    if phase!=len(self.legs)-2: self.errors.add('entered_before_pass_leg')
                    if not top<=p[2]<=bottom: self.errors.add('above_or_below_landmark')
                    if side(p)<c['clearance_m']: self.errors.add('wrong_side')
                    if side(p)>c['max_pass_clearance_m']: self.errors.add('too_far_to_pass')
                if self.prev:
                    a=self.prev[i]; fa=f(a)
                    for plane in (near,far):
                        if fp!=fa and min(fa,fp)<=plane<=max(fa,fp):
                            u=(plane-fa)/(fp-fa)
                            gap=side(a)+u*(side(p)-side(a))
                            if gap<c['clearance_m']: self.errors.add('wrong_side_crossing')
                            if gap>c['max_pass_clearance_m']: self.errors.add('too_far_to_pass')
                            if not top<=a[2]+u*(p[2]-a[2])<=bottom: self.errors.add('above_or_below_landmark')
                    if fa<=far<fp and n in self.entered: self.passed.add(n)
            specific=len(self.passed)==len(pts) and all(dot(sub(p,c['center']),c['forward'])>=c['far']+c['clearance_m'] for p in pts)
        elif self.task=='E01':
            specific=abs(self.distance-c['terminal_distance_m'])<=self.tol and self.distance<self.first_distance
        else:
            requested=c['terminal_distance_m']-c['initial_distance_m']
            specific=abs(self.distance-self.first_distance-requested)<=self.tol
        at_goal=(phase==len(self.legs)-2 and specific and not self.errors and
                 all(math.dist(p,g)<=self.tol for p,g in zip(pts,end)) and all(v<=self.speed_tol for v in speeds.values()))
        if at_goal:
            if self.since is None:
                self.since=stamp
                self.hold_motion={n:{'path_m':0.,'speed_bound_m':0.} for n in self.names}
            else:
                for i,n in enumerate(self.names):
                    m=self.hold_motion[n]; dt=(stamps[n]-self.stamps[n])/1e9
                    m['path_m']+=math.dist(pts[i],self.prev[i]); m['speed_bound_m']+=dt*max(speeds[n],self.speeds[n])
                    if m['path_m']>m['speed_bound_m']+HOLD_MOTION_SLACK_M:
                        self.errors.add('terminal_odometry_velocity_disagree')
                        raise RuntimeError(f'{n} Type 02 停稳时段实测累计位移与速度不符')
        else:
            self.since=None; self.hold_motion={}
        self.prev=[list(p) for p in pts]; self.speeds=dict(speeds); self.stamps=dict(stamps); self.last=stamp; self.samples+=1

    def report(self):
        held=(self.last-self.since)/1e9 if self.since is not None else 0.
        return {'task_id':self.task,'samples':self.samples,'max_path_error_m':self.max_error,
                **({'path_qa':{'policy':E03_HEIGHT_PATH_POLICY,'limits_m':[E03_ALIGN_PATH_TOL_M,self.tol],
                               'max_errors_m':self.phase_max.copy()}} if self.height_path else {}),
                'terminal_stable_s':held,'required_stable_s':self.hold,'errors':sorted(self.errors),
                'initial_measured_distance_m':self.first_distance,'last_measured_distance_m':self.distance,
                'minimum_member_to_anchor_m':self.min_clearance,'terminal_motion':self.hold_motion,'passed_members':sorted(self.passed),
                'pass':not self.errors and held>=self.hold}


def site_e_task(request):
    s=request.get('atomic_spec') or {}; template=s.get('template_id','')
    return next((t for t in ('E01','E02','E03') if s.get('site_ref') and template.startswith('SFAT-'+t+'-')),None)


def uses_no_preflight(q, request):
    version = q.get('collector_version')
    return bool(site_e_task(request)) and type(version) is int and version >= NO_PREFLIGHT_COLLECTOR


def consistent_landmark_report(q,request):
    task=site_e_task(request)
    if not task: return True
    summary=q.get('site_type2'); c=q.get('checks') or {}
    if not isinstance(c,dict) or not isinstance(summary,dict) or not isinstance(summary.get('trajectory'),dict): return False
    audit=summary['trajectory']
    names={p['vehicle_name'] for p in request['spawn_positions_ned_m']}
    if not (summary.get('case_id')==request['atomic_spec']['case_id'] and summary.get('task_id')==audit.get('task_id')==task
            and c.get('site_landmark_task_verified') is c.get('pilot_task_semantics_verified') is audit.get('pass')
            and type(audit.get('pass')) is bool and type(audit.get('samples')) is int and audit['samples']>=0):
        return False
    if uses_no_preflight(q,request):
        if (summary.get('preflight_policy') != NO_PREFLIGHT_POLICY or q.get('site_precontrol_status') != 'skipped'
                or q.get('site_geometry_rejection') is not None
                or {'site_precontrol_corridor_verified','site_landmark_identity_verified','site_landmark_initial_view_verified'} & c.keys()
                or {'measured_all_views','views_conclusive','visible_members','visibility_policy'} & summary.keys()):
            return False
    else:
        visible=summary.get('visible_members')
        if not (isinstance(visible,list) and all(isinstance(n,str) for n in visible) and len(visible)==len(set(visible))
                and set(visible)<=names and type(summary.get('measured_all_views')) is bool and type(summary.get('views_conclusive')) is bool
                and (not visible or summary['views_conclusive']) and (not summary['views_conclusive'] or summary['measured_all_views'])
                and (not c.get('site_precontrol_corridor_verified') or c.get('site_landmark_identity_verified') is True)
                and c.get('site_landmark_initial_view_verified') is bool(visible)
                and (not summary['measured_all_views'] or c.get('site_landmark_identity_verified') is True)
                and (not (audit['samples'] or audit['pass']) or visible)
                and (not audit['pass'] or c.get('site_landmark_identity_verified') is True)):
            return False
    def number(v): return type(v) in (int,float) and math.isfinite(v)
    if 'path_qa' in audit:
        p=audit['path_qa']; limits=[E03_ALIGN_PATH_TOL_M,.25]; peak=audit.get('max_path_error_m')
        if not (task=='E03' and isinstance(p,dict) and p.get('policy')==E03_HEIGHT_PATH_POLICY and p.get('limits_m')==limits): return False
        peaks=p.get('max_errors_m')
        if not (isinstance(peaks,list) and len(peaks)==2 and all(number(x) and x>=0 for x in peaks) and
                number(peak) and max(peaks)==peak and (not audit['pass'] or all(x<=m for x,m in zip(peaks,limits)))): return False
    elif task=='E03' and audit['pass'] and not (number(audit.get('max_path_error_m')) and 0<=audit['max_path_error_m']<=.25):
        return False  # A legacy report cannot claim the new allowance.
    if not audit['pass']: return True
    d0=audit.get('initial_measured_distance_m'); d1=audit.get('last_measured_distance_m'); held=audit.get('terminal_stable_s')
    if not (audit['samples']>=2 and
            all(number(v) for v in (d0,d1,held)) and held>=.5 and audit.get('errors')==[]): return False
    motion=audit.get('terminal_motion')
    if not isinstance(motion,dict) or set(motion)!=names: return False
    for m in motion.values():
        if not isinstance(m,dict) or not all(number(m.get(k)) and m[k]>=0 for k in ('path_m','speed_bound_m')): return False
        if m['path_m']>m['speed_bound_m']+HOLD_MOTION_SLACK_M or m['speed_bound_m']>.2*(held+.002): return False
    params=request['atomic_spec']['parameters']
    if task=='E01': return d0>d1 and abs(d1-params['standoff_m'])<=.25
    if task=='E02': return abs(d1-d0-params['distance_m'])<=.25
    return audit.get('passed_members')==sorted(names)
