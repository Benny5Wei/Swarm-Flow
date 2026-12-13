"""Analytic fixtures only, never UE evidence or a real-mode collector."""
import math
from atomic_pilot import PilotAudit
from site_landmark import BOUNDS_SCHEMA


def add_body(target):
    ref=target['hit_record']; x,y,z=ref['impact_world_ned_m']
    target['instance_bounds']={'schema':BOUNDS_SCHEMA, 'component_path':ref['component_path'],'hit_item':ref['hit_item'],
        'min_world_ned_m':[x-1,y,z-1.], 'max_world_ned_m':[x+1,y+2,z+1.]}


def replay(plan, transform=lambda phase,t,name,p:p, stop=True):
    audit=PilotAudit(plan); names=plan['atomic_contract']['slot_order']; start=dict(zip(names,audit.first)); dt=.04
    stamp=1_000_000_000; prev=start
    for phase,row in enumerate(plan['phases']):
        goals=row['targets']; count=math.ceil(math.dist(start[names[0]],goals[names[0]])/.1)
        for i in range(count+16):
            t=min(i/count,1.); pts={n:transform(phase,t,n,[a+(b-a)*t for a,b in zip(start[n],goals[n])]) for n in names}
            v={n:math.dist(pts[n],prev[n])/dt for n in names}
            if not stop and t==1: v=dict.fromkeys(names,1.)
            audit.observe(stamp,pts,v,phase,dict.fromkeys(names,stamp)); stamp+=40_000_000;prev=pts
        start=goals
    return audit.report()
