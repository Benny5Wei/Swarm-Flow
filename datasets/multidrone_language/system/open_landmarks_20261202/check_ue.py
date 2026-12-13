"""Check the streamed game, not editor bounds. Read-only, no drones flown."""
import json,math,traceback
from pathlib import Path
import unreal as u
d=Path(__file__).resolve().parent
out=[]
try:
    w=u.find_object(None,'/Game/Map/Big_City_LVL.Big_City_LVL')
    actors=u.GameplayStatics.get_all_actors_of_class(w,u.StaticMeshActor)
    rows=[json.loads((d/'probe-request.json').read_text())]
    def trace(start,end,complex):
        h=u.SystemLibrary.line_trace_single(w,u.Vector(*start),u.Vector(*end),u.TraceTypeQuery.ECC_VISIBILITY,complex,[],u.DrawDebugTrace.NONE,False)
        return h.to_dict() if h else None
    def vec(v):return [round(a,2) for a in (v.x,v.y,v.z)]
    for r in rows:
        a,=[v for v in actors if v.get_actor_label()==r['label']]
        p,e=a.get_actor_bounds(False);x,y=r['xy'];start=r['view']
        top=p.z+e.z;bottom=p.z-e.z;info=dict(id=r['id'],bounds=[vec(p),vec(e)],hits=[])
        def check(aim):
            hits=[trace(start,aim,k) for k in [False,True]]
            return all(h and h['hit_actor']==a for h in hits)
        # Prefer the original approach if genuinely open; otherwise search around
        # the actual instance. No alternative is accepted without ground & LOS.
        source=start[:]; angle=math.atan2(source[1]-y,source[0]-x)
        radius=math.hypot(source[1]-y,source[0]-x)
        best=None
        for shift in (0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8):
            th=angle+shift*math.pi/8
            xx,yy=round(x+radius*math.cos(th)),round(y+radius*math.sin(th))
            support=trace([xx,yy,3000],[xx,yy,-200],True)
            if not support or abs(support['impact_point'].z-r['ground'])>42:continue
            start=[xx,yy,round(support['impact_point'].z+370)]
            opt=[[x,y,round(bottom+2*e.z*f)] for f in [.87,.92,.82,.77,.70,.60]]
            matched=[t for t in opt if check(t)]
            if not matched:continue
            nr=0
            for i in range(8):
                th2=i*math.pi/4
                end=[xx+600*math.cos(th2),yy+600*math.sin(th2),start[2]]
                for comp in (False,True):
                    if u.SystemLibrary.sphere_trace_single(w,u.Vector(*start),u.Vector(*end),100.,u.TraceTypeQuery.ECC_VISIBILITY,comp,[],u.DrawDebugTrace.NONE,False):nr+=1
            score=(nr,abs(shift),-len(matched))
            if best is None or score<best[0]:best=(score,start[:],matched)
            if nr==0 and shift==0:break
        assert best, r['id']+' has no valid view'
        _,start,options=best
        info['view']=start
        for aim in options:
            if check(aim):info['hits'].append(aim)
        # Sample a 1m radius probe in 8 horizontal directions out to 6m around
        # the viewing position. This is not a substitute for per-formation preflight.
        hits=[]
        for i in range(8):
            t=i*math.pi/4
            end=[start[0]+600*math.cos(t),start[1]+600*math.sin(t),start[2]]
            for complex in (False,True):
                h=u.SystemLibrary.sphere_trace_single(w,u.Vector(*start),u.Vector(*end),100.,u.TraceTypeQuery.ECC_VISIBILITY,complex,[],u.DrawDebugTrace.NONE,False)
                if h:hits.append([i,complex,round(h.to_dict()['distance']/100,2)])
        info['clearance_obstructions']=hits
        for name,(xx,yy) in [('observer',start[:2]),('base',r['xy'])]:
            h=u.SystemLibrary.line_trace_single(w,u.Vector(xx,yy,1300),u.Vector(xx,yy,-200),u.TraceTypeQuery.ECC_VISIBILITY,True,[a],u.DrawDebugTrace.NONE,False)
            info[name+'_support']=vec(h.to_dict()['impact_point']) if h else None
        out.append(info)
    assert len(out)==1
except Exception:out.append(dict(error=traceback.format_exc()))
(d/('test-'+rows[0]['nonce']+'.json')).write_text(json.dumps(out,indent=2))
