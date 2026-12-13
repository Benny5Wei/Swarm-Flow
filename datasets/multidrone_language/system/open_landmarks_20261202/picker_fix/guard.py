"""Fail if the XY footprint of any survey prop reaches a registered spawn sightline.

A conservative broad-phase check; the server's real UE identity checks remain mandatory.
"""
import json,sys
from pathlib import Path
d=Path(__file__).resolve().parent.parent
def read(p):return json.loads(p.read_text())
def overlaps(p,q,b,e):
    lo,hi=0.,1.
    for start,stop,mid,r in zip(p,q,b,e):
        a,z=mid-r-25,mid+r+25  # 25 cm guard margin
        dv=stop-start
        if not dv:
            if not a<=start<=z:return False
        else:
            t1,t2=sorted(((a-start)/dv,(z-start)/dv))
            lo,hi=max(lo,t1),min(hi,t2)
            if lo>hi:return False
    return True
def run(path):
    checked=read(path);assert len(checked)==len({r['id'] for r in read(d/'points.json')})==3
    data=d.parents[1]
    ids=read(data/'config/environments/citysample_junction_targets_v1.json')['target_ids']
    orig=read(d.parent/'junction_targets_20261105/target-traces-v2.json')['origin_ue_cm']
    cat={r['landmark_id']:r for r in read(data/'config/landmarks/citysample.json')['landmarks']}
    xy=lambda p:[o+100*v for o,v in zip(orig[:2],p[:2])]
    for ident in ids:
        reg=cat[ident]['teacher_metadata']['native_surface_registration']
        for item in checked:
            b,e=item['bounds']
            if overlaps(xy(reg['trace_start_world_ned_m']),xy(reg['impact_world_ned_m']),b[:2],e[:2]):
                raise ValueError(f"{item['id']} overlaps {ident}")
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else d/'checked.json')
