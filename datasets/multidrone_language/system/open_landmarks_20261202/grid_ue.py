"""First visible collision from above, including roofs/canopies. In the offline game only."""
import json,traceback
from pathlib import Path
import unreal as u
d=Path(__file__).resolve().parent
try:
    w=u.find_object(None,'/Game/Map/Big_City_LVL.Big_City_LVL')
    zz=[]
    for x in range(-87000,-53999,250):
        row=[]
        for y in range(-38900,101,250):
            h=u.SystemLibrary.line_trace_single(w,u.Vector(x,y,80000),u.Vector(x,y,-700),u.TraceTypeQuery.ECC_VISIBILITY,True,[],u.DrawDebugTrace.NONE,False)
            row.append(round(h.to_dict()['impact_point'].z,1) if h else None)
        zz.append(row)
    (d/'grid.json').write_text(json.dumps(dict(x0=-87000,y0=-38900,step=250,z=zz)))
except Exception:(d/'error.txt').write_text(traceback.format_exc())
