"""Publish only independently measured, unobstructed static-instance views to the picker."""
import json,re
from pathlib import Path
d=Path(__file__).resolve().parent
p=d/'points.json'; rows=json.loads(p.read_text())
checks=json.loads((d/'checked.json').read_text())
plugin=d.parents[1]/'ue/ManualSceneSelection/Source/ManualSceneSelection/Private/ManualSceneSelection.cpp'
src=plugin.read_text()
assert {r['id'] for r in checks}=={r['id'] for r in rows}
for r in rows:
    c,=[v for v in checks if v['id']==r['id']]
    assert c['hits'] and not c['clearance_obstructions'] and c['observer_support'] and abs(c['base_support'][2]-r['ground'])<5
    r.setdefault('placement_facing_xy',r['view'][:2])
    r['view']=c['view'];r['aim']=c['hits'][0]
    if r['id']=='parasol':r['name']='plaza parasol'
    fmt=lambda vs:'{'+','.join(str(v) for v in vs)+'}'
    label='TEXT("'+r['title']+'")'
    pat=re.escape(label)+r', \{[-,0-9]+\}, \{[-,0-9]+\}'
    src,n=re.subn(pat,label+', '+fmt(r['view'])+', '+fmt(r['aim']),src)
    assert n==1
plugin.write_text(src);p.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
