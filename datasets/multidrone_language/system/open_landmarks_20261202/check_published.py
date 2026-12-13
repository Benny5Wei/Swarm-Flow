"""Regression: picker entries match live geometry and the default sedan entry survives."""
import json
from pathlib import Path
d=Path(__file__).resolve().parent
rows=json.loads((d/'points.json').read_text()); measured=json.loads((d/'checked.json').read_text())
s=(d.parents[1]/'ue/ManualSceneSelection/Source/ManualSceneSelection/Private/ManualSceneSelection.cpp').read_text()
assert 'const FVector CarBase = FVector(-69397., -17949., 69.69244)' in s
assert len(rows)==len(measured)==3
for r in rows:
    c,=[c for c in measured if c['id']==r['id']]
    assert r['view']==c['view'] and r['aim'] in c['hits'] and not c['clearance_obstructions']
    fmt=lambda v:'{'+','.join(map(str,v))+'}'
    assert 'TEXT("'+r['title']+'"), '+fmt(r['view'])+', '+fmt(r['aim']) in s
    assert 200<r['view'][2]-c['observer_support'][2]<3000
    assert (d/(r['id']+'.jpg')).stat().st_size>15000
print('Three measured picker views match scene and plugin')
# New props must also preserve sightlines from the production picker bootstrap.
import runpy
runpy.run_path(str(d/'picker_fix/guard.py'))['run'](d/'checked.json')
