#!/usr/bin/env python3
"""Apply, inspect or remove only the four authored landmark props; never fly."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request
DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(DATA/'service'))
from landmark_environment import load_layout, apply_layout, inspect_layout, remove_layout, matches_request

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['apply','inspect','remove'])
    p.add_argument('--report', type=Path)
    args=p.parse_args()
    layout=load_layout(DATA)
    if layout is None:
        p.error('Environment configuration missing or disabled')
    health=json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=5))
    if health.get('any_busy',health.get('busy',True)):
        p.error('Collector is busy; no scene changes allowed')
    scene=health.get('scene',{})
    if scene.get('status')!='ready' or scene.get('scene_id')!=layout['scene_id']:
        p.error('The owned CitySample scene must be ready')
    settings=json.loads(Path(scene['settings']).read_text())
    vehicles=settings['Vehicles']
    request={'scene_id':scene['scene_id'],'drone_count':len(vehicles),
        'spawn_positions_ned_m':[{'vehicle_name':n,**{k:v.get(k.upper(),0) for k in ('x','y','z')}} for n,v in vehicles.items()]}
    if not matches_request(layout,request):
        p.error('Scene spawn does not match this layout; load scene-start-request.json first')
    import cosysairsim as a
    c=a.MultirotorClient(ip='127.0.0.1',port=41461,timeout_value=40)
    result={'apply':apply_layout,'inspect':inspect_layout,'remove':remove_layout}[args.action](c,layout)
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(text)
    print(text)
    if args.action=='inspect' and not result['all_match']:
        return 1
    return 0
if __name__=='__main__':
    raise SystemExit(main())
