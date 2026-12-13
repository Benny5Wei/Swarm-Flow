#!/usr/bin/env python3
"""Read-only comparison of frozen site Type 02 probes; never turns a preflight into a flight."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'service'))
from site_landmark_live import assess_views, check_probe, check_swept_legs, replay_views
from site_view_depth import POLICY_ID

def read(path):
    return json.loads(path.read_text())

def compare(batch, root=ROOT):
    if not re.fullmatch(r'BATCH_[0-9a-f]{16}',batch): raise ValueError('invalid batch id')
    b=root/'system/console/batches'/batch
    manifest=read(b/'manifest.json'); cases=manifest['items']; state=read(b/'state.json'); reg=read(b.with_suffix('.json'))
    if (reg['id']!=batch or reg['manifest']!=manifest or state['batch_id']!=manifest['batch_id']
            or len(cases)!=len(state['items'])):raise ValueError('batch mismatch')
    rows=[]
    for spec,it in zip(cases,state['items']):
        if spec['collection_type']!='type2': continue
        eid=it.get('episode_id')
        if not eid or not re.fullmatch(r'UI_[0-9a-f]{16}',eid):raise ValueError('missing episode')
        ep=root/'staging'/eid
        q=read(ep/'quality_report.json'); plan=read(ep/'config/execution-plan.json')
        if (it['case_id']!=spec['case_id'] or q!=it.get('quality') or
                spec['case_id']!=plan['request']['atomic_spec']['case_id']):raise ValueError('unbound evidence')
        cfg=ep/'config'; c=plan['atomic_contract']['site_landmark']
        row={'case':spec['case_id'],'episode':eid,'task':spec['task_id'],
             'original_qa_pass':q['pass'],'trajectory_samples':q['site_type2']['trajectory']['samples']}
        views=cfg/'site-type2-initial-views.json'
        if not views.is_file():
            route=read(cfg/'site-paused-corridor-sweeps.json')
            check_probe(route['observations'],route['request'],c)
            blocked=check_swept_legs(route['request']['vehicles'],route['observations']['vehicles'],
                                     route['paused_starts_world_ned_m'],plan['phases'])
            if not blocked or route['case_id']!=spec['case_id'] or route['status']!='geometry_blocked':
                raise ValueError('missing or inconsistent route evidence')
            row['replayed_status']='route_blocked'
        else:
            v=read(views);cams=v['cameras']; obs=v['observations']
            if v['case_id']!=spec['case_id']:raise ValueError('view mismatch')
            check_probe(obs,v['request'],c)
            archived=replay_views(c,v,cfg)
            if archived!=v['views']:raise ValueError('archived views could not be reproduced: '+eid)
            review=archived if 'visibility_policy' in v else assess_views(c,cams,obs['vehicles'])
            row['replayed_status']=('visible' if any(r['pass'] for r in review.values()) else
                                    'not_visible' if all(r['status']=='not_visible' for r in review.values()) else 'inconclusive')
            row['cameras']=len(cams); row['disputed_points']=sum(len(r['disputed_indices']) for r in review.values())
            row['has_render_depth']=bool(v.get('render_depth'))
        rows.append(row)
    return {'batch':batch,'policy':POLICY_ID,'counts':dict(Counter(r['replayed_status'] for r in rows)), 'items':rows}

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('batch')
    print(json.dumps(compare(cli.parse_args().batch),ensure_ascii=False,indent=2))
