"""Read-only, versioned recheck of a completed E03 height supplement. JSON to stdout only."""
import argparse
import csv
import itertools
import json
import math
import re
from pathlib import Path

import auto_collect as ac
from episode_release import channels, check, read_frames, site_landmark_reference
from site_landmark_audit import E03_HEIGHT_PATH_POLICY, LandmarkAudit


def replay(path, plan, window, sampling):
    names = plan['atomic_contract']['slot_order']
    first = [[r[k] for k in ('x', 'y', 'z')] for r in plan['request']['spawn_positions_ned_m']]
    old = LandmarkAudit(plan, first, legacy_height_path=True)
    new = LandmarkAudit(plan, first)
    check(new.height_path, 'Not a height-adjusted E03')
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        while rows := list(itertools.islice(reader, len(names))):
            check([r['drone_id'] for r in rows] == names and len({r['phase'] for r in rows}) == 1,
                  'Incomplete, repeated or out-of-order fleet sample')
            stamps = {r['drone_id']: int(r['simulation_timestamp_ns']) for r in rows}
            stamp = stamps[names[0]]  # Runtime uses the first vehicle as the fleet clock.
            if not old.samples:
                check(stamp == window['atomic_start_timestamp_ns'] == sampling['origin_timestamp_ns'], 'Wrong first tick')
            pts = {r['drone_id']: [float(r[k]) for k in ('x_ned_m','y_ned_m','z_ned_m')] for r in rows}
            speeds = {r['drone_id']: math.sqrt(sum(v*v for v in (float(r[k]) for k in ('vx_mps','vy_mps','vz_mps')))) for r in rows}
            for audit in (old,new): audit.observe(stamp, pts, speeds, int(rows[0]['phase']), stamps)
    check(window['completed'] is window['execution_passed'] is True and old.samples >= 2 and old.samples == sampling['control_samples'] and
          old.last == window['atomic_end_timestamp_ns'] == sampling['end_timestamp_ns'], 'Truncated atomic window')
    return old.report(), new.report()


def recheck(root, batch_id):
    check(re.fullmatch(r'BATCH_[0-9a-f]{16}', batch_id), 'Invalid managed batch ID')
    folder = root/'system/console/batches'/batch_id
    load = ac.load_json
    manifest, state, summary = (load(folder/f'{k}.json') for k in ('manifest','state','summary'))
    register = load(folder.with_suffix('.json')); grant = state['safety_review']
    check(state['mode']=='real' and not state['stop_reason'] and state['status']==summary['status']=='completed_pending_review' and
          register['id']==grant['id']==batch_id and grant['scope']==ac.E03_HEIGHT and grant==register['last_simulation_authorization'] and
          register['manifest']==manifest and state['manifest_sha256']==ac.digest(manifest) and
          state['batch_id']==summary['batch_id']==manifest['batch_id'], 'Incomplete or inconsistent managed batch')
    ac.validate_site_grant(grant, manifest)
    rows = state['items']; items=manifest['items']; ids=[r['episode_id'] for r in rows]
    check(len(set(ids))==len(items)==len(rows)==len(summary['items'])==summary['completed_items']==summary['submitted'], 'Missing or duplicate items')
    results=[]
    for item, row, end in zip(items,rows,summary['items']):
        eid=row['episode_id']; check(re.fullmatch(r'UI_[0-9a-f]{16}',eid), 'Invalid episode ID'); ep=root/'staging'/eid
        plan=load(ep/'config/resolved-execution-plan.json'); req=plan['request']; spec=req['atomic_spec']; mf=load(ep/'manifest.json')
        q=load(ep/'quality_report.json'); window=load(ep/'config/atomic-window.json'); prov=mf['provenance']; gate=plan.get('live_route_gate')
        check(row['post_attempted'] is True and not row.get('stop_requested') and row['status']==end['status'] and
              mf['id']==end['episode_id']==eid and row['server_status']==mf['status']=='pending_review' and
              str(ep)==end['episode_directory']==row['episode_directory'] and prov['kind']=='site_auto' and prov['id']==batch_id and
              prov['site_ref']==grant['site_ref']==spec['site_ref'] and gate==prov['live_route_gate']==ac.SITE_GATE and
              ac.digest({k:v for k,v in plan.items() if k!='live_route_gate'})==prov['compiled_plan_sha256']==item['compiled_plan_sha256'] and
              req==row['request']==mf['request'] and spec==item['request']['atomic_spec'] and spec['case_id']==row['case_id']==end['case_id']==item['case_id'] and
              row['quality']==mf['quality']==q and q['site_type2']['case_id']==spec['case_id'], 'Evidence does not belong to the frozen item')
        check(row['status']=='auto_qa_failed' and ac.checked_qa_failure(mf,req)[0], 'Expected an archived, conclusive negative')
        trajectory=ep/'trajectory/all_drones.csv'; old,new=replay(trajectory,plan,window,q['rgb_sampling'])
        check(old==q['site_type2']['trajectory']==load(ep/'config/pilot-task-report.json'), 'Legacy replay did not reproduce original QA')
        # Hypothetical QA in memory only. Carry over every non-trajectory gate and never approve or re-publish.
        checks={**q['checks'],'pilot_task_semantics_verified':new['pass'],'site_landmark_task_verified':new['pass']}
        result={**q,'checks':checks,'pass':not q['error'] and all(v is True for v in checks.values()),
                'site_type2':{**q['site_type2'],'trajectory':new}}
        passed,why=ac.checked_quality({**mf,'quality':result},req)
        if passed:
            site_landmark_reference(ep,req,plan,result,new)
            check(load(ep/'config/terminal-report.json')['pass'] is True,'Missing verified terminal hold')
            read_frames(ep,mf,channels(mf),window['atomic_start_timestamp_ns'])
        results.append({'case_id':spec['case_id'],'episode_id':eid,'template':spec['template_id'],'formation':spec['formation'],
                        'drone_count':spec['drone_count'],'original_auto_qa':row['status'],'recheck_pass':passed,'reason':why,
                        'trajectory_report':new,'source_sha256':{p.relative_to(ep).as_posix():ac.file_sha(p) for p in
                        (trajectory,ep/'config/resolved-execution-plan.json',ep/'quality_report.json',ep/'config/atomic-window.json')}})
    return {'policy':E03_HEIGHT_PATH_POLICY,'scope':'offline_recheck_only_not_approval_or_release','batch_id':batch_id,'site_ref':grant['site_ref'],
            'manifest_sha256':state['manifest_sha256'],'reviewer_sources_sha256':{'replay':ac.file_sha(__file__),
            'audit':ac.file_sha(ac.DATASET/'service/site_landmark_audit.py')},'total':len(results),
            'recheck_pass':sum(r['recheck_pass'] for r in results),'items':results}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('batch_id'); p.add_argument('--data-root',type=Path,default=ac.DATASET)
    args=p.parse_args(); print(json.dumps(recheck(args.data_root.resolve(),args.batch_id),ensure_ascii=False,indent=2,allow_nan=False))
