"""Freeze and serially dispatch explicitly selected, server-verified Type 02 recovery plans (localhost UE only).
prepare DIR PARENT... is read-only against the console; run DIR SHA256 sends at most one POST per site.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib import request, error

BASE='http://127.0.0.1:8765'
DATA=Path(__file__).resolve().parents[1]
SCOPE='type2_failed_or_newly_eligible_v1'
def now():return datetime.now(timezone.utc).isoformat()
def check(ok,why):
    if not ok:raise ValueError(why)
def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def api(path,body=None):
    req=request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    try:
        with request.urlopen(req,timeout=45) as response:return json.load(response)
    except error.HTTPError as ex:
        raise RuntimeError(f'HTTP {ex.code}: '+ex.read().decode()[:500]) from ex
def endpoint(parent):
    check(re.fullmatch('BATCH_[0-9a-f]{16}',parent),'invalid parent')
    return '/api/console/batches/'+parent+'/type2-recovery'
def prepare(folder,parents):
    check(0<len(parents)==len(set(parents)),'repeated or missing parents')
    groups=[]; ids=set()
    for parent in parents:
        raw=api(endpoint(parent)); p=raw['plan']
        check(raw['batch_id'] is None and p['scope']==SCOPE and p['parent_batch_id']==parent and p['specs'],'empty or existing recovery')
        links={r['case_id']:r for r in p['retry_sources']}
        rows=[]
        for s in p['specs']:
            case=s['case_id'];check(case not in ids,'duplicate across sites');ids.add(case)
            rows.append(dict(**links[case],task=s['template_id'].split('-')[1],formation=s['formation'],nodes=s['drone_count'],
                             template=s['template_id'],parameters=s['parameters']))
        groups.append(dict(parent=parent,site_ref=p['site_ref'],landmark=p['site_inputs']['target'].get('name_en'),
                           preview_sha256=p['preview_sha256'],parent_manifest_sha256=p['parent_manifest_sha256'],
                           attempt_limit=p['limit'],eligible=p['eligible'],items=rows,
                           blocked=[{k:r[k] for k in ('case_id','task_id','reason')} for r in p['skipped']]))
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'list.json',dict(scope=SCOPE,created_at=now(),groups=groups))
    with (folder/'list.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['点位','原批次','是否派发','技能','case_id','机数','队形','原样本','原因'])
        for g in groups:
            for r in g['items']:w.writerow([g['landmark'],g['parent'],'是',r['task'],r['case_id'],r['nodes'],r['formation'],r.get('episode_id',''),r['original_reason']])
            for r in g['blocked']:w.writerow([g['landmark'],g['parent'],'否',r['task_id'],r['case_id'],'','','',r['reason']])
    print(sha(folder/'list.json'),[(g['landmark'],g['eligible']) for g in groups],flush=True)


def run(folder,expected):
    path=folder/'list.json';check(sha(path)==expected,'list fingerprint mismatch')
    plan=json.loads(path.read_text());check(plan['scope']==SCOPE,'wrong queue scope')
    status={'started_at':now(),'status':'running','groups':[{'parent':g['parent'],'status':'queued','total':len(g['items'])} for g in plan['groups']]}
    out=folder/'status.json'
    with out.open('x') as f:json.dump(status,f)  # exclusive marker: even a lost POST cannot trigger automatic resend
    try:
        for i,g in enumerate(plan['groups']):
            r=status['groups'][i]; endpoint_=endpoint(g['parent']); freeze=g['preview_sha256']
            check(0<=(datetime.now(timezone.utc)-datetime.fromisoformat(plan['created_at'])).total_seconds()<8*3600,'queue authorization expired')
            live=api(endpoint_);items=[x['case_id'] for x in g['items']]
            check(live['batch_id'] is None and live['plan']['preview_sha256']==freeze and
                  live['plan']['site_ref']==g['site_ref'] and [s['case_id'] for s in live['plan']['specs']]==items,
                  'plan changed or another operator already launched it')
            health=api('/api/health')
            check(health['any_busy'] is False and health['selection_backend_restart_required'] is False and health['data_root']==str(DATA),'console busy or backend changed')
            r.update(status='submission_intent',at=now());write(out,status)
            reply=api(endpoint_,dict(safety_confirmed=True,site_ref=g['site_ref'],limit=g['attempt_limit'],preview_sha256=freeze))
            child=reply['id'];check(re.fullmatch('BATCH_[0-9a-f]{16}',child) and not reply.get('already_exists'),'unexpected receipt')
            r.update(status='submitted',child=child);write(out,status)
            print(now(),g['landmark'],child,'submitted',flush=True)
            deadline=time.monotonic()+4*3600+120
            summary_file=DATA/'system/console/batches'/child/'summary.json'
            while time.monotonic()<deadline:
                if summary_file.is_file():
                    s=json.loads(summary_file.read_text())
                    check(s['mode']=='real' and [j['case_id'] for j in s['items']]==items,'runner summary does not match list')
                    r.update(status=s['status'],submitted=s['submitted'],completed=s.get('completed_items',0),qa_pass=s['auto_qa_pass_pending_review'],qa_fail=s.get('auto_qa_failed',0))
                    write(out,status)
                    if s['status']=='completed_pending_review':
                        check(s['completed_items']==s['submitted']==len(items) and not s['stop_reason'],'incomplete terminal receipt')
                        if not api('/api/console/batches/'+child)['running']:break
                    elif s['status'] in ('halted','interrupted'):raise RuntimeError(f"{child}: {s.get('stop_reason') or s['status']}")
                time.sleep(12)
            else:raise RuntimeError('wait budget expired; inspect existing child, do not resubmit')
        status['status']='completed'
    except Exception as ex:
        status.update(status='needs_operator',error=str(ex));raise
    finally:
        status['updated_at']=now();write(out,status)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('prepare');p.add_argument('folder',type=Path);p.add_argument('parents',nargs='+')
    p=sub.add_parser('run');p.add_argument('folder',type=Path);p.add_argument('sha256')
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.folder,args.parents)
    else:run(args.folder,args.sha256)
