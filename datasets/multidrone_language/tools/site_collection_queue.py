"""Run already saved CitySample sites serially through the local console."""
import argparse
import json
import re
import time
from pathlib import Path

from type2_recovery_queue import DATA, api, check, now, sha, write


def endpoint(ident):
    if re.fullmatch(r'SITE_[0-9a-f]{16}', ident):
        return f'/api/sites/{ident}'
    check(re.fullmatch(r'BATCH_[0-9a-f]{16}', ident), '无效的点位或批次 ID')
    return f'/api/console/batches/{ident}/remaining'


def preview(ident):
    result = api(endpoint(ident))
    check(result['batch_id'] is None, f'{ident} 已有执行批次')
    return result['plan']


def prepare(folder, total_per_site, ids):
    groups = []
    seen = set()
    for ident in ids:
        p = preview(ident)
        ref = p['site_ref']
        check(ref['id'] not in seen, '不能重复排入同一地标点位')
        seen.add(ref['id'])
        count = len(p['specs'])
        attempted = 0
        remaining_hash = None
        if ident.startswith('BATCH_'):
            parent = api(f'/api/console/batches/{ident}')['summary']
            attempted = parent['submitted']
            check(p['parent_batch_id'] == ident and parent['status'] == 'interrupted'
                  and parent['total'] == total_per_site == attempted + count, '原暂停清单与本次预算不一致')
            remaining_hash = p['preview_sha256']
        else:
            check(ref['id'] == ident and p['limit'] == total_per_site == count, '保存的点位预算与本次预算不一致')
        check(count > 0, f'{ident} 没有待派发任务')
        groups.append(dict(source=ident, site_ref=ref, name=p['site_inputs']['target'].get('name_en'),
                           total=total_per_site, already_attempted=attempted, to_submit=count,
                           remaining_preview_sha256=remaining_hash))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/'list.json'
    write(path, {'created_at': now(), 'collector_version': 74, 'groups': groups})
    print(sha(path), [(g['name'], g['total'], g['to_submit']) for g in groups], flush=True)


def wait_batch(ident, cases, group, out, status):
    file = DATA/'system/console/batches'/ident/'summary.json'
    deadline = time.monotonic() + 4 * 3600 + 120
    while time.monotonic() < deadline:
        if file.is_file():
            summary = json.loads(file.read_text())
            check(summary['mode'] == 'real' and [r['case_id'] for r in summary['items']] == cases,
                  '批次顺序与授权预览不一致')
            group.update(status=summary['status'], submitted=summary['submitted'],
                         completed=summary['completed_items'], qa_pass=summary['auto_qa_pass_pending_review'],
                         qa_fail=summary['auto_qa_failed'])
            write(out, status)
            if summary['status'] == 'completed_pending_review':
                check(summary['submitted'] == summary['completed_items'] == len(cases) and not summary['stop_reason'],
                      f'{ident} 结束记录不完整')
                if api('/api/health')['any_busy'] is False:
                    return
            if summary['status'] in ('halted', 'interrupted'):
                raise RuntimeError(f'{ident}: {summary.get("stop_reason") or summary["status"]}')
        time.sleep(6)
    raise RuntimeError(f'{ident} 超出等待时间，请核查已有批次')


def run(folder, expected):
    plan_file = folder/'list.json'
    check(sha(plan_file) == expected, '队列清单已变化')
    plan = json.loads(plan_file.read_text())
    status = dict(status='running', started_at=now(), groups=[dict(g,status='queued') for g in plan['groups']])
    out = folder/'status.json'
    with out.open('x') as f:
        json.dump(status, f, ensure_ascii=False)  # A process restart cannot replay an ambiguous POST.
    dispatched = set()
    try:
        for group in status['groups']:
            health = api('/api/health')
            check(health['data_root'] == str(DATA) and health['collector_version'] == plan['collector_version']
                  and health['any_busy'] is False and health['selection_backend_restart_required'] is False
                  and health['selection_queue']['running'] is False, '采集服务被占用或版本变化')
            source = group['source']
            p = preview(source)
            cases = [s['case_id'] for s in p['specs']]
            check(len(cases) == len(set(cases)) == group['to_submit'] and p['site_ref'] == group['site_ref']
                  and dispatched.isdisjoint(cases), '选点、待提交数量或任务去重结果变化')
            body = dict(site_ref=p['site_ref'], preview_sha256=p['preview_sha256'], safety_confirmed=True)
            path = endpoint(source)
            if source.startswith('BATCH_'):
                check(body['preview_sha256'] == group['remaining_preview_sha256'], '原暂停清单已变化')
                body['limit'] = None
            else:
                check(p['limit'] == group['total'], '已保存点位的采集上限变化')
                path += '/start'
            group.update(status='submission_intent', case_ids=cases, preview_sha256=p['preview_sha256'])
            write(out,status)
            reply = api(path,body)
            ident = reply['id']
            check(re.fullmatch(r'BATCH_[0-9a-f]{16}', ident) and not reply.get('already_exists'), '批次启动回执异常')
            group.update(status='submitted', batch_id=ident)
            dispatched.update(cases)
            write(out,status)
            print(now(), group['name'], ident, len(cases), flush=True)
            wait_batch(ident, cases, group, out, status)
        status['status'] = 'completed'
    except Exception as exc:
        status.update(status='needs_operator',error=str(exc))
        raise
    finally:
        status['updated_at'] = now()
        write(out,status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    make = sub.add_parser('prepare')
    make.add_argument('folder', type=Path)
    make.add_argument('total_per_site', type=int)
    make.add_argument('ids', nargs='+')
    start = sub.add_parser('run')
    start.add_argument('folder', type=Path)
    start.add_argument('sha256')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.folder, args.total_per_site, args.ids)
    else:
        run(args.folder, args.sha256)
