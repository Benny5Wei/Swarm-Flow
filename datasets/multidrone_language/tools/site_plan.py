#!/usr/bin/env python3
"""Offline point-group inspection; only reads the input, writes JSON to stdout."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'service'))
import site_collection as sc

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, help='saved selection.json or SITE_*.json')
    parser.add_argument('--size-regime', choices=('standard','scale_test'), default=None)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--limit',type=int,help='只预览前 N 个可用组合')
    budget.add_argument('--all',action='store_true',help='预览全部可用组合，覆盖点位保存的次数设置')
    parser.add_argument('--summary',action='store_true',help='显示各类、动作模板与地标跳过原因；不读取历史批次')
    args = parser.parse_args()
    value = json.loads(args.snapshot.read_text())
    site = sc.validate_site(value) if value.get('schema')==sc.SCHEMA else sc.from_snapshot(value)
    opts = site.get('options',sc.options())
    limit = opts['limit'] if args.limit is None else args.limit
    plan = sc.site_plan(site, size_regime=args.size_regime or opts['size_regime'], limit=None if args.all else limit)
    if args.summary:
        plan = {**{k:plan[k] for k in ('rule_version','site_ref','preview_sha256','size_regime','limit','type_counts','flight_verified')},
                'selected_count':len(plan['specs']), 'budget_deferred':plan['budget_deferred'],
                'selected_templates':dict(Counter(s['template_id'] for s in plan['specs'])),
                'selected_type2':dict(Counter(s['template_id'].split('-')[1] for s in plan['specs'] if s['template_id'].startswith('SFAT-E'))),
                'skipped_type2':{t:dict(Counter(r['reason'] for r in plan['skipped'] if r['task_id']==t)) for t in ('E01','E02','E03')}}
    print(json.dumps(dict(plan,offline_preview=True), ensure_ascii=False, indent=2))
