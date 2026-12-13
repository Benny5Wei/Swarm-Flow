#!/usr/bin/env python3
"""Read-only RGB-D archive inspection; optional explicit calibration references."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'service'))
from rgbd import RGBDError, write_json
from rgbd_validation import verify_archive
from rgbd_qualification import qualify

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path,help='episode/policy/rgbd')
    p.add_argument('--references',type=Path,help='operator-owned frozen reference specification; never policy input')
    p.add_argument('--report',type=Path,help='new report path; refuses overwrite')
    args=p.parse_args()
    try:
        if args.report and args.report.exists():raise RGBDError('report already exists; keep historical evidence')
        report=verify_archive(args.archive)
        if args.references:report['qualification']=qualify(args.archive,json.loads(args.references.read_text()))
        if args.report:write_json(args.report,report)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        passed=report['integrity_pass'] and (not args.references or report['qualification']['physical_registration_verified'])
        return 0 if passed else 2
    except (RGBDError,ValueError,OSError,KeyError,TypeError) as exc:
        print(json.dumps({'pass':False,'error':str(exc),'research_ready':False},ensure_ascii=False));return 2
if __name__=='__main__':raise SystemExit(main())
