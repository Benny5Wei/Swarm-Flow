"""Offline verifier for historical recordings. No simulator process or transport."""
import json
from pathlib import Path
import sys

from unrealzoo_task import evaluate

DATA = Path(__file__).resolve().parents[1]
sys.path.append(str(DATA / 'skills/multidrone-benchmark/scripts'))
from verify_media import verify_media


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def verify(directory):
    task = json.loads((directory / 'task.json').read_text(encoding='utf-8'))
    with (directory / 'trajectory.jsonl').open(encoding='utf-8') as stream:
        result = evaluate(task, [json.loads(line) for line in stream])
    if not result['success'] or result != json.loads((directory / 'success.json').read_text(encoding='utf-8')):
        raise ValueError(f'试飞复核未通过：{result}')
    return dict(result, **verify_media(directory, ['overview']))
