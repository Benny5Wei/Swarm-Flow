"""Rebuildable catalog of human-approved, immutable console releases (Linux)."""
import fcntl
import json
import os
from pathlib import Path
import re
import uuid

import episode_release as release


FILENAME = 'episodes.jsonl'
VERSION = 'multidrone-episode-index-v1'
ID = re.compile(r'UI_[0-9a-f]{16}')
DAY = re.compile(r'\d{4}-\d{2}-\d{2}')


def load(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def catalog_row(root, directory):
    """Only index a public directory with matching QA and human Pass evidence."""
    compact = (directory/'episode.json').is_file()
    evidence = (root/'system/console/approval-evidence'/directory.parent.name/directory.name
                if compact else directory)
    for path in (evidence/'manifest.json', evidence/'review.json', directory/'episode.json'):
        if path.resolve() != path:
            raise ValueError(f'symbolic link in {path}')
    manifest = load(evidence/'manifest.json')
    review = load(evidence/'review.json')
    # Like Store._load_approval: public rename is the commit, not the later manifest update.
    if (manifest['id'] != directory.name or manifest['status'] not in ('pending_review', 'saved') or
            (manifest.get('quality') or {}).get('pass') is not True or review.get('decision') != 'pass'):
        raise ValueError('missing or inconsistent approval evidence')
    if compact and (directory/'manifest.json').exists():
        raise ValueError('ambiguous archive layout')
    episode = load(directory/'episode.json') if compact else release.build_episode(directory, manifest)
    if (episode['schema_version'] != release.FORMAT or episode['episode_id'] != directory.name or
            episode['result']['qa_pass'] is not True or episode['result']['human_review'] != 'pass'):
        raise ValueError('release identity, version or decision mismatch')
    task, streams = episode['task'], episode['frames']['streams']
    tracks = episode['states']['by_agent']
    names = release.channels(manifest)
    if (set(streams) != set(names) or set(tracks) != set(names[:-1]) or
            any(not track for track in tracks.values()) or task['drone_count'] != len(tracks)):
        raise ValueError('inconsistent fleet or empty state track')
    for n in names:
        if streams[n]['role'] != ('review' if n == 'overview' else 'fpv'):
            raise ValueError(f'{n}: unexpected stream role')
        if compact:
            video = directory/'video'/f'{n}.mp4'
            if streams[n]['path'] != f'video/{n}.mp4' or video.resolve() != video or not video.is_file():
                raise ValueError(f'{n}: missing or unexpected video')
    first = max(t[0][0] for t in tracks.values())  # states.columns[0] in release v1 is t_ns
    last = min(t[-1][0] for t in tracks.values())
    if last < first or episode['states']['columns'][0] != 't_ns':
        raise ValueError('invalid common state time span')
    return {'index_schema': VERSION, 'episode_id': directory.name,
            'episode_dir': directory.relative_to(root).as_posix(),
            'layout': 'episode-v1' if compact else 'legacy-manifest',
            'scene_id': task['scene_id'], 'task_id': task.get('task_id'),
            'template_id': task.get('template_id'), 'agent_count': len(tracks),
            'joint_state_span_ns': last-first,
            'fpv_frames_per_agent': {n: len(streams[n]['t_ns']) for n in names[:-1]},
            'has_recorded_rgb_schedule': episode['frames']['samples'] is not None,
            'command_ticks_with_velocity': sum(bool(a['velocity_ned_mps']) for a in episode['actions']),
            'scenario_family_id': task.get('scenario_family_id'), 'split': task.get('split') or 'unassigned'}


def _directories(runs):
    for day in sorted(runs.iterdir()):
        if DAY.fullmatch(day.name):
            if day.is_symlink() or not day.is_dir():
                raise ValueError(f'invalid date directory: {day.name}')
            for sample in sorted(day.iterdir()):
                if ID.fullmatch(sample.name):
                    if sample.is_symlink() or not sample.is_dir():
                        raise ValueError(f'invalid sample directory: {sample.name}')
                    yield sample


def _cache(data):
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        ident = row['episode_id']
        if row['index_schema'] != VERSION or not ID.fullmatch(ident) or ident in rows:
            raise ValueError('invalid existing index; run rebuild_episode_index.py')
        rows[ident] = row
    return rows


def refresh(root, *, full=False, check_only=False, wait=True):
    """Serialize scan + replace with other writers. Never modify an episode or its evidence."""
    root = Path(root).resolve(strict=True)
    runs, index = root/'runs', root/FILENAME
    # The stable runs directory inode is the lock, not the atomically replaced JSONL inode.
    fd = os.open(runs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        if index.is_symlink():
            raise ValueError('index may not be a symbolic link')
        try:
            previous = index.read_bytes()
        except FileNotFoundError:
            previous = None
        cache = {} if full or check_only else _cache(previous or b'')
        seen, lines = set(), []
        for directory in _directories(runs):
            ident = directory.name
            if ident in seen:
                raise ValueError(f'duplicate archive ID: {ident}')
            seen.add(ident)
            row = cache.get(ident)
            # Published directories are immutable. Reopen only new/moved samples on Pass or restart.
            if row is None or row['episode_dir'] != directory.relative_to(root).as_posix():
                try:
                    row = catalog_row(root, directory)
                except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                    raise ValueError(f'{directory.relative_to(root)}: {exc}') from exc
            lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
        data = ''.join(lines).encode('utf-8')
        changed = data != previous
        if changed and not check_only:
            tmp = root/f'.episodes-{uuid.uuid4().hex}.tmp'
            # Exclusive creation honors the same umask as a new public episode.json.
            with tmp.open('xb') as stream:
                try:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(tmp, index)
                    release.sync_directory(root)
                finally:
                    tmp.unlink(missing_ok=True)
        return len(seen), changed
    finally:
        os.close(fd)
