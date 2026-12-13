"""Bounded, explicit ZIP exports of human-approved samples; never raw frames.

Temporary ZIPs expire after one hour and do not modify source samples. Preparation
runs on one background worker, independent of the flight/evaluation schedulers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile

from evaluation import EvaluationConflict
import episode_release as release
from runtime import utc

EXPORT_ID = re.compile(r'EXPORT_[0-9a-f]{16}\Z')
MAX_BYTES = 4 * 1024**3
RESERVE_BYTES = 10 * 1024**3
TTL = 3600


class ArchiveExports:
    def __init__(self, app):
        self.app = app
        self.root = app.root/'system/console/exports'
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = threading.RLock()
        self.records = {}
        self.job = None
        self.cancel = threading.Event()
        self.cleanup()

    def cleanup(self):
        with self.lock:
            cutoff = time.time()-TTL
            for path in self.root.iterdir():
                if (path.suffix in ('.zip', '.partial') and EXPORT_ID.fullmatch(path.stem)
                        and not path.is_symlink() and path.stat().st_mtime < cutoff):
                    record = self.records.get(path.stem)
                    if not record or record['status'] not in ('preparing', 'running'):
                        path.unlink(missing_ok=True)
            self.records = {k: v for k, v in self.records.items()
                            if v['expires_epoch'] > time.time() or v['status'] in ('preparing', 'running')}

    def status(self, ident, actor):
        with self.lock:
            if not EXPORT_ID.fullmatch(ident):
                raise KeyError('找不到导出任务')
            record = self.records.get(ident)
            if not record or record['expires_epoch'] <= time.time():
                raise KeyError('导出不存在或已过期，请重新生成')
            if record['owner'] != actor['username'] and actor['role'] != 'admin':
                raise PermissionError('只能查看本人准备的导出文件')
            return copy.deepcopy({k: v for k, v in record.items() if k != 'expires_epoch'})

    def download(self, ident, actor):
        record = self.status(ident, actor)
        if record['status'] != 'ready':
            raise EvaluationConflict('导出尚未成功完成')
        path = self.root/(ident+'.zip')
        if path.is_symlink() or not path.is_file():
            raise KeyError('导出文件已过期或不存在')
        return path

    def create(self, raw, actor):
        ids, videos = raw.get('ids'), raw.get('include_video', True)
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 10 or
                not all(isinstance(i, str) for i in ids) or len(ids) != len(set(ids))):
            raise ValueError('ZIP 导出需显式选择 1–10 个不同的已归档样本')
        if type(videos) is not bool:
            raise ValueError('include_video 必须是布尔值')
        with self.lock:
            self.cleanup()
            if self.job and self.job.is_alive():
                raise EvaluationConflict('已有 ZIP 正在准备，请等待后再导出')
            if self.app.health()['any_busy']:
                raise EvaluationConflict('任务运行期间不准备大型 ZIP；元数据与单文件下载不受此限制')
            files, legacy, size = [], [], 0
            for ident in ids:
                with self.app.store.lock:
                    directory, manifest = self.app.store.get(ident)
                    if (manifest['status'] != 'saved' or directory.is_symlink() or
                            not directory.resolve().is_relative_to((self.app.root/'runs').resolve())):
                        raise ValueError('ZIP 仅打包人工 Pass 后的正式归档；待复核样本请使用单文件证据下载')
                release.check_tree(directory)
                compact = manifest.get('release_format') == release.FORMAT
                entries = []
                if compact:
                    entries.append((directory/'episode.json', 'episode.json'))
                else:
                    legacy.append((directory, manifest))
                for n in release.channels(manifest):
                    rel = f'video/{n}.mp4'
                    source = directory/rel if compact else directory/'video'/n/'video.mp4'
                    if videos:
                        entries.append((source, rel))
                for source, rel in entries:
                    stat = source.stat()
                    size += stat.st_size
                    files.append((source, f'samples/{ident}/{rel}', stat.st_size, stat.st_mtime_ns))
                    if size > MAX_BYTES or len(files) > 20000:
                        raise ValueError('单个 ZIP 最多 4 GiB / 20000 个证据文件；请减少样本或取消视频打包')
            if shutil.disk_usage(self.root).free < size+RESERVE_BYTES:
                raise EvaluationConflict('临时空间不足，打包后必须至少保留 10 GiB')
            ident = 'EXPORT_'+uuid.uuid4().hex[:16]
            record = {'id': ident, 'owner': actor['username'], 'status': 'preparing', 'created_at': utc(),
                      'expires_epoch': time.time()+TTL, 'expires_in_s': TTL, 'sample_ids': ids,
                      'include_video': videos, 'file_count': len(files)+len(legacy), 'total_bytes': size,
                      'completed_bytes': 0, 'completed_files': 0, 'error': None}
            self.records[ident] = record
            self.cancel.clear()
            self.job = threading.Thread(target=self._work, args=(ident, files, legacy, actor),
                                        name='console-archive-export', daemon=True)
            self.job.start()
            self.app.portal.audit(actor, 'dataset.export.prepare', ident, {'sample_ids': ids, 'include_video': videos})
            return self.status(ident, actor)

    def _work(self, ident, files, legacy, actor):
        partial, destination = self.root/(ident+'.partial'), self.root/(ident+'.zip')
        temporary = None
        try:
            with self.lock:
                self.records[ident]['status'] = 'running'
            if legacy:
                temporary = tempfile.TemporaryDirectory(dir=self.root, prefix='.convert-')
                for directory, manifest in legacy:
                    if self.cancel.is_set():
                        raise RuntimeError('导出已取消')
                    sample = manifest['id']
                    path = Path(temporary.name)/(sample+'.json')
                    release.write_episode_json(release.build_episode(directory, manifest), path)
                    stat = path.stat()
                    files.append((path, f'samples/{sample}/episode.json', stat.st_size, stat.st_mtime_ns))
                    with self.lock:
                        self.records[ident]['total_bytes'] += stat.st_size
                        size = self.records[ident]['total_bytes']
                    if size > MAX_BYTES or shutil.disk_usage(self.root).free < size + RESERVE_BYTES:
                        raise ValueError('发布包超出容量或可用空间不足')
            checksums = []
            fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'wb') as output, zipfile.ZipFile(output, 'w', allowZip64=True) as archive:
                for source, name, expected_size, expected_mtime in files:
                    if self.cancel.is_set():
                        raise RuntimeError('服务停止，导出中断；源样本未修改')
                    digest, written = hashlib.sha256(), 0
                    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
                    with os.fdopen(fd, 'rb') as data:
                        before = os.fstat(data.fileno())
                        if (before.st_size, before.st_mtime_ns) != (expected_size, expected_mtime):
                            raise RuntimeError('源证据在打包前发生变化，请重新检查')
                        info = zipfile.ZipInfo(name)
                        info.compress_type = zipfile.ZIP_STORED if source.suffix == '.mp4' else zipfile.ZIP_DEFLATED
                        with archive.open(info, 'w', force_zip64=True) as target:
                            while True:
                                if self.cancel.is_set():
                                    raise RuntimeError('服务停止，导出中断；源样本未修改')
                                chunk = data.read(1024*1024)
                                if not chunk:
                                    break
                                written += len(chunk)
                                if written > expected_size:
                                    raise RuntimeError('源证据在打包中增长，拒绝不一致归档')
                                target.write(chunk)
                                digest.update(chunk)
                                with self.lock:
                                    self.records[ident]['completed_bytes'] += len(chunk)
                        after = os.fstat(data.fileno())
                        if written != expected_size or after.st_mtime_ns != expected_mtime:
                            raise RuntimeError('源证据在打包中发生变化，拒绝不一致归档')
                    checksums.append({'path': name, 'bytes': written, 'sha256': digest.hexdigest()})
                    with self.lock:
                        self.records[ident]['completed_files'] += 1
                archive.writestr('FILES.sha256.json', json.dumps(checksums, ensure_ascii=False, indent=2))
                record = self.status(ident, actor)
                archive.writestr('EXPORT.json', json.dumps({**release.select(record, 'sample_ids', 'include_video'),
                    'status': 'ready', 'finished_at': utc(),
                    'schema_version': release.FORMAT, 'scope': 'human_approved_episodes',
                    'checksums': 'FILES.sha256.json',
                    'checksum_scope': 'all sample files; excludes the two ZIP index files'}, ensure_ascii=False, indent=2))
            os.replace(partial, destination)
            with self.lock:
                self.records[ident].update(status='ready', finished_at=utc(), archive_bytes=destination.stat().st_size,
                                          download_url=f'/api/console/exports/{ident}/download')
            self.app.portal.audit(actor, 'dataset.export.ready', ident)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            with self.lock:
                self.records[ident].update(status='failed', error=str(exc), finished_at=utc())
            self.app.portal.audit(actor, 'dataset.export.failed', ident, {'error': str(exc)})
        finally:
            if temporary is not None:
                temporary.cleanup()
