#!/usr/bin/env python3
"""Verify the pinned HF release and assemble projects from licensed local files."""
import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tarfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'scenes.lock.json').read_text())
DATA = ROOT / 'datasets/multidrone_language'
PROJECTS = DATA / 'system/releases/collection-v12-20261020/projects'
UNREAL = ROOT / 'Cosys-AirSim/Unreal'
PLUGIN = PROJECTS / 'Blocks/Plugins/AirSim'
FLIGHT = ROOT / 'FLIGHT_env'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(path, record):
    if not path.is_file():
        raise SystemExit(f'Missing file: {path}')
    if path.stat().st_size != record['size'] or digest(path) != record['sha256']:
        raise SystemExit(f'File differs from the locked release: {path}')


def metadata(directory, download, full):
    if download:
        command = ['hf', 'download', LOCK['repo_id'], '--repo-type', LOCK['repo_type'],
                   '--revision', LOCK['revision'], '--local-dir', directory]
        # Field add-ons and the standalone UnrealZoo ZIP have separate installers.
        patterns = ['README.md', 'configs/*', 'metadata/*']
        if full:
            patterns.extend(['snapshot/CitySample/*', 'snapshot/Blocks/*', 'snapshot/shared/*'])
        for pattern in patterns:
            command.extend(['--include', pattern])
        subprocess.run(command, check=True)
    manifest = directory / LOCK.get('manifest_path', 'manifest.json')
    if not manifest.is_file():
        raise SystemExit(f'Missing {manifest}. Run with --download or point --metadata-dir at the HF repository root.')
    if digest(manifest) != LOCK['manifest_sha256']:
        raise SystemExit(f'Manifest does not match scenes.lock.json: {manifest}')
    release = json.loads(manifest.read_text())
    files = release['files']
    for name, record in files.items():
        verify(directory / name, record)
    scenes = json.loads(manifest.with_name('scenes.json').read_text())
    for key in ('ue_version', 'maps', 'airsim_commit'):
        if scenes[key] != LOCK[key]:
            raise SystemExit(f'Scene lock mismatch: {key}')
    print(f"Verified {1 + len(files)} HF files at {LOCK['revision']}", flush=True)
    return release, scenes


def install(src, dest, record, changes=None):
    """Publish only complete, verified files. A retry validates previously written files."""
    if dest.exists():
        verify(dest, record)
        return
    if isinstance(src, Path) and not src.is_file():
        raise SystemExit(f'Missing source: {src}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        if changes and digest(src) != record['sha256']:
            tmp.write(edit_project(src, record['path'], changes))
        else:
            with (src.open('rb') if isinstance(src, Path) else nullcontext(src)) as stream:
                shutil.copyfileobj(stream, tmp, length=1024 * 1024)
        tmp.flush()
        staged = Path(tmp.name)
        if staged.stat().st_size != record['size'] or digest(staged) != record['sha256']:
            raise SystemExit(f"Source differs from the locked release: {record.get('path', dest)}")
        staged.chmod(record.get('mode', 0o644))
        try:
            os.link(staged, dest)
        except FileExistsError:
            verify(dest, record)


def edit_project(src, name, recipe):
    if digest(src) != recipe['upstream_sha256'][name]:
        raise SystemExit(f'Expected the pinned upstream project file: {src}')
    text = src.read_text(encoding='utf-8')
    if name.endswith('.uproject'):
        project = json.loads(text)
        for plugin in recipe['plugins'][name.split('/')[0]]:
            project['Plugins'].append({'Name': plugin, 'Enabled': True})
        text = json.dumps(project, indent=2) + '\n'
    for insertion in recipe['insertions']:
        if insertion['path'] == name:
            anchor = insertion['before']
            if text.count(anchor) != 1:
                raise SystemExit(f'Cannot identify insertion point in {src}')
            text = text.replace(anchor, insertion['text'] + anchor, 1)
    return text.encode('utf-8')


def link(path, target):
    if path.is_symlink() and os.readlink(path) == target:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.symlink_to(target)


def restore_flight(directory, files, flight_index):
    source = Path(flight_index).parent
    for name, record in files.items():
        path = Path(name)
        if path.is_relative_to(source):
            install(directory / path, FLIGHT / path.relative_to(source), record)
    links = json.loads((FLIGHT / 'links.json').read_text())
    for name, target in links.items():
        link(FLIGHT / name, target)
    bundles = json.loads((FLIGHT / 'bundle-manifest.json').read_text())
    for engine, executable in bundles['executables'].items():
        ready = os.access(FLIGHT / executable, os.X_OK)
        print(engine, 'ready' if ready else f'needs runtime at {FLIGHT / executable}')
    print(f'Prepared {len(links)} FLIGHT links in {FLIGHT}')


def plugin_files(verify_only):
    source = UNREAL / 'Plugins/AirSim'
    if not verify_only:
        if not (source / 'Source/AirLib/lib/libAirLib.a').is_file():
            raise SystemExit('Run build-airsim.sh before restoring the UE projects.')
        PLUGIN.mkdir(parents=True, exist_ok=True)
        subprocess.run(['rsync', '-a', '--exclude=/Content/', '--exclude=/Binaries/',
                        '--exclude=/Intermediate/', str(source) + '/', PLUGIN], check=True)
    if not (PLUGIN / 'AirSim.uplugin').is_file():
        raise SystemExit(f'Missing AirSim plugin: {PLUGIN}')
    manual = DATA / 'ue/ManualSceneSelection'
    for name, target in [('Blocks/Plugins/ManualSceneSelection', manual),
                         ('CitySample/Plugins/ManualSceneSelection', manual),
                         ('CitySample/Plugins/AirSim', PLUGIN)]:
        path = PROJECTS / name
        if not verify_only:
            link(path, os.path.relpath(target, path.parent))
        if path.resolve(strict=True) != target.resolve(strict=True):
            raise SystemExit(f'Unexpected plugin target: {path}')


def local_source(path, args):
    if args.snapshot:
        return args.snapshot / path
    if path.parts[0] == 'CitySample':
        return args.citysample / path.relative_to('CitySample')
    if path.is_relative_to('Blocks/Content/SoulCity'):
        return args.soulcity / path.relative_to('Blocks/Content/SoulCity')
    if path.parts[0] == 'shared':
        return UNREAL / 'Plugins' / path.relative_to('shared')
    return UNREAL / 'Environments' / path


def project_path(path):
    if path.parts[0] == 'shared':
        return PLUGIN / path.relative_to('shared/AirSim')
    return PROJECTS / path


def restore_archives(directory, archives, reference):
    if not archives:
        raise SystemExit('This release has no scene archives. Check scenes.lock.json.')
    with gzip.open(directory / reference['index'], 'rt') as stream:
        records = {row['path']: row for row in map(json.loads, stream)}
    if len(records) != reference['files']:
        raise SystemExit('Incomplete scene index')
    for archive in archives:
        file = directory / archive['path']
        verify(file, archive)
        print('Restoring', archive['path'], flush=True)
        count = 0
        with subprocess.Popen(['zstd', '-dc', file], stdout=subprocess.PIPE) as proc:
            try:
                with tarfile.open(fileobj=proc.stdout, mode='r|', bufsize=256 * 1024) as tar:
                    for item in tar:
                        record = records.pop(item.name, None)
                        if not record or not item.isfile() or item.size != record['size']:
                            raise SystemExit(f'Unexpected archive entry: {item.name}')
                        with tar.extractfile(item) as stream:
                            install(stream, project_path(Path(item.name)), record)
                        count += 1
                proc.stdout.read()
            finally:
                proc.stdout.close()
            if proc.wait() or count != archive['count']:
                raise SystemExit(f'Incomplete archive: {file}')
    if records:
        raise SystemExit(f'Missing {len(records)} indexed project files')
    print(f"Verified {reference['files']} project files in {PROJECTS}")


def projects(args, scenes, release):
    directory = args.metadata_dir
    recipe = json.loads((directory / scenes['recipe']).read_text())
    reference = scenes['reference_install']
    generated = set(recipe['generated_assets'])
    exact = args.snapshot or args.exact
    count = 0
    plugin_files(args.verify_projects)
    if args.full:
        restore_archives(directory, release.get('archives', []), reference)
        return
    with gzip.open(directory / reference['index'], 'rt') as stream:
        for line in stream:
            record = json.loads(line)
            name = record['path']
            if name in generated and not exact:
                continue
            path = Path(name)
            dest = project_path(path)
            if args.verify_projects:
                verify(dest, record)
            else:
                changes = recipe if name in recipe['upstream_sha256'] else None
                install(local_source(path, args), dest, record, changes)
            count += 1
            if count % 25000 == 0:
                print(f'Checked {count} files', flush=True)
    expected = reference['files'] if exact else reference['files'] - len(generated)
    if count != expected:
        raise SystemExit(f'Expected {expected} files, checked {count}')
    print(f'Verified {count} project files in {PROJECTS}')
    if not exact:
        print(f'{len(generated)} generated assets require UE placement and validation (HANDOFF.md).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-dir', type=Path, default=ROOT / '.scenes' / LOCK['revision'],
                        help='Root of the HF download or offline copy')
    parser.add_argument('--download', action='store_true', help='Fetch the pinned metadata using the hf CLI')
    parser.add_argument('--flight', action='store_true', help='Install FLIGHT settings, scripts and links')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full', action='store_true', help='Restore CitySample, Blocks and the shared AirSim assets')
    mode.add_argument('--citysample', type=Path, help='City Sample folder containing CitySample.uproject')
    mode.add_argument('--snapshot', type=Path, help='Extracted licensed reference with CitySample, Blocks, shared')
    mode.add_argument('--verify-projects', action='store_true', help='Check installed base files and links')
    parser.add_argument('--soulcity', type=Path, help='Soul City Content/SoulCity folder')
    parser.add_argument('--exact', action='store_true', help='Include original generated assets in --verify-projects')
    args = parser.parse_args()
    if bool(args.citysample) != bool(args.soulcity):
        parser.error('Pass --citysample and --soulcity together')
    if args.exact and not args.verify_projects:
        parser.error('--exact requires --verify-projects')
    release, scenes = metadata(args.metadata_dir, args.download, args.full)
    if args.flight:
        restore_flight(args.metadata_dir, release['files'], scenes['flight_index'])
    if args.full or args.citysample or args.snapshot or args.verify_projects:
        projects(args, scenes, release)


if __name__ == '__main__':
    main()
