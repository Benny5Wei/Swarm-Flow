#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
TASK_DATA="$TASK_ROOT/datasets/multidrone_language"
TASK_PROJECT="$TASK_DATA/system/releases/collection-v12-20261020/projects/Blocks/Blocks.uproject"
TASK_BUILD="$TASK_DATA/ue/ManualSceneSelection/build"
mkdir -p "$TASK_BUILD/cache" "$TASK_BUILD/config" "$TASK_BUILD/uba"
# Generate parameters without executing UBT's dependency actions: -Module alone
# still rebuilds AirSim. CitySample Source/Binaries point outside the workspace.
export XDG_CACHE_HOME="$TASK_BUILD/cache"
export XDG_CONFIG_HOME="$TASK_BUILD/config"
export DOTNET_CLI_HOME="$TASK_BUILD/dotnet"
export UBA_ROOT="$TASK_BUILD/uba"
"$TASK_ROOT/UE5/Engine/Build/BatchFiles/Linux/Build.sh" BlocksEditor Linux Development \
  "-Project=$TASK_PROJECT" -Module=ManualSceneSelection -NoHotReload -NoUBTMakefiles -NoUBA \
  "-UBARootDir=$TASK_BUILD/uba" "-Log=$TASK_BUILD/UnrealBuildTool.log" -MaxParallelActions=2 "$@" -SkipBuild
python3 - "$TASK_ROOT" <<'PY'
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1])
engine = root / 'UE5/Engine'
data = root / 'datasets/multidrone_language'
plugin = data / 'ue/ManualSceneSelection'
# Publish no valid manifest until all compilation/link steps have succeeded.
(plugin / 'build/build-manifest.json').unlink(missing_ok=True)
project = data / 'system/releases/collection-v12-20261020/projects/Blocks'
module = plugin / 'Intermediate/Build/Linux/x64/UnrealEditor/Development/ManualSceneSelection'
clang = engine / 'Extras/ThirdPartyNotUE/SDKs/HostLinux/Linux_x64/v26_clang-20.1.8-rockylinux8/x86_64-unknown-linux-gnu/bin/clang++'
engine_id = json.loads((engine / 'Binaries/Linux/UnrealEditor.modules').read_text())['BuildId']
for scene in ('Blocks', 'CitySample'):
    airsim = project.parent / scene / 'Plugins/AirSim/Binaries/Linux/UnrealEditor.modules'
    if json.loads(airsim.read_text())['BuildId'] != engine_id:
        raise SystemExit(f'{scene} AirSim BuildId does not match this UE installation')
    if not (airsim.parent / 'libUnrealEditor-AirSim.so').is_file():
        raise SystemExit(f'{scene} requires its existing AirSim binary')

# The generated linker response explicitly lists the objects required by this
# module. Compile just those objects, using the installed Blocks shared PCH.
objects = re.findall(r'^"([^"\n]+\.o)"$', (module / 'libUnrealEditor-ManualSceneSelection.so.rsp').read_text(), re.M)
if not objects:
    raise SystemExit('UBT did not generate the plugin object list')
for obj in objects:
    path = Path(obj).resolve()
    if not path.is_relative_to(plugin.resolve()):
        raise SystemExit(f'Refusing to compile an object outside the plugin: {path}')
    response = Path(str(path) + '.rsp')
    if not response.is_file():
        raise SystemExit(f'Missing UBT compiler response: {response}')
    print(f'Compile {response.name}', flush=True)
    subprocess.run([str(clang), '@' + str(response)], cwd=engine / 'Source', check=True)

print('Link ManualSceneSelection (existing AirSim binary)', flush=True)
# UBT computes relative RPATHs from the project symlink, but the loader resolves
# the real plugin location. Add this installation's actual dependency paths.
link_response = module / 'libUnrealEditor-ManualSceneSelection.so.link.rsp'
link_text = link_response.read_text()
for runtime_path in (engine / 'Binaries/Linux', project / 'Plugins/AirSim/Binaries/Linux'):
    argument = json.dumps('-Wl,-rpath,' + str(runtime_path.resolve()))
    if argument not in link_text:
        link_text += '\n' + argument + '\n'
binary_dir = plugin / 'Binaries/Linux'
binary_dir.mkdir(parents=True, exist_ok=True)
binary = binary_dir / 'libUnrealEditor-ManualSceneSelection.so'
# Never truncate a .so already mmap'ed by an open picker. Build the linker
# and debug outputs on the same filesystem, then publish by atomic rename.
with tempfile.TemporaryDirectory(dir=binary_dir, prefix='.link-') as stage:
    published_dir = str(project / 'Plugins/ManualSceneSelection/Binaries/Linux') + '/'
    if f'-o "{published_dir}{binary.name}"' not in link_text:
        raise SystemExit('Unrecognized UBT output path; refusing in-place relink')
    stage = Path(stage)
    response = stage / 'link.rsp'
    response.write_text(link_text.replace(published_dir, str(stage) + '/'))
    script = (module / 'Link-libUnrealEditor-ManualSceneSelection.so.sh').read_text()
    script = script.replace(str(project / 'Plugins/ManualSceneSelection' / link_response.relative_to(plugin)), str(response))
    if str(response) not in script:
        raise SystemExit('Unrecognized UBT linker invocation')
    subprocess.run(['bash', '-e', '-c', script.replace(published_dir, str(stage) + '/')], cwd=engine / 'Source', check=True)
    with (stage / binary.name).open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            raise SystemExit('Plugin output is not an ELF shared library')
    for path in sorted(stage.glob('libUnrealEditor-*'), key=lambda p: p.name == binary.name):
        os.replace(path, binary_dir / path.name)
manifest = {'BuildId': engine_id, 'Modules': {'ManualSceneSelection': binary.name}}
(binary_dir / 'UnrealEditor.modules').write_text(json.dumps(manifest, indent=2) + '\n')
print(f'Built {binary} (BuildId {engine_id})', flush=True)
sys.path.insert(0, str(data / 'service'))
from selection_plugin import file_hash, source_hashes
stamp = {'schema': 'manual-selection-build-v1', 'engine_build_id': engine_id,
         'sources': source_hashes(plugin), 'binary_sha256': file_hash(binary)}
temporary = plugin / 'build/build-manifest.json.tmp'
temporary.write_text(json.dumps(stamp, indent=2) + '\n')
os.replace(temporary, plugin / 'build/build-manifest.json')
PY
