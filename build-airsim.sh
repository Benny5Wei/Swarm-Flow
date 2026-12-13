#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$ROOT/.tools/cmake-3.28.6-linux-x86_64/bin:$PATH"
mkdir -p "$ROOT/logs"
cd "$ROOT/Cosys-AirSim"
./build.sh --ue-root "$ROOT/UE5" 2>&1 | tee "$ROOT/logs/airlib-build.log"
# Do not run update_from_git.sh here: it deletes Blocks/Saved and other outputs.
mkdir -p Unreal/Environments/Blocks/Plugins
rsync -a Unreal/Plugins/AirSim Unreal/Environments/Blocks/Plugins/
"$ROOT/UE5/Engine/Build/BatchFiles/Linux/Build.sh" BlocksEditor Linux Development \
  "-Project=$ROOT/Cosys-AirSim/Unreal/Environments/Blocks/Blocks.uproject" \
  -WaitMutex -NoHotReload 2>&1 | tee "$ROOT/logs/blocks-build.log"
