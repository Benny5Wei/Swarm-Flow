#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
DATA="$ROOT/datasets/multidrone_language"
PROJECTS="$DATA/system/releases/collection-v12-20261020/projects"
BUILD="$ROOT/UE5/Engine/Build/BatchFiles/Linux/Build.sh"
mkdir -p "$ROOT/logs"
for scene in Blocks CitySample; do
    "$BUILD" "${scene}Editor" Linux Development \
        "-Project=$PROJECTS/$scene/$scene.uproject" -WaitMutex -NoHotReload -NoUBA "$@" \
        2>&1 | tee "$ROOT/logs/$scene-build.log"
done
bash "$DATA/tools/build_manual_scene_selection.sh" 2>&1 | tee "$ROOT/logs/selection-build.log"
