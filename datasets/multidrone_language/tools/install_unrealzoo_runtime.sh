#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="$ROOT/.venv-airsim/bin/python"
TARGET="$ROOT/downloads/unrealzoo/runtime-packages"
COMPAT="$ROOT/datasets/multidrone_language/tools/unrealzoo_compat"
BINARY="$ROOT/downloads/unrealzoo/UnrealZoo_UE5_7_Linux_v3.1.5/UnrealZoo_UE5_7/Binaries/Linux/UnrealZoo_UE5_7"
LAUNCHER="$ROOT/downloads/unrealzoo/UnrealZoo_UE5_7_Linux_v3.1.5/UnrealZoo_UE5_7.sh"
if [[ ! -f "$BINARY" ]]; then
  echo "UnrealZoo Linux package is missing; extract UnrealZoo_UE5_7_Linux_v3.1.5.zip into downloads/unrealzoo first." >&2
  exit 1
fi
chmod u+x "$BINARY"
if [[ -f "$LAUNCHER" ]]; then chmod u+x "$LAUNCHER"; fi
mkdir -p "$TARGET"
if [[ ! -d "$TARGET/gym" || ! -d "$TARGET/unrealcv" ]]; then
  "$PYTHON" -m pip install --ignore-installed --target "$TARGET" \
    -r "$ROOT/datasets/multidrone_language/tools/unrealzoo_runtime_requirements.txt"
fi
PYTHONPATH="$TARGET:$COMPAT:$ROOT/atom_skill/local/third_party/unrealzoo-gym" \
  "$PYTHON" -c 'import gym, gym_unrealcv, unrealcv; print("UnrealZoo Gym runtime ready")'
