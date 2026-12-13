#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/UE5/Engine/Binaries/Linux/UnrealEditor" "$ROOT/Cosys-AirSim/Unreal/Environments/Blocks/Blocks.uproject" "$@"
