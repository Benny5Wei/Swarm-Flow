#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
CITY="$ROOT/datasets/multidrone_language/system/releases/collection-v12-20261020/projects/CitySample"
MAP="/Game/Map/Big_City_LVL"
SETTINGS="$ROOT/datasets/multidrone_language/config/citysample-three-drone-settings.json"
exec "$ROOT/UE5/Engine/Binaries/Linux/UnrealEditor" "$CITY/CitySample.uproject" \
  "$MAP?game=/Script/AirSim.AirSimGameMode" \
  -game -RenderOffscreen -ResX=1920 -ResY=1080 \
  "-settings=$SETTINGS" "$@"
