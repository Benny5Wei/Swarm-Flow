#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EDITOR="$ROOT/UE5/Engine/Binaries/Linux/UnrealEditor"
PROJECT="$ROOT/datasets/multidrone_language/system/releases/collection-v12-20261020/projects/Blocks/Blocks.uproject"
MAP='/Game/SoulCity/Maps/LV_Soul_Slum'
if [[ "${1:-}" == '--editor' ]]; then
    shift
    exec "$EDITOR" "$PROJECT" "$MAP" "-settings=$ROOT/test-results/soulcity-settings.json" "$@"
fi
exec "$EDITOR" "$PROJECT" "$MAP?game=/Script/AirSim.AirSimGameMode" \
    -game -windowed -ResX=1280 -ResY=720 \
    "-settings=$ROOT/test-results/soulcity-settings.json" "$@"
