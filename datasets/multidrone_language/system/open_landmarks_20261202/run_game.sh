#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
R="$(cd -- "$D/../../../.." && pwd)"
P="$R/datasets/multidrone_language/system/releases/collection-v12-20261020/projects/CitySample/CitySample.uproject"
if ss -lnt | grep -q ':41581 '; then exit 1; fi
"$R/UE5/Engine/Binaries/Linux/UnrealEditor" "$P" '/Game/Map/Big_City_LVL?game=/Script/AirSim.AirSimGameMode' -game -RenderOffscreen -ResX=960 -ResY=540 -nosound -unattended -noraytracing -FixedSeed -CollectionPopulation -ForceDPCVars=r.RHICmd.ParallelTranslate.Enable=0 -settings="$D/settings.json" -abslog="$D/$1.log" > "$D/$1.stdout" 2>&1 &
pid=$!; trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
"$R/.venv-airsim/bin/python" "$D/camera.py" "$1"
