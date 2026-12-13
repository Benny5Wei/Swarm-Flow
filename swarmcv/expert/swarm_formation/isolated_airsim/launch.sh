#!/usr/bin/env bash
# Launch a second, isolated AirSim process. Never stops or reconfigures the
# collection AirSim process on port 41461.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$SWARMCV_ROOT/.." && pwd)"
UE="$WORKSPACE_ROOT/UE5/Engine/Binaries/Linux/UnrealEditor"
PROJECT="$WORKSPACE_ROOT/Cosys-AirSim/Unreal/Environments/Blocks/Blocks.uproject"
MAP="/Game/FlyingCPP/Maps/FlyingExampleMap"
SETTINGS="$SCRIPT_DIR/settings.json"
PORT=41471
RUN_DIR="${SWARMCV_ISOLATED_AIRSIM_RUN_DIR:-$SWARMCV_ROOT/runs/isolated-airsim-$(date -u +%Y%m%dT%H%M%SZ)}"
PID_FILE="$RUN_DIR/airsim.pid"

[[ -x "$UE" ]] || { echo "ERROR: UnrealEditor not found: $UE" >&2; exit 2; }
[[ -f "$PROJECT" ]] || { echo "ERROR: Blocks project not found: $PROJECT" >&2; exit 2; }
[[ -f "$SETTINGS" ]] || { echo "ERROR: settings missing: $SETTINGS" >&2; exit 2; }
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${PORT}$"; then
  echo "ERROR: isolated AirSim port $PORT is already in use" >&2
  exit 3
fi
mkdir -p "$RUN_DIR/user" "$RUN_DIR/saved"
cp "$SETTINGS" "$RUN_DIR/settings.json"
printf '%s\n' "$RUN_DIR" > "$SWARMCV_ROOT/.isolated-airsim-last-run"

setsid "$UE" "$PROJECT" \
  "$MAP?game=/Script/AirSim.AirSimGameMode" \
  -game -nullrhi -RenderOffscreen -ResX=320 -ResY=180 -nosound -NoSplash \
  -Unattended -NoVSync -NoTextureStreaming \
  "-settings=$SETTINGS" "-userdir=$RUN_DIR/user" "-abslog=$RUN_DIR/ue.log" \
  >"$RUN_DIR/launcher.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"
printf '%s\n' "$pid" > "$SWARMCV_ROOT/.isolated-airsim.pid"

for _ in $(seq 1 180); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "ERROR: isolated AirSim exited during startup; see $RUN_DIR/ue.log" >&2
    exit 4
  fi
  if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${PORT}$"; then
    printf 'PID=%s\nPORT=%s\nRUN_DIR=%s\n' "$pid" "$PORT" "$RUN_DIR"
    exit 0
  fi
  sleep 1
done

echo "ERROR: timed out waiting for isolated AirSim port $PORT; process left running for inspection: $pid" >&2
exit 5
