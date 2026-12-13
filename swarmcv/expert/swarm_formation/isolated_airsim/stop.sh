#!/usr/bin/env bash
# Stop only the PID created by isolated_airsim/launch.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PID_FILE="$SWARMCV_ROOT/.isolated-airsim.pid"
[[ -f "$PID_FILE" ]] || { echo "isolated AirSim PID file is absent"; exit 0; }
pid="$(cat "$PID_FILE")"
cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
if [[ "$cmd" != *"Blocks.uproject"* || "$cmd" != *"41471"* && "$cmd" != *"settings.json"* ]]; then
  echo "ERROR: refusing to stop PID $pid because it is not the isolated Blocks instance" >&2
  exit 2
fi
kill "$pid"
for _ in $(seq 1 60); do
  kill -0 "$pid" 2>/dev/null || { rm -f "$PID_FILE"; echo "stopped isolated AirSim PID $pid"; exit 0; }
  sleep 1
done
echo "ERROR: PID $pid did not stop after 60 seconds of SIGTERM grace; not sending SIGKILL automatically" >&2
exit 3
