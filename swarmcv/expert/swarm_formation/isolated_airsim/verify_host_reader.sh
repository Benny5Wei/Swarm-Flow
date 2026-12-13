#!/usr/bin/env bash
# Verify host_reader against only the isolated AirSim endpoint. This script does
# not enable API control and does not start the ROS planner container.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$SWARMCV_ROOT/.." && pwd)"
PYTHON="$WORKSPACE_ROOT/.venv-airsim/bin/python"
PORT=41471
FRAMES="${SWARMCV_SHADOW_FRAMES:-20}"
RUN_DIR="${SWARMCV_HOST_READER_RUN_DIR:-$SWARMCV_ROOT/runs/airsim-shadow-live-$(date -u +%Y%m%dT%H%M%SZ)}"
IPC_DIR="$RUN_DIR/ipc"
SOCKET="$IPC_DIR/airsim-shadow.sock"
mkdir -p "$IPC_DIR"

if ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${PORT}$"; then
  echo "ERROR: isolated AirSim is not listening on 127.0.0.1:$PORT" >&2
  exit 2
fi
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq '(^|:)41461$'; then
  printf '%s\n' 'collection AirSim detected on 41461 and intentionally left untouched' > "$RUN_DIR/existing-collection-safety.txt"
fi

"$PYTHON" "$SCRIPT_DIR/probe_read_only.py" --port "$PORT" --output "$RUN_DIR/probe.json" \
  > "$RUN_DIR/probe.log" 2>&1

"$PYTHON" "$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/host_reader.py" \
  --socket "$SOCKET" \
  --ip 127.0.0.1 --port "$PORT" \
  --vehicles ShadowDrone1 ShadowDrone2 ShadowDrone3 \
  --lidar-name ShadowLidar \
  --vehicle-origin-ned ShadowDrone1:0:-3:0 ShadowDrone2:0:0:0 ShadowDrone3:0:3:0 \
  --rate 5 --max-points 20000 --frames "$FRAMES" \
  --audit "$RUN_DIR/host_send.jsonl" \
  > "$RUN_DIR/host_reader.log" 2>&1 &
reader_pid=$!
cleanup() {
  if kill -0 "$reader_pid" 2>/dev/null; then
    kill "$reader_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

python3 "$SCRIPT_DIR/capture_socket_summary.py" \
  --socket "$SOCKET" --expected-frames "$FRAMES" --output "$RUN_DIR/result.json" \
  > "$RUN_DIR/capture.log" 2>&1
wait "$reader_pid"
trap - EXIT
cp "$SCRIPT_DIR/settings.json" "$RUN_DIR/settings.json"
printf 'RUN_DIR=%s\n' "$RUN_DIR"
cat "$RUN_DIR/result.json"
