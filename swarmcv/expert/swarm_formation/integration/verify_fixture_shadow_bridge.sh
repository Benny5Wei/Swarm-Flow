#!/usr/bin/env bash
# Gate-C fixture check: host NDJSON -> bind-mounted Unix socket -> container ROS.
# Docker uses --network none. There is no AirSim process/client in this run and
# no command path from PositionCommand to the host.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
IMAGE_TAG="${SWARM_FORMATION_INTEGRATION_IMAGE_TAG:-swarmcv/swarm-formation-triangle-shadow:${EXPECTED_COMMIT:0:12}}"
RUN_DIR="${SWARM_FORMATION_FIXTURE_BRIDGE_RUN_DIR:-$SWARMCV_ROOT/runs/airsim-shadow-fixture-$(date -u +%Y%m%dT%H%M%SZ)}"
CONTAINER="swarmcv-shadow-fixture-$$"
IPC_DIR="$RUN_DIR/ipc"
SHADOW_DIR="$RUN_DIR/shadow"
FIXTURE="$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/fixtures/three_drone_pillar.jsonl"

for command in docker python3; do
  command -v "$command" >/dev/null || { echo "ERROR: missing $command" >&2; exit 127; }
done
docker image inspect "$IMAGE_TAG" >/dev/null || { echo "ERROR: image absent: $IMAGE_TAG" >&2; exit 2; }
mkdir -p "$IPC_DIR" "$SHADOW_DIR"
cleanup() {
  docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker run -d --name "$CONTAINER" --network none \
  -e ROS_HOSTNAME=127.0.0.1 -e ROS_MASTER_URI=http://127.0.0.1:11311 \
  -v "$IPC_DIR:/shadow-ipc" -v "$SHADOW_DIR:/tmp/shadow" \
  "$IMAGE_TAG" bash -lc \
  'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; exec roslaunch swarmcv_swarm_formation_adapter three_drone_external.launch shadow_log_dir:=/tmp/shadow' \
  > "$RUN_DIR/container-id.txt"

for _ in {1..80}; do
  if docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list >/dev/null' 2>/dev/null; then
    break
  fi
  sleep 0.25
done

docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list' > "$RUN_DIR/rosnodes-before.txt"
for node in /drone_0_ego_planner_node /drone_1_ego_planner_node /drone_2_ego_planner_node; do
  grep -Fxq "$node" "$RUN_DIR/rosnodes-before.txt" || { echo "ERROR: missing planner node $node" >&2; exit 1; }
done

# Receiver starts first and can only dial the shared Unix socket. It has no
# AirSim package, TCP endpoint, host network, or actuator output implementation.
docker exec -d "$CONTAINER" bash -lc \
  'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; exec python3 /opt/swarmcv/airsim_shadow_bridge/ros_receiver.py --socket /shadow-ipc/airsim-shadow.sock --vehicle-map Drone1:0 Drone2:1 Drone3:2 --audit /tmp/shadow/bridge_receiver.jsonl > /tmp/shadow/receiver.log 2>&1'

python3 "$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/fixture_replay.py" \
  --socket "$IPC_DIR/airsim-shadow.sock" --fixture "$FIXTURE" --repeat 80 --interval 0.05 \
  > "$RUN_DIR/fixture-replay.log" 2>&1
sleep 1

docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rostopic list' > "$RUN_DIR/topics-after.txt"
for index in 0 1 2; do
  grep -Fxq "/swarmcv/drone_${index}/odom" "$RUN_DIR/topics-after.txt" || { echo "ERROR: missing odom topic $index" >&2; exit 1; }
  grep -Fxq "/swarmcv/drone_${index}/cloud" "$RUN_DIR/topics-after.txt" || { echo "ERROR: missing cloud topic $index" >&2; exit 1; }
done

python3 - "$SHADOW_DIR/bridge_receiver.jsonl" "$RUN_DIR/result.json" <<'PY'
import json
from pathlib import Path
import sys

audit_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
rows = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines() if line.strip()]
sequences = [row['sequence'] for row in rows]
expected_topics = {
    'Drone1': ['/swarmcv/drone_0/odom', '/swarmcv/drone_0/cloud'],
    'Drone2': ['/swarmcv/drone_1/odom', '/swarmcv/drone_1/cloud'],
    'Drone3': ['/swarmcv/drone_2/odom', '/swarmcv/drone_2/cloud'],
}
passed = (
    len(rows) == 80
    and sequences == list(range(80))
    and all(row.get('forwarded_to_airsim') is False for row in rows)
    and all(row.get('published_topics') == expected_topics for row in rows)
    and all(row.get('point_count_by_vehicle') == {'Drone1': 7, 'Drone2': 7, 'Drone3': 7} for row in rows)
)
result = {
    'status': 'passed' if passed else 'failed',
    'gate': 'C_fixture_transport_only',
    'frames_received': len(rows),
    'sequences_strictly_monotonic': sequences == list(range(len(rows))),
    'point_count_by_vehicle': rows[-1]['point_count_by_vehicle'] if rows else {},
    'docker_network_mode': 'none',
    'unix_domain_socket_only': True,
    'airsim_connection': False,
    'fixture_replay': True,
    'planner_commands_forwarded_to_airsim': False,
    'existing_collection_modified': False,
}
output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
if not passed:
    raise SystemExit(1)
PY

printf 'RUN_DIR=%s\n' "$RUN_DIR"
