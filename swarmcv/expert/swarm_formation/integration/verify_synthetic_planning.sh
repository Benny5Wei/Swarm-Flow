#!/usr/bin/env bash
# Gate-B planner command-output smoke test on a Docker internal network.
# It deliberately stays entirely in Docker: synthetic ENU odometry + PointCloud2
# -> three planners -> PositionCommand JSONL.  No AirSim process, client, host
# networking, published host ports, or command forwarding exists in this test.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
IMAGE_TAG="${SWARM_FORMATION_INTEGRATION_IMAGE_TAG:-swarmcv/swarm-formation-triangle-shadow:${EXPECTED_COMMIT:0:12}}"
OBSTACLE_MODE="${SWARM_FORMATION_OBSTACLE_MODE:-none}"
DURATION="${SWARM_FORMATION_SYNTHETIC_DURATION:-15}"
PILLAR_X="${SWARM_FORMATION_PILLAR_X:-4.0}"
PILLAR_Y="${SWARM_FORMATION_PILLAR_Y:--0.7216878365}"
OBSTACLE_CLEARANCE="${SWARM_FORMATION_OBSTACLE_CLEARANCE:-0.5}"
OBSTACLE_START_DELAY="${SWARM_FORMATION_OBSTACLE_START_DELAY:-0}"
RUN_DIR="${SWARM_FORMATION_SYNTHETIC_RUN_DIR:-$SWARMCV_ROOT/runs/triangle-shadow-planning-${OBSTACLE_MODE}-$(date -u +%Y%m%dT%H%M%SZ)}"
CONTAINER="sf-triangle-synthetic-$$"
NETWORK="sf-triangle-synthetic-net-$$"

case "$OBSTACLE_MODE" in none|pillar|wall) ;; *) echo "ERROR: unsupported obstacle mode: $OBSTACLE_MODE" >&2; exit 2;; esac
command -v docker >/dev/null || { echo 'ERROR: docker is required' >&2; exit 127; }
docker image inspect "$IMAGE_TAG" >/dev/null || { echo "ERROR: image absent: $IMAGE_TAG" >&2; exit 2; }
mkdir -p "$RUN_DIR"
cleanup() {
  docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true
  docker cp "$CONTAINER:/tmp/shadow/." "$RUN_DIR/shadow" > "$RUN_DIR/docker-cp.log" 2>&1 || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker network rm "$NETWORK" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create --internal "$NETWORK" >/dev/null
docker run -d --name "$CONTAINER" --network "$NETWORK" -e OBSTACLE_CLEARANCE="$OBSTACLE_CLEARANCE" "$IMAGE_TAG" bash -lc \
  'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; exec roslaunch swarmcv_swarm_formation_adapter three_drone_external.launch shadow_log_dir:=/tmp/shadow obstacle_clearance:=$OBSTACLE_CLEARANCE' \
  > "$RUN_DIR/container-id.txt"

for _ in {1..40}; do
  if docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list >/dev/null' 2>/dev/null; then
    break
  fi
  sleep 0.25
done
docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list' > "$RUN_DIR/rosnodes-before.txt"
for node in /drone_0_ego_planner_node /drone_1_ego_planner_node /drone_2_ego_planner_node; do
  grep -Fxq "$node" "$RUN_DIR/rosnodes-before.txt" || { echo "ERROR: missing planner node $node" >&2; exit 1; }
done

# Give the subscriptions a bounded settle period; all traffic remains on the
# internal Docker network.  The command writes a separate cross-check JSONL.
sleep 1
docker exec "$CONTAINER" bash -lc \
  "source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; python3 /workspace/src/swarmcv_swarm_formation_adapter/scripts/synthetic_three_drone_input.py --obstacle-mode '$OBSTACLE_MODE' --pillar-x '$PILLAR_X' --pillar-y '$PILLAR_Y' --obstacle-start-delay '$OBSTACLE_START_DELAY' --duration '$DURATION' --output /tmp/shadow/synthetic_position_commands.jsonl" \
  > "$RUN_DIR/input.log" 2>&1

docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rostopic list' > "$RUN_DIR/topics-after.txt"
# Capture planner diagnostics before evaluating the JSONL.  A nonzero retry
# count is preserved as evidence; it does not get silently relabelled as a
# clean first-attempt plan.
docker logs "$CONTAINER" > "$RUN_DIR/container-precheck.log" 2>&1 || true
first_trajectory_failures="$(grep -c 'Failed to generate the first trajectory' "$RUN_DIR/container-precheck.log" || true)"
initial_execution_transitions="$(grep -c 'SEQUENTIAL_START to EXEC_TRAJ' "$RUN_DIR/container-precheck.log" || true)"
replan_execution_transitions="$(grep -c 'REPLAN_TRAJ to EXEC_TRAJ' "$RUN_DIR/container-precheck.log" || true)"

# Do not accept a success based only on a nonempty file: verify all three drones
# emitted finite PositionCommands.  The runtime remains completely shadow-only.
docker exec -i -e OBSTACLE_MODE="$OBSTACLE_MODE" -e PILLAR_X="$PILLAR_X" -e PILLAR_Y="$PILLAR_Y" -e OBSTACLE_CLEARANCE="$OBSTACLE_CLEARANCE" -e OBSTACLE_START_DELAY="$OBSTACLE_START_DELAY" -e FIRST_TRAJECTORY_FAILURES="$first_trajectory_failures" -e INITIAL_EXECUTIONS="$initial_execution_transitions" -e REPLAN_EXECUTIONS="$replan_execution_transitions" "$CONTAINER" python3 - <<'PY' > "$RUN_DIR/result.json"
import json
import os
from collections import Counter
from pathlib import Path

path = Path('/tmp/shadow/synthetic_position_commands.jsonl')
records = []
if path.exists():
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            records.append(json.loads(line))
counts = Counter(int(row['vehicle_id']) for row in records if row.get('finite') is True)
commands_complete = all(counts[i] > 0 for i in range(3))
first_failures = int(os.environ['FIRST_TRAJECTORY_FAILURES'])
result = {
    'status': (
        'passed' if commands_complete and first_failures == 0
        else 'passed_with_transient_retries' if commands_complete
        else 'failed'
    ),
    'command_output_status': 'passed' if commands_complete else 'failed',
    'mode': 'synthetic_planner_only',
    'obstacle_mode': os.environ['OBSTACLE_MODE'],
    'pillar_center_enu_m': [float(os.environ['PILLAR_X']), float(os.environ['PILLAR_Y']), 0.5],
    'obstacle_clearance_m': float(os.environ['OBSTACLE_CLEARANCE']),
    'obstacle_start_delay_s': float(os.environ['OBSTACLE_START_DELAY']),
    'host_network': False,
    'published_host_ports': False,
    'airsim_connection': False,
    'finite_position_command_count_by_drone': {str(i): counts[i] for i in range(3)},
    'total_position_commands': len(records),
    'planner_first_trajectory_failure_count': first_failures,
    'planner_initial_execution_transition_count': int(os.environ['INITIAL_EXECUTIONS']),
    'planner_replan_execution_transition_count': int(os.environ['REPLAN_EXECUTIONS']),
}
print(json.dumps(result, indent=2, sort_keys=True))
if not commands_complete:
    raise SystemExit(1)
PY

printf 'RUN_DIR=%s\n' "$RUN_DIR"
