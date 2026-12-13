#!/usr/bin/env bash
# Verify the project-owned three-drone ROS launch on a Docker internal network.
# No host ports, host network, UE process, AirSim RPC endpoint, or AirSim client
# are used. This is a launch/parameter smoke test, not flight collection.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
IMAGE_TAG="${SWARM_FORMATION_INTEGRATION_IMAGE_TAG:-swarmcv/swarm-formation-triangle-shadow:${EXPECTED_COMMIT:0:12}}"
RUN_DIR="${SWARM_FORMATION_THREE_DRONE_RUN_DIR:-$SWARMCV_ROOT/runs/triangle-shadow-launch-$(date -u +%Y%m%dT%H%M%SZ)}"
CONTAINER="sf-triangle-shadow-verify-$$"
NETWORK="sf-triangle-shadow-net-$$"

command -v docker >/dev/null || { echo 'ERROR: docker is required' >&2; exit 127; }
docker image inspect "$IMAGE_TAG" >/dev/null || { echo "ERROR: image absent: $IMAGE_TAG" >&2; exit 2; }
mkdir -p "$RUN_DIR"
cleanup() {
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker network rm "$NETWORK" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create --internal "$NETWORK" >/dev/null
docker run -d --name "$CONTAINER" --network "$NETWORK" "$IMAGE_TAG" bash -lc \
  'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; exec roslaunch swarmcv_swarm_formation_adapter three_drone_external.launch shadow_log_dir:=/tmp/shadow' \
  > "$RUN_DIR/container-id.txt"

for _ in {1..20}; do
  status="$(docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' "$CONTAINER")"
  [[ "$status" == 'running 0' ]] && break
  sleep 0.5
done
printf '%s\n' "$status" > "$RUN_DIR/status.txt"
if [[ "$status" != 'running 0' ]]; then
  docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true
  echo "ERROR: launch did not remain running; see $RUN_DIR/container.log" >&2
  exit 1
fi

master_ready=false
for _ in {1..30}; do
  if docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list' \
      > "$RUN_DIR/rosnodes.txt" 2> "$RUN_DIR/rosnode.stderr"; then
    master_ready=true
    break
  fi
  sleep 0.5
done
if [[ "$master_ready" != true ]]; then
  docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true
  echo "ERROR: ROS master did not become ready; see $RUN_DIR/container.log" >&2
  exit 1
fi
docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rostopic list' \
  > "$RUN_DIR/topics.txt"
docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosparam get /drone_0_ego_planner_node/optimization/formation_type; rosparam get /drone_1_ego_planner_node/optimization/formation_type; rosparam get /drone_2_ego_planner_node/optimization/formation_type' \
  > "$RUN_DIR/formation-types.txt"
docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true

for node in /drone_0_ego_planner_node /drone_1_ego_planner_node /drone_2_ego_planner_node /local_trajectory_relay /shadow_logger_0 /shadow_logger_1 /shadow_logger_2; do
  grep -Fxq "$node" "$RUN_DIR/rosnodes.txt" || { echo "ERROR: missing node $node" >&2; exit 1; }
done
[[ "$(tr '\n' ' ' < "$RUN_DIR/formation-types.txt" | xargs)" == '2 2 2' ]] || {
  echo 'ERROR: triangle formation type was not loaded for all three planners' >&2; exit 1;
}
if grep -Eqi 'airsim|simulator.xml' "$RUN_DIR/rosnodes.txt" "$RUN_DIR/topics.txt" "$RUN_DIR/container.log"; then
  echo 'ERROR: unexpected AirSim/fake-simulator indication in launch evidence' >&2
  exit 1
fi
cat > "$RUN_DIR/result.json" <<JSON
{
  "status": "passed",
  "mode": "three_drone_shadow_launch_only",
  "image_tag": "$IMAGE_TAG",
  "docker_network": "internal",
  "host_network": false,
  "airsim_connection": false,
  "planner_formation_type": [2, 2, 2],
  "verified_nodes": ["drone_0", "drone_1", "drone_2", "local_trajectory_relay", "shadow_loggers"]
}
JSON
printf 'RUN_DIR=%s\n' "$RUN_DIR"
