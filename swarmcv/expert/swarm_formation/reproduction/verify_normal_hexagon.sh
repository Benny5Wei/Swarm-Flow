#!/usr/bin/env bash
# Run the upstream normal-hexagon demo headlessly and collect machine-checkable
# ROS evidence. This script does not connect to, pause, command, or inspect
# AirSim/UE; it uses only the upstream ROS simulator inside one container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
IMAGE_TAG="${SWARM_FORMATION_IMAGE_TAG:-swarmcv/swarm-formation:${EXPECTED_COMMIT:0:12}}"
RUN_DIR="${SWARM_FORMATION_REPRO_RUN_DIR:-$SWARMCV_ROOT/runs/reproduction-${EXPECTED_COMMIT:0:12}-$(date -u +%Y%m%dT%H%M%SZ)}"
CONTAINER="sf-normal-hexagon-${RANDOM}${RANDOM}"
STARTUP_TIMEOUT_S="${SWARM_FORMATION_STARTUP_TIMEOUT_S:-45}"
OUTPUT_TIMEOUT_S="${SWARM_FORMATION_OUTPUT_TIMEOUT_S:-20}"

require() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: required command not found: $1" >&2
    exit 127
  }
}
require docker
mkdir -p "$RUN_DIR"
docker image inspect "$IMAGE_TAG" >/dev/null

cleanup() {
  status=$?
  docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT INT TERM

# Everything runs in the one isolated Docker network namespace. No host network,
# ROS master, X11, AirSim RPC, UE process, or existing collection-service port is used.
docker run -d --name "$CONTAINER" \
  --mount "type=bind,src=$RUN_DIR,dst=/artifacts" \
  "$IMAGE_TAG" \
  bash -lc 'source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && exec roslaunch ego_planner normal_hexagon.launch' \
  > "$RUN_DIR/container-id.txt"

ready=0
for ((attempt = 1; attempt <= STARTUP_TIMEOUT_S; attempt++)); do
  if docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && rosnode list' \
       > "$RUN_DIR/rosnodes.txt" 2>"$RUN_DIR/rosnodes.stderr"; then
    if grep -q 'drone_0_ego_planner_node' "$RUN_DIR/rosnodes.txt"; then
      ready=1
      break
    fi
  fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  echo "ERROR: upstream normal_hexagon launch did not become ready within ${STARTUP_TIMEOUT_S}s" >&2
  exit 1
fi

docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && rostopic list' \
  > "$RUN_DIR/topics.txt"
# flight_type=3 consumes the standard RViz 2D Nav Goal topic. Publishing one
# goal is equivalent to the upstream README's manual RViz operation.
docker exec "$CONTAINER" bash -lc "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && rostopic pub -1 /move_base_simple/goal geometry_msgs/PoseStamped '{header: {frame_id: world}, pose: {position: {x: 20.0, y: 0.0, z: 0.5}, orientation: {w: 1.0}}}'" \
  > "$RUN_DIR/goal-publish.log" 2>&1
# A PositionCommand after the goal is objective evidence that the upstream
# planner + simulator reached the command-generation path without RViz.
docker exec "$CONTAINER" bash -lc "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && timeout ${OUTPUT_TIMEOUT_S}s rostopic echo -n 1 /drone_0_planning/pos_cmd" \
  > "$RUN_DIR/drone_0_position_command.yaml"
docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && rostopic hz -w 5 /drone_0_planning/pos_cmd' \
  > "$RUN_DIR/drone_0_position_command_hz.txt" 2>&1 &
hz_pid=$!
sleep 6
kill "$hz_pid" >/dev/null 2>&1 || true
wait "$hz_pid" 2>/dev/null || true

python3 - "$RUN_DIR/result.json" "$IMAGE_TAG" <<'PY'
import json
import sys
from datetime import datetime, timezone

path, image = sys.argv[1:]
with open(path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "status": "passed",
            "demo": "upstream normal_hexagon.launch",
            "image_tag": image,
            "goal_topic": "/move_base_simple/goal",
            "verified_output_topic": "/drone_0_planning/pos_cmd",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        f,
        indent=2,
        sort_keys=True,
    )
    f.write("\n")
PY

echo "PASS: upstream normal-hexagon evidence written to $RUN_DIR"
