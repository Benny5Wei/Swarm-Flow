#!/usr/bin/env bash
# Gate-C live shadow episode:
# isolated AirSim :41471 (host read-only) -> bind-mounted Unix socket ->
# --network none Docker -> ROS Odometry/PointCloud2 -> Swarm-Formation ->
# append-only PositionCommand logs. No planner output is returned to AirSim.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$SWARMCV_ROOT/.." && pwd)"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
IMAGE_TAG="${SWARM_FORMATION_INTEGRATION_IMAGE_TAG:-swarmcv/swarm-formation-triangle-shadow:${EXPECTED_COMMIT:0:12}}"
PYTHON="${SWARMCV_AIRSIM_PYTHON:-$WORKSPACE_ROOT/.venv-airsim/bin/python}"
PORT=41471
COLLECTION_PORT=41461
RATE_HZ="${SWARMCV_LIVE_SHADOW_RATE_HZ:-5}"
FRAMES="${SWARMCV_LIVE_SHADOW_FRAMES:-300}"
WARMUP_FRAMES="${SWARMCV_LIVE_SHADOW_WARMUP_FRAMES:-20}"
READINESS_TIMEOUT_S="${SWARMCV_LIVE_SHADOW_READINESS_TIMEOUT_S:-15}"
WARMUP_MIN_ODOM="${SWARMCV_LIVE_SHADOW_WARMUP_MIN_ODOM:-3}"
WARMUP_MIN_CLOUD="${SWARMCV_LIVE_SHADOW_WARMUP_MIN_CLOUD:-3}"
WARMUP_MIN_MAP="${SWARMCV_LIVE_SHADOW_WARMUP_MIN_MAP:-1}"
PREDECESSOR_SETTLE_S="${SWARMCV_LIVE_SHADOW_PREDECESSOR_SETTLE_S:-2.0}"
OBSERVED_START_RESERVATIONS="${SWARMCV_LIVE_SHADOW_OBSERVED_START_RESERVATIONS:-false}"
VEHICLE_ASSIGNMENT="${SWARMCV_LIVE_SHADOW_VEHICLE_ASSIGNMENT:-name_order}"
TRAJECTORY_TIMEOUT_S="${SWARMCV_LIVE_SHADOW_TRAJECTORY_TIMEOUT_S:-15}"
GOAL_X="${SWARMCV_LIVE_SHADOW_GOAL_X:-12.0}"
GOAL_Y="${SWARMCV_LIVE_SHADOW_GOAL_Y:-0.0}"
GOAL_Z="${SWARMCV_LIVE_SHADOW_GOAL_Z:-0.5}"
# AirSim's landed vehicles are near ENU z=-0.70 m. This is a planner map
# bound, not a coordinate offset; all observed positions remain unchanged.
GROUND_HEIGHT="${SWARMCV_LIVE_SHADOW_GROUND_HEIGHT:--1.4}"
VIRTUAL_FLOOR_HEIGHT="${SWARMCV_LIVE_SHADOW_VIRTUAL_FLOOR_HEIGHT:--1.3}"
# Optional project-overlay safety offset. Zero preserves prior Gate-B/Gate-C
# behavior; repeatability qualification can reserve the audited 0.30 m above
# the physical floor while remaining planner-only.
VIRTUAL_FLOOR_CLEARANCE="${SWARMCV_LIVE_SHADOW_VIRTUAL_FLOOR_CLEARANCE:-0.0}"
MIN_POINT_ENU_Z="${SWARMCV_LIVE_SHADOW_MIN_POINT_ENU_Z:--0.5}"
OBSTACLES_INFLATION="${SWARMCV_LIVE_SHADOW_OBSTACLES_INFLATION:-0.5}"
OBSTACLES_INFLATION_Z="${SWARMCV_LIVE_SHADOW_OBSTACLES_INFLATION_Z:-0.5}"
OBSTACLE_CLEARANCE="${SWARMCV_LIVE_SHADOW_OBSTACLE_CLEARANCE:-0.5}"
# The three real AirSim vehicles remain stationary in shadow mode. Widen only
# this live-run local x range so all planners retain obstacle evidence along
# the planned corridor; Gate-B's launch default remains the upstream 5.5 m.
LOCAL_UPDATE_RANGE_X="${SWARMCV_LIVE_SHADOW_LOCAL_UPDATE_RANGE_X:-12.0}"
OBSTACLE_METADATA="${SWARMCV_LIVE_SHADOW_OBSTACLE_METADATA:-}"
RUN_DIR="${SWARMCV_LIVE_SHADOW_RUN_DIR:-$SWARMCV_ROOT/runs/airsim-shadow-full-$(date -u +%Y%m%dT%H%M%SZ)}"
case "$VEHICLE_ASSIGNMENT" in
  name_order)
    VEHICLE_MAP_ARGS="ShadowDrone1:0 ShadowDrone2:1 ShadowDrone3:2"
    VEHICLE_MAP_JSON='{"ShadowDrone1": 0, "ShadowDrone2": 1, "ShadowDrone3": 2}'
    FORMATION_SLOT_ASSIGNMENT="canonical"
    FORMATION_CONFIG_HOST="$SWARMCV_ROOT/expert/swarm_formation/ros_adapter/config/three_drone_triangle.yaml"
    ;;
  front_to_back)
    # The upstream FSM releases planner IDs in ascending order.  For the
    # +world-ENU-x mission, assign the front vehicle first so a lower-index
    # planner never crosses an as-yet-unplanned vehicle's real start position.
    VEHICLE_MAP_ARGS="ShadowDrone3:0 ShadowDrone2:1 ShadowDrone1:2"
    VEHICLE_MAP_JSON='{"ShadowDrone1": 2, "ShadowDrone2": 1, "ShadowDrone3": 0}'
    FORMATION_SLOT_ASSIGNMENT="front_right_middle_top_rear_left"
    FORMATION_CONFIG_HOST="$SWARMCV_ROOT/expert/swarm_formation/ros_adapter/config/three_drone_triangle_front_to_back.yaml"
    ;;
  *)
    echo "ERROR: SWARMCV_LIVE_SHADOW_VEHICLE_ASSIGNMENT must be name_order or front_to_back" >&2
    exit 2
    ;;
esac
[[ -f "$FORMATION_CONFIG_HOST" ]] || { echo "ERROR: formation config missing: $FORMATION_CONFIG_HOST" >&2; exit 2; }
FORMATION_CONFIG_SHA256="$(sha256sum "$FORMATION_CONFIG_HOST" | awk '{print $1}')"
FORMATION_CONFIG_CONTAINER="/etc/swarmcv/three_drone_triangle.yaml"
IPC_DIR="${SWARMCV_LIVE_SHADOW_IPC_DIR:-/tmp/swarmcv-air-$UID-$$}"
SHADOW_DIR="$RUN_DIR/shadow"
SOCKET="$IPC_DIR/airsim-shadow.sock"
CONTAINER="swarmcv-airsim-shadow-$$"
READER_PID=""

for command in docker ss awk grep python3 sha256sum; do
  command -v "$command" >/dev/null || { echo "ERROR: missing $command" >&2; exit 127; }
done
[[ -x "$PYTHON" ]] || { echo "ERROR: AirSim Python is not executable: $PYTHON" >&2; exit 2; }
docker image inspect "$IMAGE_TAG" >/dev/null || { echo "ERROR: image absent: $IMAGE_TAG" >&2; exit 2; }
[[ "$FRAMES" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SWARMCV_LIVE_SHADOW_FRAMES must be a positive integer" >&2; exit 2; }
[[ "$WARMUP_FRAMES" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SWARMCV_LIVE_SHADOW_WARMUP_FRAMES must be a positive integer" >&2; exit 2; }
[[ "$WARMUP_MIN_ODOM" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SWARMCV_LIVE_SHADOW_WARMUP_MIN_ODOM must be a positive integer" >&2; exit 2; }
[[ "$WARMUP_MIN_CLOUD" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SWARMCV_LIVE_SHADOW_WARMUP_MIN_CLOUD must be a positive integer" >&2; exit 2; }
[[ "$WARMUP_MIN_MAP" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SWARMCV_LIVE_SHADOW_WARMUP_MIN_MAP must be a positive integer" >&2; exit 2; }
case "$OBSERVED_START_RESERVATIONS" in
  true) RESERVATION_ARGS="--observed-start-reservations" ;;
  false) RESERVATION_ARGS="" ;;
  *) echo "ERROR: SWARMCV_LIVE_SHADOW_OBSERVED_START_RESERVATIONS must be true or false" >&2; exit 2 ;;
esac
(( FRAMES > WARMUP_FRAMES )) || { echo "ERROR: total frames must exceed pre-goal warmup frames" >&2; exit 2; }
python3 - "$RATE_HZ" "$READINESS_TIMEOUT_S" "$PREDECESSOR_SETTLE_S" "$TRAJECTORY_TIMEOUT_S" <<'PY_VALIDATE'
import math
import sys
try:
    values = [float(value) for value in sys.argv[1:]]
except ValueError as exc:
    raise SystemExit("ERROR: live-shadow rate/time parameters must be numeric") from exc
if not all(math.isfinite(value) for value in values):
    raise SystemExit("ERROR: live-shadow rate/time parameters must be finite")
if values[0] <= 0 or values[1] <= 0 or values[2] < 0 or values[3] <= 0:
    raise SystemExit("ERROR: rate/timeouts must be positive and predecessor settle must be non-negative")
PY_VALIDATE
mkdir -p "$IPC_DIR" "$SHADOW_DIR"

listener_pid() {
  local port="$1" pid=""
  pid="$(ss -ltnp 2>/dev/null | awk -v needle=":${port}" '$4 ~ needle "$" {if (match($0, /pid=[0-9]+/)) print substr($0, RSTART+4, RLENGTH-4)}' | head -1)"
  if [[ -z "$pid" ]]; then
    # `sg docker` can hide ss process metadata even though /proc remains
    # readable. Fall back to the two audited, disjoint Unreal command lines.
    case "$port" in
      41461) pid="$(ps -eo pid=,args= | awk '/UnrealEditor/ && /CitySample\.uproject/ {print $1; exit}')" ;;
      41471) pid="$(ps -eo pid=,args= | awk '/UnrealEditor/ && /isolated_airsim\/settings\.json/ {print $1; exit}')" ;;
    esac
  fi
  printf '%s\n' "$pid"
}

listener_present() {
  local port="$1"
  ss -ltn 2>/dev/null | awk -v needle=":${port}" '$4 ~ needle "$" {found=1} END {exit !found}'
}

listener_present "$COLLECTION_PORT" || { echo "ERROR: existing collection AirSim is not listening on 127.0.0.1:$COLLECTION_PORT" >&2; exit 2; }
listener_present "$PORT" || { echo "ERROR: isolated AirSim is not listening on 127.0.0.1:$PORT" >&2; exit 2; }
COLLECTION_PID_BEFORE="$(listener_pid "$COLLECTION_PORT")"
ISOLATED_PID_BEFORE="$(listener_pid "$PORT")"
[[ -n "$COLLECTION_PID_BEFORE" ]] || { echo "ERROR: cannot identify the existing collection AirSim PID" >&2; exit 2; }
[[ -n "$ISOLATED_PID_BEFORE" ]] || { echo "ERROR: cannot identify the isolated AirSim PID" >&2; exit 2; }
[[ "$COLLECTION_PID_BEFORE" != "$ISOLATED_PID_BEFORE" ]] || { echo "ERROR: AirSim endpoints unexpectedly share one PID" >&2; exit 2; }
ISOLATED_CMD="$(ps -p "$ISOLATED_PID_BEFORE" -o args=)"
COLLECTION_CMD="$(ps -p "$COLLECTION_PID_BEFORE" -o args=)"
[[ "$ISOLATED_CMD" == *"Blocks.uproject"* && "$ISOLATED_CMD" == *"isolated_airsim/settings.json"* ]] || {
  echo "ERROR: port $PORT is not the expected isolated Blocks instance" >&2; exit 2;
}
[[ "$COLLECTION_CMD" == *"CitySample"* ]] || { echo "ERROR: port $COLLECTION_PORT is not the expected collection instance" >&2; exit 2; }

cat > "$RUN_DIR/safety-before.txt" <<SAFETY
collection_port=$COLLECTION_PORT
collection_pid=$COLLECTION_PID_BEFORE
collection_command=$COLLECTION_CMD
isolated_port=$PORT
isolated_pid=$ISOLATED_PID_BEFORE
isolated_command=$ISOLATED_CMD
container_network=none
planner_commands_forwarded_to_airsim=false
vehicle_assignment=$VEHICLE_ASSIGNMENT
vehicle_map=$VEHICLE_MAP_ARGS
formation_slot_assignment=$FORMATION_SLOT_ASSIGNMENT
formation_config_sha256=$FORMATION_CONFIG_SHA256
observed_start_reservations=$OBSERVED_START_RESERVATIONS
SAFETY
cp "$SWARMCV_ROOT/expert/swarm_formation/isolated_airsim/settings.json" "$RUN_DIR/settings.json"
if [[ -n "$OBSTACLE_METADATA" ]]; then
  [[ -f "$OBSTACLE_METADATA" ]] || { echo "ERROR: obstacle metadata not found: $OBSTACLE_METADATA" >&2; exit 2; }
  cp "$OBSTACLE_METADATA" "$RUN_DIR/obstacle.json"
fi

cleanup() {
  local status=$?
  if [[ -n "$READER_PID" ]] && kill -0 "$READER_PID" 2>/dev/null; then
    kill "$READER_PID" 2>/dev/null || true
    wait "$READER_PID" 2>/dev/null || true
  fi
  docker logs "$CONTAINER" > "$RUN_DIR/container.log" 2>&1 || true
  docker inspect "$CONTAINER" > "$RUN_DIR/container-inspect.json" 2>/dev/null || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  rm -f "$SOCKET"
  rmdir "$IPC_DIR" 2>/dev/null || true
  local collection_after isolated_after
  collection_after="$(listener_pid "$COLLECTION_PORT")"
  isolated_after="$(listener_pid "$PORT")"
  cat > "$RUN_DIR/safety-after.txt" <<SAFETY
collection_port=$COLLECTION_PORT
collection_pid_before=$COLLECTION_PID_BEFORE
collection_pid_after=$collection_after
isolated_port=$PORT
isolated_pid_before=$ISOLATED_PID_BEFORE
isolated_pid_after=$isolated_after
existing_collection_same_pid=$([[ "$collection_after" == "$COLLECTION_PID_BEFORE" ]] && echo true || echo false)
isolated_instance_same_pid=$([[ "$isolated_after" == "$ISOLATED_PID_BEFORE" ]] && echo true || echo false)
planner_commands_forwarded_to_airsim=false
SAFETY
  return "$status"
}
trap cleanup EXIT

docker run -d --name "$CONTAINER" --network none \
  -e ROS_HOSTNAME=127.0.0.1 -e ROS_MASTER_URI=http://127.0.0.1:11311 \
  -v "$IPC_DIR:/shadow-ipc" -v "$SHADOW_DIR:/tmp/shadow" \
  -v "$FORMATION_CONFIG_HOST:$FORMATION_CONFIG_CONTAINER:ro" \
  "$IMAGE_TAG" bash -lc \
  "source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; exec roslaunch swarmcv_swarm_formation_adapter three_drone_external.launch triangle_config:=$FORMATION_CONFIG_CONTAINER shadow_log_dir:=/tmp/shadow ground_height:=$GROUND_HEIGHT virtual_floor_height:=$VIRTUAL_FLOOR_HEIGHT virtual_floor_clearance:=$VIRTUAL_FLOOR_CLEARANCE obstacles_inflation:=$OBSTACLES_INFLATION obstacles_inflation_z:=$OBSTACLES_INFLATION_Z obstacle_clearance:=$OBSTACLE_CLEARANCE local_update_range_x:=$LOCAL_UPDATE_RANGE_X goal_topic_0:=/swarmcv/drone_0/formation_goal goal_topic_1:=/swarmcv/drone_1/formation_goal goal_topic_2:=/swarmcv/drone_2/formation_goal" \
  > "$RUN_DIR/container-id.txt"

nodes_ready=false
EXPECTED_NODES=(
  /drone_0_ego_planner_node /drone_1_ego_planner_node /drone_2_ego_planner_node
  /drone_0_traj_server /drone_1_traj_server /drone_2_traj_server
  /local_trajectory_relay /shadow_logger_0 /shadow_logger_1 /shadow_logger_2
)
for _ in {1..120}; do
  if docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list' \
      > "$RUN_DIR/rosnodes-before.txt" 2> "$RUN_DIR/rosnode-before.stderr"; then
    nodes_ready=true
    for node in "${EXPECTED_NODES[@]}"; do
      if ! grep -Fxq "$node" "$RUN_DIR/rosnodes-before.txt"; then
        nodes_ready=false
        break
      fi
    done
    [[ "$nodes_ready" == true ]] && break
  fi
  sleep 0.25
done
[[ "$nodes_ready" == true ]] || { echo "ERROR: expected ROS nodes did not all become ready" >&2; exit 1; }

# Start the only container-side bridge. It has no AirSim package and can only
# connect to the bind-mounted AF_UNIX path. The names here match the isolated
# AirSim instance; no synthetic odometry or cloud publisher is started.
docker exec -d "$CONTAINER" bash -lc \
  "source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; exec python3 /opt/swarmcv/airsim_shadow_bridge/ros_receiver.py --socket /shadow-ipc/airsim-shadow.sock --vehicle-map $VEHICLE_MAP_ARGS --audit /tmp/shadow/bridge_receiver.jsonl --connect-timeout 30 --max-live-age 1.0 > /tmp/shadow/receiver.log 2>&1"

# This host process owns the only AirSim RPC connection. Its implementation is
# read-only and the endpoint is fixed to the isolated Blocks instance.
"$PYTHON" "$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/host_reader.py" \
  --socket "$SOCKET" --ip 127.0.0.1 --port "$PORT" \
  --vehicles ShadowDrone1 ShadowDrone2 ShadowDrone3 --lidar-name ShadowLidar \
  --vehicle-origin-ned ShadowDrone1:0:-3:0 ShadowDrone2:0:0:0 ShadowDrone3:0:3:0 \
  --rate "$RATE_HZ" --max-points 20000 --min-point-enu-z "$MIN_POINT_ENU_Z" --frames "$FRAMES" \
  --audit "$RUN_DIR/host_send.jsonl" --record-frames "$RUN_DIR/observation_frames.jsonl" \
  > "$RUN_DIR/host_reader.log" 2>&1 &
READER_PID=$!

cat > "$RUN_DIR/episode.json" <<EPISODE
{
  "mode": "live_isolated_airsim_read_only_shadow",
  "airsim_endpoint": "127.0.0.1:$PORT",
  "vehicles": ["ShadowDrone1", "ShadowDrone2", "ShadowDrone3"],
  "planner_vehicle_assignment": "$VEHICLE_ASSIGNMENT",
  "vehicle_to_planner_id": $VEHICLE_MAP_JSON,
  "formation_slot_assignment": "$FORMATION_SLOT_ASSIGNMENT",
  "formation_config_sha256": "$FORMATION_CONFIG_SHA256",
  "lidar": "ShadowLidar",
  "rate_hz": $RATE_HZ,
  "requested_frames": $FRAMES,
  "pre_goal_warmup_frames": $WARMUP_FRAMES,
  "pre_goal_min_odom_messages_per_drone": $WARMUP_MIN_ODOM,
  "pre_goal_min_cloud_messages_per_drone": $WARMUP_MIN_CLOUD,
  "pre_goal_min_map_messages_per_drone": $WARMUP_MIN_MAP,
  "pre_goal_readiness_timeout_s": $READINESS_TIMEOUT_S,
  "goal_dispatch_mode": "staged_private_goal_topics",
  "observed_start_reservations_enabled": $OBSERVED_START_RESERVATIONS,
  "reservation_source": "real_bridge_odometry",
  "reservation_handoff_mode": "atomic_real_trajectory_replacement",
  "predecessor_settle_s_before_drone_2": $PREDECESSOR_SETTLE_S,
  "trajectory_timeout_s": $TRAJECTORY_TIMEOUT_S,
  "goal_center_enu_m": [$GOAL_X, $GOAL_Y, $GOAL_Z],
  "planner_ground_height_enu_m": $GROUND_HEIGHT,
  "planner_virtual_floor_height_enu_m": $VIRTUAL_FLOOR_HEIGHT,
  "planner_virtual_floor_clearance_m": $VIRTUAL_FLOOR_CLEARANCE,
  "lidar_min_point_enu_z_m": $MIN_POINT_ENU_Z,
  "planner_obstacles_inflation_m": $OBSTACLES_INFLATION,
  "planner_obstacles_inflation_z_m": $OBSTACLES_INFLATION_Z,
  "planner_obstacle_clearance_m": $OBSTACLE_CLEARANCE,
  "planner_local_update_range_x_m": $LOCAL_UPDATE_RANGE_X,
  "synthetic_odom_or_cloud": false,
  "docker_network_mode": "none",
  "planner_commands_forwarded_to_airsim": false
}
EPISODE

# Gate 1: enough consecutive, fresh, read-only AirSim frames must reach the ROS
# bridge before any planner receives a goal. No synthetic input is accepted.
receiver_ready=false
for _ in {1..400}; do
  rows=0
  [[ -f "$SHADOW_DIR/bridge_receiver.jsonl" ]] && rows="$(wc -l < "$SHADOW_DIR/bridge_receiver.jsonl")"
  if (( rows >= WARMUP_FRAMES )); then
    receiver_ready=true
    break
  fi
  if ! kill -0 "$READER_PID" 2>/dev/null; then
    break
  fi
  sleep 0.25
done
[[ "$receiver_ready" == true ]] || { echo "ERROR: live bridge did not publish $WARMUP_FRAMES warmup frames" >&2; exit 1; }

python3 - "$SHADOW_DIR/bridge_receiver.jsonl" "$RUN_DIR/host_send.jsonl" "$RUN_DIR/transport-readiness.json" "$WARMUP_FRAMES" "$RATE_HZ" "$WARMUP_MIN_CLOUD" <<'PY_TRANSPORT'
import json
from pathlib import Path
import sys
import time

receiver_path = Path(sys.argv[1])
host_path = Path(sys.argv[2])
output = Path(sys.argv[3])
warmup_frames = int(sys.argv[4])
rate_hz = float(sys.argv[5])
minimum_lidar_timestamp_updates = min(warmup_frames, int(sys.argv[6]))
receiver_rows = [json.loads(line) for line in receiver_path.read_text(encoding="utf-8").splitlines() if line.strip()]
host_rows = [json.loads(line) for line in host_path.read_text(encoding="utf-8").splitlines() if line.strip()]
window = receiver_rows[-warmup_frames:]
host_by_sequence = {row.get("sequence"): row for row in host_rows}
vehicles = ("ShadowDrone1", "ShadowDrone2", "ShadowDrone3")
sequences = [row.get("sequence") for row in window]
sequence_contiguous = len(sequences) == warmup_frames and all(
    right == left + 1 for left, right in zip(sequences, sequences[1:])
)
lidar_timestamp_stats = {}
lidar_progress = {}
lidar_strictly_increasing = {}
for vehicle in vehicles:
    timestamps = [
        int(row.get("lidar_timestamp_ns_by_vehicle", {}).get(vehicle, -1))
        for row in window
    ]
    nondecreasing = all(right >= left for left, right in zip(timestamps, timestamps[1:]))
    strictly_increasing = all(right > left for left, right in zip(timestamps, timestamps[1:]))
    distinct_count = len(set(timestamps))
    lidar_progress[vehicle] = (
        len(window) == warmup_frames
        and all(timestamp >= 0 for timestamp in timestamps)
        and nondecreasing
        and distinct_count >= minimum_lidar_timestamp_updates
    )
    lidar_strictly_increasing[vehicle] = strictly_increasing
    lidar_timestamp_stats[vehicle] = {
        "distinct_timestamp_count": distinct_count,
        "strict_advance_count": sum(
            right > left for left, right in zip(timestamps, timestamps[1:])
        ),
        "duplicate_adjacent_count": sum(
            right == left for left, right in zip(timestamps, timestamps[1:])
        ),
        "reverse_count": sum(
            right < left for left, right in zip(timestamps, timestamps[1:])
        ),
    }
transport_ages = []
for row in window:
    host = host_by_sequence.get(row.get("sequence"), {})
    if isinstance(host.get("host_timestamp_ns"), int) and isinstance(row.get("received_wall_time_ns"), int):
        transport_ages.append((row["received_wall_time_ns"] - host["host_timestamp_ns"]) / 1e9)
latest_age_s = (
    (time.time_ns() - int(window[-1]["received_wall_time_ns"])) / 1e9
    if window and isinstance(window[-1].get("received_wall_time_ns"), int)
    else None
)
max_latest_age_s = max(2.0, 3.0 / rate_hz)
checks = {
    "enough_frames": len(window) == warmup_frames,
    "sequence_contiguous": sequence_contiguous,
    "host_sequences_present": len(transport_ages) == warmup_frames,
    "source_is_airsim_read_only": all(row.get("source") == "airsim_read_only" for row in window),
    "never_forwarded_to_airsim": all(row.get("forwarded_to_airsim") is False for row in window),
    "all_vehicle_clouds_nonempty": all(
        all(int(row.get("point_count_by_vehicle", {}).get(vehicle, 0)) > 0 for vehicle in vehicles)
        for row in window
    ),
    "lidar_timestamps_progress": all(lidar_progress.values()),
    "transport_age_is_sane": len(transport_ages) == warmup_frames and all(-0.1 <= age <= 1.0 for age in transport_ages),
    "latest_frame_is_fresh": latest_age_s is not None and -0.1 <= latest_age_s <= max_latest_age_s,
}
result = {
    "status": "passed" if all(checks.values()) else "failed",
    "warmup_frames_required": warmup_frames,
    "warmup_frames_checked": len(window),
    "sequence_first": sequences[0] if sequences else None,
    "sequence_last": sequences[-1] if sequences else None,
    "checks": checks,
    "minimum_distinct_lidar_timestamps_per_vehicle": minimum_lidar_timestamp_updates,
    "lidar_timestamp_progress_by_vehicle": lidar_progress,
    "lidar_timestamp_strictly_increasing_by_vehicle": lidar_strictly_increasing,
    "lidar_timestamp_stats_by_vehicle": lidar_timestamp_stats,
    "transport_frame_age_s": {
        "min": min(transport_ages) if transport_ages else None,
        "max": max(transport_ages) if transport_ages else None,
        "mean": sum(transport_ages) / len(transport_ages) if transport_ages else None,
    },
    "latest_frame_wall_age_s": latest_age_s,
    "maximum_latest_frame_wall_age_s": max_latest_age_s,
    "read_only": True,
}
output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2, sort_keys=True))
if result["status"] != "passed":
    raise SystemExit(1)
PY_TRANSPORT

# Gate 2: verify that each planner has consumed finite real odometry, non-empty
# LiDAR, and at least one non-empty inflated occupancy map before goal release.
docker exec "$CONTAINER" bash -lc \
  "source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosrun swarmcv_swarm_formation_adapter live_shadow_readiness_probe.py --output /tmp/shadow/live-readiness.json --timeout $READINESS_TIMEOUT_S --min-odom $WARMUP_MIN_ODOM --min-cloud $WARMUP_MIN_CLOUD --min-map $WARMUP_MIN_MAP" \
  > "$RUN_DIR/readiness-probe.log" 2>&1

# Gate 3: release the same center goal on private topics in sequence. When
# explicitly enabled, stationary reservations are derived only from the real
# bridge odometry. Each reservation remains present through goal release, then
# is atomically replaced by that planner's first real PolyTraj. PositionCommand
# remains log-only and is never returned to AirSim.
docker exec "$CONTAINER" bash -lc \
  "source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosrun swarmcv_swarm_formation_adapter staged_formation_goal_publisher.py --goal-x $GOAL_X --goal-y $GOAL_Y --goal-z $GOAL_Z --output /tmp/shadow/staged-goal.json --trajectory-timeout $TRAJECTORY_TIMEOUT_S --predecessor-settle $PREDECESSOR_SETTLE_S $RESERVATION_ARGS" \
  > "$RUN_DIR/goal-publish.log" 2>&1

wait "$READER_PID"
READER_PID=""
sleep 2

docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rosnode list' > "$RUN_DIR/rosnodes-after.txt" 2>&1 || true
docker exec "$CONTAINER" bash -lc 'source /opt/ros/noetic/setup.bash; source /workspace/devel/setup.bash; rostopic list' > "$RUN_DIR/topics-after.txt" 2>&1 || true
docker logs "$CONTAINER" > "$RUN_DIR/container-precheck.log" 2>&1 || true

FIRST_FAILURES="$(grep -c 'Failed to generate the first trajectory' "$RUN_DIR/container-precheck.log" || true)"
INITIAL_EXECUTIONS="$(grep -c 'SEQUENTIAL_START to EXEC_TRAJ' "$RUN_DIR/container-precheck.log" || true)"
REPLAN_EXECUTIONS="$(grep -c 'REPLAN_TRAJ to EXEC_TRAJ' "$RUN_DIR/container-precheck.log" || true)"

python3 - "$RUN_DIR" "$FRAMES" "$FIRST_FAILURES" "$INITIAL_EXECUTIONS" "$REPLAN_EXECUTIONS" <<'PY'
import json
import math
from pathlib import Path
import sys

run_dir = Path(sys.argv[1])
expected_frames = int(sys.argv[2])
first_failures = int(sys.argv[3])
initial_exec = int(sys.argv[4])
replan_exec = int(sys.argv[5])
shadow = run_dir / "shadow"

def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def read_json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

host_rows = read_jsonl(run_dir / "host_send.jsonl")
receiver_rows = read_jsonl(shadow / "bridge_receiver.jsonl")
transport_readiness = read_json(run_dir / "transport-readiness.json")
live_readiness = read_json(shadow / "live-readiness.json")
staged_goal = read_json(shadow / "staged-goal.json")
episode = read_json(run_dir / "episode.json")
recorded_frame_count = sum(1 for line in (run_dir / "observation_frames.jsonl").open(encoding="utf-8") if line.strip())
sequences = [row.get("sequence") for row in receiver_rows]
command_counts = {}
finite_counts = {}
for index in range(3):
    rows = read_jsonl(shadow / ("drone_%d_position_commands.jsonl" % index))
    command_counts[str(index)] = len(rows)
    finite_counts[str(index)] = sum(row.get("finite") is True for row in rows)

ages = []
for row in receiver_rows:
    host_ns = next((item.get("host_timestamp_ns") for item in host_rows if item.get("sequence") == row.get("sequence")), None)
    received_ns = row.get("received_wall_time_ns")
    if isinstance(host_ns, int) and isinstance(received_ns, int):
        ages.append((received_ns - host_ns) / 1e9)

transport_ok = (
    len(host_rows) == expected_frames
    and recorded_frame_count == expected_frames
    and len(receiver_rows) == expected_frames
    and sequences == list(range(expected_frames))
    and all(row.get("source") == "airsim_read_only" for row in receiver_rows)
    and all(row.get("forwarded_to_airsim") is False for row in receiver_rows)
    and all(all(int(count) > 0 for count in row.get("point_count_by_vehicle", {}).values()) for row in receiver_rows)
    and transport_readiness.get("status") == "passed"
    and live_readiness.get("status") == "passed"
    and staged_goal.get("status") == "passed"
)
commands_complete = all(command_counts[str(i)] > 0 for i in range(3))
commands_finite = all(command_counts[str(i)] == finite_counts[str(i)] for i in range(3))
if transport_ok and commands_complete and commands_finite:
    status = "passed_with_transient_retries" if first_failures else "passed"
elif transport_ok:
    status = "transport_passed_planning_no_complete_output"
else:
    status = "failed"

last = receiver_rows[-1] if receiver_rows else {}
result = {
    "status": status,
    "gate": "C_live_isolated_airsim_full_shadow_episode",
    "frames_sent": len(host_rows),
    "frames_received": len(receiver_rows),
    "full_observation_frames_recorded": recorded_frame_count,
    "full_observation_frames_path": "observation_frames.jsonl",
    "sequences_strictly_monotonic": sequences == list(range(len(receiver_rows))),
    "last_point_count_by_vehicle": last.get("point_count_by_vehicle", {}),
    "collision_seen_by_vehicle": {
        name: any(row.get("collision_by_vehicle", {}).get(name) is True for row in receiver_rows)
        for name in ("ShadowDrone1", "ShadowDrone2", "ShadowDrone3")
    },
    "receiver_frame_age_s": {
        "min": min(ages) if ages else None,
        "max": max(ages) if ages else None,
        "mean": sum(ages) / len(ages) if ages else None,
    },
    "finite_position_command_count_by_drone": finite_counts,
    "total_position_command_count_by_drone": command_counts,
    "planner_first_trajectory_failure_count": first_failures,
    "planner_initial_execution_transition_count": initial_exec,
    "planner_replan_execution_transition_count": replan_exec,
    "pre_goal_transport_readiness_passed": transport_readiness.get("status") == "passed",
    "pre_goal_readiness_passed": live_readiness.get("status") == "passed",
    "pre_goal_readiness_counts_by_drone": live_readiness.get("counts_by_drone", {}),
    "goal_dispatch_passed": staged_goal.get("status") == "passed",
    "goal_dispatch_mode": staged_goal.get("dispatch_mode"),
    "goal_published_wall_time_ns_by_drone": staged_goal.get("goal_published_wall_time_ns_by_drone", {}),
    "first_trajectory_wall_time_ns_by_drone": staged_goal.get("first_trajectory_wall_time_ns_by_drone", {}),
    "first_trajectory_wait_s_by_drone": staged_goal.get("first_trajectory_wait_s_by_drone", {}),
    "predecessor_settle_s_before_drone_2": staged_goal.get("predecessor_settle_s_before_drone_2"),
    "observed_start_reservations_enabled": staged_goal.get("observed_start_reservations_enabled", False),
    "reservation_kind": staged_goal.get("reservation_kind"),
    "reservation_odom_topics_by_drone": staged_goal.get("reservation_odom_topics_by_drone", {}),
    "observed_start_position_enu_m_by_drone": staged_goal.get("observed_start_position_enu_m_by_drone", {}),
    "observed_odom_message_count_by_drone": staged_goal.get("observed_odom_message_count_by_drone", {}),
    "reservation_publish_count_by_drone": staged_goal.get("reservation_publish_count_by_drone", {}),
    "reservation_stopped_wall_time_ns_by_drone": staged_goal.get("reservation_stopped_wall_time_ns_by_drone", {}),
    "reservation_handoff_mode": staged_goal.get("reservation_handoff_mode"),
    "reservation_handoff_wall_time_ns_by_drone": staged_goal.get("reservation_handoff_wall_time_ns_by_drone", {}),
    "reservation_handoff_republish_count_by_drone": staged_goal.get("reservation_handoff_republish_count_by_drone", {}),
    "first_relayed_after_handoff_wall_time_ns_by_drone": staged_goal.get("first_relayed_after_handoff_wall_time_ns_by_drone", {}),
    "planner_vehicle_assignment": episode.get("planner_vehicle_assignment"),
    "vehicle_to_planner_id": episode.get("vehicle_to_planner_id", {}),
    "formation_slot_assignment": episode.get("formation_slot_assignment"),
    "formation_config_sha256": episode.get("formation_config_sha256"),
    "real_airsim_observations": True,
    "synthetic_odom_or_cloud": False,
    "planner_ground_height_enu_m": episode["planner_ground_height_enu_m"],
    "planner_virtual_floor_height_enu_m": episode["planner_virtual_floor_height_enu_m"],
    "planner_virtual_floor_clearance_m": episode["planner_virtual_floor_clearance_m"],
    "lidar_min_point_enu_z_m": episode["lidar_min_point_enu_z_m"],
    "planner_obstacles_inflation_m": episode["planner_obstacles_inflation_m"],
    "planner_obstacles_inflation_z_m": episode["planner_obstacles_inflation_z_m"],
    "planner_obstacle_clearance_m": episode["planner_obstacle_clearance_m"],
    "planner_local_update_range_x_m": episode["planner_local_update_range_x_m"],
    "docker_network_mode": "none",
    "unix_domain_socket_only": True,
    "planner_commands_forwarded_to_airsim": False,
    "existing_collection_modified": False,
    "note": "PositionCommand is a recorded shadow reference only; it was not executed by AirSim.",
}
(run_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2, sort_keys=True))
if not transport_ok:
    raise SystemExit(1)
PY

printf 'RUN_DIR=%s\n' "$RUN_DIR"
