#!/usr/bin/env python3
"""Release one formation-center goal to three planners in safe sequence.

Optionally, the node publishes short-lived stationary ``PolyTraj`` reservations
for every vehicle from the real bridge odometry observed before goal release.
A reservation remains active while that vehicle receives its private goal.  The
planner ignores its own broadcast trajectory, so the reservation cannot block
its first plan.  As soon as the private real trajectory arrives, this node
atomically stops the stationary publisher and republishes that exact real
trajectory on the broadcast topic.  Other planners therefore see either the
real observed start reservation or a real planner trajectory, never a gap.
This uses no fabricated odometry/cloud data and has no AirSim command path.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import threading
import time
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple


DRONE_IDS = (0, 1, 2)
ODOM_TOPIC_TEMPLATE = "/swarmcv/drone_%d/odom"
RESERVATION_TOPIC = "/broadcast_traj_to_planner"


def write_result(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def constant_quintic_coefficients(position: float) -> List[float]:
    """Return upstream's descending-power coefficients for a fixed position."""
    value = float(position)
    if not math.isfinite(value):
        raise ValueError("reservation position must be finite")
    return [0.0, 0.0, 0.0, 0.0, 0.0, value]


def validate_observed_positions(
    positions: Mapping[int, Sequence[float]], drone_ids: Iterable[int] = DRONE_IDS
) -> Dict[int, Tuple[float, float, float]]:
    """Validate and normalize one real observed xyz position per drone."""
    normalized = {}
    for drone_id in drone_ids:
        if drone_id not in positions:
            raise ValueError("missing observed position for drone_%d" % drone_id)
        xyz = tuple(float(value) for value in positions[drone_id])
        if len(xyz) != 3 or not all(math.isfinite(value) for value in xyz):
            raise ValueError("invalid observed position for drone_%d" % drone_id)
        normalized[drone_id] = xyz
    return normalized


def reservation_active_ids(drone_ids: Iterable[int], released_ids: Iterable[int]) -> List[int]:
    """Return the deterministic set of vehicles that still need reservations."""
    released = set(released_ids)
    return [drone_id for drone_id in drone_ids if drone_id not in released]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal-x", type=float, required=True)
    parser.add_argument("--goal-y", type=float, required=True)
    parser.add_argument("--goal-z", type=float, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trajectory-timeout", type=float, default=15.0)
    parser.add_argument("--predecessor-settle", type=float, default=1.5)
    parser.add_argument("--publish-count", type=int, default=1)
    parser.add_argument(
        "--observed-start-reservations",
        action="store_true",
        help="publish stationary PolyTraj reservations derived from real bridge odometry",
    )
    parser.add_argument("--reservation-duration", type=float, default=30.0)
    parser.add_argument("--reservation-rate", type=float, default=20.0)
    parser.add_argument("--reservation-warmup", type=float, default=0.5)
    parser.add_argument("--reservation-odom-timeout", type=float, default=5.0)
    parser.add_argument("--reservation-replacement-settle", type=float, default=0.1)
    args = parser.parse_args()
    if args.trajectory_timeout <= 0 or args.predecessor_settle < 0 or args.publish_count <= 0:
        raise SystemExit("invalid timeout, settle time, or publish count")
    if (
        args.reservation_duration <= 0
        or args.reservation_rate < 5.0
        or args.reservation_warmup < 0.3
        or args.reservation_odom_timeout <= 0
        or args.reservation_replacement_settle < 0.05
    ):
        raise SystemExit("invalid reservation duration, rate, warmup, or odometry timeout")

    import rospy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from traj_utils.msg import PolyTraj

    rospy.init_node("staged_formation_goal_publisher", anonymous=True)
    lock = threading.Lock()
    goal_published_wall_time_ns = {}
    first_trajectory_wall_time_ns = {}
    first_trajectory_messages = {}
    first_relayed_real_trajectory_wall_time_ns = {}
    first_relayed_after_handoff_wall_time_ns = {}
    relayed_real_trajectory_count = {str(index): 0 for index in DRONE_IDS}
    trajectory_count = {str(index): 0 for index in DRONE_IDS}
    latest_odom_positions: MutableMapping[int, Tuple[float, float, float]] = {}
    latest_odom_wall_time_ns: MutableMapping[int, int] = {}
    odom_message_count = {str(index): 0 for index in DRONE_IDS}
    reservation_handoff_wall_time_ns = {}
    reservation_handoff_republish_count = {str(index): 0 for index in DRONE_IDS}

    def trajectory_callback(message, index):
        key = str(index)
        with lock:
            trajectory_count[key] += 1
            # Ignore any pre-goal traffic. Only a trajectory emitted after this
            # private goal was released can satisfy the stage barrier.
            if key in goal_published_wall_time_ns and key not in first_trajectory_wall_time_ns:
                first_trajectory_wall_time_ns[key] = time.time_ns()
                first_trajectory_messages[key] = message

    def relayed_trajectory_callback(message):
        index = int(message.drone_id)
        if index not in DRONE_IDS or int(message.traj_id) < 0:
            return
        key = str(index)
        with lock:
            relayed_real_trajectory_count[key] += 1
            if key in goal_published_wall_time_ns and key not in first_relayed_real_trajectory_wall_time_ns:
                first_relayed_real_trajectory_wall_time_ns[key] = time.time_ns()
            if key in reservation_handoff_wall_time_ns and key not in first_relayed_after_handoff_wall_time_ns:
                first_relayed_after_handoff_wall_time_ns[key] = time.time_ns()

    def odom_callback(message, index):
        xyz = (
            float(message.pose.pose.position.x),
            float(message.pose.pose.position.y),
            float(message.pose.pose.position.z),
        )
        if not all(math.isfinite(value) for value in xyz):
            return
        with lock:
            latest_odom_positions[index] = xyz
            latest_odom_wall_time_ns[index] = time.time_ns()
            odom_message_count[str(index)] += 1

    trajectory_subscribers = [
        rospy.Subscriber(
            "/drone_%d_planning/trajectory" % index,
            PolyTraj,
            trajectory_callback,
            callback_args=index,
            queue_size=20,
        )
        for index in DRONE_IDS
    ]
    odom_subscribers = []
    relayed_trajectory_subscriber = None
    if args.observed_start_reservations:
        relayed_trajectory_subscriber = rospy.Subscriber(
            RESERVATION_TOPIC,
            PolyTraj,
            relayed_trajectory_callback,
            queue_size=100,
            tcp_nodelay=True,
        )
        odom_subscribers = [
            rospy.Subscriber(
                ODOM_TOPIC_TEMPLATE % index,
                Odometry,
                odom_callback,
                callback_args=index,
                queue_size=10,
                tcp_nodelay=True,
            )
            for index in DRONE_IDS
        ]
    goal_publishers = [
        rospy.Publisher(
            "/swarmcv/drone_%d/formation_goal" % index,
            PoseStamped,
            queue_size=1,
            latch=True,
        )
        for index in DRONE_IDS
    ]
    reservation_publisher = None
    if args.observed_start_reservations:
        reservation_publisher = rospy.Publisher(RESERVATION_TOPIC, PolyTraj, queue_size=100)

    def base_result(status, failure_reason=None):
        with lock:
            observed = {
                str(index): list(latest_odom_positions[index])
                for index in DRONE_IDS
                if index in latest_odom_positions
            }
            observed_wall_times = {
                str(index): latest_odom_wall_time_ns[index]
                for index in DRONE_IDS
                if index in latest_odom_wall_time_ns
            }
        return {
            "status": status,
            "failure_reason": failure_reason,
            "goal_center_enu_m": [args.goal_x, args.goal_y, args.goal_z],
            "subscriber_connections_by_drone": {
                str(index): goal_publishers[index].get_num_connections() for index in DRONE_IDS
            },
            "observed_start_reservations_enabled": args.observed_start_reservations,
            "reservation_topic": RESERVATION_TOPIC if args.observed_start_reservations else None,
            "reservation_odom_topics_by_drone": {
                str(index): ODOM_TOPIC_TEMPLATE % index for index in DRONE_IDS
            }
            if args.observed_start_reservations
            else {},
            "observed_start_position_enu_m_by_drone": observed,
            "observed_odom_wall_time_ns_by_drone": observed_wall_times,
            "observed_odom_message_count_by_drone": dict(odom_message_count),
            "synthetic_odom_or_cloud": False,
            "planner_commands_forwarded_to_airsim": False,
            "direct_airsim_dependency": False,
        }

    connection_deadline = time.monotonic() + args.trajectory_timeout
    while not rospy.is_shutdown() and time.monotonic() < connection_deadline:
        goals_connected = all(publisher.get_num_connections() > 0 for publisher in goal_publishers)
        reservations_connected = (
            not args.observed_start_reservations
            or reservation_publisher.get_num_connections() >= len(DRONE_IDS) + 1
        )
        if goals_connected and reservations_connected:
            break
        rospy.sleep(0.02)
    goals_connected = all(publisher.get_num_connections() > 0 for publisher in goal_publishers)
    reservations_connected = (
        not args.observed_start_reservations
        or reservation_publisher.get_num_connections() >= len(DRONE_IDS) + 1
    )
    if not goals_connected or not reservations_connected:
        reason = "goal subscribers unavailable"
        if goals_connected and not reservations_connected:
            reason = "reservation planner subscribers unavailable"
        result = base_result("subscriber_timeout", reason)
        result["reservation_subscriber_connections"] = (
            reservation_publisher.get_num_connections() if reservation_publisher else 0
        )
        write_result(args.output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        raise SystemExit(1)

    observed_start_positions = {}
    if args.observed_start_reservations:
        odom_deadline = time.monotonic() + args.reservation_odom_timeout
        while not rospy.is_shutdown() and time.monotonic() < odom_deadline:
            with lock:
                if all(index in latest_odom_positions for index in DRONE_IDS):
                    observed_start_positions = validate_observed_positions(dict(latest_odom_positions))
                    break
            rospy.sleep(0.02)
        if not observed_start_positions:
            result = base_result("reservation_odom_timeout", "not all real bridge odometry arrived")
            write_result(args.output, result)
            print(json.dumps(result, indent=2, sort_keys=True))
            raise SystemExit(1)

    active_reservations = set(DRONE_IDS if args.observed_start_reservations else ())
    reservation_publish_count = {str(index): 0 for index in DRONE_IDS}
    reservation_stopped_wall_time_ns = {}
    reservation_first_publish_wall_time_ns = {}
    reservation_last_publish_wall_time_ns = {}
    reservation_stop_event = threading.Event()

    def make_reservation_message(index):
        xyz = observed_start_positions[index]
        message = PolyTraj()
        message.drone_id = index
        message.traj_id = -1000 - index
        message.start_time = rospy.Time.now()
        message.order = 5
        message.coef_x = constant_quintic_coefficients(xyz[0])
        message.coef_y = constant_quintic_coefficients(xyz[1])
        message.coef_z = constant_quintic_coefficients(xyz[2])
        message.duration = [args.reservation_duration]
        return message

    def reservation_loop():
        period = 1.0 / args.reservation_rate
        while not rospy.is_shutdown() and not reservation_stop_event.is_set():
            cycle_started = time.monotonic()
            for index in DRONE_IDS:
                with lock:
                    if index not in active_reservations:
                        continue
                    reservation_publisher.publish(make_reservation_message(index))
                    published_ns = time.time_ns()
                    key = str(index)
                    reservation_publish_count[key] += 1
                    reservation_first_publish_wall_time_ns.setdefault(key, published_ns)
                    reservation_last_publish_wall_time_ns[key] = published_ns
            reservation_stop_event.wait(max(0.0, period - (time.monotonic() - cycle_started)))

    reservation_thread = None
    if args.observed_start_reservations:
        reservation_thread = threading.Thread(
            target=reservation_loop, name="observed-start-reservations", daemon=True
        )
        reservation_thread.start()
        warmup_deadline = time.monotonic() + args.reservation_warmup
        while not rospy.is_shutdown() and time.monotonic() < warmup_deadline:
            rospy.sleep(0.02)
        with lock:
            warmed = all(reservation_publish_count[str(index)] >= 2 for index in DRONE_IDS)
        if not warmed:
            reservation_stop_event.set()
            reservation_thread.join(timeout=1.0)
            result = base_result("reservation_warmup_failed", "fewer than two publishes per drone")
            result["reservation_publish_count_by_drone"] = reservation_publish_count
            write_result(args.output, result)
            print(json.dumps(result, indent=2, sort_keys=True))
            raise SystemExit(1)

    stage_wait_s = {}
    status = "passed"
    failure_reason = None

    def publish_goal(index):
        message = PoseStamped()
        message.header.frame_id = "world"
        message.pose.position.x = args.goal_x
        message.pose.position.y = args.goal_y
        message.pose.position.z = args.goal_z
        message.pose.orientation.w = 1.0
        key = str(index)
        with lock:
            goal_published_wall_time_ns[key] = time.time_ns()
        rate = rospy.Rate(20)
        for publish_index in range(args.publish_count):
            message.header.stamp = rospy.Time.now()
            goal_publishers[index].publish(message)
            if publish_index + 1 < args.publish_count:
                rate.sleep()

    def wait_for_first_trajectory(index):
        started = time.monotonic()
        deadline = started + args.trajectory_timeout
        key = str(index)
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            with lock:
                private_ready = key in first_trajectory_wall_time_ns
                if private_ready:
                    stage_wait_s[key] = (
                        first_trajectory_wall_time_ns[key] - goal_published_wall_time_ns[key]
                    ) / 1e9
                    break
            rospy.sleep(0.01)
        else:
            stage_wait_s[key] = time.monotonic() - started
            return False
        if args.observed_start_reservations:
            # Lock exclusion makes the handoff transactional: after removing
            # this ID, the reservation loop can never publish another negative
            # trajectory. Republishing the exact private planner message then
            # leaves every other planner with a real trajectory as its newest
            # state for this vehicle.
            with lock:
                active_reservations.discard(index)
                reservation_stopped_wall_time_ns[key] = time.time_ns()
                reservation_handoff_wall_time_ns[key] = time.time_ns()
                reservation_publisher.publish(first_trajectory_messages[key])
                reservation_handoff_republish_count[key] += 1
            while not rospy.is_shutdown() and time.monotonic() < deadline:
                with lock:
                    if key in first_relayed_after_handoff_wall_time_ns:
                        break
                rospy.sleep(0.01)
            else:
                return False
            rospy.sleep(args.reservation_replacement_settle)
        return True

    try:
        for index in DRONE_IDS:
            if index == 2 and args.predecessor_settle > 0:
                rospy.sleep(args.predecessor_settle)
            publish_goal(index)
            if not wait_for_first_trajectory(index):
                status = "trajectory_timeout"
                failure_reason = "drone_%d emitted no first trajectory" % index
                break
    finally:
        reservation_stop_event.set()
        if reservation_thread is not None:
            reservation_thread.join(timeout=1.0)

    result = base_result(status, failure_reason)
    result.update(
        {
            "dispatch_mode": "staged_private_goal_topics",
            "predecessor_settle_s_before_drone_2": args.predecessor_settle,
            "goal_published_wall_time_ns_by_drone": goal_published_wall_time_ns,
            "first_trajectory_wall_time_ns_by_drone": first_trajectory_wall_time_ns,
            "first_trajectory_wait_s_by_drone": stage_wait_s,
            "trajectory_count_by_drone_at_exit": trajectory_count,
            "relayed_real_trajectory_count_by_drone_at_exit": relayed_real_trajectory_count,
            "first_relayed_real_trajectory_wall_time_ns_by_drone": first_relayed_real_trajectory_wall_time_ns,
            "reservation_kind": "observed_stationary_polytraj"
            if args.observed_start_reservations
            else None,
            "reservation_duration_s": args.reservation_duration
            if args.observed_start_reservations
            else None,
            "reservation_rate_hz": args.reservation_rate
            if args.observed_start_reservations
            else None,
            "reservation_warmup_s": args.reservation_warmup
            if args.observed_start_reservations
            else None,
            "reservation_replacement_settle_s": args.reservation_replacement_settle
            if args.observed_start_reservations
            else None,
            "reservation_handoff_mode": "atomic_real_trajectory_replacement"
            if args.observed_start_reservations
            else None,
            "reservation_handoff_wall_time_ns_by_drone": reservation_handoff_wall_time_ns,
            "reservation_handoff_republish_count_by_drone": reservation_handoff_republish_count,
            "first_relayed_after_handoff_wall_time_ns_by_drone": first_relayed_after_handoff_wall_time_ns,
            "reservation_publish_count_by_drone": reservation_publish_count,
            "reservation_first_publish_wall_time_ns_by_drone": reservation_first_publish_wall_time_ns,
            "reservation_last_publish_wall_time_ns_by_drone": reservation_last_publish_wall_time_ns,
            "reservation_stopped_wall_time_ns_by_drone": reservation_stopped_wall_time_ns,
            "reservation_active_ids_at_exit": reservation_active_ids(
                DRONE_IDS, [int(key) for key in reservation_stopped_wall_time_ns]
            ),
            "reservation_coefficients_are_constant_quintic": args.observed_start_reservations,
            "airsim_dependency": False,
        }
    )
    write_result(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
