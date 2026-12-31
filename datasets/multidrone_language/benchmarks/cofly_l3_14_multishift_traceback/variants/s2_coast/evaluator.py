"""Role-agnostic, observation-driven CoFly-S L3-14 (S2 Coast) evaluator."""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
DATA = next(p for p in BENCH_DIR.parents if p.name == "multidrone_language")
if str(DATA / "service") not in sys.path:
    sys.path.insert(0, str(DATA / "service"))

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_task_spec(path=None):
    return load_json(path or (BENCH_DIR / "task_spec.json"))


def configure_task(task, *, alarm_order=None):
    out = copy.deepcopy(task)
    if alarm_order is not None:
        order = list(alarm_order)
        if len(order) != 3 or set(order) != set(out["alarm_candidates"]):
            raise ValueError(f"alarm_order must be permutation of {out['alarm_candidates']}, got {order}")
        out["alarm_order"] = order
        out["expected_earliest_station"] = order[0]
    return out


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def norm(v):
    return math.sqrt(sum(c * c for c in v))


def dist_xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist_3d(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    sr, cr = math.sin(r), math.cos(r)
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def quat_to_rot(q):
    x, y, z, w = [float(v) for v in q]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def point_in_camera_frame(cam, target_ned):
    pos = cam["position_world_ned_m"]
    rot = quat_to_rot(cam["quaternion_xyzw"])
    rel = [target_ned[i] - pos[i] for i in range(3)]
    fwd = sum(rel[i] * rot[i][0] for i in range(3))
    right = sum(rel[i] * rot[i][1] for i in range(3))
    down = sum(rel[i] * rot[i][2] for i in range(3))
    if fwd <= 1.0:
        return False
    hfov = math.radians(float(cam["hfov_deg"]))
    if "width_px" in cam and "height_px" in cam:
        w_px, h_px = float(cam["width_px"]), float(cam["height_px"])
    else:
        w_px, h_px = [float(v) for v in cam["size_px"]]
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * h_px / w_px)
    return (
        abs(math.atan2(right, fwd)) <= hfov / 2.0
        and abs(math.atan2(down, fwd)) <= vfov / 2.0
    )


def compute_downwash_pairs(agents, c):
    pairs = []
    pos = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    for a, b in itertools.combinations(NAMES, 2):
        dz = pos[b][2] - pos[a][2]
        d_xy = dist_xy(pos[a], pos[b])
        if abs(dz) > c["downwash_z_same_layer_m"]:
            if dz > 0 and dz <= c["downwash_h_dw_m"] and d_xy < c["downwash_r_dw_m"]:
                pairs.append((a, b, dz, d_xy))
            elif dz < 0 and (-dz) <= c["downwash_h_dw_m"] and d_xy < c["downwash_r_dw_m"]:
                pairs.append((b, a, -dz, d_xy))
    return pairs


def _unordered_2v2_partitions():
    out = []
    rest = NAMES[1:]
    for peer in rest:
        pa = (NAMES[0], peer)
        pb = tuple(n for n in rest if n != peer)
        out.append((pa, pb))
    return out


def frame_metrics(task, agents, *, pair_a=("Drone1", "Drone2"), pair_b=("Drone3", "Drone4"), lane_sign=None):
    """Per-frame observation, South-to-North (+X) relay progress, and Y-lane separation metrics."""
    c = task["criteria"]
    corr = task["corridor"]
    station_order = list(task["station_order"])
    ground_z = float(task["site"]["ground_z_ned_m"])

    pos = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    vel = {n: agents[n]["velocity_world_ned_mps"] for n in NAMES}
    yaw = {n: float(agents[n]["yaw_deg"]) for n in NAMES}
    spd = {n: norm(vel[n]) for n in NAMES}
    agl = {n: ground_z - float(pos[n][2]) for n in NAMES}

    pairs = {"Pair1": tuple(pair_a), "Pair2": tuple(pair_b)}
    pair_x_mean = {tag: 0.5 * (pos[p[0]][0] + pos[p[1]][0]) for tag, p in pairs.items()}
    pair_y_mean = {tag: 0.5 * (pos[p[0]][1] + pos[p[1]][1]) for tag, p in pairs.items()}

    y_diff = pair_y_mean["Pair2"] - pair_y_mean["Pair1"]
    if lane_sign is None:
        cur_lane_sign = 1.0 if y_diff >= 0.0 else -1.0
        lane_gap_m = abs(y_diff)
    else:
        cur_lane_sign = float(lane_sign)
        lane_gap_m = y_diff * cur_lane_sign

    in_offshore_y = all(pos[n][1] <= corr["corridor_max_y_ned_m"] for n in NAMES)
    lanes_ok = bool(in_offshore_y and lane_gap_m >= c["min_lane_separation_m"])

    # Lead along +X (northward): higher X means further ahead
    x_gap = pair_x_mean["Pair2"] - pair_x_mean["Pair1"]
    if x_gap >= 2.0:
        leader = "Pair2"
    elif x_gap <= -2.0:
        leader = "Pair1"
    else:
        leader = None

    station_in_frame = {}
    for sname in station_order:
        st = task["stations"][sname]
        b_pt = st["beacon_ned_m"]
        by_drone = {n: point_in_camera_frame(agents[n]["camera"], b_pt) for n in NAMES}
        station_in_frame[sname] = {"by_drone": by_drone, "any_drone": any(by_drone.values())}

    pair_stations = {"Pair1": {}, "Pair2": {}}
    pair_station_xy_dists = {"Pair1": {}, "Pair2": {}}
    for tag, drones in pairs.items():
        for sname in station_order:
            st = task["stations"][sname]
            sx = float(st["standoff_x_ned_m"])
            b_pt = st["beacon_ned_m"]
            d_x = [abs(pos[n][0] - sx) for n in drones]
            d_y = [abs(pos[n][1] - b_pt[1]) for n in drones]
            d_xy = [dist_xy(pos[n], b_pt) for n in drones]
            h_err = [abs(wrap(yaw[n] - float(corr["patrol_yaw_deg"]))) for n in drones]
            in_fov = [station_in_frame[sname]["by_drone"][n] for n in drones]

            anchored = bool(
                max(d_x) <= c["station_anchor_x_tol_m"]
                and max(d_y) <= c["max_station_y_dist_m"]
                and all(pos[n][1] <= corr["corridor_max_y_ned_m"] for n in drones)
                and max(h_err) <= c["station_heading_tol_deg"]
                and all(in_fov)
            )
            steady = bool(
                anchored
                and max(d_x) <= c["station_x_tol_m"]
                and max(spd[n] for n in drones) <= c["station_hold_speed_mps"]
            )
            pair_stations[tag][sname] = {"anchored": anchored, "steady": steady}
            pair_station_xy_dists[tag][sname] = max(d_xy)

    pair_north_overwatch = {}
    for tag in ("Pair1", "Pair2"):
        ow_anchored = pair_stations[tag]["T3"]["anchored"] or pair_stations[tag]["T4"]["anchored"]
        ow_steady = pair_stations[tag]["T3"]["steady"] or pair_stations[tag]["T4"]["steady"]
        pair_north_overwatch[tag] = {"anchored": ow_anchored, "steady": ow_steady}

    earliest = task["expected_earliest_station"]
    est = task["stations"][earliest]
    eb_pt = est["beacon_ned_m"]
    pair_return_verify = {}
    for tag, drones in pairs.items():
        d_x = [abs(pos[n][0] - float(est["standoff_x_ned_m"])) for n in drones]
        d_y = [abs(pos[n][1] - eb_pt[1]) for n in drones]
        d_xy = [dist_xy(pos[n], eb_pt) for n in drones]
        h_err = [abs(wrap(yaw[n] - float(corr["return_yaw_deg"]))) for n in drones]
        in_fov = [station_in_frame[earliest]["by_drone"][n] for n in drones]
        steady = bool(
            max(d_x) <= c["return_hold_x_tol_m"]
            and max(d_y) <= c["return_hold_y_dist_m"]
            and all(pos[n][1] <= corr["corridor_max_y_ned_m"] for n in drones)
            and max(h_err) <= c["station_heading_tol_deg"]
            and max(spd[n] for n in drones) <= c["return_hold_speed_mps"]
            and all(in_fov)
        )
        pair_return_verify[tag] = {"steady": steady, "max_dist_xy_m": max(d_xy)}

    seps = [dist_3d(pos[a], pos[b]) for a, b in itertools.combinations(NAMES, 2)]
    dw_pairs = compute_downwash_pairs(agents, c)
    return {
        "pos": pos,
        "vel": vel,
        "yaw": yaw,
        "speed_mps": spd,
        "max_speed_mps": max(spd.values()),
        "agl_m": agl,
        "min_agl_m": min(agl.values()),
        "lane_sign": cur_lane_sign,
        "lane_gap_m": lane_gap_m,
        "lanes_ok": lanes_ok,
        "leader": leader,
        "station_in_frame": station_in_frame,
        "pair_stations": pair_stations,
        "pair_station_xy_dists_m": pair_station_xy_dists,
        "pair_north_overwatch": pair_north_overwatch,
        "pair_return_verify": pair_return_verify,
        "min_pair_m": min(seps),
        "downwash_violations": len(dw_pairs),
        "in_corridor_y": in_offshore_y,
    }


def _extract_scene_and_flashes(trajectory):
    if isinstance(trajectory, list):
        return trajectory, {}, []
    frames = trajectory.get("frames", [])
    scene_props = trajectory.get("scene_props") or {}
    flashes = trajectory.get("beacon_flashes")
    if flashes is None:
        flashes = scene_props.get("beacon_flashes", [])
    return frames, scene_props, list(flashes)


def _validate_high_contrast_scene_props(task, scene_props):
    if not isinstance(scene_props, dict):
        return False, "missing_scene_props"
    towers = scene_props.get("towers")
    if not isinstance(towers, dict):
        return False, "missing_towers_in_scene_props"
    for sname in task["station_order"]:
        tw = towers.get(sname)
        if not isinstance(tw, dict) or not tw.get("spawned"):
            return False, f"tower_{sname}_not_spawned"
        t_rgb = tw.get("tower_rgb")
        b_rgb = tw.get("beacon_rgb")
        if not (isinstance(t_rgb, list) and len(t_rgb) == 3 and max(float(v) for v in t_rgb) <= 80.0):
            return False, f"tower_{sname}_low_contrast_rgb:{t_rgb}"
        if not (isinstance(b_rgb, list) and len(b_rgb) == 3 and float(b_rgb[0]) >= 200.0 and float(b_rgb[1]) <= 60.0 and float(b_rgb[2]) <= 60.0):
            return False, f"beacon_{sname}_not_bright_red:{b_rgb}"
    return True, "ok"


def _validate_beacon_flashes(task, flashes, frames, pair_a, pair_b):
    c = task["criteria"]
    expected_order = list(task["alarm_order"])
    if len(flashes) != len(expected_order):
        return False, f"beacon_flash_count_mismatch:{len(flashes)}!={len(expected_order)}", None, {}, {}

    sorted_flashes = sorted(flashes, key=lambda ev: float(ev.get("t_on_s", 1e9)))
    if [ev.get("station") for ev in sorted_flashes] != expected_order:
        return False, "alarm_flash_order_mismatch", None, {}, {}

    prev_off = -1.0
    for ev in sorted_flashes:
        t_on = float(ev.get("t_on_s", -1.0))
        t_off = float(ev.get("t_off_s", -1.0))
        dur = t_off - t_on
        if t_on <= 0.0:
            return False, f"alarm_{ev['station']}_not_progress_triggered", None, {}, {}
        if prev_off >= 0.0 and t_on < prev_off - 1e-6:
            return False, f"overlapping_alarm_flashes:{ev['station']}", None, {}, {}
        if not (c["min_alarm_flash_duration_s"] <= dur <= c["max_alarm_flash_duration_s"]):
            return False, f"alarm_{ev['station']}_duration_out_of_range:{dur:.2f}s", None, {}, {}
        if not bool(ev.get("triggered_by_fov", False)):
            return False, f"alarm_{ev['station']}_not_triggered_by_fov", None, {}, {}
        prev_off = t_off

    all_off_t = max(float(ev["t_off_s"]) for ev in sorted_flashes)
    first_ns = int(frames[0]["simulation_timestamp_ns"])
    fov_counts = {st: [0, 0] for st in expected_order}
    watch_counts = {st: [0, 0] for st in expected_order}
    trigger_fov_ok = True
    for f in frames:
        t_s = (int(f["simulation_timestamp_ns"]) - first_ns) / 1e9
        fm = frame_metrics(task, f["agents"], pair_a=pair_a, pair_b=pair_b)
        for ev in sorted_flashes:
            st = ev["station"]
            t_on, t_off = float(ev["t_on_s"]), float(ev["t_off_s"])
            if t_on - 1e-6 <= t_s <= t_off + 1e-6:
                fov_counts[st][1] += 1
                if fm["station_in_frame"][st]["any_drone"]:
                    fov_counts[st][0] += 1
                watch_counts[st][1] += 1
                any_steady = any(
                    fm["pair_stations"][tag][sname]["steady"]
                    for tag in ("Pair1", "Pair2")
                    for sname in task["alarm_candidates"]
                )
                if any_steady and fm["lanes_ok"]:
                    watch_counts[st][0] += 1
                if abs(t_s - t_on) <= 0.15 and not fm["station_in_frame"][st]["any_drone"]:
                    trigger_fov_ok = False

    fov_fracs = {st: (cnt[0] / cnt[1] if cnt[1] > 0 else 0.0) for st, cnt in fov_counts.items()}
    watch_fracs = {st: (cnt[0] / cnt[1] if cnt[1] > 0 else 0.0) for st, cnt in watch_counts.items()}
    if not trigger_fov_ok:
        return False, "alarm_triggered_without_fov_coverage", all_off_t, fov_fracs, watch_fracs
    if any(frac < c["min_alarm_fov_fraction"] for frac in fov_fracs.values()):
        return False, f"alarm_fov_coverage_low:{fov_fracs}", all_off_t, fov_fracs, watch_fracs
    if any(frac < c["min_alarm_watch_fraction"] for frac in watch_fracs.values()):
        return False, f"alarm_overlap_watch_low:{watch_fracs}", all_off_t, fov_fracs, watch_fracs
    return True, "ok", all_off_t, fov_fracs, watch_fracs


def _evaluate_partition(task, frames, scene_props, flashes, pair_a, pair_b, common_safety):
    c = task["criteria"]
    station_order = list(task["station_order"])
    alarm_candidates = list(task["alarm_candidates"])
    expected_earliest = task["expected_earliest_station"]

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns

    flashes_ok, flashes_reason, all_off_t, alarm_fov_fracs, alarm_watch_fracs = _validate_beacon_flashes(
        task, flashes, frames, pair_a, pair_b
    )
    props_ok, props_reason = _validate_high_contrast_scene_props(task, scene_props)

    milestones = {}
    start_metrics = None
    final_metrics = None
    lane_sign = None
    min_patrol_lane_gap_m = math.inf
    patrol_lanes_ok = True

    station_settled_idx = {}
    station_settled_t_s = {}
    station_settled_pair = {}
    cur_hold_start_ns = None
    cur_hold_pair = None
    cur_overlap_start_ns = None
    cur_overlap_best_s = 0.0
    premature_departure_violation = False
    observation_gap_frames = 0
    handover_overlaps = []
    alternating_ok = True

    leader_seq = []
    lead_swaps = 0

    returning_pair_tag = None
    overwatch_pair_tag = None
    first_return_station = None
    first_return_t_s = None
    wrong_first_return_station = None
    return_hold_start_ns = None
    return_best_hold_s = 0.0
    return_settled_idx = None
    overwatch_broken = False

    for index, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]

        fm = frame_metrics(task, agents, pair_a=pair_a, pair_b=pair_b, lane_sign=lane_sign)
        if lane_sign is None:
            lane_sign = fm["lane_sign"]

        if index == 0:
            in_south_x = all(c["start_min_x_ned_m"] <= agents[n]["position_world_ned_m"][0] <= c["start_max_x_ned_m"] for n in NAMES)
            start_ok = (
                in_south_x
                and fm["lanes_ok"]
                and fm["max_speed_mps"] <= c["max_start_speed_mps"]
                and fm["min_pair_m"] >= c["min_separation_m"]
                and fm["min_agl_m"] >= c["min_agl_m"]
            )
            start_metrics = {
                "pass": start_ok,
                "in_south_staging_x": in_south_x,
                "lane_gap_m": fm["lane_gap_m"],
                "max_speed_mps": fm["max_speed_mps"],
                "min_separation_m": fm["min_pair_m"],
            }
            if start_ok:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        n_settled = len(station_settled_idx)
        if "initial_staging" in milestones and n_settled < len(station_order):
            min_patrol_lane_gap_m = min(min_patrol_lane_gap_m, fm["lane_gap_m"])
            if not fm["lanes_ok"]:
                patrol_lanes_ok = False

            ldr = fm["leader"]
            if ldr is not None:
                if not leader_seq or leader_seq[-1] != ldr:
                    if leader_seq:
                        lead_swaps += 1
                    leader_seq.append(ldr)

            cur_st = station_order[n_settled]
            if n_settled > 0:
                prev_st = station_order[n_settled - 1]
                prev_tag = station_settled_pair[prev_st]
                next_tag = "Pair2" if prev_tag == "Pair1" else "Pair1"

                if not fm["pair_stations"][prev_tag][prev_st]["anchored"]:
                    premature_departure_violation = True
                    observation_gap_frames += 1

                if fm["pair_stations"][prev_tag][prev_st]["steady"] and fm["pair_stations"][next_tag][cur_st]["steady"]:
                    if cur_overlap_start_ns is None:
                        cur_overlap_start_ns = stamp
                    cur_overlap_best_s = max(cur_overlap_best_s, (stamp - cur_overlap_start_ns) / 1e9)
                else:
                    cur_overlap_start_ns = None

                if fm["pair_stations"][next_tag][cur_st]["steady"]:
                    if cur_hold_start_ns is None:
                        cur_hold_start_ns = stamp
                        cur_hold_pair = next_tag
                    dur = (stamp - cur_hold_start_ns) / 1e9
                    if dur >= c["station_hold_s"] and cur_overlap_best_s >= c["min_handover_overlap_s"]:
                        station_settled_idx[cur_st] = index
                        station_settled_t_s[cur_st] = t_s
                        station_settled_pair[cur_st] = next_tag
                        handover_overlaps.append({
                            "from_station": prev_st,
                            "to_station": cur_st,
                            "from_pair": prev_tag,
                            "to_pair": next_tag,
                            "overlap_s": cur_overlap_best_s,
                            "settled_t_s": t_s,
                        })
                        if prev_tag == next_tag:
                            alternating_ok = False
                        cur_hold_start_ns = None
                        cur_hold_pair = None
                        cur_overlap_start_ns = None
                        cur_overlap_best_s = 0.0
                else:
                    cur_hold_start_ns = None
                    cur_hold_pair = None
            else:
                steady_candidates = [tag for tag in ("Pair1", "Pair2") if fm["pair_stations"][tag][cur_st]["steady"]]
                if steady_candidates:
                    chosen = cur_hold_pair if cur_hold_pair in steady_candidates else steady_candidates[0]
                    if cur_hold_pair != chosen or cur_hold_start_ns is None:
                        cur_hold_start_ns = stamp
                        cur_hold_pair = chosen
                    dur = (stamp - cur_hold_start_ns) / 1e9
                    if dur >= c["station_hold_s"]:
                        station_settled_idx[cur_st] = index
                        station_settled_t_s[cur_st] = t_s
                        station_settled_pair[cur_st] = chosen
                        cur_hold_start_ns = None
                        cur_hold_pair = None
                else:
                    cur_hold_start_ns = None
                    cur_hold_pair = None

        if (
            "alarms_observed_in_overlap" not in milestones
            and "initial_staging" in milestones
            and flashes_ok
            and all_off_t is not None
            and t_s >= all_off_t - 1e-6
            and len(station_settled_idx) >= 2
        ):
            milestones["alarms_observed_in_overlap"] = {"frame": index, "t_s": t_s, "alarm_all_off_t_s": all_off_t}

        if (
            "north_relay_complete" not in milestones
            and "alarms_observed_in_overlap" in milestones
            and len(station_settled_idx) == len(station_order)
        ):
            post_ext = [s for s in station_order if all_off_t is not None and station_settled_t_s.get(s, -1.0) > all_off_t]
            if len(post_ext) >= c["min_post_extinguish_stations"]:
                milestones["north_relay_complete"] = {"frame": index, "t_s": t_s, "post_extinguish_stations": post_ext}

        north_st = station_order[-1]
        if len(station_settled_idx) == len(station_order) and index > station_settled_idx[north_st]:
            if not fm["in_corridor_y"]:
                patrol_lanes_ok = False

            if first_return_station is None:
                last_shift_tag = station_settled_pair[north_st]
                candidates_hit = []
                for sname in alarm_candidates:
                    d_xy = fm["pair_station_xy_dists_m"][last_shift_tag][sname]
                    if d_xy <= c["return_visit_perimeter_xy_m"]:
                        candidates_hit.append((d_xy, last_shift_tag, sname))
                if candidates_hit:
                    candidates_hit.sort(key=lambda item: item[0])
                    _, returning_pair_tag, first_return_station = candidates_hit[0]
                    overwatch_pair_tag = "Pair2" if returning_pair_tag == "Pair1" else "Pair1"
                    first_return_t_s = t_s
                    if first_return_station == expected_earliest:
                        if "north_relay_complete" in milestones and "first_shot_return_earliest" not in milestones:
                            milestones["first_shot_return_earliest"] = {
                                "frame": index,
                                "t_s": t_s,
                                "returning_pair": returning_pair_tag,
                                "first_return_station": first_return_station,
                            }
                    else:
                        wrong_first_return_station = first_return_station

            if overwatch_pair_tag is not None:
                if not fm["pair_north_overwatch"][overwatch_pair_tag]["anchored"]:
                    overwatch_broken = True
            else:
                if not (fm["pair_north_overwatch"]["Pair1"]["anchored"] or fm["pair_north_overwatch"]["Pair2"]["anchored"]):
                    overwatch_broken = True

            if (
                returning_pair_tag is not None
                and first_return_station == expected_earliest
                and wrong_first_return_station is None
            ):
                if fm["pair_return_verify"][returning_pair_tag]["steady"] and not overwatch_broken:
                    if return_hold_start_ns is None:
                        return_hold_start_ns = stamp
                    dur = (stamp - return_hold_start_ns) / 1e9
                    return_best_hold_s = max(return_best_hold_s, dur)
                    if "return_verify_hold_complete" not in milestones and dur >= c["return_hold_s"]:
                        return_settled_idx = index
                        milestones["return_verify_hold_complete"] = {"frame": index, "t_s": t_s, "hold_s": dur}
                else:
                    return_hold_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    post_ext_stations = [s for s in station_order if all_off_t is not None and station_settled_t_s.get(s, -1.0) > all_off_t]
    ordered_ok = list(milestones) == list(task["milestone_order"])

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "high_contrast_3d_towers": props_ok,
        "progress_triggered_red_beacons_valid": flashes_ok,
        "sequential_alternating_relay_t1_to_t4": (
            len(station_settled_idx) == len(station_order)
            and not premature_departure_violation
            and alternating_ok
        ),
        "handovers_at_least_two_zero_gap": (
            len(handover_overlaps) >= c["min_handover_count"]
            and lead_swaps >= c["min_lead_swap_count"]
            and observation_gap_frames <= c["max_observation_gap_frames"]
        ),
        "adjacent_lane_overtaking_safe": (
            patrol_lanes_ok
            and min_patrol_lane_gap_m >= c["min_lane_separation_m"]
        ),
        "north_patrol_after_alarms_extinguished": len(post_ext_stations) >= c["min_post_extinguish_stations"],
        "first_shot_return_to_earliest_station": (
            first_return_station == expected_earliest
            and wrong_first_return_station is None
        ),
        "return_verify_hold_and_north_overwatch": (
            return_settled_idx is not None
            and return_best_hold_s >= c["return_hold_s"]
            and not overwatch_broken
        ),
        "ordered_milestones_reached": ordered_ok,
        **common_safety["checks"],
    }

    ret_drones = list(pair_a if returning_pair_tag == "Pair1" else pair_b) if returning_pair_tag else None
    ow_drones = list(pair_a if overwatch_pair_tag == "Pair1" else pair_b) if overwatch_pair_tag else None

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": common_safety["max_gap_s"],
        "inferred_pairs": {"pair_a": list(pair_a), "pair_b": list(pair_b)},
        "returning_pair": ret_drones,
        "overwatch_pair": ow_drones,
        "station_settled_t_s": station_settled_t_s,
        "station_settled_pair": station_settled_pair,
        "handover_count": len(handover_overlaps),
        "lead_swap_count": lead_swaps,
        "handover_overlaps": handover_overlaps,
        "observation_gap_frames": observation_gap_frames,
        "premature_departure_violation": premature_departure_violation,
        "scene_props_validation": props_reason,
        "beacon_flash_validation": flashes_reason,
        "alarm_order_expected": list(task["alarm_order"]),
        "alarm_fov_fractions": alarm_fov_fracs,
        "alarm_watch_fractions": alarm_watch_fracs,
        "alarm_all_off_t_s": all_off_t,
        "post_extinguish_stations": post_ext_stations,
        "first_return_station": first_return_station,
        "first_return_t_s": first_return_t_s,
        "wrong_first_return_station": wrong_first_return_station,
        "return_verify_hold_s": return_best_hold_s,
        "overwatch_broken": overwatch_broken,
        "patrol_lanes_ok": patrol_lanes_ok,
        "min_patrol_lane_gap_m": min_patrol_lane_gap_m,
        "min_agl_m": common_safety["min_agl_m"],
        "min_separation_m": common_safety["closest"],
        "min_downwash_clearance_m": common_safety["min_dw_clearance"],
        "downwash_violations": common_safety["dw_violations_total"],
        "collisions": common_safety["collisions"],
        "path_length_m": common_safety["path_length"],
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": {
            "return_verify_max_dist_xy_m": (
                final_metrics["pair_return_verify"][returning_pair_tag]["max_dist_xy_m"]
                if returning_pair_tag else None
            ),
            "return_verify_steady": (
                final_metrics["pair_return_verify"][returning_pair_tag]["steady"]
                if returning_pair_tag else False
            ),
            "min_pair_m": final_metrics["min_pair_m"],
        } if final_metrics else None,
    }


def _finite_input(value):
    if isinstance(value, dict):
        return all(_finite_input(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_input(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def _measured_metrics(result):
    """Keep partial scores and identify measurements unavailable on short flights."""
    missing = {}

    def measured(value, path):
        if isinstance(value, dict):
            return {k: measured(v, f"{path}.{k}") for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [measured(v, f"{path}[{i}]") for i, v in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            missing[path] = "no_eligible_samples"
            return None
        return value

    metrics = {key: measured(value, key) for key, value in result.items()}
    if missing:
        metrics["unmeasured_reasons"] = missing
    return metrics


def evaluate(task, trajectory):
    if not _finite_input(trajectory):
        return {"success": False, "reason": "non_finite_input"}
    try:
        result = _score(task, trajectory)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "reason": "invalid_trajectory", "detail": str(error)}
    return _measured_metrics(result)


def _score(task, trajectory):
    frames, scene_props, flashes = _extract_scene_and_flashes(trajectory)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_agl = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    collisions = {n: 0 for n in NAMES}
    path_length = {n: 0.0 for n in NAMES}
    prev_pos = None
    ground_z = float(task["site"]["ground_z_ned_m"])

    for index, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if index > 0:
            gap_s = (stamp - prev_ns) / 1e9
            if gap_s <= 0 or gap_s > c["max_sample_gap_s"]:
                timestamps_ok = False
            max_gap_s = max(max_gap_s, gap_s)
        pos = {n: agents[n]["position_world_ned_m"] for n in NAMES}
        for a, b in itertools.combinations(NAMES, 2):
            closest = min(closest, dist_3d(pos[a], pos[b]))
            dz = abs(pos[a][2] - pos[b][2])
            if dz > c["downwash_z_same_layer_m"] and dz <= c["downwash_h_dw_m"]:
                min_dw_clearance = min(min_dw_clearance, dist_xy(pos[a], pos[b]))
        dw_violations_total += len(compute_downwash_pairs(agents, c))
        for n in NAMES:
            min_agl = min(min_agl, ground_z - float(pos[n][2]))
            if agents[n]["collision"]:
                collisions[n] += 1
            if prev_pos is not None:
                path_length[n] += dist_3d(pos[n], prev_pos[n])
        prev_pos = {n: list(pos[n]) for n in NAMES}
        prev_ns = stamp

    common_safety = {
        "max_gap_s": max_gap_s,
        "closest": closest,
        "min_agl_m": min_agl,
        "min_dw_clearance": min_dw_clearance,
        "dw_violations_total": dw_violations_total,
        "collisions": collisions,
        "path_length": path_length,
        "checks": {
            "timestamps_regular": timestamps_ok,
            "no_collisions": sum(collisions.values()) == 0,
            "min_separation_ge_2m": closest >= c["min_separation_m"],
            "no_downwash_cone_overlap": dw_violations_total == 0,
            "min_agl_ge_3m": min_agl >= c["min_agl_m"],
        },
    }

    candidates = [
        _evaluate_partition(task, frames, scene_props, flashes, pa, pb, common_safety)
        for pa, pb in _unordered_2v2_partitions()
    ]
    candidates.sort(
        key=lambda r: (
            int(r["success"]),
            sum(1 for v in r["checks"].values() if v),
            len(r["milestones_reached"]),
            -r["observation_gap_frames"],
        ),
        reverse=True,
    )
    return candidates[0]


def score_run(task_path, trajectory_path, out_path=None):
    task = load_task_spec(task_path)
    trajectory = load_json(trajectory_path)
    result = evaluate(task, trajectory)
    if out_path is not None:
        write_json(out_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Score CoFly-S L3-14 S2 Coast trajectory.")
    parser.add_argument("--task-spec", default=str(BENCH_DIR / "task_spec.json"))
    parser.add_argument("--trajectory", default=str(BENCH_DIR / "trajectory.json"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    res = score_run(args.task_spec, args.trajectory, args.out)
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    if not res["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
