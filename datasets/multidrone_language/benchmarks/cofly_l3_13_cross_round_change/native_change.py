"""Score cross-round observation using map-native objects and measured camera poses."""
import argparse
import json
import math
from pathlib import Path

NAMES = ("Drone1", "Drone2")
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    """Load task_spec.json."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Write formatted JSON without NaN/Inf."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap_deg(degrees):
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt):
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt):
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Roll, pitch, yaw (degrees) in aerospace NED frame -> [qx, qy, qz, qw]."""
    r = math.radians(float(roll_deg)) * 0.5
    p = math.radians(float(pitch_deg)) * 0.5
    y = math.radians(float(yaw_deg)) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def rotate_vec(q, v, inverse=False):
    x, y, z, w = [float(a) for a in q]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        raise ValueError("Invalid zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = [float(a) for a in v]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    ]


def yaw_degrees(q):
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def yaw_toward_xy(from_xy, to_xy):
    """UE/NED yaw (deg from +East toward +North) pointing from from_xy toward to_xy."""
    return math.degrees(math.atan2(float(to_xy[1]) - float(from_xy[1]), float(to_xy[0]) - float(from_xy[0])))


def projection(target_ned_m, camera_pos_ned_m, camera_q_xyzw, hfov_degrees, aspect=16.0 / 9.0):
    delta = [a - b for a, b in zip(target_ned_m, camera_pos_ned_m)]
    forward, right, down = rotate_vec(camera_q_xyzw, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tangent = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tangent)
    v = 0.5 + down * aspect / (2.0 * forward * tangent)
    return {
        "in_front": True,
        "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0,
        "u": u,
        "v": v,
    }


def _finite_input(value):
    if isinstance(value, dict):
        return all(_finite_input(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_input(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def verify_stock(client, task):
    """Require all surveyed actors at the original map transforms."""
    for obj in task["stations_native"]:
        reply = client.request(f"vget /object/{obj['actor']}/location")
        actual = list(map(float, str(reply).split()))
        if math.dist(actual, obj["origin_ue_cm"]) > 3:
            raise RuntimeError(f"Native object moved before inspection: {obj['actor']}")


def remove_item(client, task, time_s):
    """Remove one native load from view only in this simulator instance."""
    item = task["stations_native"][task["changed_index"]]
    reply = client.request(f"vset /object/{item['actor']}/hide")
    if "ok" not in str(reply).lower():
        raise RuntimeError(f"Could not remove native load: {reply}")
    return {"t_s": time_s, "actor": item["actor"], "operation": "hide"}


def observation(task, agent, index, sign, *, verdict=False):
    """Require a stable and centered observation of the same physical bay."""
    target = task["stations_native"][index]["aim"]
    cam = agent["camera"]
    pos = agent["position_world_ned_m"]
    speed = math.hypot(*agent["velocity_world_ned_mps"])
    c = task["criteria"]
    limit = c["max_hold_speed_mps"] if verdict else c["obs_max_speed_mps"]
    view = projection(target, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"])
    side = task["side_axis"]
    offset = pos[side] - target[side]
    yaw_error = abs(wrap_deg(yaw_degrees(agent["quaternion_xyzw"]) - yaw_toward_xy(pos, target)))
    return (
        speed <= limit and view["in_frame"] and 0.14 <= view["u"] <= 0.86
        and 0.12 <= view["v"] <= 0.88 and abs(pos[1-side] - target[1-side]) <= 4.2
        and sign * offset >= c["verdict_min_wall_clearance_m"]
        and math.dist(pos[:2], target[:2]) <= c["verdict_max_dist_xy_m" if verdict else "obs_max_dist_xy_m"]
        and yaw_error <= c["verdict_heading_error_deg" if verdict else "obs_heading_error_deg"]
    )


def on_side(task, agent):
    pos = agent["position_world_ned_m"]
    side = task["side_axis"]
    axis = sum(o["aim"][side] for o in task["stations_native"]) / 3
    return 1 if pos[side] > axis else -1


def valid_switch(task, event):
    if not event or event.get("operation") != "hide":
        return False
    idx = task["changed_index"]
    obj = task["stations_native"][idx]
    if event.get("actor") != obj["actor"]:
        return False
    before, after = event.get("before", []), event.get("after", [])
    return (len(before) == len(after) == 3 and min(before) >= 60
            and after[idx] < 0.08 * before[idx]
            and all(after[i] >= 0.65 * before[i] for i in range(3) if i != idx))


def check_frame(task, agents, stamp, first):
    c = task["criteria"]
    p, q = [agents[n]["position_world_ned_m"] for n in NAMES]
    separation = math.dist(p, q)
    safe = separation >= c["min_separation_m"]
    dz = abs(p[2] - q[2])
    if c["downwash_z_same_layer_m"] < dz <= c["downwash_h_dw_m"]:
        safe &= math.dist(p[:2], q[:2]) >= c["downwash_r_dw_m"]
    ready = True
    for name in NAMES:
        ag = agents[name]
        pos = ag["position_world_ned_m"]
        safe &= (not ag["collision"] and task["site"]["ground_z_ned_m"] - pos[2] >= c["min_agl_m"]
                 and ag["camera"]["simulation_timestamp_ns"] == stamp)
        if first:
            slot = task["staging"][name]
            ready &= math.dist(pos, slot["world_ned_m"]) <= c["start_pos_error_m"]
            ready &= math.hypot(*ag["velocity_world_ned_mps"]) <= c["max_start_speed_mps"]
            ready &= abs(wrap_deg(yaw_degrees(ag["quaternion_xyzw"]) - slot["yaw_deg"])) <= c["heading_error_deg"]
    return safe, ready, separation


def mask_counts(client, camera, task, path=None):
    """Use the unchanged overhead camera to verify which actual mesh disappeared."""
    import re

    import cv2
    import numpy as np

    raw = client.request(f"vget /camera/{camera}/object_mask png", timeout=30)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or (path is not None and not cv2.imwrite(str(path), image)):
        raise RuntimeError("No native instance mask")
    counts = []
    for obj in task["stations_native"]:
        raw = str(client.request(f"vget /object/{obj['actor']}/color"))
        channels = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", raw))
        bgr = [int(channels[k]) for k in "BGR"] if channels else list(map(int, raw.split()[:3]))[::-1]
        counts.append(int(np.count_nonzero(np.all(image == bgr, axis=2))))
    return counts


class NativeChangeTracker:
    """Measure first-round coverage and verify the map change on the next rendered frames."""

    def __init__(self, task):
        self.task = task
        self.sides = {}
        self.coverage = {(n, i): 0.0 for n in NAMES for i in range(3)}
        self.event = None
        self.valid_start = False

    def step(self, client, agents, time_s, dt, first):
        if client is None:
            return False
        if first:
            verify_stock(client, self.task)
            self.sides = {n: on_side(self.task, agents[n]) for n in NAMES}
            stamp = agents[NAMES[0]]["camera"]["simulation_timestamp_ns"]
            safe, ready, _ = check_frame(self.task, agents, stamp, True)
            self.valid_start = safe and ready and len(set(self.sides.values())) == 2
        if not self.valid_start:
            return False
        if self.event is not None:
            if "after" in self.event or time_s - self.event["t_s"] < 0.3 - 1e-6:
                return False
            self.event["after"] = mask_counts(client, 0, self.task)
            if not valid_switch(self.task, self.event):
                raise RuntimeError("The overview did not verify the single native object change")
            return True
        threshold = self.task["criteria"]["obs_min_hold_s"]
        if min(self.coverage.values()) >= threshold:
            before = mask_counts(client, 0, self.task)
            if min(before) < 60:
                raise RuntimeError("The overhead view does not show all three native objects")
            self.event = remove_item(client, self.task, time_s)
            self.event["before"] = before
            return False
        if any(on_side(self.task, agents[n]) != sign for n, sign in self.sides.items()):
            self.valid_start = False
            return False
        for n, index in self.coverage:
            if observation(self.task, agents[n], index, self.sides[n]):
                self.coverage[n, index] += dt
        return False


def _score(task, trajectory):
    frames = trajectory["frames"]
    c = task["criteria"]
    event = trajectory.get("native_change")
    changed = valid_switch(task, event)
    switch_s = event["t_s"] if changed else math.inf
    phases = task["phase_order"]
    reached = {}
    safe = True
    coverage = [[[0.0] * 3 for _ in NAMES] for _ in range(2)]
    t0 = prev = frames[0]["simulation_timestamp_ns"]
    initial = [on_side(task, frames[0]["agents"][n]) for n in NAMES]
    sep = math.inf
    hold = 0.0
    seen_opposite = False
    for idx, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t = (stamp - t0) / 1e9
        dt = (stamp - prev) / 1e9
        if idx and not 0 < dt <= c["max_sample_gap_s"]:
            raise ValueError("Unsynchronized trajectory")
        prev = stamp
        agents = frame["agents"]
        ok, ready, distance = check_frame(task, agents, stamp, not idx)
        safe &= ok
        sep = min(sep, distance)
        if not idx and ready and len(set(initial)) == 2:
            reached[phases[0]] = t
        if not reached:
            continue
        round_idx = int(t >= switch_s)
        signs = [sign * (1 - 2 * round_idx) for sign in initial]
        sides = [on_side(task, agents[n]) for n in NAMES]
        if round_idx == 0 and phases[1] not in reached and sides != initial:
            raise ValueError("Swapped before both sides were inspected")
        if round_idx == 1:
            if phases[1] not in reached:
                raise ValueError("Physical change occurred before the initial inspection")
            if sides != signs:
                hold = 0.0
                if seen_opposite and phases[3] not in reached:
                    raise ValueError("Left the swapped sides before the second inspection")
                continue
            seen_opposite = True
            reached.setdefault(phases[2], t)
        for i, name in enumerate(NAMES):
            for j in range(3):
                if observation(task, agents[name], j, signs[i]):
                    coverage[round_idx][i][j] += dt
        if min(min(side) for side in coverage[round_idx]) >= c["obs_min_hold_s"]:
            reached.setdefault(phases[1 + round_idx * 2], t)
        if phases[3] in reached:
            goal = task["changed_index"]
            steady = all(observation(task, agents[n], goal, s, verdict=True) for n, s in zip(NAMES, signs))
            stable_alt = all(c["verdict_min_alt_up_m"] <= task["site"]["ground_z_ned_m"]
                             - ag["position_world_ned_m"][2] <= c["verdict_max_alt_up_m"] for ag in agents.values())
            hold = hold + dt if steady and stable_alt else 0.0
    if hold + 1e-6 >= c["verdict_hold_s"]:
        reached[phases[-1]] = t
    return {"task_id": task["task_id"], "success": len(reached) == len(phases) and safe and changed,
            "checks": {**{k: k in reached for k in phases}, "safety": safe, "verified_change": changed},
            "milestones": {k: {"t_s": v} for k, v in reached.items()}, "coverage_s": coverage,
            "min_pair_m": sep, "terminal_hold_s": hold, "frames": len(frames), "duration_s": t}


def evaluate(task, trajectory):
    try:
        if not _finite_input(trajectory):
            raise ValueError("Non-finite measurements")
        return _score(task, trajectory)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return {"success": False, "task_id": task["task_id"], "failure_reason": str(exc), "milestones": {}}


def cli(default):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-spec", "--spec", type=Path, default=default)
    parser.add_argument("--trajectory", type=Path, required=True)
    args = parser.parse_args()
    metrics = evaluate(load_task_spec(args.task_spec), json.loads(args.trajectory.read_text()))
    print(json.dumps(metrics, ensure_ascii=False, allow_nan=False))
