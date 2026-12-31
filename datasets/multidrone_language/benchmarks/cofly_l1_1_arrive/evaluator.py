"""Score one fleet's approach and terminal hover at a single landmark."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

DEFAULT_SPEC_PATH = Path(__file__).with_name("task_spec.json")


def load_task_spec(path: Path = DEFAULT_SPEC_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def vector(values: list, size: int) -> list[float]:
    if len(values) != size or not all(math.isfinite(v) for v in values):
        raise ValueError(f"Expected {size} finite components, got {values}")
    return values


def wrap_deg(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
    norm = math.hypot(*vector(q, 4))
    if norm < 1e-9:
        raise ValueError("Invalid zero quaternion")
    x, y, z, w = [a / norm for a in q]
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return [vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx]


def yaw_degrees(q: list[float]) -> float:
    forward = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(forward[1], forward[0]))


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    hy, hp = math.radians(yaw_deg) / 2, math.radians(pitch_deg) / 2
    return [-math.sin(hy) * math.sin(hp), math.cos(hy) * math.sin(hp),
            math.sin(hy) * math.cos(hp), math.cos(hy) * math.cos(hp)]


def inward_yaw_deg(target_xy: list[float], point: list[float]) -> float:
    return math.degrees(math.atan2(target_xy[1] - point[1], target_xy[0] - point[0]))


def framing(anchors: list[list[float]], camera: dict, margin: float) -> dict:
    """Measure the projected surveyed landmark outline in the actual camera pose."""
    eye = vector(camera["position_world_ned_m"], 3)
    width, height = vector(camera["size_px"], 2)
    hfov = camera["hfov_deg"]
    if not (0 < hfov < 180 and width > 0 and height > 0):
        raise ValueError("Invalid camera intrinsics")
    focal = 0.5 / math.tan(math.radians(hfov) / 2)
    points = []
    for anchor in anchors:
        delta = [a - x for a, x in zip(anchor, eye)]
        forward, right, down = rotate_vec(camera["quaternion_xyzw"], delta, inverse=True)
        if forward <= 0:
            return {"in_frame": False, "span_fraction": 0.0}
        points.append((0.5 + focal * right / forward, 0.5 + focal * down * width / (forward * height)))
    us, vs = zip(*points)
    return {
        "in_frame": all(margin <= p <= 1 - margin for xy in points for p in xy),
        "span_fraction": max(max(us) - min(us), max(vs) - min(vs)),
    }


class FleetArrival:
    """Track observed progress, per-frame safety and the uninterrupted terminal hover."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.criteria = spec["criteria"]
        self.names = spec["names"]
        self.target = spec["target"]
        self.first_ns = None
        self.previous_ns = None
        self.hold_start_ns = None
        self.hold_s = 0.0
        self.max_hold_s = 0.0
        self.max_gap_s = 0.0
        self.timeline_ok = True
        self.initial = {}
        self.final = {}
        self.milestones = {}
        self.min_sep = math.inf
        self.min_agl = math.inf
        self.downwash_violations = 0
        self.collisions = set()

    def observe(self, frame: dict) -> None:
        c = self.criteria
        agents = frame["agents"]
        stamp = frame["simulation_timestamp_ns"]
        if set(agents) != set(self.names):
            raise ValueError(f"Expected one synchronized sample for each of {self.names}")
        if type(stamp) is not int:
            raise ValueError("Simulation timestamp must be an integer in nanoseconds")
        first = self.first_ns is None
        gap = 0.0
        if first:
            self.first_ns = stamp
        else:
            gap = (stamp - self.previous_ns) / 1e9
            self.max_gap_s = max(self.max_gap_s, gap)
            self.timeline_ok &= 0 < gap <= c["max_sample_gap_s"]
        self.previous_ns = stamp
        self.timeline_ok &= stamp > 0
        t_s = (stamp - self.first_ns) / 1e9
        pos = {n: vector(ag["position_world_ned_m"], 3) for n, ag in agents.items()}
        speed = {n: math.hypot(*vector(ag["velocity_world_ned_mps"], 3)) for n, ag in agents.items()}
        ground = self.spec["staging"]["ground_z_ned_m"]
        center = self.target["center_2d_ned_m"]
        normal = self.target["approach_normal_xy"]
        anchor_key = "staging_outline_ned_m" if first else "anchor_samples_ned_m"
        per_agent = {}
        for n, ag in agents.items():
            if type(ag["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision observation for {n}")
            if ag["collision"]:
                self.collisions.add(n)
            p = pos[n]
            agl = ground - p[2]
            self.min_agl = min(self.min_agl, agl)
            camera = ag["camera"]
            self.timeline_ok &= camera["simulation_timestamp_ns"] == stamp
            view = framing(self.target[anchor_key], camera, c["frame_margin_fraction"])
            r = math.dist(p[:2], center)
            heading_error = abs(wrap_deg(yaw_degrees(ag["quaternion_xyzw"]) - inward_yaw_deg(center, p)))
            front = sum((x - y) * axis for x, y, axis in zip(p, center, normal))
            per_agent[n] = {
                "distance_m": r, "speed_mps": speed[n], "agl_m": agl,
                "heading_error_deg": heading_error, **view,
                "on_station": (
                    c["standoff_min_m"] <= r <= c["standoff_max_m"]
                    and front >= c["standoff_min_m"]
                    and c["min_observe_agl_m"] <= agl <= c["max_observe_agl_m"]
                    and heading_error <= c["heading_error_deg"] and view["in_frame"]
                ),
            }
        for a, b in itertools.combinations(pos.values(), 2):
            self.min_sep = min(self.min_sep, math.dist(a, b))
            dx, dz = math.dist(a[:2], b[:2]), abs(a[2] - b[2])
            self.downwash_violations += (
                dx < c["min_separation_m"] if dz < c["downwash_z_same_layer_m"]
                else dx < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]
            )

        marker = {"frame": frame["frame"], "t_s": t_s}
        if first:
            self.initial = self._start_state(pos, speed, per_agent, agents)
            if self.initial["pass"]:
                self.milestones["initial_staging"] = marker
        advance = min(self.initial["distance_m"][n] - item["distance_m"] for n, item in per_agent.items())
        if "initial_staging" in self.milestones and advance >= c["transit_min_progress_m"]:
            self.milestones.setdefault("fleet_approaches_landmark", marker)
        all_on_station = (
            all(item["on_station"] for item in per_agent.values()) and advance >= c["transit_min_progress_m"]
        )
        if "fleet_approaches_landmark" in self.milestones and all_on_station and max(speed.values()) <= c["max_arrival_speed_mps"]:
            self.milestones.setdefault("fleet_arrives_at_landmark", marker)
        if "fleet_arrives_at_landmark" in self.milestones and all_on_station and max(speed.values()) <= c["max_hold_speed_mps"]:
            if self.hold_start_ns is None or not 0 < gap <= c["max_sample_gap_s"]:
                self.hold_start_ns = stamp
            self.hold_s = (stamp - self.hold_start_ns) / 1e9
        else:
            self.hold_start_ns = None
            self.hold_s = 0.0
        self.max_hold_s = max(self.max_hold_s, self.hold_s)
        if self.hold_s >= c["joint_hold_s"]:
            self.milestones.setdefault("joint_hover_hold", marker)
        self.final = {"agents": per_agent, "min_progress_m": advance}

    def _start_state(self, pos: dict, speed: dict, measures: dict, agents: dict) -> dict:
        c = self.criteria
        slots = self.spec["staging"]["slots"]
        yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in self.names}
        errors = min(
            (max(math.dist(pos[n], slot["world_ned_m"]) for n, slot in zip(self.names, perm)),
             max(abs(wrap_deg(yaws[n] - slot["yaw_deg"])) for n, slot in zip(self.names, perm)))
            for perm in itertools.permutations(slots)
        )
        framed = all(x["in_frame"] and x["span_fraction"] >= c["min_start_landmark_span_fraction"] for x in measures.values())
        return {
            "pass": (errors[0] <= c["start_pos_error_m"] and errors[1] <= c["heading_error_deg"]
                     and max(speed.values()) <= c["max_start_speed_mps"] and framed),
            "max_start_error_m": errors[0],
            "max_heading_error_deg": errors[1],
            "max_speed_mps": max(speed.values()),
            "all_fpv_framed": framed,
            "distance_m": {n: x["distance_m"] for n, x in measures.items()},
            "agents": measures,
        }

    def result(self, count: int) -> dict:
        c = self.criteria
        checks = {name: name in self.milestones for name in self.spec["milestone_order"]}
        checks["joint_hover_hold"] = self.hold_s >= c["joint_hold_s"]
        if not checks["joint_hover_hold"]:
            self.milestones.pop("joint_hover_hold", None)
        checks.update({
            "timestamps_valid": self.timeline_ok,
            "collision_free": not self.collisions,
            "min_separation_ok": self.min_sep >= c["min_separation_m"],
            "downwash_safety": self.downwash_violations == 0,
            "min_agl_safety": self.min_agl >= c["min_agl_m"],
        })
        return {
            "task_id": self.spec["task_id"], "task_version": self.spec["task_version"],
            "success": all(checks.values()), "checks": checks, "frames": count,
            "target": self.target["label"], "milestones_reached": list(self.milestones), "milestones": self.milestones,
            "duration_s": (self.previous_ns - self.first_ns) / 1e9,
            "max_sample_gap_s": self.max_gap_s, "joint_terminal_hold_s": self.hold_s,
            "max_continuous_hold_s": self.max_hold_s, "min_separation_m": self.min_sep,
            "min_agl_m": self.min_agl, "downwash_violations": self.downwash_violations,
            "collisions": sorted(self.collisions), "start": self.initial, "final": self.final,
            "framing_evidence": "calibrated_projection",
        }


def evaluate(spec: dict, frames: list[dict]) -> dict:
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    score = FleetArrival(spec)
    for frame in frames:
        score.observe(frame)
    return score.result(len(frames))


def load_frames(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / "trajectory.json"
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    payload = json.loads(path.read_text())
    return payload if isinstance(payload, list) else payload["frames"]


def main(spec_path: Path = DEFAULT_SPEC_PATH) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--spec", type=Path, default=spec_path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(load_task_spec(args.spec), load_frames(args.trajectory))
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
