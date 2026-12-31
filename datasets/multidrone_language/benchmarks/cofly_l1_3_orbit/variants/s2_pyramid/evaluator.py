"""Observed-state role-agnostic evaluator for CoFly-S L1-3 S2 (Pyramid West Obelisk CCW ring orbit)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC_PATH = HERE / "task_spec.json"


def load_task_spec(path: Path | None = None) -> dict:
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap_deg(degrees: float) -> float:
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt: list[float]) -> list[float]:
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt: list[float]) -> list[float]:
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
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


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
    return euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg)


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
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


def yaw_degrees(q: list[float]) -> float:
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def projection(
    target: list[float],
    camera_position: list[float],
    camera_q: list[float],
    hfov_degrees: float,
    aspect: float = 16.0 / 9.0,
) -> dict:
    delta = [a - b for a, b in zip(target, camera_position)]
    forward, right, down = rotate_vec(camera_q, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def polar_from_target(target_2d: list[float], point_xy: list[float]) -> tuple[float, float]:
    """Return horizontal radius (m) and XY azimuth (deg, +X=0, +Y=90) from target center."""
    dx = float(point_xy[0]) - float(target_2d[0])
    dy = float(point_xy[1]) - float(target_2d[1])
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))


def polar_point_ned(target_2d: list[float], radius_m: float, az_deg: float, z_ned_m: float) -> list[float]:
    rad = math.radians(az_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def inward_yaw_deg(target_2d: list[float], point_xy: list[float]) -> float:
    return math.degrees(math.atan2(float(target_2d[1]) - float(point_xy[1]), float(target_2d[0]) - float(point_xy[0])))


def adjacent_angular_spacings(azimuths_by_drone: dict[str, float]) -> tuple[list[float], list[str]]:
    """Sort drones around the circle in CCW (decreasing UE/NED azimuth) and return adjacent gaps."""
    # In UE/NED (+X=0, +Y=90), top-down CCW corresponds to decreasing azimuth (0 -> -90 -> 180 -> +90).
    ordered = sorted(azimuths_by_drone.items(), key=lambda item: item[1] % 360.0, reverse=True)
    n = len(ordered)
    gaps = [((ordered[i][1] - ordered[(i + 1) % n][1]) % 360.0) for i in range(n)]
    return gaps, [name for name, _ in ordered]


def deployment_motion_aligned(geom: dict, previous_radii: dict | None, previous_azimuths: dict | None,
                              elapsed_s: float, limit_mps: float) -> bool:
    """Lock the reference once ingress radial motion and relative angular motion have settled."""
    if previous_radii is None or previous_azimuths is None or elapsed_s <= 0.0:
        return False
    limit_m = limit_mps * elapsed_s
    radial_motion = [abs(radius - previous_radii[name]) for name, radius in geom["radii_m"].items()]
    arc_motion = [
        geom["mean_radius_m"] * math.radians(wrap_deg(previous_azimuths[name] - azimuth))
        for name, azimuth in geom["azimuths_deg"].items()
    ]
    return max(radial_motion) <= limit_m and max(arc_motion) - min(arc_motion) <= limit_m


def _downwash_metrics(positions: dict[str, list[float]], names: list[str], criteria: dict) -> tuple[float, float, int]:
    z_same = float(criteria.get("downwash_z_same_layer_m", 1.0))
    r_dw = float(criteria.get("downwash_r_dw_m", 1.5))
    h_dw = float(criteria.get("downwash_h_dw_m", 2.5))
    d_min = float(criteria["min_separation_m"])

    min_pair = math.inf
    min_clr = math.inf
    violations = 0
    for i, a in enumerate(names):
        pa = positions[a]
        for b in names[i + 1:]:
            pb = positions[b]
            min_pair = min(min_pair, math.dist(pa, pb))
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < z_same:
                clr = dxy - d_min
                if dxy < d_min:
                    violations += 1
            else:
                clr = max(dxy - r_dw, dz - h_dw)
                if dxy < r_dw and dz < h_dw:
                    violations += 1
            min_clr = min(min_clr, clr)
    return min_pair, min_clr, violations


def frame_geometry(
    spec: dict,
    agents: dict,
    locked_orbit_r: float | None = None,
    locked_orbit_z: float | None = None,
) -> dict:
    """Compute role-agnostic circular ring orbit geometry from raw observed drone states."""
    names = list(spec["names"])
    tspec = spec["target"]
    t2d = tspec["center_2d_ned_m"]
    look_at = tspec["look_at_world_ned_m"]
    anchors = tspec["anchor_samples_ned_m"]
    min_vis = int(spec["criteria"].get("min_visible_anchors", 2))
    target_r = float(tspec["radius_m"] if locked_orbit_r is None else locked_orbit_r)
    target_z = float(tspec["orbit_z_ned_m"] if locked_orbit_z is None else locked_orbit_z)
    ideal_gap = 360.0 / len(names)

    positions: dict[str, list[float]] = {}
    radii: dict[str, float] = {}
    azimuths: dict[str, float] = {}
    speeds: dict[str, float] = {}
    z_vals: dict[str, float] = {}
    heading_err: dict[str, float] = {}
    target_in_frame: dict[str, bool] = {}

    for name in names:
        ag = agents[name]
        pos = [float(v) for v in ag["position_world_ned_m"]]
        vel = [float(v) for v in ag["velocity_world_ned_mps"]]
        positions[name] = pos
        r_xy, az = polar_from_target(t2d, pos[:2])
        radii[name] = r_xy
        azimuths[name] = az
        speeds[name] = math.hypot(*vel)
        z_vals[name] = pos[2]
        yaw = yaw_degrees(ag["quaternion_xyzw"])
        heading_err[name] = abs(wrap_deg(yaw - inward_yaw_deg(t2d, pos[:2])))

        cam = ag.get("camera")
        if cam is not None:
            aspect = cam["size_px"][0] / cam["size_px"][1]
            look_ok = bool(projection(look_at, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
            vis = sum(
                int(projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
                for pt in anchors
            )
            target_in_frame[name] = look_ok and vis >= min_vis
        else:
            target_in_frame[name] = False

    gaps, ccw_order = adjacent_angular_spacings(azimuths)
    mean_r = sum(radii.values()) / len(names)
    mean_z = sum(z_vals.values()) / len(names)
    min_pair, min_clr, dw_viol = _downwash_metrics(positions, names, spec["criteria"])

    return {
        "target_radius_m": target_r,
        "target_z_ned_m": target_z,
        "mean_radius_m": mean_r,
        "mean_z_ned_m": mean_z,
        "radii_m": radii,
        "azimuths_deg": azimuths,
        "adjacent_gaps_deg": gaps,
        "ccw_order": ccw_order,
        "max_radius_error_m": max(abs(r - target_r) for r in radii.values()),
        "max_angular_spacing_error_deg": max(abs(g - ideal_gap) for g in gaps),
        "max_z_error_m": max(abs(z - target_z) for z in z_vals.values()),
        "max_heading_error_deg": max(heading_err.values()),
        "max_speed_mps": max(speeds.values()),
        "min_pair_m": min_pair,
        "min_downwash_clearance_m": min_clr,
        "downwash_violations": dw_viol,
        "target_in_frame": target_in_frame,
        "all_in_frame": all(target_in_frame.values()),
    }


def evaluate(spec: dict, frames: list[dict]) -> dict:
    """Evaluate telemetry against L1-3 S2 circular CCW ring orbit criteria."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    score = _OrbitScore(spec, frames)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _OrbitScore:
    def __init__(self, spec, frames):
        self.spec = spec
        self.frames = frames
        self.names = list(self.spec["names"])
        c = self.spec["criteria"]
        self.phase_order = list(self.spec["milestone_order"])
        self.ground_z = float(self.spec["target"]["ground_z_ned_m"])

        self.first_ns = int(self.frames[0]["simulation_timestamp_ns"])
        self.previous = self.first_ns
        self.timestamps_ok = True
        self.max_gap_s = 0.0
        self.closest = math.inf
        self.min_dw_clr = math.inf
        self.dw_violations = 0
        self.min_agl = math.inf
        self.airborne_collisions: set[str] = set()
        self.ground_contacts: set[str] = set()
        self.path_length = dict.fromkeys(self.names, 0.0)
        self.last_pos: dict[str, list[float]] = {}

        self.reached: dict[str, dict] = {}
        self.phase_idx = 0
        self.hold_from: int | None = None
        self.in_frame_count = 0

        self.locked_orbit_r: float | None = None
        self.locked_orbit_z: float | None = None
        self.previous_radii: dict[str, float] | None = None
        self.prev_frame_az: dict[str, float] | None = None
        self.cum_deg = dict.fromkeys(self.names, 0.0)
        self.max_reverse_deg = 0.0
        self.max_orbit_radius_err = 0.0
        self.max_orbit_spacing_err = 0.0
        self.max_orbit_z_err = 0.0
        self.max_orbit_heading_err = 0.0
        self.start_summary: dict | None = None
        self.final_summary: dict | None = None

    def observe(self, index, frame):
        c = self.spec["criteria"]
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if set(agents) != set(self.names):
            raise ValueError(f"Frame {index}: expected agents {self.names}, got {sorted(agents)}")

        gap_s = (stamp - self.previous) / 1e9
        if index > 0:
            self.max_gap_s = max(self.max_gap_s, gap_s)
        self.timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= float(c["max_sample_gap_s"]))

        for n in self.names:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"{n}: missing bool collision observation")
            pos = [float(v) for v in ag["position_world_ned_m"]]
            agl = self.ground_z - pos[2]
            self.min_agl = min(self.min_agl, agl)
            if ag["collision"]:
                if agl <= float(c["ground_contact_margin_m"]):
                    self.ground_contacts.add(n)
                else:
                    self.airborne_collisions.add(n)
            if n in self.last_pos:
                self.path_length[n] += math.dist(self.last_pos[n], pos)
            self.last_pos[n] = pos
            cam = ag.get("camera")
            if cam is not None:
                self.timestamps_ok &= int(cam["simulation_timestamp_ns"]) == stamp

        geom = frame_geometry(self.spec, agents, locked_orbit_r=self.locked_orbit_r, locked_orbit_z=self.locked_orbit_z)
        self.closest = min(self.closest, geom["min_pair_m"])
        self.min_dw_clr = min(self.min_dw_clr, geom["min_downwash_clearance_m"])
        self.dw_violations += geom["downwash_violations"]
        if geom["all_in_frame"]:
            self.in_frame_count += 1

        z_ok = geom["max_z_error_m"] <= float(c["altitude_error_m"])
        heading_ok = geom["max_heading_error_deg"] <= float(c["heading_error_deg"])

        if index == 0:
            staging_z = self.spec["staging"]["z_ned_m"]
            staging_z_error = max(abs(agents[n]["position_world_ned_m"][2] - staging_z) for n in self.names)
            not_predeployed = max(geom["radii_m"].values()) > float(c["max_orbit_radius_m"])
            outside_target = min(geom["radii_m"].values()) >= float(c["min_orbit_radius_m"])
            start_ok = (
                not_predeployed
                and outside_target
                and geom["max_speed_mps"] <= float(c["start_speed_mps"])
                and geom["min_pair_m"] >= float(c["min_separation_m"])
                and staging_z_error <= float(c["altitude_error_m"])
                and heading_ok
            )
            self.start_summary = {
                "pass": start_ok,
                "not_predeployed": not_predeployed,
                "outside_target": outside_target,
                "radii_m": geom["radii_m"],
                "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_z_error_m": staging_z_error,
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "min_pair_m": geom["min_pair_m"],
            }
            if start_ok and self.phase_idx == 0 and self.phase_order[self.phase_idx] == "initial_staging":
                self.reached["initial_staging"] = {"frame": 0, "t_s": 0.0, **self.start_summary}
                self.phase_idx = 1

        if self.phase_idx == 1 and self.phase_order[self.phase_idx] == "ring_deployment":
            entry_geom = frame_geometry(self.spec, agents, locked_orbit_r=geom["mean_radius_m"], locked_orbit_z=geom["mean_z_ned_m"])
            entry_radius_in_band = float(c["min_orbit_radius_m"]) <= entry_geom["mean_radius_m"] <= float(c["max_orbit_radius_m"])
            entry_agl_ok = self.ground_z - entry_geom["mean_z_ned_m"] > 2.5
            non_reverse_entry = True
            if self.prev_frame_az is not None:
                entry_ccw = [wrap_deg(self.prev_frame_az[n] - geom["azimuths_deg"][n]) for n in self.names]
                non_reverse_entry = min(entry_ccw) >= -1.0
            deploy_ok = (
                entry_radius_in_band
                and entry_agl_ok
                and entry_geom["max_radius_error_m"] <= float(c["entry_radius_error_m"])
                and deployment_motion_aligned(entry_geom, self.previous_radii, self.prev_frame_az, gap_s, c["max_hold_speed_mps"])
                and entry_geom["max_z_error_m"] <= float(c["altitude_error_m"])
                and entry_geom["max_heading_error_deg"] <= float(c["heading_error_deg"])
                and non_reverse_entry
            )
            if deploy_ok:
                self.locked_orbit_r = entry_geom["mean_radius_m"]
                self.locked_orbit_z = entry_geom["mean_z_ned_m"]
                geom = frame_geometry(self.spec, agents, locked_orbit_r=self.locked_orbit_r, locked_orbit_z=self.locked_orbit_z)
                z_ok = geom["max_z_error_m"] <= float(c["altitude_error_m"])
                heading_ok = geom["max_heading_error_deg"] <= float(c["heading_error_deg"])
                self.reached["ring_deployment"] = {
                    "frame": index,
                    "t_s": (stamp - self.first_ns) / 1e9,
                    "locked_orbit_radius_m": self.locked_orbit_r,
                    "locked_orbit_z_ned_m": self.locked_orbit_z,
                    "max_radius_error_m": geom["max_radius_error_m"],
                    "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                }
                self.phase_idx = 2

        self._orbit(index, stamp, geom, z_ok, heading_ok)

    def _orbit(self, index, stamp, geom, z_ok, heading_ok):
        c = self.spec["criteria"]
        if "ring_deployment" in self.reached:
            if self.prev_frame_az is not None and index > self.reached["ring_deployment"]["frame"]:
                for n in self.names:
                    # CCW step in UE/NED (+X=0, +Y=90): decreasing azimuth => prev - now > 0
                    d_ccw = wrap_deg(self.prev_frame_az[n] - geom["azimuths_deg"][n])
                    self.cum_deg[n] += d_ccw
                    if d_ccw < 0.0:
                        self.max_reverse_deg = max(self.max_reverse_deg, -d_ccw)

            self.max_orbit_radius_err = max(self.max_orbit_radius_err, geom["max_radius_error_m"])
            self.max_orbit_spacing_err = max(self.max_orbit_spacing_err, geom["max_angular_spacing_error_deg"])
            self.max_orbit_z_err = max(self.max_orbit_z_err, geom["max_z_error_m"])
            self.max_orbit_heading_err = max(self.max_orbit_heading_err, geom["max_heading_error_deg"])

            orbit_geom_ok = (
                geom["max_radius_error_m"] <= float(c["orbit_radius_error_m"])
                and z_ok
                and heading_ok
            )
            min_orb = min(self.cum_deg.values())
            mean_orb = sum(self.cum_deg.values()) / len(self.names)

            for m_name, deg_thresh in (("orbit_90deg", 90.0), ("orbit_180deg", 180.0), ("orbit_270deg", 270.0)):
                if self.phase_idx < len(self.phase_order) and self.phase_order[self.phase_idx] == m_name:
                    if min_orb >= deg_thresh - 1e-6 and orbit_geom_ok:
                        self.reached[m_name] = {
                            "frame": index,
                            "t_s": (stamp - self.first_ns) / 1e9,
                            "min_orbit_angle_deg": min_orb,
                            "mean_orbit_angle_deg": mean_orb,
                            "max_radius_error_m": geom["max_radius_error_m"],
                            "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                        }
                        self.phase_idx += 1

            terminal_ok = (
                all((float(c["min_orbit_angle_deg"]) - 1e-6) <= v <= float(c["max_orbit_angle_deg"]) for v in self.cum_deg.values())
                and geom["max_radius_error_m"] <= float(c["entry_radius_error_m"])
                and z_ok
                and heading_ok
                and geom["max_speed_mps"] <= float(c["max_hold_speed_mps"])
            )
            if self.phase_idx == 5 and self.phase_order[self.phase_idx] == "orbit_360deg_hold" and terminal_ok:
                self.reached["orbit_360deg_hold"] = {
                    "frame": index,
                    "t_s": (stamp - self.first_ns) / 1e9,
                    "min_orbit_angle_deg": min_orb,
                    "mean_orbit_angle_deg": mean_orb,
                    "max_radius_error_m": geom["max_radius_error_m"],
                    "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                }
                self.phase_idx = 6

            if self.phase_idx == len(self.phase_order) and terminal_ok:
                if self.hold_from is None:
                    self.hold_from = stamp
            else:
                self.hold_from = None

        self.final_summary = {
            "per_drone_orbit_angle_deg": dict(self.cum_deg),
            "mean_orbit_angle_deg": sum(self.cum_deg.values()) / len(self.names),
            "radii_m": geom["radii_m"],
            "max_radius_error_m": geom["max_radius_error_m"],
            "adjacent_gaps_deg": geom["adjacent_gaps_deg"],
            "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
            "max_z_error_m": geom["max_z_error_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
        }
        self.previous_radii = dict(geom["radii_m"])
        self.prev_frame_az = dict(geom["azimuths_deg"])
        self.previous = stamp

    def result(self):
        c = self.spec["criteria"]
        joint_s = (self.previous - self.hold_from) / 1e9 if self.hold_from is not None else 0.0
        in_frame_fraction = self.in_frame_count / len(self.frames)
        min_orbit_deg = min(self.cum_deg.values())
        max_orbit_deg = max(self.cum_deg.values())
        mean_orbit_deg = sum(self.cum_deg.values()) / len(self.names)
        arrived = "ring_deployment" in self.reached

        checks = {
            "initial_staging": bool(self.start_summary and self.start_summary["pass"]),
            "ordered_milestones_reached": self.phase_idx == len(self.phase_order),
            "orbit_angle_completed": (float(c["min_orbit_angle_deg"]) - 1e-6) <= min_orbit_deg and max_orbit_deg <= float(c["max_orbit_angle_deg"]),
            "orbit_direction_monotonic": self.max_reverse_deg <= float(c["max_reverse_angle_deg"]),
            "orbit_radius_maintained": arrived and self.max_orbit_radius_err <= float(c["orbit_radius_error_m"]),
            "altitude_and_inward_facing_maintained": (
                arrived
                and self.max_orbit_z_err <= float(c["altitude_error_m"])
                and self.max_orbit_heading_err <= float(c["heading_error_deg"])
            ),
            "joint_terminal_hold": joint_s >= float(c["joint_hold_s"]),
            "target_in_frame": in_frame_fraction >= float(c["min_target_in_frame_fraction"]),
            "continuous_synchronized_sampling": self.timestamps_ok,
            "separation_and_downwash": self.closest >= float(c["min_separation_m"]) and self.dw_violations == 0,
            "airborne_collision_free": not self.airborne_collisions and not self.ground_contacts,
        }
        return {
            "success": all(checks.values()),
            "task_id": self.spec["task_id"],
            "parent_task_id": self.spec["parent_task_id"],
            "variant_id": self.spec["variant_id"],
            "scene_slot": self.spec["scene_slot"],
            "scene_id": self.spec["scene_id"],
            "task_slug": self.spec["task_slug"],
            "level": self.spec["level"],
            "primary_dimension": self.spec["primary_dimension"],
            "checks": checks,
            "frames": len(self.frames),
            "duration_s": (self.previous - self.first_ns) / 1e9,
            "max_sample_gap_s": self.max_gap_s,
            "t_arr_s": self.reached["ring_deployment"]["t_s"] if arrived else None,
            "per_drone_orbit_angle_deg": dict(self.cum_deg),
            "min_orbit_angle_deg": min_orbit_deg,
            "max_orbit_angle_deg": max_orbit_deg,
            "mean_orbit_angle_deg": mean_orbit_deg,
            "max_reverse_angle_deg": self.max_reverse_deg,
            "max_orbit_radius_error_m": self.max_orbit_radius_err if arrived else None,
            "max_orbit_spacing_error_deg": self.max_orbit_spacing_err if arrived else None,
            "max_orbit_z_error_m": self.max_orbit_z_err if arrived else None,
            "max_orbit_heading_error_deg": self.max_orbit_heading_err if arrived else None,
            "joint_terminal_hold_s": joint_s,
            "target_in_frame_fraction": in_frame_fraction,
            "min_separation_m": self.closest,
            "min_downwash_clearance_m": self.min_dw_clr,
            "downwash_violations": self.dw_violations,
            "min_agl_m": self.min_agl,
            "airborne_collisions": sorted(self.airborne_collisions),
            "ground_contacts": sorted(self.ground_contacts),
            "path_length_m": self.path_length,
            "milestones_reached": list(self.reached),
            "milestones": self.reached,
            "phases_reached": list(self.reached),
            "phases": self.reached,
            "start": self.start_summary,
            "final": self.final_summary,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--trajectory", type=Path, default=HERE / "trajectory.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    episode_spec = args.trajectory.with_name("task_spec.json")
    spec = load_task_spec(args.spec or (episode_spec if episode_spec.is_file() else DEFAULT_SPEC_PATH))
    traj = json.loads(args.trajectory.read_text(encoding="utf-8"))
    result = evaluate(spec, traj["frames"] if isinstance(traj, dict) else traj)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
