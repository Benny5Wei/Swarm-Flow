"""Runtime event/fault triggers and benchmark-exact trajectory serialization for CoFly-S."""
from __future__ import annotations

import copy
import math
from typing import Any

from .task_registry import BENCHMARKS_ROOT, TaskConfig, _load_module


POWER_LOSS_VERSIONS = {
    "L2-7": (
        "cofly-s-l2-7-citysample-native-power-loss-v2",
        "cofly-s-l2-7-citysample-native-power-loss-v5",
    ),
    "L2-7__s2_ridge_ruins": (
        "cofly-s-l2-7-ridge-ruins-power-loss-v2",
        "cofly-s-l2-7-ridge-ruins-power-loss-v2-r1230",
    ),
    "L2-7__s3_industrial_plant": ("cofly-s-l2-7-s3-native-supports-v2",),
    "L2-15": ("cofly-s-l2-15-s1_industrial_plant-power-loss-v2",),
    "L2-15__s2_forest": ("cofly-s-l2-15-s2_industrial_plant-power-loss-v2",),
    "L2-15__s3_pyramid": ("cofly-s-l2-15-s3-pyramid-power-loss-v2",),
}


def uses_simulator_power_loss(cfg: TaskConfig) -> bool:
    return cfg.raw_spec.get("task_version") in POWER_LOSS_VERSIONS.get(cfg.task_id, ())


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Convert ZYX Euler angles (deg) to [x, y, z, w] quaternion."""
    hr = math.radians(roll_deg) * 0.5
    hp = math.radians(pitch_deg) * 0.5
    hy = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def yaw_degrees_from_quat(q: list[float]) -> float:
    x, y, z, w = q
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


class RuntimeEventTracker:
    """Tracks and triggers authentic mid-mission events/faults without leaking hidden spec to pilot."""

    def __init__(self, cfg: TaskConfig) -> None:
        self.cfg = cfg
        self.slug = cfg.task_slug.split("/")[0]
        self.key = cfg.task_id.split("__")[0]
        self.ev = _load_module("_runtime_eval", cfg.evaluator_path) if self.key in {
            "L3-4", "L3-5", "L3-8", "L3-10", "L3-11", "L3-13", "L3-14"
        } else None
        self.task = copy.deepcopy(cfg.internal_task)
        self.prev_t = 0.0
        self.holds = {}
        self.completed = set()
        self.interrupts = []
        self.join_event = None
        self.waiting = self.task.get("reinforcement_drone")
        self.payloads = self.task.get("sensors", {}).get("drone_payloads", {})
        self.flash_log = []
        self.round_valid = True
        self.sides = {}
        self.orbit_start = {}
        self.swap_start = None
        self.first_lane = None
        self.lanes = None

        self.faulted_drones: set[str] = set()
        self.dropout_event_record: dict[str, Any] | None = None
        self.dropout_safe_park_ned: dict[str, list[float]] = {}
        self.simulator_power_loss = uses_simulator_power_loss(cfg)
        self.pre_loss_arc = dict.fromkeys(cfg.drone_ids, 0.0)
        self.previous_ring_azimuth = None
        self.orbit_entered = False
        if self.simulator_power_loss and self.key == "L2-15":
            geometry = BENCHMARKS_ROOT / "cofly_l2_15_dropout_resume_orbit/variants/s3_pyramid/evaluator.py"
            self.orbit_geometry = _load_module("_runtime_power_loss_geometry", geometry)

        # L3-10 state
        self.l3_10_scene_props: dict[str, Any] | None = None
        self.l3_10_obs_acc: dict[str, float] = {}
        self.l3_10_obs_done: set[str] = set()
        self.l3_10_switched = False

        # L3-13 state
        self.l3_13_scene_props: dict[str, Any] | None = None
        self.l3_13_r1_cov = {}
        self.l3_13_opened = False

        self.native_change = None
        self.native_runner = "mission" in self.task or "native_patrol" in self.task
        if "stations_native" in self.task and self.key == "L3-13":
            module = _load_module("_cofly_native_change", BENCHMARKS_ROOT / self.slug / "native_change.py")
            self.native_change = module.NativeChangeTracker(self.task)
        elif not self.native_runner:
            self._init_task_state()

    def _init_task_state(self) -> None:
        if self.slug == "cofly_l3_10_cross_memory_verify":
            palette = self.task["color_palette"]
            stack_colors = self.task["stack_colors"]
            target_color = self.task["target_color"]
            stack_order = self.task["stack_order"]
            self.l3_10_obs_acc = dict.fromkeys(stack_order, 0.0)
            self.l3_10_scene_props = {
                "west_boards": {
                    sname: {
                        "actor": self.task["stacks"][sname]["marker_actor"],
                        "color": stack_colors[sname],
                        "rgb": list(palette[stack_colors[sname]]["rgb"]),
                        "pos_ned_m": list(self.task["stacks"][sname]["marker_center_ned_m"]),
                        "spawned": False,
                        "ue_verified": False,
                        "removed_after_round1": False,
                        "removed_t_s": None,
                        "visible_after_removal": True,
                    }
                    for sname in stack_order
                },
                "east_beacon": {
                    "actor": self.task["east_gantry"]["beacon_actor"],
                    "color": target_color,
                    "rgb": list(palette[target_color]["rgb"]),
                    "pos_ned_m": list(self.task["east_gantry"]["beacon_center_ned_m"]),
                    "spawned": False,
                    "ue_verified": False,
                    "initially_hidden": True,
                    "revealed": False,
                    "revealed_t_s": None,
                },
            }

        elif self.slug == "cofly_l3_13_cross_round_change":
            palette = self.task["door_palette"]
            open_rgb = list(palette["open_shutter"]["rgb"])
            closed_rgb = list(palette["closed_shutter"]["rgb"])
            dock_order = list(self.task["dock_order"])
            self.l3_13_r1_cov = {(d, side): 0.0 for d in dock_order for side in ("east", "west")}
            self.l3_13_scene_props = {
                "west_markers": {
                    d: {
                        "actor": self.task["docks"][d]["west_marker"].get("actor_name") or self.task["docks"][d]["west_marker"]["actor"],
                        "color": self.task["docks"][d]["west_marker"]["color"],
                        "rgb": list(self.task["docks"][d]["west_marker"]["rgb"]),
                        "shape": self.task["docks"][d]["west_marker"]["shape"],
                        "pos_ned_m": list(self.task["docks"][d]["west_marker"]["center_ned_m"]),
                        "spawned": False,
                        "ue_verified": False,
                    }
                    for d in dock_order
                },
                "east_doors": {
                    d: {
                        "actor": self.task["docks"][d]["east_door"]["shutter_actor"],
                        "door_center_ned_m": list(self.task["docks"][d]["east_door"]["center_ned_m"]),
                        "spawned": False,
                        "ue_verified": False,
                        "round1_state": self.task["docks"][d]["round1_door_state"],
                        "round2_state": self.task["docks"][d]["round2_door_state"],
                        "round1_shutter_pos_ned_m": list(
                            self.task["docks"][d]["east_door"]["open_shutter_ned_m"]
                            if self.task["docks"][d]["round1_door_state"] == "open"
                            else self.task["docks"][d]["east_door"]["closed_shutter_ned_m"]
                        ),
                        "round1_shutter_rgb": (
                            open_rgb if self.task["docks"][d]["round1_door_state"] == "open" else closed_rgb
                        ),
                        "round2_shutter_pos_ned_m": list(
                            self.task["docks"][d]["east_door"]["open_shutter_ned_m"]
                            if self.task["docks"][d]["round1_door_state"] == "open"
                            else self.task["docks"][d]["east_door"]["closed_shutter_ned_m"]
                        ),
                        "round2_shutter_rgb": (
                            open_rgb if self.task["docks"][d]["round1_door_state"] == "open" else closed_rgb
                        ),
                        "opened_between_rounds": False,
                        "door_changed_t_s": None,
                    }
                    for d in dock_order
                },
            }

    def _held(self, key, condition, now, duration):
        if not condition:
            self.holds.pop(key, None)
            return False
        return now - self.holds.setdefault(key, now) >= duration - 1e-6

    def _fault(self, agents, now):
        task = self.task
        c = task["criteria"]
        drop = task.get("dropout", {})
        if self.key == "L3-3":
            nominal = task["nominal_dropout"]
            name = nominal["agent"]
            x, y = task["target"]["target_2d_ned_m"]
            px, py, _ = agents[name]["position_world_ned_m"]
            az = math.degrees(math.atan2(py - y, px - x))
            if not c["orbit_r_min_m"] <= math.hypot(px - x, py - y) <= c["orbit_r_max_m"]:
                return None
            if not -1e-6 <= wrap_deg(az - nominal["dropout_az_deg"]) <= c["max_step_az_deg"]:
                return None
            angle = math.radians(az)
            r = nominal["park_radius_m"]
            self.dropout_safe_park_ned[name] = [x + r * math.cos(angle), y + r * math.sin(angle), nominal["park_z_ned_m"]]
            return name
        if self.key == "L3-8":
            fm = self.ev.frame_metrics(task, agents)
            for pair, state in fm["group_target"].items():
                if self._held(pair, state["steady"], now, c["round1_hold_s"]):
                    self.completed.add(tuple(pair.split("@")))
            if self.swap_start is None and any(
                g != other and t != target for g, t in self.completed for other, target in self.completed
            ):
                self.swap_start = now
            # Match the reference mid-swap delay, measured from both inspections.
            if self.swap_start is None or now - self.swap_start < 3.2 - 1e-6:
                return None
            name = drop["reference_agent"]
        elif self.key == "L3-11":
            fm = self.ev.frame_metrics(task, agents)
            required = [k for k, status in task["initial_status"].items() if status != "unvisited"]
            for name, targets in fm["by_agent_target"].items():
                for target in required:
                    key = name, target
                    if self._held(key, targets[target]["steady"], now, c["waypoint_hold_s"]):
                        self.completed.add(key)
                if all((name, target) in self.completed for target in required):
                    break
            else:
                return None
        else:
            name = drop.get("nominal_agent") or drop.get("agent")
            if not name or now < drop.get("t_drop_s", 12.0) - 1e-6:
                return None
        park = drop.get("nominal_safe_exit_ned_m") or (drop.get("safe_park") or drop.get("park_station", {})).get("world_ned_m")
        if park:
            self.dropout_safe_park_ned[name] = park
        return name

    def _power_loss_candidate(self, agents: dict, now: float) -> str | None:
        if self.key == "L2-7":
            drop = self.task["dropout"]
            return drop["nominal_agent"] if now >= drop["t_drop_s"] - 1e-6 else None

        geometry = self.orbit_geometry
        p = self.task["parameters"]
        c = self.task["criteria"]
        target = self.task["target"]
        center = target["target_2d_ned_m"]
        angles = {}
        all_entered = True
        for name, agent in agents.items():
            pos = agent["position_world_ned_m"]
            az = geometry.compass_az_deg(center, pos[:2])
            bearing_error = abs(wrap_deg(yaw_degrees_from_quat(agent["quaternion_xyzw"]) - az - 180.0))
            radius_error = abs(math.dist(center, pos[:2]) - p["orbit_radius_m"])
            altitude_ok = abs(pos[2] - p["orbit_z_ned_m"]) <= c["altitude_error_m"]
            all_entered &= (
                altitude_ok and radius_error <= c["entry_radius_error_m"]
                and bearing_error <= c["entry_yaw_error_deg"]
            )
            if (altitude_ok and radius_error <= c["orbit_radius_error_m"]
                    and bearing_error <= c["orbit_yaw_error_deg"]
                    and any(geometry.is_in_camera_fov(agent["camera"], point) for point in target["anchor_samples_ned_m"])):
                angles[name] = az
        if not self.orbit_entered:
            if all_entered:
                self.orbit_entered = True
                self.previous_ring_azimuth = angles
            return None
        for name in angles.keys() & self.previous_ring_azimuth.keys():
            self.pre_loss_arc[name] += max(0.0, wrap_deg(angles[name] - self.previous_ring_azimuth[name]))
        self.previous_ring_azimuth = angles
        nominal = p["nominal_dropout_drone"]
        ready = (nominal in angles and self.pre_loss_arc[nominal] >= p["dropout_pre_sweep_deg"] - 1e-6
                 and min(self.pre_loss_arc.values()) >= c["min_pre_drop_arc_deg"] - 1e-6)
        return nominal if ready else None

    def _dropout(self, agents, stamp, t_s, timestamp_ns, inject_power_loss):
        if self.simulator_power_loss:
            if stamp["frame"] == 0:
                return None
            name = self._power_loss_candidate(agents, t_s)
            if name is None:
                return None
            if inject_power_loss is not None:
                inject_power_loss(name, agents[name]["position_world_ned_m"], timestamp_ns)
                agents[name].pop("camera")
                agents[name]["camera_lost"] = True
                stamp = {**stamp, "ue_verified": True, "simulation_timestamp_ns": timestamp_ns,
                         "mechanism": "simulator_power_loss"}
        else:
            name = self._fault(agents, t_s)
            if name is None:
                return None
        self.faulted_drones.add(name)
        self.dropout_event_record = {**stamp, "event_type": "logical_node_dropout", "agent": name}
        return self.dropout_event_record

    def _interrupt_ready(self, agents, now):
        if self.lanes is None:
            info = self.ev.infer_initial_pairs_and_lanes(self.task, agents)
            self.lanes = {key: info[key] for key in ("LaneA", "LaneB")}
        bands = self.ev.frame_metrics(self.task, agents, self.lanes)["cottage_bands"]
        c = self.task["criteria"]
        if self.first_lane is None:
            for lane in self.lanes:
                if self._held(lane, bands[f"{lane}@P1"]["steady"], now, c["step1_hold_s"]):
                    self.first_lane = lane
                    break
            return False
        other = "LaneB" if self.first_lane == "LaneA" else "LaneA"
        ready = bands[f"{self.first_lane}@P1"]["anchored"] and bands[f"{other}@P2"]["steady"]
        return self._held("P2", ready, now, c["step2_hold_s"])

    def _join_ready(self, agents):
        # Require actual angular progress from both on-duty drones before releasing the reserve.
        task = self.task
        fm = self.ev.frame_metrics(task, agents)
        c = task["criteria"]
        active = set()
        in_orbit = {}
        for tid, target in task["targets"].items():
            occupants = fm["occupancy_by_target"][tid]
            if len(occupants) != 1 or occupants[0] == self.waiting:
                continue
            name = occupants[0]
            pos = fm["positions"][name]
            x, y = target["center_2d_ned_m"]
            radius = math.hypot(pos[0] - x, pos[1] - y)
            az = math.degrees(math.atan2(pos[1] - y, pos[0] - x))
            if not (
                c["orbit_min_radius_m"] <= radius <= c["orbit_max_radius_m"]
                and abs(pos[2] - target["orbit_z_ned_m"]) <= c["orbit_session_alt_tol_m"]
                and abs(wrap_deg(fm["yaws_deg"][name] - az - 180)) <= c["max_heading_error_deg"]
            ):
                continue
            key = name, tid
            start = self.orbit_start.get(key, az)
            in_orbit[key] = start
            if abs(wrap_deg(az - start)) >= c["min_orbit_angle_deg"] / 4:
                active.add(name)
        self.orbit_start = in_orbit
        return len(active) == len(agents) - 1

    def _round_ready(self, agents, first, dt, now):
        task = self.task
        c = task["criteria"]
        fm = self.ev.frame_metrics(task, agents)
        if first:
            speed = fm["max_speed_mps"] if "max_speed_mps" in fm else max(fm["speed_mps"].values())
            self.round_valid = (
                speed <= c["max_start_speed_mps"] and fm["min_pair_m"] >= c["min_separation_m"]
                and fm["min_agl_m"] >= c["min_agl_m"] and fm.get("min_dock_aabb_clearance_m", 0) >= 0
            )
        if self.key == "L3-10":
            positions = fm["positions"].values()
            if first:
                self.round_valid &= all(self.ev._in_staging_zone(task, p) for p in positions)
            if "beacon_premature_max_dist_xy_m" in c:
                center = task["east_gantry"]["landmark_xy_ned_m"]
                premature = any(math.dist(p[:2], center) <= c["beacon_premature_max_dist_xy_m"] for p in positions)
            else:
                premature = any(p[0] >= c.get("east_cross_x_ned_m", 15.0) for p in positions)
            self.round_valid &= not premature
            for stack, observations in fm["west_board_obs"].items():
                if any(v["obs_ok"] for v in observations.values()):
                    self.l3_10_obs_acc[stack] += dt
                if self.l3_10_obs_acc[stack] >= c["west_obs_min_hold_s"] - 1e-6:
                    self.l3_10_obs_done.add(stack)
            return self.round_valid and len(self.l3_10_obs_done) == len(task["stack_order"])

        if first:
            if "side" in fm:
                self.sides = fm["side"]
                self.round_valid &= fm["opposite_sides"]
            else:
                west, east, ok = self.ev.infer_round1_sides(task, [{"agents": agents}])
                self.sides = {west: "west", east: "east"}
                self.round_valid &= ok
        if not self.round_valid:
            return False
        hold = c["obs_min_hold_s"]
        for name, side in self.sides.items():
            for dock in task["dock_order"]:
                key = dock, side
                if "side" in fm:
                    self.round_valid &= fm["side"][name] == side
                    if self._held(key, fm["obs"][name][side][dock], now, hold):
                        self.l3_13_r1_cov[key] = hold
                else:
                    self.round_valid &= fm[f"on_{side}"][name]
                    if fm[f"{side}_obs"][dock][name]["obs_ok"]:
                        self.l3_13_r1_cov[key] += dt
        return self.round_valid and min(self.l3_13_r1_cov.values()) >= hold - 1e-6

    def _switch_scene(self, client, now):
        task = self.task
        live = client is not None and self.cfg.eval_support_tier == "full"
        expected = {}
        if live:
            ctrl = _load_module("_scene_control", self.cfg.suite_dir / "controller.py")
        if self.key == "L3-10":
            self.l3_10_switched = True
            props = self.l3_10_scene_props
            for board in props["west_boards"].values():
                if live:
                    x, y, _ = board["pos_ned_m"]
                    expected[board["actor"]] = [100*x, 100*y, -1500.0]
                    ctrl.hide_cube_physically(client, board["actor"], expected[board["actor"]])
                board.update(removed_after_round1=True, removed_t_s=now, visible_after_removal=False)
            beacon = props["east_beacon"]
            if live:
                pos = task["east_gantry"]["beacon_center_ue_cm"]
                ctrl.show_cube_physically(client, beacon["actor"], pos, beacon["rgb"], color_name=beacon["color"])
                expected[beacon["actor"]] = [*pos[:2], pos[2] + ctrl.COLOR_BOARD_MESHES[beacon["color"]]["beacon_z_offset_cm"]]
            beacon.update(revealed=True, revealed_t_s=now)
            changed = [*props["west_boards"].values(), beacon]
            event = "west_boards_removed_east_beacon_revealed"
        else:
            self.l3_13_opened = True
            dock = task["expected_changed_dock"]
            spec = task["docks"][dock]
            door = spec["east_door"]
            if live:
                ctrl.open_dock_door_physically(client, task, dock)
                y = spec["center_ue_cm"][1]
                expected[door["shutter_actor"]] = [1480.0, y, -1500.0]
                expected[door["interior_actor"]] = [1480.0, y, 480.0]
            record = self.l3_13_scene_props["east_doors"][dock]
            record.update(
                round2_shutter_pos_ned_m=door["open_shutter_ned_m"],
                round2_shutter_rgb=task["door_palette"]["open_shutter"]["rgb"],
                opened_between_rounds=True, door_changed_t_s=now,
            )
            changed = [record]
            event = "dock_door_opened_between_rounds"
        for actor, position in expected.items():
            actual = list(map(float, client.request(f"vget /object/{actor}/location").split()))
            if not math.dist(actual, position) <= 2.0:
                raise RuntimeError("Scene transition failed UE position readback")
        for prop in changed:
            prop["ue_verified"] = live
        return event, live

    def on_substep(self, *, frame_idx: int, t_s: float, agents: dict, ue_client: Any = None,
                   timestamp_ns: int | None = None, inject_power_loss=None):
        first = frame_idx == 0
        dt = 0.0 if first else t_s - self.prev_t
        self.prev_t = t_s
        events, alerts = [], []
        stamp = {"t_s": round(t_s, 6), "frame": frame_idx, "ue_verified": False}
        if self.native_change is not None:
            if self.native_change.step(ue_client, agents, t_s, dt, first):
                events.append({**stamp, "event_type": "native_change_verified", "ue_verified": True})
            return events, alerts
        if self.native_runner:
            # The dedicated runner owns the observed census, motor interruption or patrol command.
            return events, alerts
        if first:
            props = self.l3_10_scene_props or self.l3_13_scene_props
            if props:
                for group, records in props.items():
                    items = [records] if group == "east_beacon" else records.values()
                    for prop in items:
                        if ue_client is not None and self.cfg.eval_support_tier == "full":
                            pos = ue_client.request(f"vget /object/{prop['actor']}/location")
                            xyz = list(map(float, pos.split()))
                            if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
                                raise RuntimeError("UE scene object unavailable at reset")
                            prop.update(spawned=True, ue_verified=True)
            for name, payload in self.payloads.items():
                events.append({**stamp, "event_type": "payload_status", "agent": name, "payload_type": payload})

        if not self.faulted_drones and self.key in {"L1-7", "L2-7", "L2-15", "L3-3", "L3-8", "L3-11"}:
            dropout = self._dropout(agents, stamp, t_s, timestamp_ns, inject_power_loss)
            if dropout:
                events.append(dropout)
                alerts.append({"from": "SYSTEM", "type": "FAULT_ALERT", "agent": dropout["agent"], "t_s": t_s})

        if self.key == "L3-4" and not self.interrupts and self._interrupt_ready(agents, t_s):
            message = "返回原址"
            command = {**stamp, "event_type": "interrupt_command", "command_zh": message}
            self.interrupts.append(command)
            events.append(command)
            alerts.append({"from": "SYSTEM", "type": "INTERRUPT", "message": message, "t_s": t_s})

        if self.waiting and self._join_ready(agents):
            self.join_event = {**stamp, "event": "join_event", "event_type": "join_event", "drone": self.waiting}
            events.append(self.join_event)
            alerts.append({"from": "SYSTEM", "type": "JOIN", "agent": self.waiting, "t_s": t_s})
            self.waiting = None

        if self.key in {"L3-10", "L3-13"} and not (self.l3_10_switched or self.l3_13_opened):
            if self._round_ready(agents, first, dt, t_s):
                event, verified = self._switch_scene(ue_client, t_s)
                events.append({**stamp, "event_type": event, "ue_verified": verified})

        if self.key == "L3-14":
            flashes = self.flash_log
            if flashes and "t_off_s" not in flashes[-1]:
                if t_s - flashes[-1]["t_on_s"] >= self.task.get("alarm_flash_duration_s", 1.4) - 1e-6:
                    flashes[-1]["t_off_s"] = t_s
                    events.append({**stamp, "event_type": "flash_off"})
            elif len(flashes) < len(self.task["alarm_order"]) and (
                not flashes or t_s >= flashes[-1]["t_off_s"] + self.task.get("alarm_inter_gap_s", 0.3)
            ):
                station = self.task["alarm_order"][len(flashes)]
                fm = self.ev.frame_metrics(self.task, agents)
                watching = any(
                    pair[s]["steady"] for pair in fm["pair_stations"].values() for s in self.task["alarm_candidates"]
                )
                if watching and fm["lanes_ok"] and fm["station_in_frame"][station]["any_drone"]:
                    flashes.append({"station": station, "t_on_s": t_s, "triggered_by_fov": True, "ue_verified": False})
                    events.append({**stamp, "event_type": "flash_on"})
        return events, alerts

    def build_top_level_metadata(
        self,
        *,
        overview_camera_meta: dict[str, Any] | None = None,
        measured_ground_z_ned_m: float | None = None,
        scene_objects_override: dict[str, Any] | None = None,
        failure_ground_actor: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return task-specific top-level keys required by unmodified evaluator.py."""
        meta: dict[str, Any] = {
            "task_id": self.cfg.task_id,
            "task_slug": self.cfg.task_slug,
            "scene_id": self.cfg.scene_id,
            "map": self.cfg.map_asset,
            "hz": self.cfg.hz,
            "names": list(self.cfg.drone_ids),
        }
        if self.join_event:
            meta["join_event"] = self.join_event
        if self.interrupts:
            meta["interrupt_events"] = self.interrupts
        if self.flash_log:
            meta["beacon_flashes"] = self.flash_log
        if overview_camera_meta is not None:
            meta["overview_camera"] = overview_camera_meta
        if self.dropout_event_record is not None:
            meta["dropout_event"] = self.dropout_event_record
        if self.simulator_power_loss and self.cfg.backend == "airsim":
            meta["failure_ground_actor"] = failure_ground_actor or []
            if measured_ground_z_ned_m is not None:
                meta["fault_ground_z_ned_m"] = measured_ground_z_ned_m
        if self.native_change is not None and self.native_change.event is not None:
            meta["native_change"] = dict(self.native_change.event)
        if self.l3_10_scene_props is not None:
            meta["scene_props"] = self.l3_10_scene_props
        if self.l3_13_scene_props is not None:
            meta["scene_props"] = self.l3_13_scene_props
        if scene_objects_override is not None:
            meta["scene_objects"] = scene_objects_override
        elif self.slug == "cofly_l2_11_orbit_locate_verify":
            mg = self.task.get("marker_geometry")
            if isinstance(mg, dict):
                meta["scene_objects"] = {"red_anomaly_marker": copy.deepcopy(mg)}
        if self.slug == "cofly_l2_17_complementary_view":
            meta["schema"] = "cofly-trajectory-v1"
            meta["measured_ground_z_ned_m"] = (
                measured_ground_z_ned_m if measured_ground_z_ned_m is not None else self.cfg.ground_z_ned_m
            )
        if self.slug == "cofly_l3_1_high_low_search":
            meta["events"] = []
        return meta


def format_eval_trajectory(
    cfg: TaskConfig,
    frames: list[dict[str, Any]],
    tracker: RuntimeEventTracker,
    *,
    overview_camera_meta: dict[str, Any] | None = None,
    measured_ground_z_ned_m: float | None = None,
    scene_objects_override: dict[str, Any] | None = None,
    failure_ground_actor: list[str] | None = None,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Serialize recorded frames into the exact schema expected by cfg.evaluator_path."""
    if cfg.evaluator_cli_style == "score_task_spec":
        for frame in frames:
            frame["time_s"] = frame["t_s"]
            for agent in frame["agents"].values():
                camera = agent["camera"]
                agent.update(
                    pos_ned_m=agent["position_world_ned_m"],
                    vel_ned_mps=agent["velocity_world_ned_mps"],
                    cam_pos_ned_m=camera["position_world_ned_m"],
                    cam_yaw_deg=yaw_degrees_from_quat(camera["quaternion_xyzw"]),
                    cam_pitch_deg=camera.get("pitch_deg", cfg.camera_mount["pitch_deg"]),
                )
    if cfg.trajectory_format == "list":
        return frames
    meta = tracker.build_top_level_metadata(
        overview_camera_meta=overview_camera_meta,
        measured_ground_z_ned_m=measured_ground_z_ned_m,
        scene_objects_override=scene_objects_override,
        failure_ground_actor=failure_ground_actor,
    )
    meta["frames"] = frames
    return meta
