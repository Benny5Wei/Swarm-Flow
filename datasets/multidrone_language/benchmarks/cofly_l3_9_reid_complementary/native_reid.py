"""Verify vehicle re-identification across a real occlusion from two cameras."""
from __future__ import annotations

import itertools
import math


class NativeReidentification:
    def __init__(self, task, vehicles, bridge=None):
        self.task = task
        self.criteria = task["criteria"]
        ordered = sorted(vehicles, key=lambda name: vehicles[name]["length_m"])
        self.target = ordered[0] if task["native_reid"]["selection"] == "shorter" else ordered[-1]
        self.identities = set(vehicles)
        self.distinct = len(vehicles) == 2 and vehicles[ordered[-1]]["length_m"] - vehicles[ordered[0]]["length_m"] >= 0.65
        self.stamp = self.start = self.initial_since = self.hidden_since = self.final_since = None
        self.front_after = None
        self.posts = {}
        self.safe = True
        self.geometry = True
        self.initial = self.interruption = self.reidentified = False
        self.final_hold = self.hidden_hold = 0.0
        self.min_sep = math.inf
        self.events = []
        self.bridge = bridge
        self.overflight_required = "roof_entry_m" in task["native_reid"]
        self.before_bridge = set()
        self.above_bridge_deck = set()
        self.crossed_bridge = set()
        self.bridge_ok = True
        self.moving_since = None
        self.moving_hold = 0.0

    def observe_bridge(self, frame):
        if not self.overflight_required or self.bridge is None:
            return
        cfg = self.task["native_reid"]
        heading = math.radians(cfg["heading_deg"])
        axis = math.cos(heading), math.sin(heading)
        already_crossed = len(self.crossed_bridge)
        for name, drone in frame["agents"].items():
            p = drone["position_world_ned_m"]
            along = sum((p[i] - cfg["structure_center_ned_m"][i]) * axis[i] for i in range(2))
            if along < cfg["roof_entry_m"]:
                self.before_bridge.add(name)
                continue
            if along <= cfg["roof_exit_m"]:
                clear = self.bridge["highest_z_ned_m"] - p[2] >= cfg["min_deck_clearance_m"]
                self.bridge_ok &= clear
                floor = drone.get("native_surface_below")
                if clear and name in self.before_bridge and floor and floor["actor"] in self.bridge["actors"]:
                    deck_z = floor["point_ned_m"][2]
                    if deck_z <= cfg["ground_z_ned_m"] - 2.0 and deck_z - p[2] >= cfg["min_deck_clearance_m"]:
                        self.above_bridge_deck.add(name)
                continue
            if name in self.above_bridge_deck:
                self.crossed_bridge.add(name)
        if already_crossed < len(self.task["names"]) and len(self.crossed_bridge) == len(self.task["names"]):
            self.mark("both_drones_crossed_above_native_bridge", frame)

    def legible(self, agent, vehicle, hemisphere):
        camera = agent["camera"]
        sight = camera["visible_vehicles"].get(vehicle["name"])
        if sight is None or not sight["complete"]:
            return False
        pos = camera["position_world_ned_m"]
        center = vehicle["center_ned_m"]
        angle = math.radians(vehicle["yaw_deg"])
        div = (pos[0] - center[0]) * math.cos(angle) + (pos[1] - center[1]) * math.sin(angle)
        side = 1.0 if hemisphere == "front" else -1.0
        distance = math.dist(pos[:2], center[:2]) - vehicle["length_m"] / 2
        return (
            side * div >= vehicle["length_m"] / 2 + self.criteria["hemisphere_margin_m"]
            and self.criteria["standoff_min_dist_xy_m"] <= distance <= self.criteria["standoff_max_dist_xy_m"]
            and sight["framing_heading_error_deg"] <= self.criteria["heading_error_deg"]
        )

    def mark(self, stage, frame):
        self.events.append({"milestone": stage, "frame": frame["frame"], "t_s": frame["t_s"]})

    def observe(self, frame):
        now = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        vehicles = frame["vehicles"]
        if set(vehicles) != self.identities or set(agents) != set(self.task["names"]):
            raise ValueError("The re-identification frame must contain every registered vehicle and camera")
        if self.stamp is not None:
            self.safe &= 0.0 < (now - self.stamp) / 1e9 <= self.criteria["max_sample_gap_s"]
        self.stamp = now
        for agent in agents.values():
            self.safe &= (agent["camera"]["simulation_timestamp_ns"] == now and not agent["collision"]
                          and agent["ground_clearance_m"] >= self.criteria["min_agl_m"])
        self.observe_bridge(frame)
        for a, b in itertools.combinations(agents.values(), 2):
            p, q = a["position_world_ned_m"], b["position_world_ned_m"]
            lateral, vertical = math.dist(p[:2], q[:2]), abs(p[2] - q[2])
            self.min_sep = min(self.min_sep, math.dist(p, q))
            self.safe &= self.min_sep >= self.criteria["min_separation_m"]
            if vertical >= self.criteria["downwash_z_same_layer_m"]:
                self.safe &= vertical >= self.criteria["downwash_h_dw_m"] or lateral >= self.criteria["downwash_r_dw_m"]
        target_velocity = None
        for key, vehicle in vehicles.items():
            self.geometry &= vehicle["identity_readback"] and not vehicle["body_sweep_blocked"] and vehicle["grounded"]
            prev = self.posts.get(key)
            if prev is not None:
                dt = (now - prev[0]) / 1e9
                pace = math.dist(prev[1], vehicle["center_ned_m"]) / dt if dt > 0.0 else math.inf
                self.geometry &= pace <= self.task["native_reid"]["speed_limit_mps"] + 0.3
                if key == self.target and dt > 0.0:
                    target_velocity = [(b - a) / dt for a, b in zip(prev[1], vehicle["center_ned_m"])]
            self.posts[key] = now, vehicle["center_ned_m"]

        if self.start is None:
            self.start = {k: v["center_ned_m"] for k, v in vehicles.items()}
        if not self.initial:
            whole = any(
                all(self.legible(agents[front], vehicle, "front") and self.legible(agents[rear], vehicle, "rear")
                    for vehicle in vehicles.values())
                for front, rear in itertools.permutations(agents, 2)
            )
            self.initial_since = self.initial_since if whole else None
            if whole:
                self.initial_since = now if self.initial_since is None else self.initial_since
                self.initial = (now - self.initial_since) / 1e9 >= self.criteria["initial_hold_s"]
                if self.initial:
                    self.mark("initial_complementary_views", frame)
            return

        if not self.interruption:
            hidden = all(not set(a["camera"]["visible_vehicles"]) & self.identities
                         and set(a["camera"]["native_occlusion_vehicles"]) == self.identities for a in agents.values())
            self.hidden_since = self.hidden_since if hidden else None
            if hidden:
                self.hidden_since = now if self.hidden_since is None else self.hidden_since
                self.hidden_hold = max(self.hidden_hold, (now - self.hidden_since) / 1e9)
                if self.hidden_hold >= self.task["native_reid"]["min_occlusion_s"]:
                    self.interruption = True
                    self.mark("both_vehicles_lost_under_native_structure", frame)
            return

        target_pose = vehicles[self.target]
        progress = math.dist(self.start[self.target], target_pose["center_ned_m"])
        if progress < self.task["native_reid"]["minimum_vehicle_travel_m"] or any(
            vehicle.get("overhead_structure_hits") for vehicle in vehicles.values()
        ) or (self.overflight_required and len(self.crossed_bridge) != len(agents)):
            self.final_since = None
            self.final_hold = 0.0
            self.moving_since = None
            self.moving_hold = 0.0
            return
        if not self.reidentified:
            selected_end = self.task["native_reid"]["reidentify_from"]
            for name, agent in agents.items():
                if self.legible(agent, target_pose, selected_end) and agent["camera"]["selected_vehicle"] == self.target:
                    self.reidentified = True
                    self.front_after = name if selected_end == "front" else next(other for other in agents if other != name)
                    self.mark("same_vehicle_reidentified", frame)
                    break
        if self.reidentified:
            rear_name = next(name for name in agents if name != self.front_after)
            front, rear = agents[self.front_after], agents[rear_name]
            steady = all(math.hypot(*a["velocity_world_ned_mps"]) <= self.criteria["max_hold_speed_mps"]
                         for a in (front, rear))
            if self.overflight_required:
                steady &= target_velocity is not None and math.hypot(*target_velocity[:2]) <= 0.10
            paired = (self.legible(front, target_pose, "front")
                      and self.legible(rear, target_pose, "rear")
                      and front["camera"]["selected_vehicle"] == rear["camera"]["selected_vehicle"] == self.target)
            if self.overflight_required:
                self.observe_moving_pair(frame, paired, (front, rear), target_velocity)
            moving_verified = not self.overflight_required or self.moving_hold >= self.criteria["sync_overlap_s"]
            if paired and steady and moving_verified:
                self.final_since = now if self.final_since is None else self.final_since
                self.final_hold = (now - self.final_since) / 1e9
                if self.final_hold >= self.criteria["sync_overlap_s"] and not any(
                    row["milestone"] == "same_vehicle_simultaneous_front_and_rear_hold" for row in self.events
                ):
                    self.mark("same_vehicle_simultaneous_front_and_rear_hold", frame)
            else:
                self.final_since = None
                self.final_hold = 0.0

    def observe_moving_pair(self, frame, paired, pair, velocity):
        now = frame["simulation_timestamp_ns"]
        pace = math.hypot(*velocity[:2]) if velocity is not None else 0.0
        moving = pace >= self.task["native_reid"]["minimum_track_speed_mps"] and all(
            math.dist(drone["velocity_world_ned_mps"], velocity) <= self.criteria["max_hold_speed_mps"]
            and sum(a * b for a, b in zip(drone["velocity_world_ned_mps"][:2], velocity[:2])) >= 0.5 * pace * pace
            for drone in pair
        )
        completed = self.moving_hold >= self.criteria["sync_overlap_s"]
        if not paired or (not moving and not completed):
            self.moving_since = None
            self.moving_hold = 0.0
        elif moving and not completed:
            self.moving_since = now if self.moving_since is None else self.moving_since
            self.moving_hold = (now - self.moving_since) / 1e9
            if self.moving_hold >= self.criteria["sync_overlap_s"]:
                self.mark("same_vehicle_continuous_front_and_rear_tracking", frame)

    def result(self):
        checks = {
            "different_original_vehicles": self.distinct,
            "first_complementary_views": self.initial,
            "continuous_native_occlusion": self.interruption,
            "same_vehicle_identified_after_occlusion": self.reidentified,
            "same_vehicle_simultaneous_front_and_rear_hold": self.final_hold >= self.criteria["sync_overlap_s"],
            "vehicle_sweep_and_motion_safe": bool(self.geometry),
            "safe_synchronized_flight": bool(self.safe),
        }
        if self.overflight_required:
            checks["both_drones_crossed_above_native_bridge"] = self.bridge_ok and len(self.crossed_bridge) == len(self.task["names"])
            checks["same_vehicle_continuous_front_and_rear_tracking"] = self.moving_hold >= self.criteria["sync_overlap_s"]
        return {"task_id": self.task["task_id"], "checks": checks, "success": all(checks.values()),
                "native_occlusion_s": self.hidden_hold, "paired_steady_view_s": self.final_hold,
                "paired_moving_view_s": self.moving_hold, "min_separation_m": self.min_sep, "milestones": self.events}


def evaluate(task, trajectory):
    result = NativeReidentification(task, trajectory["registered_vehicles"], trajectory.get("bridge_profile"))
    for frame in trajectory["frames"]:
        result.observe(frame)
    return result.result()
