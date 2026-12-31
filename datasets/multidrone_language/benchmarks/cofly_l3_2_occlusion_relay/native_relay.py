"""Score continuous relay coverage across a real obstruction."""
from __future__ import annotations

import itertools
import math


class RelayScorer:
    def __init__(self, task):
        self.task = task
        self.criteria = task["criteria"]
        self.names = tuple(task["roster"])
        self.initial_positions = {}
        self.initial_visible = False
        self.stamp = None
        self.live_pairs = {}
        self.ready_pairs = set()
        self.handoffs = {}
        self.best_overlap_s = 0.0
        self.best_final_s = 0.0
        self.coverage = True
        self.safe = True
        self.min_separation_m = math.inf
        self.min_agl_m = math.inf

    def observe(self, frame):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(self.names):
            raise ValueError("Relay samples must include every aircraft")
        if self.stamp is not None:
            self.safe &= 0.0 < (stamp - self.stamp) / 1e9 <= self.criteria["max_sample_gap_s"]
        positions = {name: row["position_world_ned_m"] for name, row in agents.items()}
        visible, steady = set(), set()
        blocked = set()
        for name, row in agents.items():
            cam = row["camera"]
            self.safe &= cam["simulation_timestamp_ns"] == stamp and not row["collision"]
            agl = row["ground_z_ned_m"] - positions[name][2]
            self.min_agl_m = min(agl, self.min_agl_m)
            self.safe &= agl >= self.criteria["min_agl_m"]
            if cam["landmark_visible"]:
                visible.add(name)
                if math.hypot(*row["velocity_world_ned_mps"]) <= self.criteria["max_hold_speed_mps"]:
                    steady.add(name)
            if cam["native_occlusion"] and not cam["landmark_visible"]:
                blocked.add(name)
        for a, b in itertools.combinations(positions.values(), 2):
            gap = math.dist(a, b)
            lateral, vertical = math.dist(a[:2], b[:2]), abs(a[2] - b[2])
            self.min_separation_m = min(self.min_separation_m, gap)
            self.safe &= gap >= self.criteria["min_separation_m"]
            if vertical >= self.criteria["downwash_z_same_layer_m"]:
                self.safe &= vertical >= self.criteria["downwash_h_dw_m"] or lateral >= self.criteria["downwash_r_dw_m"]

        if not self.initial_positions:
            self.initial_positions = positions
            self.initial_visible = visible == set(self.names)
        self.stamp = stamp
        self.coverage &= bool(visible)

        self.ready_pairs = {(outgoing, receiver) for outgoing, receiver in self.ready_pairs if receiver in steady}
        self.live_pairs = {
            frozenset(pair): self.live_pairs.get(frozenset(pair), stamp)
            for pair in itertools.combinations(sorted(steady), 2)
        }
        for pair, since in self.live_pairs.items():
            elapsed = (stamp - since) / 1e9
            self.best_overlap_s = max(self.best_overlap_s, elapsed)
            if elapsed >= self.criteria["min_overlap_hold_s"]:
                self.ready_pairs.update(itertools.permutations(pair, 2))
        for name in blocked:
            if math.dist(self.initial_positions[name], positions[name]) < self.criteria["min_retreat_distance_m"]:
                continue
            for receiver in steady:
                if (name, receiver) in self.ready_pairs:
                    self.handoffs.setdefault((name, receiver), stamp)
        for pair, since in list(self.handoffs.items()):
            outgoing, receiver = pair
            if outgoing not in blocked or receiver not in steady:
                del self.handoffs[pair]
            else:
                self.best_final_s = max(self.best_final_s, (stamp - since) / 1e9)

    def result(self):
        checks = {
            "first_views_visible": self.initial_visible,
            "unbroken_recording": self.coverage,
            "overlap_before_real_occlusion": self.best_overlap_s >= self.criteria["min_overlap_hold_s"],
            "receiver_holds_through_occlusion": self.best_final_s >= self.criteria["min_final_hold_s"],
            "flight_safety": bool(self.safe),
        }
        return {
            "task_id": self.task["task_id"],
            "success": all(checks.values()),
            "checks": checks,
            "longest_joint_view_s": self.best_overlap_s,
            "longest_relay_hold_s": self.best_final_s,
            "min_separation_m": self.min_separation_m,
            "minimum_agl_m": float(self.min_agl_m),
        }


def evaluate(task, trajectory):
    scorer = RelayScorer(task)
    for frame in trajectory["frames"]:
        scorer.observe(frame)
    return scorer.result()
