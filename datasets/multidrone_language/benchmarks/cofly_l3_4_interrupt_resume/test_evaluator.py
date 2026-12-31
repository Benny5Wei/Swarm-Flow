"""Offline checks for native patrol, milestone timing, and interruption ablation."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from native_patrol import NAMES, PatrolScorer, evaluate, positions_for_stage
from native_patrol_capture import pitch_yaw, quat

BASE = Path(__file__).resolve().parent
SPECS = [BASE / name for name in (
    "task_spec.json", "variants/s2_fishing_village/task_spec.json", "variants/s3_farmstead/task_spec.json"
)]


def run_fixture(path, ablate=False):
    spec = json.loads(path.read_text())
    config = spec["native_patrol"]
    config["interrupt_enabled"] = not ablate
    assets = {}
    for i, stage in enumerate(config["stations"]):
        for actor in stage["actors"]:
            assets[actor] = stage.get("aim_ned_m", [30.0 * i, 0.0, config["flight_z_ned_m"] + 12.0])
    if "surface_actor_prefixes" in config["interrupt"]:
        interruption = config["interrupt"]
        assets[interruption["surface_actor_prefixes"][0] + "fixture"] = interruption["aim_ned_m"]
    trajectory = {"registered_actors_ned_m": assets, "frames": []}
    scorer = PatrolScorer(spec, assets)
    positions = None

    def add_frame(stage, positions, visible):
        index = len(trajectory["frames"])
        stamp = 1_000_000_000 + index * 100_000_000
        frame = {
            "frame": index, "t_s": index / 10.0, "simulation_timestamp_ns": stamp,
            "agents": {
                name: {
                    "position_world_ned_m": positions[name].tolist(),
                    "velocity_world_ned_mps": [0.0, 0.0, 0.0],
                    "ground_z_ned_m": positions[name][2] + 10.0,
                    "collision": False,
                    "camera": {
                        "position_world_ned_m": positions[name].tolist(),
                        "quaternion_xyzw": quat(*pitch_yaw(positions[name], stage["aim"])),
                        "simulation_timestamp_ns": stamp,
                        "visible_actors": list(stage["actors"]) if visible else [],
                    },
                }
                for name in NAMES
            },
        }
        scorer.observe(frame, emit_event=True)
        trajectory["frames"].append(frame)

    for stage in scorer.stages:
        positions = positions_for_stage(stage, config["observation_distance_m"], config["flight_z_ned_m"], positions)
        if stage["kind"] == "interrupt":
            add_frame(stage, positions, False)
        for _ in range(11):
            add_frame(stage, positions, True)
    for _ in range(17):
        add_frame(scorer.stages[-1], positions, True)
    return spec, trajectory


class PatrolTests(unittest.TestCase):
    def test_all_handoffs_and_ablations(self):
        for path in SPECS:
            for ablate in (False, True):
                with self.subTest(path=path, ablate=ablate):
                    spec, trajectory = run_fixture(path, ablate)
                    result = evaluate(spec, trajectory)
                    self.assertTrue(result["success"], result)
                    self.assertEqual("milestone_interrupt_exact" in result["checks"], not ablate)
                    self.assertEqual(sum(bool(f.get("events")) for f in trajectory["frames"]), int(not ablate))

    def test_removing_or_moving_event_fails(self):
        spec, trajectory = run_fixture(SPECS[0])
        moved = deepcopy(trajectory)
        source = next(f for f in moved["frames"] if f.get("events"))
        moved["frames"][0]["events"] = source.pop("events")
        self.assertFalse(evaluate(spec, moved)["checks"]["milestone_interrupt_exact"])
        moved["frames"][0].pop("events")
        self.assertFalse(evaluate(spec, moved)["success"])

    def test_background_cabin_at_first_frame_is_not_a_visit(self):
        spec, trajectory = run_fixture(SPECS[0])
        background = spec["native_patrol"]["stations"][1]["actors"]
        for agent in trajectory["frames"][0]["agents"].values():
            agent["camera"]["visible_actors"].extend(background)
        self.assertTrue(evaluate(spec, trajectory)["success"])

    def test_continuous_sight_cannot_count_as_reacquisition(self):
        spec, trajectory = run_fixture(SPECS[0])
        event_index = next(i for i, frame in enumerate(trajectory["frames"]) if frame.get("events"))
        next_frame, later = trajectory["frames"][event_index + 1:event_index + 3]
        for name in NAMES:
            next_frame["agents"][name]["camera"]["visible_actors"] = later["agents"][name]["camera"]["visible_actors"]
        self.assertFalse(evaluate(spec, trajectory)["checks"]["reacquired_after_leaving_view"])

    def test_collision_and_skipping_next_cabin_fail(self):
        spec, trajectory = run_fixture(SPECS[0])
        trajectory["frames"][0]["agents"]["Drone1"]["collision"] = True
        cabin = spec["native_patrol"]["stations"][2]["actors"]
        for frame in trajectory["frames"]:
            for agent in frame["agents"].values():
                visible = agent["camera"]["visible_actors"]
                if set(visible) == set(cabin):
                    visible.clear()
        result = evaluate(spec, trajectory)
        self.assertFalse(result["checks"]["resumed_at_next_unvisited"])
        self.assertFalse(result["checks"]["continuous_safety"])


if __name__ == "__main__":
    unittest.main()
