"""Causal native City Sample search and rendezvous replay checks."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from city_search import CHECK, SEARCH, UE_PERSON, WATCH, evaluate

HERE = Path(__file__).resolve().parent


def fixture(task):
    config = task["city_search"]
    position = config["staging"]
    planned = [dict(position)] * 3
    planned += [{**position, SEARCH: [-107.0, 11.0, -2.0]}] * 3
    planned += [{**position, SEARCH: config["vacate_goal_ned_m"]}] * 3
    planned += [{**position, SEARCH: config["vacate_goal_ned_m"], CHECK: config["inspect_goal_ned_m"]}] * 14
    planned += [{**position, **config["meet_slots"]}] * 18
    frames = []
    for index, goals in enumerate(planned):
        stamp = 1_000_000_000 + 100_000_000 * index
        rows = {}
        for name, point in goals.items():
            visible = name == SEARCH and 3 <= index < 6 or name == CHECK and 9 <= index < 23
            rows[name] = {
                "position_world_ned_m": list(point), "velocity_world_ned_mps": [0.0, 0.0, 0.0],
                "collision": False, "ground_clearance_m": 4.0,
                "camera": {"search_area_framed": True, "person_visible": visible, "person_height_px": 50,
                           "simulation_timestamp_ns": stamp},
            }
        frames.append({"frame": index, "t_s": index / 10.0, "simulation_timestamp_ns": stamp,
                       "agents": rows, "person": {"center_ned_m": config["search_area_ned_m"], "name": "NativePedestrian"}})
    return {"frames": frames}


class CitySearchTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((HERE / "task_spec.json").read_text())
        self.data = fixture(self.spec)

    def test_searcher_reports_then_clears_camera_before_verifier_and_meeting(self):
        result = evaluate(self.spec, self.data)
        self.assertTrue(result["success"], result)
        self.assertEqual(list(result["milestones"]), self.spec["milestone_order"])

    def test_person_must_be_visually_confirmed(self):
        for row in self.data["frames"]:
            row["agents"][CHECK]["camera"]["person_visible"] = False
        self.assertFalse(evaluate(self.spec, self.data)["checks"]["low_altitude_visual_confirmation"])

    def test_early_overwatch_loss_and_collision_fail(self):
        row = self.data["frames"][4]["agents"][WATCH[0]]
        row["position_world_ned_m"][2] -= 3.0
        row["collision"] = True
        checks = evaluate(self.spec, self.data)["checks"]
        self.assertFalse(checks["high_overwatch_continuous"])
        self.assertFalse(checks["continuous_flight_safety"])

    def test_runtime_console_places_the_discovered_original_class(self):
        native = SimpleNamespace(get_path_name=lambda: "/Game/Crowd/Blueprints/BP_CrowdCharacter.BP_CrowdCharacter_C")
        requested = SimpleNamespace(x=100,y=200,z=300)
        commands = []
        actors = [SimpleNamespace(get_name=lambda: "OriginalActor")]
        spawned = SimpleNamespace(get_name=lambda: "NativeCrowdCharacter",get_actor_location=lambda: requested)
        spawned.set_actor_location = lambda location,sweep,teleport: self.assertIs(location,requested)

        def execute(world, command, player):
            commands.append(command)
            if command.startswith("Summon "):
                actors.append(spawned)

        fake = SimpleNamespace(GameplayStatics=SimpleNamespace(
            get_all_actors_of_class=lambda world,cls: actors,
            get_player_controller=lambda world,index: object(),
        ),SystemLibrary=SimpleNamespace(execute_console_command=execute))
        with patch.dict(sys.modules,{"unreal":fake}):
            module = {}
            exec(compile(UE_PERSON,"<native City Sample person probe>","exec"),module)
        evidence = {}
        actual = module["place_native_person"](object(),native,requested,evidence)
        self.assertIs(actual,spawned)
        self.assertIn("Summon "+native.get_path_name(),commands)
        self.assertEqual(evidence["console_created_actors"],["NativeCrowdCharacter"])


if __name__ == "__main__":
    unittest.main()
