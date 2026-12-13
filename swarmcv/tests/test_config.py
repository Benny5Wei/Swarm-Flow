import unittest
from pathlib import Path

from swarmcv.core.config import ConfigError, load_json, validate_static_vehicle_settings


ROOT = Path(__file__).resolve().parents[1]


class StaticConfigTests(unittest.TestCase):
    def test_four_explicit_non_overlapping_vehicles(self):
        settings = load_json(ROOT / "configs/vehicles/four_drone_square.json")
        result = validate_static_vehicle_settings(settings, ["Drone1", "Drone2", "Drone3", "Drone4"], 1.5)
        self.assertEqual(len(result["configured_positions_ned_m"]), 4)
        self.assertGreater(min(result["configured_pairwise_distance_m"].values()), 1.5)

    def test_dynamic_vehicle_is_rejected(self):
        settings = load_json(ROOT / "configs/vehicles/four_drone_square.json")
        settings["Vehicles"]["Drone4"]["AutoCreate"] = False
        with self.assertRaises(ConfigError):
            validate_static_vehicle_settings(settings, ["Drone1", "Drone2", "Drone3", "Drone4"], 1.5)
