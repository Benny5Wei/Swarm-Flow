import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / "importers" / "import_swarmcv_episode.py"
spec = importlib.util.spec_from_file_location("import_swarmcv_episode", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(module)


class ImportSwarmCvEpisodeTest(unittest.TestCase):
    def test_group_actual_states_computes_real_pair_distance(self):
        rows = []
        positions = {
            "ShadowDrone1": [0.0, 0.0, -1.0],
            "ShadowDrone2": [0.0, 3.0, -1.0],
            "ShadowDrone3": [4.0, 0.0, -1.0],
        }
        for sequence, vehicle in enumerate(module.VEHICLES):
            rows.append({"sequence": sequence, "host_unix_ns": sequence, "vehicle": vehicle,
                         "position_world_ned_m": positions[vehicle]})
        groups = module.group_actual_states(rows, module.VEHICLES)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["minimum_pair_distance_m"], 3.0)
        self.assertEqual(groups[0]["pair_distance_m"]["ShadowDrone2--ShadowDrone3"], 5.0)

    def test_validate_report_rejects_unsafe_clearance(self):
        report = {
            "gate": "D3", "status": "passed", "closed_loop": True, "collision_free": True,
            "inter_uav_avoidance_verified_from_actual_state": True,
            "static_obstacle_avoidance_verified_from_actual_state": True,
            "vehicles": list(module.VEHICLES),
            "minimum_actual_inter_uav_separation_m": 2.0,
            "limits": {"min_inter_uav_separation_m": 1.65},
            "minimum_actual_fixture_clearance_m_by_vehicle": {v: 0.29 for v in module.VEHICLES},
        }
        with self.assertRaises(module.ImportErrorDetail):
            module.validate_report(report)

    def test_write_checksums_excludes_its_own_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a.txt").write_text("a", encoding="utf-8")
            self.assertEqual(module.write_checksums(root), 1)
            lines = (root / "checksums.sha256").read_text(encoding="ascii").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].endswith("  a.txt"))


if __name__ == "__main__":
    unittest.main()
