"""Unit tests for the native L2-5 S2 container-row passage."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from controller import MorphBypassPlanner  # noqa: E402
from evaluator import NAMES, default_task_spec, evaluate  # noqa: E402
from run_benchmark import (  # noqa: E402
    candidate_gaps, group_container_rows, matches_registered_face, ned_to_ue,
    projected_landmark, row_view_angles, seed_row_extent, verified_sections,
)


class ContainerPassageEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = default_task_spec()
        self.planner = MorphBypassPlanner(self.spec)
        self.traj = self.planner.build_synthetic_trajectory(hz=20.0)

    def test_prompt_and_schema_contract(self) -> None:
        self.assertEqual(self.spec["variant_id"], "L2-5__s2_farmstead")
        self.assertEqual(self.spec["scene_slot"], "S2")
        self.assertEqual(self.spec["map"], "ContainerYard_Night")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)

    def test_nominal_trajectory_passes(self) -> None:
        metrics = evaluate(self.traj, self.spec)
        self.assertTrue(metrics["success"], metrics)
        self.assertEqual(metrics["score"], 1.0)

    def test_role_swapped_drones_pass(self) -> None:
        swapped = copy.deepcopy(self.traj)
        perm = {"Drone1": "Drone3", "Drone2": "Drone1", "Drone3": "Drone2"}
        for frame in swapped["frames"]:
            frame["agents"] = {perm[k]: v for k, v in frame["agents"].items()}
        metrics = evaluate(swapped, self.spec)
        self.assertTrue(metrics["success"], metrics)

    def test_wrong_side_of_container_lane_fails(self) -> None:
        bad = copy.deepcopy(self.traj)
        for frame in bad["frames"]:
            for n in NAMES:
                state = frame["agents"][n]
                if abs(state["pos_ned_m"][0] - 6.6) <= 7.5:
                    state["pos_ned_m"][1] += 8.0
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["measured_narrow_passage"])

    def test_stop_and_morph_fails_motion_invariant(self) -> None:
        bad = copy.deepcopy(self.traj)
        # Zero forward velocity in mid-morph frames [125:165] (t=6.25..8.25s).
        for frame in bad["frames"][125:165]:
            for n in NAMES:
                frame["agents"][n]["vel_ned_mps"][0] = 0.0
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["morph_abreast_to_column_in_motion"])

    def test_measured_opposite_wall_limits_passage(self) -> None:
        self.spec["site"]["corridor_walls_m"] = [-5.5, 5.5]
        self.assertTrue(evaluate(self.traj, self.spec)["checks"]["measured_narrow_passage"])
        self.spec["site"]["corridor_walls_m"][0] = -2.4
        self.assertFalse(evaluate(self.traj, self.spec)["checks"]["measured_narrow_passage"])

    def test_missing_restore_abreast_fails(self) -> None:
        bad = copy.deepcopy(self.traj)
        last = bad["frames"][-1]["agents"]
        for i, n in enumerate(NAMES):
            last[n]["pos_ned_m"][1] = 11.0
            last[n]["pos_ned_m"][0] = -24.9 + (1 - i) * 3.5
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["final_abreast_hover_east_of_barn"])

    def test_container_survey_requires_contiguous_clear_native_walls(self) -> None:
        stations = list(range(7))
        readings = [{"native_surfaces": [True, True], "wall_ranges_m": [3.1, 3.4]} for _ in stations]
        self.assertEqual(list(verified_sections(stations, readings, 2.5, 5.0))[0][:2], (0.0, 6.0))
        readings[3]["native_surfaces"][0] = False
        self.assertEqual(list(verified_sections(stations, readings, 2.5, 5.0)), [])
        readings[3]["native_surfaces"][0] = True
        readings[3]["wall_ranges_m"] = [2.4, 3.4]
        self.assertEqual(list(verified_sections(stations, readings, 2.5, 5.0)), [])
        readings[3]["wall_ranges_m"] = [5.5, 5.5]
        self.assertEqual(list(verified_sections(stations, readings, 2.5, 5.0)), [])

    def test_measured_container_overlap_seeds_both_travel_directions(self) -> None:
        walls = [{"bounds_x_ned_m": [-0.9, 14.1], "bounds_y_ned_m": [-6.6, 5.6]},
                 {"bounds_x_ned_m": [-0.9, 14.1], "bounds_y_ned_m": [16.4, 28.6]}]
        options = [row for row in candidate_gaps(walls, 2.5, 5.0) if row[1] in (0, 180)]
        self.assertEqual({row[1] for row in options}, {0, 180})
        for width, _, entry, exit, *_ in options:
            self.assertAlmostEqual(width, 10.8, places=1)
            self.assertGreaterEqual(exit - entry, 5.0)

    def test_original_rows_group_by_physical_dock_coordinates(self) -> None:
        config = self.spec["native_survey"]
        positions = {f"native_{row}_{col}": [120 * col, 100 * y, 250] for row, y in enumerate((-42.5, -23.5))
                     for col in range(10)}
        positions["side_asset"] = [2000, -50, 0]
        groups = group_container_rows(positions, config)
        self.assertEqual([len(row) for row in groups], [10, 10])
        self.assertTrue(all("side_asset" not in row for row in groups))
        seeded = [seed_row_extent(row, [[0, 0, 1]]) for row in groups]
        self.assertTrue(all(row["geometry_source"] == "native_mesh_pose_seed" for row in seeded))
        self.assertTrue(any(heading == 180 and abs(width - 6.8) < 0.001
                            for width, heading, *_ in candidate_gaps(seeded, 2.5, 5.0)))

    def test_depth_contact_must_match_registered_native_box_face(self) -> None:
        wall = {"native_face_registration_ned_m": [[-29.6, -17.4], [[10.33, -23.5, -5.0]]]}
        eye = [10.33, -33.0, -6.0]
        self.assertTrue(matches_registered_face([10.33, -29.44, -6.0], eye, wall))
        self.assertFalse(matches_registered_face([10.33, -28.5, -6.0], eye, wall))
        self.assertFalse(matches_registered_face([6.0, -29.44, -6.0], eye, wall))
        self.assertFalse(matches_registered_face([10.33, -29.44, -9.0], eye, wall))

    def test_first_view_centers_the_two_visible_rows_at_staging(self) -> None:
        bounds = [
            {"bounds_x_ned_m": [-0.75, 14.1], "bounds_y_ned_m": [-29.6, -17.4], "bounds_z_ned_m": [-12.5, 0.0]},
            {"bounds_x_ned_m": [-1.2, 14.3], "bounds_y_ned_m": [-48.75, -36.25], "bounds_z_ned_m": [-7.5, 0.0]},
        ]
        for lateral in (-30.0, -33.0, -36.0):
            eye = [28.8, lateral, -6.0]
            pitch, yaw = row_view_angles(eye, bounds, 180.0)

            class Camera:
                def request(self, command):
                    values = {"location": " ".join(map(str, ned_to_ue(eye))), "rotation": f"{pitch} {yaw} 0", "fov": "106"}
                    return values[command.split("/")[-1]]

            for wall in bounds:
                left, top, right, bottom = projected_landmark(Camera(), 1, wall, 960, 540)
                self.assertTrue(38.4 <= left < right <= 921.6 and 21.6 <= top < bottom <= 518.4)

    def test_post_exit_detour_keeps_the_column_clear_before_reforming(self) -> None:
        site = self.spec["site"]
        center_y = -32.9244
        site.update(start_center_ned_m=[28.79, center_y, -6.0], goal_center_ned_m=[-12.83, center_y, -6.0],
                    corridor_walls_m=[-3.46, 3.61])
        site["landmark"].update(center_ned_m=[10.23, center_y, -6.0], half_along_m=3.56)
        before = MorphBypassPlanner(self.spec).build_synthetic_trajectory()
        site["exit_detour"] = {"along_m": [3.56 + d for d in (0.9, 4.3, 9.0, 12.5)],
                               "lateral_m": center_y + 32.1, "restore_distance_m": 5.7}
        after = MorphBypassPlanner(self.spec).build_synthetic_trajectory()
        obstacle = (-0.882, -33.0)
        gaps = [min(math.dist(agent["pos_ned_m"][:2], obstacle) for frame in trajectory["frames"]
                    for agent in frame["agents"].values()) for trajectory in (before, after)]
        self.assertLess(gaps[0], 0.15)
        self.assertGreater(gaps[1], 0.85)
        self.assertTrue(evaluate(after, self.spec)["success"])
        self.assertTrue(all(agent["pos_ned_m"][0] - 1.5 > -15.89 for frame in after["frames"]
                            for agent in frame["agents"].values()))

if __name__ == "__main__":
    unittest.main()
