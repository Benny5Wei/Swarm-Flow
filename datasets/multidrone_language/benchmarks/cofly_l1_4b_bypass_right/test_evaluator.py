"""Discriminating unit tests for CoFly-S L1-4b right-side bypass."""
import copy
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, TOTAL_MOTION_S, overview_camera_spec, reference_pose
from evaluator import (
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    make_task,
    projection,
    yaw_quat,
)
from run_benchmark import overview_candidates, probe_tree


from city_pier import pier_coordinates, pier_ned

def make_frame_from_poses(task, index, stamp, poses, *, speed=0.0, collision=False):
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in poses:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, cam_cfg["pitch_deg"]),
                "hfov_deg": cam_cfg["hfov_deg"],
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def compact_right_bypass_fixture():
    """Fast 10 Hz fixture covering start -> approach -> right pass -> clear pier -> finish hold."""
    task = make_task()
    zero = 1_000_000_000
    step_ns = 100_000_000
    yaw = task["site"]["heading_deg"]
    cz = task["parameters"]["flight_z_ned_m"]
    waypoints = [
        (-17.0, 6.0, 0.0), (-10.0, 6.0, 2.5), (-4.0, 6.0, 2.5),
        (-1.0, 6.0, 2.5), (0.0, 6.0, 2.5), (1.0, 6.0, 2.5),
        (6.0, 6.0, 2.5), (10.0, 4.0, 2.5), (14.0, 2.0, 2.5),
    ] + [(17.0, 0.0, 0.0)] * 16
    frames = []
    for i, (cx, cy, spd) in enumerate(waypoints):
        center = pier_ned(task["site"], cx, cy, cz)
        poses = {n: (body_slot_to_ned(center, yaw, task["formation"]["slots_body_m"][n]), yaw) for n in task["formation"]["slots_body_m"]}
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return task, frames


class L14bRightBypassTests(unittest.TestCase):
    def test_overview_candidates_cover_the_full_route(self):
        task = make_task()
        routes = [
            [reference_pose(task, name, frame / HZ)[0] for frame in range(round(TOTAL_MOTION_S * HZ) + 1)]
            for name in task["agents"]
        ]
        cameras = overview_candidates(task, routes)
        self.assertGreaterEqual(len(cameras), 10)
        self.assertLess(math.dist(cameras[1]["eye_ned_m"], [447.199, 306.974, -6.0]), 0.001)
        for camera in cameras:
            view = overview_camera_spec({"overview_camera": camera})
            for route in routes:
                self.assertTrue(all(projection(p, view["position_world_ned_m"], view["quaternion_xyzw"],
                                               view["hfov_deg"])["in_frame"] for p in route))

    def _probe_plaza(self, *, blocked=False):
        task = make_task()
        blocked_eye = task["overview_camera"]["eye_ned_m"]
        tree = task["site"]["pier"]
        contacts = tree["radial_contacts_ned_m"]
        target_hit = {"actor": tree["actor_name"], "point_ned_m": contacts[0]}

        with TemporaryDirectory() as directory:
            work = Path(directory)

            def trace_overviews(_command):
                request = json.loads((work / "tree-probe-request.json").read_text(encoding="utf-8"))
                self.assertTrue(request["check_pawn_corridor"])
                self.assertGreaterEqual(len({tuple(eye) for eye, _ in request["overview_segments"]}), 10)
                result = {
                    "pier_radial_hits": [{**target_hit, "point_ned_m": point} for point in contacts],
                    "pier_sightlines": [target_hit] * len(request["pier_sightlines"]),
                    "corridor_hits": [None] * len(request["corridor_segments"]),
                    "pawn_hits": [None] * len(request["corridor_segments"]),
                    "overview_hits": [target_hit if eye == blocked_eye and index == 0 else None
                                      for index, (eye, _) in enumerate(request["overview_segments"])],
                    "ground_hits": [{**target_hit, "point_ned_m": [*p[:2], task["site"]["ground_z_ned_m"]]}
                                    for p, _ in request["ground_segments"]],
                }
                if blocked:
                    result["pawn_hits"][0] = target_hit
                Path(request["result"]).write_text(json.dumps(result), encoding="utf-8")
                return True

            client = Mock()
            client.simRunConsoleCommand.side_effect = trace_overviews
            result = probe_tree(client, task, work)

        client.simRunConsoleCommand.assert_called_once()
        return task, result

    def test_blocked_aircraft_path_fails_even_when_visibility_is_clear(self):
        with self.assertRaisesRegex(RuntimeError, "pawn_hits"):
            self._probe_plaza(blocked=True)

    def test_ue_preflight_selects_a_clear_overview_in_one_request(self):
        task, result = self._probe_plaza()
        self.assertTrue(result["overview_candidates"][0]["hits"])
        self.assertFalse(any(result["overview_hits"]))
        self.assertEqual(task["overview_camera"]["eye_ned_m"], result["overview_candidates"][1]["eye_ned_m"])

    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        self.assertIn("方形树池", prompt)
        self.assertNotIn("沙岩桥墩", prompt)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_curved_right_bypass_and_alt_v_geometry_pass(self):
        task = make_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        yaw = task["site"]["heading_deg"]
        cz = 1.4
        custom_slots = {
            "Drone1": [3.0, 0.0, 0.0],
            "Drone2": [-1.5, -1.2, 0.0],
            "Drone3": [-1.5, 1.2, 0.0],
        }
        task["formation"]["slots_body_m"] = custom_slots
        task["formation"]["verify_initial_template"] = False
        waypoints = [
            (-17.0, 7.0, 0.0), (-10.0, 7.5, 2.5), (-3.0, 6.0, 2.5), (0.0, 5.5, 2.5),
            (1.0, 5.5, 2.5), (6.0, 4.5, 2.5), (9.0, 2.0, 2.5),
        ] + [(12.0, 0.0, 0.0)] * 16
        frames = []
        for i, (cx, cy, spd) in enumerate(waypoints):
            center = pier_ned(task["site"], cx, cy, cz)
            poses = {n: (body_slot_to_ned(center, yaw, custom_slots[n]), yaw) for n in task["formation"]["slots_body_m"]}
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_right_bypass_passes_all_checks(self):
        task, frames = compact_right_bypass_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertTrue(res["all_crossed_finish_line"])
        self.assertGreaterEqual(res["min_pier_lateral_clearance_m"], 1.24)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.03)
        self.assertLessEqual(res["max_slot_error_m"], 1e-6)

    def test_permuted_drone_roles_pass(self):
        task, base = compact_right_bypass_fixture()
        names = tuple(base[0]["agents"])
        perm_map = dict(zip(names, names[1:] + names[:1], strict=True))
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_reference_trajectory_passes_and_stays_in_overview_frame(self):
        task = make_task()
        cam = overview_camera_spec(task)
        steps = int((TOTAL_MOTION_S + 0.5) * HZ) + 1
        zero, step_ns = 1_000_000_000, round(1e9 / HZ)
        frames = []
        for i in range(steps):
            t = i * STEP
            poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in task["formation"]["slots_body_m"]}
            spd = 0.0 if (i == 0 or t >= TOTAL_MOTION_S - 1.7) else max(
                math.dist(poses[n][0], reference_pose(task, n, t + STEP)[0].tolist()) / STEP for n in task["formation"]["slots_body_m"]
            )
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
            for n in task["formation"]["slots_body_m"]:
                p = projection(poses[n][0], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {i}: {p}")
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_wrong_initial_template_and_incomplete_roster_are_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for name, right in zip(task["formation"]["slots_body_m"], (1.5, 4.5, 7.5, 10.5), strict=True):
            p = frames[0]["agents"][name]["position_world_ned_m"]
            frames[0]["agents"][name]["position_world_ned_m"] = pier_ned(task["site"], -17.0, right, p[2])
        self.assertFalse(evaluate(task, frames)["checks"]["initial_formation"])
        del frames[0]["agents"]["Drone2"]
        with self.assertRaisesRegex(ValueError, "synchronized frame"):
            evaluate(task, frames)

    def test_wrong_side_left_bypass_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for frame in frames[3:7]:
            for agent in frame["agents"].values():
                p = agent["position_world_ned_m"]
                along, right = pier_coordinates(task["site"], p)
                agent["position_world_ned_m"] = pier_ned(task["site"], along, -right, p[2])
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_right_side"])

    def test_straight_approach_cannot_pass_the_tree(self):
        task, frames = compact_right_bypass_fixture()
        site = task["site"]
        _, start_right = pier_coordinates(site, site["start_center_ned_m"])
        for frame in frames:
            for agent in frame["agents"].values():
                position = agent["position_world_ned_m"]
                along, _ = pier_coordinates(site, position)
                agent["position_world_ned_m"] = pier_ned(site, along, start_right, position[2])
        self.assertFalse(evaluate(task, frames)["checks"]["passed_on_right_side"])

    def test_insufficient_pier_lateral_clearance_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for agent in frames[5]["agents"].values():
            p = agent["position_world_ned_m"]
            along, right = pier_coordinates(task["site"], p)
            agent["position_world_ned_m"] = pier_ned(task["site"], along, right - 4.0, p[2])
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_right_side"])

    def test_incomplete_finish_line_crossing_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for f in frames[8:]:
            p = f["agents"]["Drone2"]["position_world_ned_m"]
            f["agents"]["Drone2"]["position_world_ned_m"] = pier_ned(task["site"], 2.9, -1.5, p[2])
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["all_crossed_finish_line_and_hold"])

        task2, frames2 = compact_right_bypass_fixture()
        for f in frames2[7:]:
            for n in task["formation"]["slots_body_m"]:
                p = f["agents"][n]["position_world_ned_m"]
                along, _ = pier_coordinates(task2["site"], p)
                f["agents"][n]["position_world_ned_m"] = pier_ned(task2["site"], along, 6.0, p[2])
        res2 = evaluate(task2, frames2)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["all_crossed_finish_line_and_hold"])

    def test_broken_formation_and_heading_drift_rejected(self):
        task, frames = compact_right_bypass_fixture()
        broken = copy.deepcopy(frames)
        broken[4]["agents"]["Drone2"]["position_world_ned_m"][1] -= 1.5
        res = evaluate(task, broken)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["formation_rigidity_maintained"])

        yaw_drift = copy.deepcopy(frames)
        yaw_drift[4]["agents"]["Drone1"]["quaternion_xyzw"] = yaw_quat(105.0, 0.0)
        res2 = evaluate(task, yaw_drift)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["formation_rigidity_maintained"])

    def test_collision_altitude_and_short_hold_rejected(self):
        task, frames = compact_right_bypass_fixture()
        col_frames = copy.deepcopy(frames)
        col_frames[4]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(task, col_frames)["checks"]["collision_free"])

        alt_frames = copy.deepcopy(frames)
        for n in task["formation"]["slots_body_m"]:
            alt_frames[4]["agents"][n]["position_world_ned_m"][2] = 5.0
        self.assertFalse(evaluate(task, alt_frames)["checks"]["altitude_and_corridor_clearance"])

        self.assertFalse(evaluate(task, frames[:-5])["checks"]["all_crossed_finish_line_and_hold"])


if __name__ == "__main__":
    unittest.main()
