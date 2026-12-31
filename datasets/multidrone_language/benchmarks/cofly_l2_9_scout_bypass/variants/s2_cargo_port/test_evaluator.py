"""Positive, permutation, overview-bounds, and adversarial negative unit tests for CoFly-S L2-9 S2."""
from __future__ import annotations

import copy
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import (
    DemoVideoWriter, HZ, STEP, T_FOLLOWER_DEPART, T_SCOUT_REPORT_NOMINAL, command_drones, motion_duration_s,
    native_lane_entry, overview_camera_spec, post_recon_time_s, reference_pose,
)
from evaluator import NAMES, SCOUT, evaluate, make_task as make_native_task, ned_m_to_ue_cm, projection, rotate_yard_point, rotate_yard_yaw, scoring_agents, ue_cm_to_ned_m, yaw_quat
from run_benchmark import (
    StagingPathCollision, native_channel_survey, native_collision_probe, probe_corridor_and_paths,
    recenter_mounted_eye, run_episode, validate_mounted_staging, verify_barrier_metadata,
)
from port_survey import (
    choose_staging_camera, clear_staging_poses, layout_candidates, measure_port_candidate, place_hidden_staging,
    route_beyond_native_row, translate_task,
)

def make_task(**kwargs):
    return make_native_task(**kwargs, barrier_override={"live_depth_evidence": {"closed_lane_ranges_m": [10.0]*10, "open_lane_ranges_m":[23.0]*10}})



def _build_reference_trajectory(task, *, report_t_s=None, emit_report=True):
    if report_t_s is None:
        report_t_s = post_recon_time_s(task, T_SCOUT_REPORT_NOMINAL)
    total_s = motion_duration_s(task)
    steps = int(round(total_s * HZ)) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    open_side = task["parameters"]["open_side"]
    blocked_side = task["parameters"]["blocked_side"]
    report_idx = round(report_t_s * HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        agents = {}
        for n in NAMES:
            pos, yaw = reference_pose(task, n, t)
            if i == 0 or t >= total_s - 1.5:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _ = reference_pose(task, n, t + STEP)
                vel = ((nxt - pos) / STEP).tolist()
            p_list = pos.tolist()
            agents[n] = {
                "position_world_ned_m": p_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": False,
                "camera": {
                    "position_world_ned_m": p_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(task["camera_mount"]["pitch_deg"])),
                    "hfov_deg": float(task["camera_mount"]["hfov_deg"]),
                    "size_px": list(task["camera_mount"]["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frame = {"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
        if emit_report and i == report_idx:
            rep = {
                "event": "scout_report",
                "reporter": SCOUT,
                "open_side": open_side,
                "blocked_side": blocked_side,
                "scout_pos_ned_m": list(agents[SCOUT]["position_world_ned_m"]),
                "timestamp_ns": stamp,
                "t_s": t,
            }
            frame["events"] = [rep]
            frame["scout_report"] = rep
        frames.append(frame)
    return frames


class L29S2CargoPortTests(unittest.TestCase):
    def test_native_dock_search_translates_all_flight_points_without_altering_criteria(self):
        base = make_task(open_side="left")
        x, y, side, rotation, height, lane_shift = next(layout_candidates(base["native_port_survey"]))
        self.assertEqual((x, y, side, rotation, height, lane_shift), (0.4, -45.0, "left", 90, 7.0, 0.1))
        task = translate_task(copy.deepcopy(base), x - 6.6, y + 0.5, -2.0, flight_height=6.5)
        self.assertEqual(task["criteria"], base["criteria"])
        self.assertEqual(task["parameters"]["nominal_agl_m"], 6.5)
        self.assertEqual(task["site"]["ground_z_ned_m"], -2.0)
        self.assertEqual(task["site"]["barrier"]["bounds_z_ned_m"], [-12.0, -2.0])
        for name in NAMES:
            pos, _ = reference_pose(task, name, 0.0)
            self.assertAlmostEqual(pos[2], -8.5)
        self.assertTrue(evaluate(task, _build_reference_trajectory(task))["success"])

    def test_rotated_site_applies_world_yaw_to_native_drone(self):
        task = make_task(open_side="left")
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90}
        agents = {}
        for name in NAMES:
            position, heading = reference_pose(task, name, 0.0)
            agents[name] = {"position_ue_cm": ned_m_to_ue_cm(position), "velocity_world_ned_mps": [0.0, 0.0, 0.0],
                            "yaw_deg": heading + 10.0}

        class Client:
            def request(self, command):
                commands.append(command)

        commands = []
        command_drones(Client(), task, agents, 0.0, None)
        self.assertIn("vbp Drone1 set_rotation -180.00", commands)
        self.assertNotIn("vbp Drone1 set_rotation -270.00", commands)

    def test_measured_aisle_route_holds_center_until_scout_is_past_stack(self):
        task = make_task(open_side="left")
        task["site"]["left_channel_x_ned_m"] += 0.1
        task["site"]["scout_left_peek_ned_m"][0] += 0.1
        task["site"]["scout_exit_turn_lateral_m"] = 0.0
        translate_task(task, 0.4 - 6.6, -45.0 + 0.5, 0.0)
        local = _build_reference_trajectory(task)
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90}
        at_exit, _ = reference_pose(task, SCOUT, 19.2)
        self.assertAlmostEqual(rotate_yard_point(task, at_exit)[1], -32.0)
        traced = [dict(frame, agents=scoring_agents(task, frame["agents"], inverse=False)) for frame in local]
        self.assertTrue(evaluate(task, traced)["success"])

    def test_terminal_turn_clears_measured_container_row_and_preserves_bypass_order(self):
        task = translate_task(make_task(open_side="left"), 0.4 - 6.6, -45.0 + 0.5, 0.0)
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90}
        site = task["site"]
        site["pier"]["bounds_y_ned_m"][1] = -43.70522
        site.update(
            left_channel_x_ned_m=13.4, scout_start_ned_m=[21.8, -40.45522, -7.0],
            scout_left_peek_ned_m=[13.4, -42.50522, -7.0], scout_right_peek_ned_m=[-12.2, -41.70522, -8.25],
            start_yaws_deg={"Drone1": -156.3, "Drone2": -143.8, "Drone3": -135.7, "Drone4": -150.0},
            follower_starts_ned_m={
                "Drone2": [15.4, -39.80522, -7.0], "Drone3": [12.2, -39.80522, -7.0],
                "Drone4": [18.6, -39.80522, -7.0],
            },
            reconnaissance_extra_s=7.05,
        )
        site["barrier"]["inspection_target_ned_m"] = [-8.7, -46.0164, -7.5]
        evidence = route_beyond_native_row(task, {"SM_Container12m387": [2.9, -57.43382, -5.0]})
        self.assertAlmostEqual(evidence["turn_y_ned_m"], evidence["outer_face_y_ned_m"] - 1.6)
        frames = [dict(frame, agents=scoring_agents(task, frame["agents"], inverse=False))
                  for frame in _build_reference_trajectory(task)]
        result = evaluate(task, frames)
        self.assertTrue(result["success"], result["checks"])
        self.assertGreater(result["min_separation_m"], 2.6)
        old_contact = [13.7, -37.7, -7.0]
        self.assertGreater(min(math.dist(agent["position_world_ned_m"], old_contact)
                               for frame in frames for agent in frame["agents"].values()), 1.9)
        with self.assertRaisesRegex(ValueError, "too little space"):
            route_beyond_native_row(task, {"SM_Container12m387": [2.9, -60.0, -5.0]})

    def test_lane_entry_holds_forward_until_actual_lateral_motion_has_settled(self):
        task = make_task(open_side="left")
        task["site"]["native_rejoin_turn_y_ned_m"] = -14.0
        heading = task["site"]["heading_deg"]
        x, y, z = native_lane_entry(task)
        agents = {name: {"position_ue_cm": ned_m_to_ue_cm([x, y, z]),
                         "velocity_world_ned_mps": [0.0, 0.0, 0.0], "yaw_deg": heading} for name in NAMES}
        client = Mock()

        for lateral_error, lateral_speed, blocked in [(0.9, 0.0, True), (0.0, 0.8, True), (0.0, 0.0, False)]:
            with self.subTest(lateral_error=lateral_error, lateral_speed=lateral_speed):
                client.reset_mock()
                agents["Drone3"]["position_ue_cm"] = ned_m_to_ue_cm([x + lateral_error, y, z])
                agents["Drone3"]["velocity_world_ned_mps"][0] = lateral_speed
                command_drones(client, task, agents, post_recon_time_s(task, T_FOLLOWER_DEPART + 6.3),
                               post_recon_time_s(task, T_SCOUT_REPORT_NOMINAL))
                movement = next(call.args[0] for call in client.request.call_args_list
                                if call.args[0].startswith("vbp Drone3 set_move "))
                forward = float(movement.split()[3])
                if blocked:
                    self.assertAlmostEqual(forward, 0.0)
                else:
                    self.assertGreater(forward, 0.1)

    def test_failed_flight_retains_the_collision_frame_in_world_coordinates(self):
        task = make_task(open_side="left")
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90.0}
        agents = scoring_agents(task, _build_reference_trajectory(task)[0]["agents"], inverse=False)
        agents["Drone4"]["collision"] = True
        cams = {name: i for i, name in enumerate(NAMES, start=1)}
        api = Mock()
        with (
            patch("run_benchmark.Path.mkdir"),
            patch("run_benchmark.setup_scene", return_value=(cams, {})),
            patch("run_benchmark.validate_mounted_staging", return_value={}),
            patch("run_benchmark.read_images_bgr", return_value={}),
            patch("run_benchmark.read_observations", return_value=agents),
            patch("run_benchmark.DemoVideoWriter"),
            patch("run_benchmark.command_drones") as command,
            patch("run_benchmark.write_json") as write,
        ):
            with self.assertRaisesRegex(RuntimeError, "Drone4.*world NED"):
                run_episode(api, task, Path("episode"), {})
        command.assert_not_called()
        path, payload = write.call_args.args
        self.assertEqual(path.name, "trajectory.json")
        final = payload["frames"][-1]["agents"]["Drone4"]
        self.assertTrue(final["collision"])
        self.assertEqual(final["position_world_ned_m"], agents["Drone4"]["position_world_ned_m"])

    def test_full_closed_flank_probe_and_open_route_clearance_are_both_required(self):
        actors = {f"native_{index}": [0.4, -45.0, -0.1 * index] for index in range(9)}
        evidence = {"depth_rays": []}

        def depth(_client, _task, pose, _pitch, yaw):
            if yaw != -90.0:
                return 1.9
            return 8.0 if pose[0] < 0.4 else 20.0

        with patch("port_survey.route_ground", return_value=[0.0] * 3), patch("port_survey._depth_at_view", side_effect=depth):
            with self.assertRaisesRegex(ValueError, "physical clearance"):
                measure_port_candidate(None, 0.4, -45.0, "left", 90, 7.0, actors, evidence,
                                       lane_shift=0.1, open_half_width=0.75)
        for lane, span in (("closed", 7.0), ("open", 1.5)):
            rays = [ray["survey_ned_m"][0] for ray in evidence["depth_rays"] if ray["lane"] == lane]
            self.assertEqual(len(rays), 10)
            self.assertAlmostEqual(max(rays) - min(rays), span)

    def test_scout_can_reveal_the_tall_face_above_the_nearer_stack(self):
        task = make_task(open_side="left")
        elevation_used = []

        def sightline(_client, _task, eye, _target):
            elevation_used.append(eye[2])
            return (4.0 if eye[2] > -8.25 else 8.0), 7.0

        evidence = {}
        rays = [{"survey_ned_m": [-6.0, 7.5, -7.5], "forward_depth_m": 8.0}]
        row = [[6.6, 3.0, 0.0]]
        with patch("port_survey._sightline_distance", side_effect=sightline), patch("port_survey._surface_occluded", return_value=True):
            place_hidden_staging(None, task, row, "right", rays, 7.5, evidence)
        self.assertEqual(elevation_used, [-7.0, -8.25])
        self.assertEqual(task["site"]["scout_right_peek_ned_m"][2], -8.25)
        front = task["site"]["pier"]["bounds_y_ned_m"][1]
        pad = task["criteria"]["pier_zone_pad_m"]
        for trial in evidence["scout_view_trials"]:
            self.assertAlmostEqual(trial["peek_world_ned_m"][1], front + pad + 1.0)
        self.assertEqual(len(evidence["staging_trials"][-1]["hidden_for"]), 4)

    def test_camera_choice_requires_a_single_pose_setting_that_frames_all_four(self):
        task = make_task(open_side="left")
        posed = []

        class Client:
            def request(self, _command, timeout=None):
                return b""

        def place(_client, _task, _point, pitch, _yaw, fov):
            posed.append((pitch, fov))

        def visible(_client, name, _colors, _preview):
            if posed[-1][1] == 102.0 and name == "Drone2":
                raise ValueError("the native stack is cropped")
            return {"red_native_pixels": 4500}

        evidence = {}
        with (
            patch("port_survey._camera", side_effect=place),
            patch("port_survey.step_wait"),
            patch("port_survey.staging_stack_frame", side_effect=visible),
        ):
            actual = choose_staging_camera(Client(), task, [], evidence)
        self.assertEqual(set(actual), set(NAMES))
        self.assertEqual(task["camera"]["hfov_deg"], 108.0)
        self.assertEqual(task["camera_mount"]["pitch_deg"], -25.0)
        self.assertEqual(evidence["staging_camera_trials"][0]["rejected_for"], "Drone2")

    def test_hidden_lineup_can_reject_a_cropped_red_stack_and_try_next_pose(self):
        task = make_task(open_side="left")
        evidence = {}
        rays = [{"survey_ned_m": [-6.0, 7.5, -7.5], "forward_depth_m": 8.0}]
        row = [[6.6, 3.0, 0.0]]
        accepted = {"Drone1": {"red_native_pixels": 4800}}
        with (
            patch("port_survey._sightline_distance", return_value=(8.0, 7.0)),
            patch("port_survey._surface_occluded", return_value=True),
            patch("port_survey.choose_staging_camera", side_effect=[ValueError("cropped"), accepted]) as capture,
        ):
            place_hidden_staging(None, task, row, "right", rays, 7.5, evidence, validate_view=capture)
        self.assertEqual([item["lateral_shift_m"] for item in evidence["staging_trials"]], [7.0, 9.0])
        self.assertEqual(evidence["staging_trials"][0]["view_rejection"], "cropped")
        self.assertEqual(evidence["staging_visibility"], accepted)

    def test_mounted_first_frame_recovers_only_the_cropped_camera(self):
        task = make_task(open_side="left")
        task["camera"]["hfov_deg"] = 108.0
        survey = {"target_colors_bgr": []}
        camera_ids = {name: i for i, name in enumerate(NAMES, start=1)}
        client = Mock()
        fovs = {}

        def request(command):
            operation, path, *args = command.split()
            camera = int(path.split("/")[2])
            if operation == "vset":
                fovs[camera] = float(args[0])
            elif path.endswith("/fov"):
                return str(fovs[camera])
            else:
                return "1.0 2.0 3.0"

        def capture(_client, name, _colors, preview, *, camera):
            self.assertIn(name, preview.name)
            self.assertEqual(camera, camera_ids[name])
            if name == "Drone3" and fovs[camera] == 108.0:
                raise ValueError("mask touches both vertical edges")
            return {"red_native_pixels": 4500}

        client.request.side_effect = request
        with (
            patch("run_benchmark.step_wait"),
            patch("run_benchmark.staging_stack_frame", side_effect=capture) as save,
            patch("run_benchmark.recenter_mounted_eye") as calibrate,
        ):
            accepted = validate_mounted_staging(client, task, camera_ids, dict.fromkeys(NAMES, 90.0),
                                                survey, Path("mounted-staging"))
        self.assertEqual(save.call_count, 6)
        self.assertEqual(calibrate.call_args.args[2], "Drone3")
        self.assertEqual(task["camera"]["mounted_hfov_deg"],
                         {"Drone1": 108.0, "Drone2": 108.0, "Drone3": 114.0, "Drone4": 108.0})
        self.assertEqual(accepted["Drone3"]["hfov_deg"], 114.0)
        rejected = survey["mounted_camera_trials"]["Drone3"][0]
        self.assertEqual(rejected["rejection"], "mask touches both vertical edges")
        self.assertEqual(rejected["image"], "Drone3-attempt-00.png")
        self.assertEqual(rejected["mask"], "Drone3-attempt-00-mask.png")

    def test_mounted_eye_uses_measured_local_offset_to_recover_preview_perspective(self):
        task = make_task(open_side="left")
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90.0}
        spawn, _ = reference_pose(task, "Drone3", 0.0)
        origin = np.asarray(ned_m_to_ue_cm(rotate_yard_point(task, spawn)))
        observed = origin + [155.0, -155.0, -22.0]
        transform = np.asarray([[0.071, -0.071, 0.0], [0.071, 0.071, 0.0], [0.0, 0.0, 0.1]])
        offset = np.asarray([0.0, 40.0, 0.0])
        client = Mock()

        def request(command):
            parts = command.split()
            if command.startswith("vbp Drone3 set_cam "):
                offset[:] = [float(value) for value in parts[3:6]]
            else:
                position = observed + transform @ (offset - [0.0, 40.0, 0.0])
                return " ".join(map(str, position))

        client.request.side_effect = request
        evidence = {}
        with patch("run_benchmark.step_wait"):
            recenter_mounted_eye(client, task, "Drone3", 4, 90.0, evidence)
        self.assertLess(evidence["error_m"], 0.01)
        self.assertNotIn("rejection", evidence)
        self.assertAlmostEqual(math.dist(evidence["actual_world_ned_m"], ue_cm_to_ned_m(origin)), 0.30, places=3)

    def test_native_staging_collision_moves_the_affected_follower_only(self):
        task = make_task(open_side="left")
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90.0}
        poses = {"Drone1": [21.8, -40.455, -7.0], "Drone2": [15.4, -39.805, -7.0],
                 "Drone3": [12.2, -39.805, -7.0], "Drone4": [18.6, -39.805, -7.0]}
        point = [-4.795, -26.8, -7.0]
        shifted = clear_staging_poses(task, poses, lambda pose: math.dist(pose, point) < 0.6)
        self.assertEqual({name: shifted[name] for name in NAMES[:-1]}, {name: poses[name] for name in NAMES[:-1]})
        self.assertEqual(shifted["Drone4"], [18.6, -38.905, -7.0])
        self.assertGreater(math.dist(rotate_yard_point(task, shifted["Drone4"]), point), 0.85)
        self.assertIsNone(clear_staging_poses(task, poses, lambda pose: True))

    def test_full_path_retries_the_colliding_spawn_with_fresh_views_and_clearance(self):
        layout = (0.4, -45.0, "left", 90.0, 7.0, 0.1)
        first = make_task(open_side="left")
        shifted = copy.deepcopy(first)
        x, y, z = shifted["site"]["follower_staging_center_ned_m"]
        shifted["site"]["follower_starts_ned_m"] = {
            "Drone2": [x, y, z], "Drone3": [x - 3.2, y, z], "Drone4": [x + 2.55, y + 1.4, z],
        }
        collision = reference_pose(first, "Drone4", 0.0)[0].tolist()
        api = Mock()
        api.client.request.return_value = ""

        def verify_path(api, task, hit, evidence):
            if task is first:
                raise StagingPathCollision("Drone4", 0.0, collision)
            self.assertIs(task, shifted)
            self.assertGreater(math.dist(reference_pose(task, "Drone4", 0.0)[0], collision), 0.8)

        with (
            patch("run_benchmark.layout_candidates", return_value=[layout]),
            patch("run_benchmark.native_collision_probe", side_effect=lambda *_args: nullcontext(Mock())),
            patch("run_benchmark.measure_port_candidate", side_effect=[first, shifted]) as measure,
            patch("run_benchmark.probe_corridor_and_paths", side_effect=verify_path) as probe,
            patch("run_benchmark.write_json") as write,
        ):
            actual, trial = native_channel_survey(api, {}, Path("corridor-depth.json"))
        self.assertIs(actual, shifted)
        self.assertEqual(measure.call_args_list[0].kwargs["staging_nudge"], None)
        self.assertEqual(measure.call_args_list[1].kwargs["staging_nudge"], ("Drone4", -0.65, 1.4))
        self.assertEqual(trial["staging_nudge"]["drone"], "Drone4")
        self.assertIn("Drone4_t0.0", write.call_args.args[1]["attempts"][0]["rejection"])
        self.assertEqual(probe.call_count, 2)

    def test_full_path_parks_camera_after_last_first_frame_and_still_rejects_native_contact(self):
        task = make_task(open_side="left")
        task["scoring_frame"] = {"origin_world_ned_m": [0.4, -45.0], "yaw_deg": 90.0}
        last_eye, _ = reference_pose(task, "Drone4", 0.0)
        collision = rotate_yard_point(task, last_eye)
        camera_ue = ned_m_to_ue_cm(collision)
        api = Mock()
        tested_yaws = []

        def request(command):
            if command.startswith("vset /camera/0/location "):
                camera_ue[:] = map(float, command.split()[-3:])
            if command == "vget /camera/0/location":
                return " ".join(map(str, camera_ue))
            return "ok"

        def probe_with_scene_camera(point, yaw):
            tested_yaws.append(yaw)
            return math.dist(point, ue_cm_to_ned_m(camera_ue)) < 0.25

        api.client.request.side_effect = request
        evidence = {}
        with (
            patch("run_benchmark.step_wait"),
            patch("run_benchmark.route_ground", side_effect=lambda _client, points, _step: [z + 7.0 for _, _, z in points]),
        ):
            probe_corridor_and_paths(api, task, probe_with_scene_camera, evidence)
            with self.assertRaisesRegex(StagingPathCollision, "Drone4_t0.0"):
                probe_corridor_and_paths(api, task, lambda point, yaw: math.dist(point, collision) < 0.25, {})
        self.assertAlmostEqual(math.dist(evidence["path_probe_camera"]["before_world_ned_m"], collision), 0.0)
        self.assertGreater(evidence["path_probe_camera"]["minimum_distance_to_path_m"], 5.0)
        _, yaw = reference_pose(task, "Drone4", 0.0)
        self.assertEqual(tested_yaws[3], rotate_yard_yaw(task, yaw))

    def test_native_collision_probe_reuses_verified_placement_and_waits_for_the_new_body(self):
        class Client:
            def __init__(self):
                self.position = [3000.0, 2000.0, 5000.0]
                self.initializations = 0

            def request(self, command):
                if command.endswith("nav_update_collision"):
                    self.initializations += 1
                    return "" if self.initializations == 1 else '{"ReturnValue": 35}'
                if "/location " in command:
                    self.position = [float(value) for value in command.split()[-3:]]
                if command.endswith("/location"):
                    return " ".join(map(str, self.position))
                if command.endswith("get_hit"):
                    return '{"Hit": 1}' if self.position[0] > -500.0 else '{"Hit": 0}'
                return "ok"

        class API:
            client = Client()

            def new_obj_fromPath(self, _asset, name, _position, _rotation):
                self.name = name

        api = API()
        with patch("run_benchmark.step_wait"):
            with native_collision_probe(api, "ProbePortCandidate01") as hit:
                self.assertTrue(hit([-4.79478, -26.8, -7.0]))
                self.assertFalse(hit([-5.69478, -26.8, -7.0]))
        self.assertEqual(api.name, "ProbePortCandidate01")
        self.assertEqual(api.client.initializations, 2)

    def test_translated_live_route_preserves_scoring_gate(self):
        task = translate_task(make_task(open_side="left"), -31.0, 27.0, -5.0)
        valid, reason = verify_barrier_metadata(task)
        self.assertTrue(valid, reason)
        self.assertTrue(evaluate(task, _build_reference_trajectory(task))["success"])
        task["site"]["barrier"]["live_depth_evidence"]["closed_lane_ranges_m"][0] = 20.0
        self.assertFalse(verify_barrier_metadata(task)[0])

    def test_reverse_approach_reads_world_trajectory_without_changing_safety(self):
        task = translate_task(make_task(open_side="right"), -77.0, -30.0, 1.5)
        local = _build_reference_trajectory(task)
        for yaw in (90, 180, 270):
            task["scoring_frame"] = {"origin_world_ned_m": task["site"]["pier"]["center_ned_m"], "yaw_deg": yaw}
            world = [dict(frame, agents=scoring_agents(task, frame["agents"], inverse=False)) for frame in local]
            self.assertNotEqual(world[0]["agents"]["Drone1"]["position_world_ned_m"],
                                local[0]["agents"]["Drone1"]["position_world_ned_m"])
            result = evaluate(task, world)
            self.assertTrue(result["success"], result)
            world[12]["agents"]["Drone1"]["collision"] = True
            self.assertFalse(evaluate(task, world)["success"])

    def test_prompt_and_milestones_contract(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L2-9")
        self.assertEqual(task["variant_id"], "s2_cargo_port")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(task["phase_order"]))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for bad in ("Drone", "Bay-2", "-7.0"):
                self.assertNotIn(bad, ms)

    def test_positive_open_left_and_right_pass_and_stay_in_overview(self):
        for side in ("left", "right"):
            task = make_task(open_side=side)
            frames = _build_reference_trajectory(task)
            ov = overview_camera_spec(task)
            for fr in frames[::5]:
                for n, ag in fr["agents"].items():
                    pr = projection(ag["position_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"], 16 / 9)
                    self.assertTrue(pr["in_frame"], f"{side} {n} left overview at t={fr['t_s']:.2f}s pos={ag['position_world_ned_m']} pr={pr}")
            res = evaluate(task, frames)
            self.assertTrue(res["success"], f"{side}: {res}")
            self.assertGreater(res["causal_timing"]["causal_lead_s"], 0.0)

    def test_positive_permuted_scout_id_passes(self):
        task = make_task(open_side="left")
        frames = _build_reference_trajectory(task)
        perm = {"Drone1": "Drone4", "Drone2": "Drone1", "Drone3": "Drone2", "Drone4": "Drone3"}
        permuted = copy.deepcopy(frames)
        for fr in permuted:
            fr["agents"] = {perm[k]: copy.deepcopy(v) for k, v in fr["agents"].items()}
            if "scout_report" in fr:
                fr["scout_report"]["reporter"] = perm[fr["scout_report"]["reporter"]]
                fr["events"] = [fr["scout_report"]]
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["scout"], "Drone4")

    def test_negative_follower_early_departure_fails(self):
        task = make_task(open_side="left")
        frames = _build_reference_trajectory(task)
        # Move Drone2 out of staging at t=2.0s before scout confirms LOS
        for fr in frames:
            if 2.0 <= fr["t_s"] <= 4.0:
                fr["agents"]["Drone2"]["position_world_ned_m"][1] -= 3.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["causal_order_follower_waited"])

    def test_negative_wrong_side_blocked_channel_fails(self):
        task_blocked_right = make_task(open_side="left")
        task_fly_right = make_task(open_side="right")
        frames_fly_right = _build_reference_trajectory(task_fly_right, emit_report=False)
        res = evaluate(task_blocked_right, frames_fly_right)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["bypass_on_open_side"])

    def test_negative_airborne_collision_fails(self):
        task = make_task(open_side="left")
        frames = _build_reference_trajectory(task)
        frames[150]["agents"]["Drone3"]["collision"] = True
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["collision_free"])

    def test_video_writer_1080p_faststart_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo.mp4"
            w = DemoVideoWriter(mp4)
            z = 1_000_000_000
            for i in range(4):
                w.add_bgr(np.full((1080, 1920, 3), 40 + 20 * i, np.uint8), z + i * 100_000_000, z)
            w.close()
            with av.open(str(mp4)) as c:
                vs = c.streams.video[0]
                self.assertEqual((vs.width, vs.height), (1920, 1080))
                self.assertEqual(vs.codec_context.name, "h264")


if __name__ == "__main__":
    unittest.main(verbosity=2)
