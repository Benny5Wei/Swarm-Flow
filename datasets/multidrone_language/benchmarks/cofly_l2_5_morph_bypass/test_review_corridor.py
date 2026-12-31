"""Reference and failure-case tests for the city corridor review."""
import copy
import math
import unittest
from unittest.mock import patch

from review_corridor import CorridorPlan, corridor_coordinates, corridor_point, evaluate
from review_probe import (assess_candidate, dense_morph_ground_points, measured_alley_sections,
                          measured_corridor_candidates, survey_morph_ground)


def specification(mode):
    size = 3 if mode == "morph" else 4
    return {
        "maneuver": mode,
        "agents": [f"Drone{i}" for i in range(1, 1 + size)],
        "site": {"origin_ned_m": [17.0, -32.0, -3.0], "ground_z_ned_m": 0.0,
                 "heading_deg": 135.0, "length_m": 10.0, "bounds_r_m": [-3.0, 3.0], "scout_peek_s_m": -1.0, "witness_s_m": 2.5, "blocked_lane_r_m": 6.5, "scout_probe": [{"actor": "TestWall"}, None]},
        "criteria": {"min_agl_m": 2.5, "min_separation_m": 1.5 if mode == "morph" else 2.0,
                     "joint_hold_s": 1.2, "max_hold_speed_mps": 0.35, "max_altitude_error_m": 1.5,
                     "max_sample_gap_s": 0.12, "wall_clearance_m": 1.0},
    }


def planned_frames(task, release=None):
    plan = CorridorPlan(task)
    if release is None:
        release = plan.nominal_release()
    frames = []
    for i in range(round(plan.duration(release) * 20) + 1):
        t = i / 20
        positions = plan.targets(t, release)
        last = plan.targets(max(0, t - 0.025), release)
        following = plan.targets(t + 0.025, release)
        dt = t + 0.025 - max(0, t - 0.025)
        cameras = {}
        for n, p in positions.items():
            yaw = math.radians(plan.yaw(n, t, release))
            cameras[n] = {"position_world_ned_m": p,
                          "quaternion_xyzw": [0.0, 0.0, math.sin(yaw/2), math.cos(yaw/2)], "hfov_deg": 86.0}
        frames.append({"simulation_timestamp_ns": 1_000_000_000 + i * 50_000_000,
                       "agents": {n: {"position_world_ned_m": p, "collision": False, "camera": cameras[n],
                                      "velocity_world_ned_mps": [(a - b) / dt for a, b in zip(following[n], last[n])]}
                                  for n, p in positions.items()}})
    return frames


class ReviewCorridorTests(unittest.TestCase):
    def test_reference_plans(self):
        for mode in ("morph", "batch", "scout", "zipper"):
            with self.subTest(mode=mode):
                task = specification(mode)
                result = evaluate(task, planned_frames(task))
                self.assertTrue(result["success"], result)

    def test_curved_corridor_preserves_formation_gate(self):
        task = specification("morph")
        task["site"]["centerline_r_samples"] = [[-6.5, 0.0], [0.0, -1.4], [3.0, 0.3], [12.0, 0.0]]
        score = evaluate(task, planned_frames(task))
        self.assertTrue(score["success"], score)

    def test_morph_path_speed_cap_retimes_bend_without_moving_endpoints(self):
        task = specification("morph")
        task["site"]["centerline_r_samples"] = [[-3.0, 0.0], [-1.0, -4.0], [1.0, -4.0], [3.0, 0.0]]
        straight_clock = CorridorPlan(task)
        task["flight_control"] = {"morph_path_speed_limit_mps": 3.0}
        capped = CorridorPlan(task)
        self.assertGreater(capped.duration(), straight_clock.duration())
        self.assertEqual(capped.targets(0.0), straight_clock.targets(0.0))
        self.assertEqual(capped.targets(capped.duration()), straight_clock.targets(straight_clock.duration()))
        frames = planned_frames(task)
        fastest = max(math.dist(a["agents"][name]["position_world_ned_m"], b["agents"][name]["position_world_ned_m"]) / 0.05
                      for a, b in zip(frames, frames[1:]) for name in task["agents"])
        self.assertLessEqual(fastest, 3.08)

    def test_morph_clock_resolves_a_steep_climb_before_the_next_turn(self):
        task = specification("morph")
        task["site"]["centerline_z_samples"] = [[-1.0, 0.0], [0.701, 0.0], [0.714, -2.4], [5.0, -2.4]]
        task["flight_control"] = {"morph_path_speed_limit_mps": 3.0}
        frames = planned_frames(task)
        climb_speed = max(abs(a["agents"]["Drone2"]["position_world_ned_m"][2]
                              - b["agents"]["Drone2"]["position_world_ned_m"][2]) / 0.05
                          for a, b in zip(frames, frames[1:]))
        self.assertLessEqual(climb_speed, 3.35)

    def test_morph_approach_can_narrow_around_the_outer_aircraft(self):
        task = specification("morph")
        task["site"].update(start_s_m=-12.0, morph_merge_s_m=[-8.0, -4.0],
                            centerline_r_samples=[[-12.0, 0.0], [-10.0, 0.65], [-8.0, 0.0]],
                            morph_abreast_gap_samples=[[-12.0, 3.0], [-10.0, 2.35], [-8.0, 3.0]])
        plan = CorridorPlan(task)
        staging = plan.targets(0.0)
        approach = plan._morph_targets(-10.0)
        self.assertAlmostEqual(corridor_coordinates(task["site"], staging["Drone1"])[1], -3.0)
        self.assertAlmostEqual(corridor_coordinates(task["site"], approach["Drone1"])[1], -1.7)
        self.assertAlmostEqual(corridor_coordinates(task["site"], approach["Drone3"])[1], 3.0)

    def test_morph_local_speed_limit_preserves_the_approach_clock(self):
        task = specification("morph")
        task["flight_control"] = {"morph_path_speed_limit_mps": 4.7}
        reference = CorridorPlan(task)
        task["site"]["morph_path_speed_samples"] = [[-18.0, 4.7], [-1.0, 4.7], [0.0, 1.4], [8.0, 1.4], [9.0, 4.7]]
        capped = CorridorPlan(task)
        self.assertGreater(capped.duration(), reference.duration())
        self.assertEqual(capped.targets(4.0), reference.targets(4.0))
        points = [frame["agents"]["Drone2"]["position_world_ned_m"] for frame in planned_frames(task)]
        turn_speeds = [math.dist(a, b) / 0.05 for a, b in zip(points, points[1:])
                       if 1.0 < corridor_coordinates(task["site"], a)[0] < 7.0]
        self.assertTrue(turn_speeds)
        self.assertLessEqual(max(turn_speeds), 1.42)

    def test_morph_vehicle_speed_limit_applies_at_the_lead_aircraft_station(self):
        task = specification("morph")
        task["flight_control"] = {"morph_path_speed_limit_mps": 4.7}
        task["site"]["morph_vehicle_speed_samples"] = [[-18.0, 4.7], [-1.0, 4.7], [0.0, 1.2],
                                                       [3.0, 1.2], [4.0, 4.7]]
        data = planned_frames(task)
        names = ("Drone1", "Drone2")
        observed = []
        for a, b in zip(data, data[1:]):
            first = [a["agents"][name]["position_world_ned_m"] for name in names]
            along = [corridor_coordinates(task["site"], point)[0] for point in first]
            if .25 < along[0] < 2.75 and along[1] < -1.0:
                following = b["agents"][names[0]]["position_world_ned_m"]
                observed.append(math.dist(first[0], following) / 0.05)
        self.assertTrue(observed)
        self.assertLessEqual(max(observed), 1.22)

    def test_morph_clock_waits_for_the_measured_climb_without_replaying_wait_time(self):
        from run_review import AirSimCapture

        task = specification("morph")
        capture = AirSimCapture.__new__(AirSimCapture)
        capture.task = task
        capture.plan = CorridorPlan(task)
        capture.morph_clock_s = 0.0
        capture.morph_clock_stamp_s = 0.0
        capture.morph_climb_gates = None
        capture.morph_gate_index = 0
        progress = {"crest_s_m": .7, "clearance_z_ned_m": -6.14, "release_vertical_speed_mps": .46,
                    "lag_check_end_s_m": -100.0}
        agents = {name: {"position_world_ned_m": point[:], "velocity_world_ned_mps": [0.0, 0.0, 0.0]}
                  for name, point in capture.plan.targets(0.0).items()}
        before = capture.plan.duration()
        gated_time = capture.morph_command_time(before, agents, progress)
        name = capture.morph_climb_gates[0][1]
        self.assertLess(gated_time, before)
        self.assertEqual(capture.morph_command_time(before + 1.0, agents, progress), gated_time)
        self.assertEqual(capture.morph_clock_rate, 0.0)
        agents[name]["position_world_ned_m"][2] = -6.20
        agents[name]["velocity_world_ned_mps"][2] = -.60
        self.assertEqual(capture.morph_command_time(before + 2.0, agents, progress), gated_time)
        agents[name]["velocity_world_ned_mps"][2] = 0.0
        self.assertAlmostEqual(capture.morph_command_time(before + 2.05, agents, progress), gated_time + .05)
        self.assertEqual(capture.morph_gate_index, 1)

    def test_dense_morph_ground_is_independent_of_flight_speed_and_rejects_a_drop(self):
        task = specification("morph")
        task["criteria"]["max_agl_m"] = 12.0
        task["site"]["morph_dense_ground_s_m"] = [[0.0, 0.5]]
        original = dense_morph_ground_points(CorridorPlan(task))
        task["flight_control"] = {"morph_path_speed_limit_mps": 1.0}
        self.assertEqual(original, dense_morph_ground_points(CorridorPlan(task)))
        self.assertGreater(len(original), 20)
        dropped = next(iter(original))
        eligible = original - {dropped}
        task["morph_ground_context"] = [{"along_s_m": [1.0, 1.1], "lateral_r_m": [2.0, 2.1],
                                         "step_m": 0.05, "z_ned_m": -3.0},
                                        {"along_s_m": [2.0, 2.1], "lateral_r_m": [2.0, 2.1],
                                         "step_m": 0.05, "z_ned_m": -3.0}]

        def trace(client, spec, work, stem, world, origin, rows):
            points = [point for point, _ in rows[0]["floor"]]
            self.assertEqual(len(points), len(original) + 18)
            hits = [{"distance_m": 5.0 if point in eligible else 17.0} for point in points]
            return {"results": [{"wet": hits}]}

        with patch("review_probe.dense_morph_ground_points", side_effect=[original, eligible]), \
                patch("review_probe._run_trace_request", side_effect=trace):
            candidates = [task["site"], task["site"]]
            self.assertEqual(survey_morph_ground(None, task, None, None, None, candidates), {1})

    def test_scout_facing_away_cannot_confirm(self):
        task = specification("scout")
        frames = planned_frames(task)
        for frame in frames:
            frame["agents"]["Drone1"]["camera"]["quaternion_xyzw"] = [0.0, 0.0, 0.0, 1.0]
        self.assertFalse(evaluate(task, frames)["checks"]["scout_reached_verified_view"])

    def test_rejects_early_departure(self):
        for mode in ("batch", "scout"):
            with self.subTest(mode=mode):
                task = specification(mode)
                result = evaluate(task, planned_frames(task, release=2.0))
                self.assertFalse(result["success"])

    def test_batches_keep_separation_when_rejoining_on_a_curve(self):
        task = specification("batch")
        task["flight_control"] = {"translation_speed_mps": 1.37}
        task["site"].update(length_m=2.2, start_s_m=-15.0, goal_s_m=10.7, batch_restore_s_m=[5.15, 10.4],
                            batch_file_gap_m=5.1, batch_abreast_gap_m=2.8, batch_merge_start_s_m=-11.7,
                            centerline_r_samples=[[-15.0, 0.0], [0.2, 0.0], [2.0, -0.57],
                                                  [5.0, -0.57], [9.1, 2.55], [10.7, 2.55]])
        result = evaluate(task, planned_frames(task))
        self.assertTrue(result["success"], result)

    def test_rejects_left_column_out_of_order(self):
        task = specification("zipper")
        frames = planned_frames(task)
        for frame in frames:
            for name in ("Drone2", "Drone3"):
                agent = frame["agents"][name]
                along, right = corridor_coordinates(task["site"], agent["position_world_ned_m"])
                agent["position_world_ned_m"] = corridor_point(task["site"], along, -right)
        self.assertFalse(evaluate(task, frames)["checks"]["alternating_order_preserved"])

    def test_rejects_collision_and_sampling_gap(self):
        task = specification("morph")
        frames = planned_frames(task)
        clipped = copy.deepcopy(frames)
        clipped[25]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, clipped)["checks"]["collision_free"])
        self.assertFalse(evaluate(task, frames[:20] + frames[25:])["checks"]["synchronized_sampling"])

    def test_native_corridor_requires_two_consecutive_measured_narrow_sections(self):
        task = specification("morph")
        task["criteria"].update(min_wide_formation_span_m=6.0, wall_clearance_m=2.5)
        task["native_corridor_windows"] = [{"centers_xy_ned_m": [[70.0, -15.0]], "flight_z_ned_m": [-4.0],
                                           "heading_deg": [270], "length_m": [4.0]}]
        site, = measured_corridor_candidates(task)
        probe = {"wet": [{"distance_m": 4.0}], "open": [None], "closed": [{"actor": "Wall"}],
                 "reference": None, "roof": [], "scout_seen": []}
        exact_pair = [{"distance_m": 3.0, "actor": "WallLeft", "point_ned_m": [1, 3, -4]},
                      {"distance_m": 3.1, "actor": "WallRight", "point_ned_m": [1, -3.1, -4]}]
        probe["sides"] = exact_pair + exact_pair
        self.assertEqual(assess_candidate(task, site, probe)["landmark_actor"], ["WallLeft", "WallRight"])
        probe["sides"] = [dict(exact_pair[0], distance_m=8.0), exact_pair[1],
                          exact_pair[0], dict(exact_pair[1], distance_m=8.1)]
        self.assertIsNone(assess_candidate(task, site, probe))
        probe["sides"] = exact_pair + exact_pair
        site["bridge_column_ned_m"] = [10.0, 10.0]
        self.assertIsNone(assess_candidate(task, site, probe))
        site["bridge_column_ned_m"] = [1.0, 3.0]
        self.assertIsNotNone(assess_candidate(task, site, probe))

    def test_bridge_aperture_measures_clearance_envelope_at_unchanged_radius(self):
        task = specification("zipper")
        task["criteria"].update(min_wide_formation_span_m=6.4, wall_clearance_m=1.5)
        site = dict(task["site"], side_trace_extent_m=12.0, verify_measured_route=True,
                    verify_bridge_aperture=True, require_roof=True)
        a = {"distance_m": 0.9, "actor": "NativeBridge", "point_ned_m": [1.0, -3.0, -4.0]}
        b = {"distance_m": 1.1, "actor": "NativeBridge", "point_ned_m": [1.0, 3.0, -4.0]}
        probe = {"wet": [{"distance_m": 5.1}], "open": [None], "closed": [a, b],
                 "roof": [{"distance_m": 1.7}], "sides": [None] * 4, "reference": None,
                 "scout_seen": [], "aperture": [a, b, a, b], "aperture_center": [None]}
        self.assertEqual(assess_candidate(task, site, probe)["bounds_r_m"], [-2.4, 2.6])
        probe["aperture_center"] = [a]
        self.assertIsNone(assess_candidate(task, site, probe))

    def test_alley_scan_requires_three_neighboring_clear_sections(self):
        settings = {"step_m": 2}
        criteria = {"wall_clearance_m": 2.5, "min_wide_formation_span_m": 6.0}
        grid = [(0, 21, 1.0, x) for x in (12, 14, 16)]
        probes = [{"sides": [{"actor": "Front", "point_ned_m": [x, 18.0, 1.0], "distance_m": 3.0},
                             {"actor": "Back", "point_ned_m": [x, 25.0, 1.0], "distance_m": 4.0}]}
                  for x in (12, 14, 16)]
        self.assertEqual(len(measured_alley_sections(settings, criteria, grid, probes)), 1)
        probes[1]["sides"][1] = None
        self.assertEqual(measured_alley_sections(settings, criteria, grid, probes), [])


if __name__ == "__main__":
    unittest.main()
