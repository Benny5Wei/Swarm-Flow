"""Positive references and task-specific failure cases for the native L3 evaluator."""
import copy
import json
import math
from pathlib import Path
import unittest

from native_capture import connect_city_streets, search_city_passage, search_city_turns
from native_routes import NAMES, NativePlan, coordinates, evaluate, ordinal_choice, world_point

HERE = Path(__file__).resolve().parent
CASES = [HERE, HERE / "variants/s2_ridge_ruins", HERE / "variants/s3_cargo_port",
         HERE.parent / "cofly_l3_7_split_zipper_merge", HERE.parent / "cofly_l3_7_split_zipper_merge/variants/s2_fishing_village",
         HERE.parent / "cofly_l3_7_split_zipper_merge/variants/s3_industrial_plant", HERE.parent / "cofly_l3_12_reroute_memory",
         HERE.parent / "cofly_l3_12_reroute_memory/variants/s2_ridge_ruins", HERE.parent / "cofly_l3_12_reroute_memory/variants/s3_canyon"]


def fixture(path):
    task = json.loads((path / "task_spec.json").read_text())
    task["site"] = copy.deepcopy(task["candidate_sites"][0])
    if task["maneuver"] == "scout":
        task["site"]["selected_passage"] = "left"
        passage = task["site"]["passages"]["left"]
        passage["width_class"] = "mixed" if any(s[2] == "wide" for s in passage["width_stations"]) else "single"
        passage["narrow_checks"] = [[s, 0.8 if width == "single" else 4.2, width] for s, _, width in passage["width_stations"]]
    return task


def quaternion(yaw, pitch):
    y, p = map(lambda v: math.radians(v) * 0.5, (yaw, pitch))
    return [-math.sin(p) * math.sin(y), math.sin(p) * math.cos(y), math.cos(p) * math.sin(y), math.cos(p) * math.cos(y)]


def reference_frames(task):
    plan = NativePlan(task)
    release = plan.nominal_release()
    frames = []
    for i in range(round(plan.duration(release) * 20.0) + 1):
        t = i * 0.05
        agents = {}
        for name in NAMES:
            pos, yaw, pitch = plan.pose(name, t, release)
            before = plan.pose(name, max(0.0, t - 0.025), release)[0]
            after = plan.pose(name, t + 0.025, release)[0]
            velocity = [(a-b) / 0.05 for a,b in zip(after, before)]
            agents[name] = {"position_world_ned_m": pos, "velocity_world_ned_mps": velocity, "collision": False,
                            "camera":{"position_world_ned_m": pos,"quaternion_xyzw":quaternion(yaw,pitch),"hfov_deg":86.0}}
        f = {"agents": agents, "t_s": t, "simulation_timestamp_ns": 1_000_000_000 + i * 50_000_000}
        if i == round(release * 20) - 1:
            if plan.kind == "scout":
                f["scout_report"] = {"side": plan.site["selected_passage"], "width_class": plan.pick["width_class"]}
            if plan.kind == "reroute":
                f["route_update"] = task["route_update"]
        frames.append(f)
    return frames


class NativeRoutesTests(unittest.TestCase):
    def test_reference_routes_pass(self):
        for path in CASES:
            with self.subTest(path=path.name):
                task = fixture(path)
                metrics = evaluate(task, reference_frames(task))
                self.assertTrue(metrics["success"], metrics)

    def test_scout_wrong_side_and_early_follower_fail(self):
        task = fixture(CASES[0])
        frames = reference_frames(task)
        report = next(f for f in frames if "scout_report" in f)
        report["scout_report"]["side"] = "right"
        frames[10]["agents"]["Drone4"]["position_world_ned_m"][1] += 1.5
        self.assertFalse(evaluate(task, frames)["checks"]["scout_reports_observed_route"])
        self.assertFalse(evaluate(task, frames)["checks"]["followers_wait"])

    def test_zipper_fake_stop_rejected(self):
        task = fixture(CASES[3])
        frames = reference_frames(task)
        for frame in frames:
            if 18.0 < frame["t_s"] < 25.0:
                frame["agents"]["Drone2"]["velocity_world_ned_mps"] = [0.0] * 3
        self.assertFalse(evaluate(task, frames)["checks"]["merge_without_holding"])

    def test_memory_cannot_replace_both_segments(self):
        self.assertEqual(ordinal_choice([1, 2], {"segment": 2, "ordinal": 1}), [1, 1])
        with self.assertRaises(ValueError):
            ordinal_choice([1, 2], {"segment": 1, "ordinal": 1})
        task = fixture(CASES[-1])
        frames = reference_frames(task)
        next(f for f in frames if "route_update" in f).pop("route_update")
        self.assertFalse(evaluate(task, frames)["checks"]["exactly_one_update"])

    def test_city_alley_uses_two_measured_sides_and_a_clear_connector(self):
        task = fixture(CASES[0])
        site = task["site"]
        site.update(origin_ned_m=[-124.0, 49.0, 0.5], heading_deg=90.0, range_s_m=[-11.0, 31.0],
                    ground_z_ned_m=5.42, landmark={"target_ned_m": [-135.0, 54.0, -1.7]},
                    search_city_passages={"stations_s_m": [8.0], "r_range_m": [-20.0, 20.0]})

        class AlleyProbe:
            def __init__(self, clear_links):
                self.clear_links = clear_links

            def trace(self, groups, stem):
                if stem.endswith("alley-throats"):
                    return {"open": [None if 0.2 <= coordinates(site, start)[1] <= 3.4 else {"distance_m": 1.0}
                                     for start, _ in groups["open"]]}
                if stem.endswith("-sides"):
                    rays = groups["sides"]
                    hits = []
                    for start, end in rays[len(rays) // 2:]:
                        s, outside = coordinates(site, start)
                        _, inside = coordinates(site, end)
                        hit = {"point_ned_m": world_point(site, s, inside + math.copysign(3.0, outside - inside))}
                        hits.append(hit if 10.2 <= s <= 11.0 else None)
                    return {"sides": [None] * len(hits) + hits}
                field, rays = next(iter(groups.items()))
                hits = [None] * len(rays) if self.clear_links else [{"distance_m": 0.0}] * len(rays)
                return {field: hits}

        self.assertIsNone(search_city_passage(task, copy.deepcopy(site), AlleyProbe(False), 0))
        proof = search_city_passage(task, site, AlleyProbe(True), 0)
        self.assertEqual(site["selected_passage"], "right")
        self.assertGreaterEqual(len(proof["narrow_checks"]), 2)
        self.assertTrue(all(check[0] > 10.0 for check in proof["narrow_checks"]))
        metrics = evaluate(task, reference_frames(task))
        self.assertTrue(metrics["success"], metrics)

    def test_reversed_cargo_passage_keeps_the_scanner_and_followers_off_the_exit_obstruction(self):
        task = fixture(CASES[0])
        frames = reference_frames(task)
        post = (-0.882, -33.0)
        nearest = min(math.dist(agent["position_world_ned_m"][:2], post)
                      for frame in frames for agent in frame["agents"].values())
        self.assertGreater(nearest, 0.85)
        metrics = evaluate(task, frames)
        self.assertTrue(metrics["success"], metrics)

    def test_city_cross_street_has_one_ordinal(self):
        task = fixture(CASES[-1])
        site = task["site"]
        test = self

        class StreetProbe:
            def __init__(self, distinct):
                self.distinct = distinct

            def trace(self, groups, stem):
                spans = ((8, 22, -1), (8, 22, 1), (36, 48, 1)) if stem.endswith("-1") else (
                    (68, 80, 1), (92, 104, -1))
                hits = []
                for first, last in groups["open"]:
                    test.assertAlmostEqual(first[2], site["street_survey_z_ned_m"])
                    test.assertAlmostEqual(last[2], site["street_survey_z_ned_m"])
                    s, _ = coordinates(site, first)
                    _, lateral = coordinates(site, last)
                    open_street = any(lo <= round(s) <= hi and lateral * side > 0
                                      for lo, hi, side in (spans if self.distinct else spans[:2]))
                    hits.append(None if open_street else {"distance_m": 1.0})
                return {"open": hits}

        with self.assertRaisesRegex(ValueError, "distinct native streets"):
            search_city_turns(copy.deepcopy(site), StreetProbe(False), 0)
        search_city_turns(site, StreetProbe(True), 0)
        self.assertEqual([opening["center"] for opening in site["rows"][0]["openings"]], [[15, -8.5], [42, 8.5]])
        self.assertEqual([opening["center"] for opening in site["rows"][1]["openings"]], [[74, 8.5], [98, -8.5]])
        self.assertTrue(evaluate(task, reference_frames(task))["success"])
        self.assertAlmostEqual(NativePlan(task).pose("Drone1", 0.0)[0][2], site["origin_ned_m"][2])

        class AvenueProbe:
            def __init__(self, closes_every_lane):
                self.closes_every_lane = closes_every_lane

            def trace(self, groups, stem):
                results = {}
                for field, rays in groups.items():
                    hits = []
                    for first, last in rays:
                        along, right = coordinates(site, [(a + b) / 2.0 for a, b in zip(first, last, strict=True)])
                        if field == "floor":
                            hit = {"distance_m": 6.0}
                        elif field == "open" and 20.0 < along < 26.0 and (self.closes_every_lane or abs(right) < 2.0):
                            hit = {"distance_m": 0.0}
                        else:
                            hit = None
                        hits.append(hit)
                    results[field] = hits
                return results

        with self.assertRaisesRegex(ValueError, "No measured avenue"):
            connect_city_streets(task, copy.deepcopy(site), AvenueProbe(True), 0)
        connect_city_streets(task, site, AvenueProbe(False), 0)
        self.assertTrue(any(20.0 < along < 26.0 and abs(right) >= 2.0 for along, right in site["street_scout_route"]))
        self.assertTrue(evaluate(task, reference_frames(task))["success"])

    def test_collision_and_timing_fail(self):
        task = fixture(CASES[3])
        frames = reference_frames(task)
        frames[40]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, frames)["checks"]["collision_free"])
        self.assertFalse(evaluate(task, frames[:20] + frames[26:])["checks"]["synchronized_samples"])


if __name__ == "__main__":
    unittest.main()
