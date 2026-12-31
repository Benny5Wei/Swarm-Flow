"""Positive and adversarial negative unit tests for CoFly-S L2-3 segmented cooperative orbit."""
import copy
import math
import unittest

from controller import HZ, MAX_SPEED_MPS, STEP, TOTAL_MOTION_S, overview_camera_spec, reference_pose
from evaluator import (
    NAMES,
    build_task_manifest,
    evaluate,
    inward_yaw_deg,
    load_spec,
    projection,
    ring_point_ned,
    wrap_deg,
    yaw_quat,
)


def make_frame(task, index, stamp, poses, *, speed=0.0, collision=False):
    agents = {}
    pitch = task["camera_mount"]["pitch_deg"]
    hfov = task["camera_mount"]["hfov_deg"]
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, pitch),
                "hfov_deg": hfov,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    steps = int((TOTAL_MOTION_S + 0.2) * HZ) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0 or t >= TOTAL_MOTION_S - 1.5:
            spd = 0.0
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            spd = max(math.dist(poses[n][0], nxt[n]) / STEP for n in NAMES)
        frames.append(make_frame(task, i, zero + i * step_ns, poses, speed=spd))
    return frames


def compact_segmented_fixture(*, sweep_deg=128.0, direction_sign=1.0, sector_overrides=None, hold_frames=12):
    """Fast 10 Hz fixture covering staging -> start sectors -> segmented sweep -> terminal hold."""
    task = build_task_manifest(load_spec())
    t2d = task["target"]["target_2d_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    z_ned = task["parameters"]["orbit_z_ned_m"]
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz

    frames = []
    poses0 = {
        n: (task["milestones"]["initial_staging"][n]["world_ned_m"],
            task["milestones"]["initial_staging"][n]["yaw_deg"])
        for n in NAMES
    }
    frames.append(make_frame(task, 0, zero, poses0, speed=0.0))

    starts = {n: task["sectors"][n]["start_az_deg"] for n in NAMES}
    if sector_overrides:
        starts.update(sector_overrides)

    # Deploy to start sectors
    for idx, frac in enumerate((0.4, 0.8, 1.0), start=1):
        poses = {}
        for n in NAMES:
            r0, az0 = task["sectors"][n]["staging_polar"]
            r = r0 + min(1.0, frac / 0.5) * (r_orb - r0)
            az = wrap_deg(az0 + frac * (starts[n] - az0))
            p = ring_point_ned(t2d, r, az, z_ned)
            poses[n] = (p, inward_yaw_deg(t2d, p[:2]))
        frames.append(make_frame(task, idx, zero + idx * step_ns, poses, speed=1.2 if frac < 1.0 else 0.0))

    # Stabilize at start sectors (>= 0.6s -> 8 frames at 10 Hz)
    for _ in range(8):
        poses = {}
        for n in NAMES:
            p = ring_point_ned(t2d, r_orb, starts[n], z_ned)
            poses[n] = (p, inward_yaw_deg(t2d, p[:2]))
        frames.append(make_frame(task, len(frames), zero + len(frames) * step_ns, poses, speed=0.0))

    # Sweep arcs
    n_steps = 16
    for k in range(1, n_steps + 1):
        ang = sweep_deg * k / n_steps
        poses = {}
        for n in NAMES:
            az = starts[n] + direction_sign * ang
            p = ring_point_ned(t2d, r_orb, az, z_ned)
            poses[n] = (p, inward_yaw_deg(t2d, p[:2]))
        frames.append(make_frame(task, len(frames), zero + len(frames) * step_ns, poses, speed=1.0))

    # Hold at endpoints
    for _ in range(hold_frames):
        poses = {}
        for n in NAMES:
            az = starts[n] + direction_sign * sweep_deg
            p = ring_point_ned(t2d, r_orb, az, z_ned)
            poses[n] = (p, inward_yaw_deg(t2d, p[:2]))
        frames.append(make_frame(task, len(frames), zero + len(frames) * step_ns, poses, speed=0.0))

    return task, frames


class L23SegmentedOrbitTests(unittest.TestCase):
    def test_nominal_segmented_orbit_passes(self):
        task, frames = compact_segmented_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], task["phase_order"])
        self.assertAlmostEqual(res["covered_union_deg"], 360.0, places=3)
        self.assertLessEqual(res["uncovered_gap_deg"], 1e-4)
        self.assertGreaterEqual(res["min_arc_deg"], 127.9)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.5)

    def test_reference_trajectory_continuity_separation_and_overview(self):
        task = build_task_manifest(load_spec())
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["min_separation_m"], 3.0)
        self.assertAlmostEqual(res["covered_union_deg"], 360.0, places=2)
        self.assertEqual(res["uncovered_intervals_deg"], [])

        for i in range(len(frames) - 1):
            for n in NAMES:
                v = math.dist(
                    frames[i]["agents"][n]["position_world_ned_m"],
                    frames[i + 1]["agents"][n]["position_world_ned_m"],
                ) / STEP
                self.assertLess(v, MAX_SPEED_MPS)

        cam = overview_camera_spec(task)
        for f in frames:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    1280.0 / 720.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview at t={f['t_s']}")

    def test_angular_coverage_gap_fails(self):
        # Sweeping 108 deg each leaves three 12-deg uncovered gaps (total 324/360 deg).
        task, frames = compact_segmented_fixture(sweep_deg=108.0)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["full_360_coverage"])
        self.assertFalse(res["checks"]["assigned_arcs_completed"])
        self.assertGreater(res["uncovered_gap_deg"], 30.0)

    def test_wrong_start_sector_fails(self):
        # Swap Drone1 (0 deg) and Drone2 (120 deg) start azimuths.
        task, frames = compact_segmented_fixture(sector_overrides={"Drone1": 120.0, "Drone2": 0.0})
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["distinct_start_sectors"])

    def test_duplicate_start_sector_fails(self):
        # Drone2 starts at Drone1's 0 deg sector, leaving [120, 240] uncovered.
        task, frames = compact_segmented_fixture(sector_overrides={"Drone2": 0.0})
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["distinct_start_sectors"])

    def test_wrong_orbit_direction_fails(self):
        task, frames = compact_segmented_fixture(direction_sign=-1.0)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["assigned_arcs_completed"])
        self.assertFalse(res["checks"]["orbit_direction_monotonic"])

    def test_radial_drift_fails(self):
        task, frames = compact_segmented_fixture()
        t2d = task["target"]["target_2d_ned_m"]
        z_ned = task["parameters"]["orbit_z_ned_m"]
        # Push Drone1 outward by +1.5 m mid-sweep -> violates <= 0.60 m radial limit and creates coverage gap
        for f in frames[15:23]:
            az = wrap_deg(math.degrees(math.atan2(
                f["agents"]["Drone1"]["position_world_ned_m"][1] - t2d[1],
                f["agents"]["Drone1"]["position_world_ned_m"][0] - t2d[0],
            )))
            f["agents"]["Drone1"]["position_world_ned_m"] = ring_point_ned(t2d, 9.5, az, z_ned)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbit_radius_maintained"])
        self.assertFalse(res["checks"]["full_360_coverage"])

    def test_collision_fails(self):
        task, frames = compact_segmented_fixture()
        frames[18]["agents"]["Drone2"]["collision"] = True
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["airborne_collision_free"])
        self.assertIn("Drone2", res["collisions"])

    def test_spacing_breach_fails(self):
        task, frames = compact_segmented_fixture()
        # Move Drone2 within 1.0 m of Drone1 during sweep
        p1 = copy.deepcopy(frames[18]["agents"]["Drone1"]["position_world_ned_m"])
        frames[18]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.0, p1[1], p1[2]]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["separation_and_downwash"])
        self.assertLess(res["min_separation_m"], 2.5)

    def test_insufficient_terminal_hold_fails(self):
        task, frames = compact_segmented_fixture(hold_frames=4)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["joint_terminal_hold"])


if __name__ == "__main__":
    unittest.main()
