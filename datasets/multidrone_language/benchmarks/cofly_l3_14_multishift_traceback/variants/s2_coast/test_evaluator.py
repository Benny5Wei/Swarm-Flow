"""Unit tests for CoFly-S L3-14 (S2 Coast) evaluator and relay alarm tracker."""
import copy
import unittest

from controller import HZ, STEP, TOTAL_MOTION_S, ProgressAlarmTracker, build_scene_props_metadata, desired_state_ned
from evaluator import NAMES, configure_task, euler_zyx_to_quat, evaluate, frame_metrics, load_task_spec


def _make_frame(task, index, stamp_ns, pos_map, yaw_map, prev_pos=None):
    pitch_deg = float(task["camera_mount"]["pitch_deg"])
    hfov_deg = float(task["camera_mount"]["hfov_deg"])
    size_px = list(task["camera_mount"]["size_px"])
    agents = {}
    for n in NAMES:
        pos = list(pos_map[n])
        yaw = float(yaw_map[n])
        vel = [0.0, 0.0, 0.0] if prev_pos is None else [(pos[k] - prev_pos[n][k]) / STEP for k in range(3)]
        agents[n] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": vel,
            "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw),
            "yaw_deg": yaw,
            "collision": False,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw),
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "pitch_deg": pitch_deg,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


def _sim_episode(*, alarm_order=None, remap_drones=None):
    base = load_task_spec()
    task = configure_task(base, alarm_order=alarm_order) if alarm_order else base
    c = task["criteria"]
    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    phase_state = {}
    alarm_tracker = ProgressAlarmTracker(task)
    prev_pos = None
    station_order = task["station_order"]
    settled = {}
    cur_hold_s = None
    overlap_s = None
    best_overlap_s = 0.0
    ret_hold_s = None

    for idx in range(int((TOTAL_MOTION_S + 15.0) * HZ)):
        t_s = idx * STEP
        stamp = zero + idx * step_ns
        pos_map, yaw_map, _ = desired_state_ned(task, t_s, phase_state)
        if remap_drones:
            pos_map = {dst: pos_map[src] for src, dst in remap_drones.items()}
            yaw_map = {dst: yaw_map[src] for src, dst in remap_drones.items()}
        frame = _make_frame(task, idx, stamp, pos_map, yaw_map, prev_pos)
        prev_pos = {n: list(pos_map[n]) for n in NAMES}

        fm = frame_metrics(task, frame["agents"])
        alarm_tracker.step(t_s, fm, len(settled) >= 1)
        if alarm_tracker.all_extinguished and phase_state.get("all_alarms_off_t") is None:
            phase_state["all_alarms_off_t"] = alarm_tracker.last_off_s

        n_s = len(settled)
        pair_a, pair_b = (("Drone3", "Drone4"), ("Drone1", "Drone2")) if remap_drones else (("Drone1", "Drone2"), ("Drone3", "Drone4"))
        fm_p = frame_metrics(task, frame["agents"], pair_a=pair_a, pair_b=pair_b)
        if n_s < len(station_order):
            st = station_order[n_s]
            if n_s > 0:
                p_st = station_order[n_s - 1]
                p_tag = "Pair1" if (n_s - 1) % 2 == 0 else "Pair2"
                c_tag = "Pair2" if p_tag == "Pair1" else "Pair1"
                if fm_p["pair_stations"][p_tag][p_st]["steady"] and fm_p["pair_stations"][c_tag][st]["steady"]:
                    overlap_s = t_s if overlap_s is None else overlap_s
                    best_overlap_s = max(best_overlap_s, t_s - overlap_s)
                else:
                    overlap_s = None
            else:
                c_tag = "Pair1"
            if fm_p["pair_stations"][c_tag][st]["steady"]:
                cur_hold_s = t_s if cur_hold_s is None else cur_hold_s
                if (t_s - cur_hold_s) >= c["station_hold_s"] and (n_s == 0 or best_overlap_s >= c["min_handover_overlap_s"]):
                    settled[st] = t_s
                    phase_state[f"{st.lower()}_t"] = t_s
                    cur_hold_s = None
                    overlap_s = None
                    best_overlap_s = 0.0
            else:
                cur_hold_s = None
        else:
            if fm_p["pair_return_verify"]["Pair2"]["steady"]:
                ret_hold_s = t_s if ret_hold_s is None else ret_hold_s
                if (t_s - ret_hold_s) >= c["return_hold_s"] + 0.4:
                    frames.append(frame)
                    break
            else:
                ret_hold_s = None

        frames.append(frame)
    return task, {"scene_props": build_scene_props_metadata(task), "beacon_flashes": alarm_tracker.completed, "frames": frames}


class L314CoastTest(unittest.TestCase):
    def test_nominal_and_role_swapped_and_alternate_alarm_pass(self):
        for alarm_order in (None, ["T1", "T3", "T2"], ["T3", "T2", "T1"]):
            task, traj = _sim_episode(alarm_order=alarm_order)
            res = evaluate(task, traj)
            self.assertTrue(res["success"], msg=res)
            self.assertEqual(res["milestones_reached"], task["milestone_order"])

        task_sw, traj_sw = _sim_episode(remap_drones={"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone1", "Drone4": "Drone2"})
        res_sw = evaluate(task_sw, traj_sw)
        self.assertTrue(res_sw["success"], msg=res_sw)

    def test_wrong_flash_order_fails(self):
        task, traj = _sim_episode()
        traj["beacon_flashes"][0]["station"], traj["beacon_flashes"][2]["station"] = (
            traj["beacon_flashes"][2]["station"],
            traj["beacon_flashes"][0]["station"],
        )
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["progress_triggered_red_beacons_valid"])

    def test_low_contrast_tower_fails(self):
        task, traj = _sim_episode()
        bad = copy.deepcopy(traj)
        bad["scene_props"]["towers"]["T2"]["tower_rgb"] = [210, 210, 210]
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["high_contrast_3d_towers"])


if __name__ == "__main__":
    unittest.main()
