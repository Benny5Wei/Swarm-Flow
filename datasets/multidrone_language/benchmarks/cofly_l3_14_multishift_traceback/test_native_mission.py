import copy
from pathlib import Path
import unittest

import cv2
import numpy as np

from cofly_l3_14_multishift_traceback.native_mission import (
    STEP, evaluate, load_task_spec, orbit_route, pitch_yaw, quat, swap_route,
)
from cofly_l2_7_dropout_takeover.motor_loss import fall_position
from cofly_l3_14_multishift_traceback.native_census import census_route, fan_tokens, recall_target


ROOT = Path(__file__).resolve().parent.parent
FOLDERS = {
    "orbit": ("cofly_l3_3_dropout_resume_verify/variants/s2_forest",
              "cofly_l3_3_dropout_resume_verify/variants/s3_industrial_plant"),
    "swap": ("cofly_l3_8_swap_dropout_takeover",
             "cofly_l3_8_swap_dropout_takeover/variants/s2_arctic",
             "cofly_l3_8_swap_dropout_takeover/variants/s3_coast"),
    "census": ("cofly_l3_10_cross_memory_verify",
               "cofly_l3_10_cross_memory_verify/variants/s2_pyramid",
               "cofly_l3_11_interrupt_ledger_recovery/variants/s2_industrial_plant",
               "cofly_l3_11_interrupt_ledger_recovery/variants/s3_snow_village",
               "cofly_l3_14_multishift_traceback",
               "cofly_l3_14_multishift_traceback/variants/s3_fishing_village"),
}


def synthetic_frames(route):
    frames = []
    fault_index, failed = getattr(route, "fault", (None,None))
    for i,(goals,looks,_) in enumerate(route.steps):
        agents = {}
        stamp = 1_000_000_000+i*100_000_000
        for n,pos in goals.items():
            inactive = n == failed and i >= fault_index
            if inactive:
                origin = route.steps[fault_index][0][n]
                pos = fall_position(origin,(i-fault_index)*STEP,origin[2]+12)
            previous = frames[-1]["agents"][n]["position_world_ned_m"] if frames else pos
            velocity = [(p-q)/STEP for p,q in zip(pos,previous)]
            row = {"position_world_ned_m":pos,"velocity_world_ned_mps":velocity}
            if inactive:
                row["camera_lost"] = True
            else:
                row["camera"] = {"position_world_ned_m":pos,"quaternion_xyzw":quat(*pitch_yaw(pos,looks[n])),
                                 "hfov_deg":92,"size_px":[1280,720],"simulation_timestamp_ns":stamp}
            agents[n] = row
        frame = {"frame":i,"t_s":i*STEP,"simulation_timestamp_ns":stamp,"agents":agents}
        if i == fault_index:
            frame["events"] = [{"frame":i,"agent":failed,"event_type":"logical_node_dropout","mechanism":"simulator_power_loss"}]
        frames.append(frame)
    return frames


def fixture(task):
    mission = task["mission"]
    mode = mission["mode"]
    if mode in {"orbit","swap"}:
        route = (orbit_route if mode == "orbit" else swap_route)(task)
        return synthetic_frames(route)
    counts = [2,3,4] if len(mission["stations"])==3 else [1,1,1,1]
    truth = [list(map(str,range(n))) for n in counts]
    mission["surveyed_counts"] = truth
    answer = recall_target(counts,mission["query"]) if "query" in mission else None
    route = census_route(task,answer)
    frames = synthetic_frames(route)
    for i,name,site in route.visits:
        frames[i]["observations"] = [{"station":site,"agent":name,"tokens":truth[site]}]
    if mode == "recovery":
        frames[route.visits[-1][0]]["reported_total"] = sum(counts)
    else:
        frames[route.recall]["recall_order"] = mission["recall_prompt_zh"]
    return frames


def check_case(case, path):
    task = load_task_spec(path)
    frames = fixture(task)
    metrics = evaluate(task,frames)
    case.assertTrue(metrics["success"],metrics)
    frames[-1]["agents"][task["names"][0]]["collision"] = True
    case.assertFalse(evaluate(task,frames)["success"])


class NativeMissionTests(unittest.TestCase):
    def test_fan_counter_requires_complete_visual_rims(self):
        color = (32, 74, 135)
        mask = np.zeros((240, 420, 3), dtype=np.uint8)
        mask[45:205, 48:365] = color
        image = np.full_like(mask, 72)
        colors = {"cooler": color}
        cv2.rectangle(image, (50, 50), (360, 200), (130, 130, 130), 3)
        cv2.ellipse(image, (286, 129), (54, 35), -28, 0, 145, (205, 205, 205), 4, cv2.LINE_AA)
        self.assertEqual(fan_tokens(colors, image, mask), [])

        cv2.ellipse(image, (128, 115), (52, 35), 32, 0, 360, (205, 205, 205), 4, cv2.LINE_AA)
        cv2.ellipse(image, (128, 115), (46, 30), 32, 0, 360, (162, 162, 162), 2, cv2.LINE_AA)
        self.assertEqual(fan_tokens(colors, image, mask), ["cooler:1"])
        cv2.ellipse(image, (286, 129), (54, 35), -28, 0, 360, (205, 205, 205), 4, cv2.LINE_AA)
        self.assertEqual(fan_tokens(colors, image, mask), ["cooler:1", "cooler:2"])

        mask[:, 48:135] = (0, 0, 0)
        self.assertEqual(fan_tokens(colors, image, mask), ["cooler:1"])
        self.assertEqual(fan_tokens({"other": (1, 2, 3)}, image, mask), [])

    def test_reference_geometry(self):
        for folders in FOLDERS.values():
            for path in folders:
                with self.subTest(path=path):
                    check_case(self,ROOT/path/"task_spec.json")

    def test_evaluator_rejects_continued_fpv_and_missing_close_view(self):
        task = load_task_spec(ROOT/FOLDERS["orbit"][1]/"task_spec.json")
        route = orbit_route(task)
        frames = synthetic_frames(route)
        fault_index, failed = route.fault
        broken = copy.deepcopy(frames)
        broken[fault_index]["agents"][failed]["camera"] = frames[fault_index-1]["agents"][failed]["camera"]
        self.assertFalse(evaluate(task,broken)["checks"]["power_loss"])
        for f in frames[-40:]:
            f["agents"]["Drone4"].pop("camera")
        self.assertFalse(evaluate(task,frames)["checks"]["close_same_feature_after_clear"])

    def test_evaluator_requires_second_group_camera_and_safety(self):
        task = load_task_spec(ROOT/FOLDERS["swap"][1]/"task_spec.json")
        route = swap_route(task)
        frames = synthetic_frames(route)
        fault_index,_ = route.fault
        for f in frames[fault_index+1:]:
            f["agents"]["Drone3"].pop("camera")
        frames[-1]["agents"]["Drone1"]["collision"] = True
        result = evaluate(task,frames)["checks"]
        self.assertFalse(result["visible_two_rounds_1"])
        self.assertFalse(result["collision_separation_and_samples"])

    def test_census_requires_unique_answer_fresh_command_and_correct_report(self):
        self.assertIsNone(recall_target([3,3,4],"three"))
        self.assertIsNone(recall_target([1,2,1],"least"))
        task = load_task_spec(ROOT/FOLDERS["census"][0]/"task_spec.json")
        frames = fixture(task)
        command = next(f for f in frames if "recall_order" in f)
        frames[0]["recall_order"] = command.pop("recall_order")
        self.assertFalse(evaluate(task,frames)["checks"]["answer_unique_and_prior_scene_hidden"])
        task = load_task_spec(ROOT/FOLDERS["census"][2]/"task_spec.json")
        frames = fixture(task)
        report = next(f for f in frames if "reported_total" in f)
        report["reported_total"] -= 1
        self.assertFalse(evaluate(task,frames)["checks"]["correct_census_total"])


if __name__ == "__main__":
    unittest.main()
