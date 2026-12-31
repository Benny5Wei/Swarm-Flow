"""Transform the local bridge-passage task to City Sample world coordinates."""
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l2_7_dropout_takeover.variants.s3_industrial_plant.controller import reference_pose
from cofly_l2_7_dropout_takeover.variants.s3_industrial_plant.evaluator import evaluate as evaluate_passage


class BridgeBinding:
    def __init__(self, task):
        self.task = task
        config = task["city_binding"]
        self.angle = config["heading_deg"] - 90.0
        th = math.radians(self.angle)
        self.rotation = np.array([[math.cos(th), -math.sin(th), 0.0],
                                  [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
        self.offset = np.asarray(config["gate_center_world_ned_m"]) - self.rotation @ config["gate_center_local_ned_m"]

    def world(self, local):
        return self.rotation @ local + self.offset

    def local(self, world):
        return self.rotation.T @ (np.asarray(world) - self.offset)

    def pose(self, name, t):
        pos, yaw = reference_pose(self.task, name, t)
        return self.world(pos), yaw + self.angle

    def local_quaternion(self, q):
        x, y, z, w = q
        half = math.radians(-self.angle / 2.0)
        c, s = math.cos(half), math.sin(half)
        return [c*x - s*y, c*y + s*x, c*z + s*w, c*w - s*z]

    def local_agent(self, state, allowed_ground_actor=None):
        row = dict(state)
        pos = self.local(state["position_world_ned_m"])
        row["position_world_ned_m"] = pos.tolist()
        row["velocity_world_ned_mps"] = (self.rotation.T @ state["velocity_world_ned_mps"]).tolist()
        row["quaternion_xyzw"] = self.local_quaternion(state["quaternion_xyzw"])
        camera = state.get("camera")
        if camera is not None:
            cp = self.local(camera["position_world_ned_m"])
            row["camera"] = dict(camera, position_world_ned_m=cp.tolist(), quaternion_xyzw=self.local_quaternion(camera["quaternion_xyzw"]))
        if (allowed_ground_actor and row["collision"] and row["collision_object"] in allowed_ground_actor
                and pos[2] >= self.task["site"]["ground_z_ned_m"] - 0.55 and self.is_landing_contact(row)):
            row["collision"] = False
        return row

    def is_landing_contact(self, row):
        landing = self.task["city_binding"].get("verified_geometry", {}).get("failure_landing")
        if landing is None:
            return True
        hit = row.get("ground_contact_readback")
        if hit is None:
            return False
        point = hit["world_point_ned_m"]
        floor_min, floor_max = landing["floor_z_range_ned_m"]
        return (math.dist(point[:2], landing["center_world_xy_m"]) <= landing["radius_m"]
                and floor_min - 0.15 <= point[2] <= floor_max + 0.15 and hit["normal_ned"][2] <= -0.80)

    def evaluate(self, payload):
        ground = payload["failure_ground_actor"]
        drop = self.task["dropout"]["nominal_agent"]
        frames = [
            dict(frame, agents={name: self.local_agent(state, ground if name == drop and state.get("camera_lost") else None)
                                for name, state in frame["agents"].items()})
            for frame in payload["frames"]
        ]
        result = evaluate_passage(self.task, frames)
        result["task_id"] = self.task["task_id"]
        return result


def load_task(path=HERE / "task_spec.json"):
    return json.loads(Path(path).read_text())
