"""Associate UnrealCV mask pixels with the existing objects used for dynamic join."""
import math
import re

import cv2
import numpy as np


def register(api, spec):
    client = api.client
    assets = {actor for target in spec["targets"].values() for actor in target["native_actors"]}
    existing = set(str(client.request("vget /objects", timeout=45)).split())
    if missing := assets - existing:
        raise RuntimeError(f"Missing native orbit landmarks: {sorted(missing)}")
    colors, poses = {}, {}
    for actor in sorted(assets):
        raw = str(client.request(f"vget /object/{actor}/color"))
        rgba = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", raw))
        colors[actor] = [int(rgba[k]) for k in "BGR"] if rgba else [int(v) for v in raw.split()[:3]][::-1]
        x, y, z = map(float, str(client.request(f"vget /object/{actor}/location")).split())
        poses[actor] = [x / 100.0, y / 100.0, -z / 100.0]
    if len(set(map(tuple, colors.values()))) != len(colors):
        raise RuntimeError("Native orbit landmarks have conflicting instance mask colors")
    for tid, target in spec["targets"].items():
        if not any(math.dist(poses[actor][:2], target["center_2d_ned_m"]) <= 6.0 for actor in target["native_actors"]):
            raise RuntimeError(f"Measured pose does not match surveyed orbit target {tid}")
    return colors, poses


def visible(api, camera, targets, colors, position, first):
    nearby = targets if first else {
        tid: target for tid, target in targets.items()
        if math.dist(position[:2], target["center_2d_ned_m"]) <= target["occupancy_zone_radius_m"] + 3.0
    }
    if not nearby:
        return []
    raw = api.client.request(f"vget /camera/{camera}/object_mask png", timeout=35)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("UnrealCV did not return the requested synchronized object mask")
    observed = []
    for tid, target in nearby.items():
        matches = np.logical_or.reduce([np.all(image == colors[actor], axis=2) for actor in target["native_actors"]])
        ys, xs = np.where(matches)
        if len(xs) >= 90 and (not first or (2 <= xs.min() <= xs.max() < image.shape[1] - 2
                                          and 2 <= ys.min() <= ys.max() < image.shape[0] - 2)):
            observed.append(tid)
    return observed
