"""Measure existing UnrealZoo bypass landmarks with synchronized mask and depth readbacks."""
import io
from itertools import product
import math
import re

import cv2
import numpy as np


_SURVEY_HFOV_DEG = 70.0


def actors_near(client, pattern, center_ned_m, radius_m):
    rows = []
    names = str(client.request("vget /objects")).split()
    for name in names:
        if not re.search(pattern, name, re.IGNORECASE):
            continue
        x, y, z = map(float, str(client.request(f"vget /object/{name}/location")).split())
        if math.dist((x / 100.0, y / 100.0), center_ned_m) <= radius_m:
            rows.append((name, [x, y, z]))
    return rows


def actor_colors(client, names):
    colors = []
    for name in names:
        response = str(client.request(f"vget /object/{name}/color"))
        channels = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", response))
        if channels:
            color = [int(channels[k]) for k in "BGR"]
        else:
            red, green, blue, *_ = map(int, response.split())
            color = [blue, green, red]
        colors.append(color)
    return colors


def object_mask(client, camera, colors):
    raw = client.request(f"vget /camera/{camera}/object_mask png", timeout=30)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    mask = np.zeros(image.shape[:2], dtype=bool)
    for color in colors:
        mask |= np.all(image == color, axis=2)
    return mask


def measure_landmark(client, actors, step_wait, *, single_component=False):
    names = [name for name, _ in actors]
    points = np.array([point for _, point in actors])
    x, y, _ = points.mean(axis=0)
    z = points[:, 2].max() + 5500.0
    client.request(f"vset /camera/0/location {x} {y} {z}")
    client.request("vset /camera/0/rotation -90 0 0")
    client.request(f"vset /camera/0/fov {_SURVEY_HFOV_DEG}")
    step_wait(client, 2)
    colors = actor_colors(client, names)
    mask = object_mask(client, 0, colors)
    if single_component:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        within = [i for i in range(1, count)
                  if stats[i, cv2.CC_STAT_AREA] >= 100
                  and stats[i, cv2.CC_STAT_LEFT] > 4 and stats[i, cv2.CC_STAT_TOP] > 4
                  and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < mask.shape[1] - 4
                  and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < mask.shape[0] - 4]
        if not within:
            raise ValueError(f"Overhead survey finds no complete single piece for {names}")
        selected = max(within, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        component_fraction = int(stats[selected, cv2.CC_STAT_AREA]) / int(mask.sum())
        mask = labels == selected
    else:
        component_fraction = 1.0
    row, col = mask.nonzero()
    height, width = mask.shape
    if (len(row) < 100 or min(row.min(), col.min()) < 4
            or row.max() >= height - 4 or col.max() >= width - 4):
        raise ValueError(f"Overhead survey cannot isolate {names}")
    slab = np.load(io.BytesIO(client.request("vget /camera/0/depth npy", timeout=30))).squeeze()
    depth = slab[row, col]
    if not np.isfinite(depth).all() or not (depth > 0).all():
        raise ValueError(f"Missing depth inside {names}")
    focal = width / (2 * math.tan(math.radians(_SURVEY_HFOV_DEG) / 2))
    world_x = (x - (row + 0.5 - height / 2) * depth / focal) / 100.0
    world_y = (y + (col + 0.5 - width / 2) * depth / focal) / 100.0
    world_z = (depth - z) / 100.0
    pad = 0.25
    return {
        "actors": names,
        "colors_bgr": colors,
        "largest_component_fraction": component_fraction,
        "bounds_x_ned_m": [float(world_x.min()) - pad, float(world_x.max()) + pad],
        "bounds_y_ned_m": [float(world_y.min()) - pad, float(world_y.max()) + pad],
        "top_z_ned_m": float(world_z.min()),
        "visible_plan_area_m2": float((depth * depth).sum()) / (100.0 * focal) ** 2,
    }


def route_ground(client, points, step_wait):
    z_values = []
    client.request("vset /camera/0/rotation -90 0 0")
    client.request("vset /camera/0/fov 70")
    for x, y, flight_z in points:
        client.request(f"vset /camera/0/location {x * 100} {y * 100} {-flight_z * 100}")
        step_wait(client, 2)
        depth = np.load(io.BytesIO(client.request("vget /camera/0/depth npy", timeout=30))).squeeze()
        height, width = depth.shape
        patch = depth[height // 2 - 7:height // 2 + 8, width // 2 - 7:width // 2 + 8] / 100.0
        if not np.isfinite(patch).all() or float(patch.min()) < 2.5:
            raise ValueError(f"Terrain/obstacle inside the route at {[x, y, flight_z]}")
        z_values.append(flight_z + float(patch.min()))
    return z_values


def initial_visibility(client, cameras, colors):
    measurements = {}
    for name, camera in cameras.items():
        if name == "overview":
            continue
        mask = object_mask(client, camera, colors)
        height, width = mask.shape
        row, col = mask.nonzero()
        area = len(row) / mask.size
        if (area < 0.003 or min(row.min(), col.min()) < 0.04 * min(height, width)
                or row.max() > 0.96 * height or col.max() > 0.96 * width):
            bounds = [int(col.min()), int(row.min()), int(col.max()), int(row.max())] if len(row) else []
            raise ValueError(f"{name} initial landmark fails framing: area={area:.4f}, "
                             f"bounds={bounds}, image={width}x{height}")
        measurements[name] = {
            "mask_area_fraction": area,
            "mask_bounds_xyxy_px": [int(col.min()), int(row.min()), int(col.max()), int(row.max())],
        }
    return measurements


def choose_clearance_route(client, spec, candidates, step_wait, log_path, build_task):
    """Pick a route whose sampled surface gives every craft the declared AGL margin."""
    from copy import deepcopy
    from itertools import pairwise
    import json

    c = spec["criteria"]
    route_measurements = {}
    client.request("vset /camera/0/rotation -90 0 0")
    client.request("vset /camera/0/fov 70")
    for index, candidate in enumerate(candidates):
        task = build_task(spec=deepcopy(spec))
        task["site"].update(candidate)
        task = build_task(spec=task)
        waypoints = list(task["milestones"].values())
        rows = []
        ground_bounds = []
        for name in task["agents"]:
            points = [w[name]["world_ned_m"] for w in waypoints]
            for p, q in pairwise(points):
                steps = max(1, math.ceil(math.dist(p, q) / 3.0))
                for i in range(steps + 1):
                    x, y, flight_z = [a + i / steps * (b - a) for a, b in zip(p, q)]
                    key = (round(x, 2), round(y, 2))
                    if key in route_measurements:
                        sample = route_measurements[key]
                    else:
                        camera_z = flight_z - 14.0
                        client.request(f"vset /camera/0/location {x * 100} {y * 100} {-camera_z * 100}")
                        step_wait(client, 2)
                        raw = client.request("vget /camera/0/depth npy", timeout=30)
                        depth = np.load(io.BytesIO(raw)).squeeze()
                        height, width = depth.shape
                        patch = depth[height // 2 - 2:height // 2 + 3, width // 2 - 2:width // 2 + 3]
                        valid = patch[np.isfinite(patch) & (patch >= 1.0) & (patch <= 10_000.0)]
                        sample = {
                            "xy_ned_m": list(key),
                            "camera_ned_m": [x, y, camera_z],
                            "depth_center_cm": float(depth[height // 2, width // 2]) if np.isfinite(depth[height // 2, width // 2]) else None,
                            "valid_pixels": int(valid.size),
                            "surface_bounds_ned_m": [camera_z + float(valid.min()) / 100.0,
                                                     camera_z + float(valid.max()) / 100.0] if valid.size == patch.size else None,
                        }
                        route_measurements[key] = sample
                    rows.append(sample)
        log_path.write_text(json.dumps({"candidate": index, "samples": list(route_measurements.values())}, indent=2), encoding="utf-8")
        if any(row["surface_bounds_ned_m"] is None for row in rows):
            continue
        ground_bounds = [row["surface_bounds_ned_m"] for row in rows]
        ground_min = min(row[0] for row in ground_bounds)
        ground_max = max(row[1] for row in ground_bounds)
        margin = 0.4
        lowest_z = ground_max - c["max_agl_m"] + margin
        highest_z = ground_min - c["min_agl_m"] - margin
        if lowest_z > highest_z:
            continue
        prior_z = spec["parameters"]["flight_z_ned_m"]
        flight_z = min(highest_z, max(lowest_z, prior_z))
        # Preserve the surveyed site floor in scoring and check its AGL separately.
        site_ground = task["site"]["ground_z_ned_m"]
        if not c["min_agl_m"] <= site_ground - flight_z <= c["max_agl_m"]:
            continue
        for phase in ("start_center_ned_m", "approach_center_ned_m", "abreast_center_ned_m",
                      "goal_center_ned_m"):
            task["site"][phase][2] = flight_z
        clear_key = "clear_landmark_center_ned_m" if "clear_landmark_center_ned_m" in task["site"] else "clear_pier_center_ned_m"
        task["site"][clear_key][2] = flight_z
        task["parameters"].update(flight_z_ned_m=flight_z, nominal_agl_m=site_ground - flight_z)
        task["overview_camera"]["look_ned_m"][2] = flight_z + 1.0
        report = {"candidate": index, "flight_z_ned_m": flight_z, "bounds_ground_ned_m": [ground_min, ground_max],
                  "samples": rows}
        return build_task(spec=task), report
    raise ValueError(f"No route meets the surveyed AGL range. Raw depth evidence: {log_path}")


def projected_landmark(client, camera, landmark, width, height):
    loc = np.array(list(map(float, str(client.request(f"vget /camera/{camera}/location")).split()))) / 100.0
    pitch, yaw, roll = np.radians(list(map(float, str(client.request(f"vget /camera/{camera}/rotation")).split())))
    fov = math.radians(float(client.request(f"vget /camera/{camera}/fov")))
    forward = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up = np.cross(forward, right)
    right, up = right * math.cos(roll) - up * math.sin(roll), up * math.cos(roll) + right * math.sin(roll)
    focal = width / (2 * math.tan(fov / 2.0))
    world = np.array([[x, y, -z] for x, y, z in product(
        landmark["bounds_x_ned_m"], landmark["bounds_y_ned_m"], landmark["bounds_z_ned_m"])])
    ray = world - loc
    axial = ray @ forward
    if (axial <= 0.0).any():
        raise ValueError(f"Surveyed landmark falls behind camera {camera}")
    pixels = np.column_stack((width / 2.0 + focal * (ray @ right) / axial,
                              height / 2.0 - focal * (ray @ up) / axial))
    box = [float(pixels[:, 0].min()), float(pixels[:, 1].min()),
           float(pixels[:, 0].max()), float(pixels[:, 1].max())]
    return box


def visible_native_floe(client, cameras, colors, landmark, directory):
    measurements = {}
    for name, camera in cameras.items():
        if name == "overview":
            continue
        mask = object_mask(client, camera, colors)
        height, width = mask.shape
        box = projected_landmark(client, camera, landmark, width, height)
        x0, y0, x1, y1 = box
        count, labels, stats, center = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        inside = [i for i in range(1, count) if x0 <= center[i, 0] <= x1 and y0 <= center[i, 1] <= y1]
        if not inside:
            cv2.imwrite(str(directory / f"initial_mask_{name}.png"), mask.astype(np.uint8) * 255)
            raise ValueError(f"{name} cannot see the surveyed native floe at projected bounds {box}")
        chosen = max(inside, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        x, y, w, h, pixels = map(int, stats[chosen])
        cv2.imwrite(str(directory / f"initial_mask_{name}.png"), (labels == chosen).astype(np.uint8) * 255)
        area = pixels / mask.size
        if (area < 0.003 or min(x, y) < 0.04 * min(width, height)
                or x + w > width * 0.96 or y + h > height * 0.96):
            raise ValueError(f"{name} surveyed floe is cropped or too small: projected={box}, component={[x,y,w,h]}, area={area:.4f}")
        measurements[name] = {"projected_ned_landmark_xyxy_px": box,
                              "connected_mask_bounds_xyxy_px": [x, y, x+w, y+h], "mask_area_fraction": area}
    return measurements


def visible_native_farmhouse(client, cameras, images, landmark):
    measurements = {}
    for name, camera in cameras.items():
        if name == "overview":
            continue
        image = images[name]
        height, width = image.shape[:2]
        margin = 0.025 * min(height, width)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        red = ((hue < 15) | (hue > 168)) & (sat > 66) & (val > 33)
        connected = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(connected)
        roofs = [row for row in stats[1:count] if row[cv2.CC_STAT_AREA] >= 0.004 * width * height]
        roofs = [row for row in roofs if row[cv2.CC_STAT_WIDTH] >= 0.09 * width and row[cv2.CC_STAT_HEIGHT] >= 0.035 * height
                 and row[cv2.CC_STAT_WIDTH] >= 2.1 * row[cv2.CC_STAT_HEIGHT]]
        warm_wall = (hue < 42) & (sat < 102) & (val > 140)
        houses = []
        for roof in roofs:
            x, y, w, h, pixels = map(int, roof)
            if not (margin <= x and x + w <= width - margin and margin <= y and y + h <= height - margin):
                continue
            fx0, fx1 = max(0, x - w // 6), min(width, x + w + w // 2)
            fy0, fy1 = y + h // 2, min(height, y + h + w)
            rows, cols = warm_wall[fy0:fy1, fx0:fx1].nonzero()
            if len(rows) < 0.45 * pixels or np.percentile(rows, 90) < h:
                continue
            wall_x0, wall_x1 = np.percentile(cols + fx0, [2, 98])
            wall_y1 = float(np.percentile(rows + fy0, 98))
            if margin <= wall_x0 and wall_x1 <= width - margin and wall_y1 <= height - margin:
                houses.append({"roof_bounds_xyxy_px": [x, y, x + w, y + h], "visible_red_roof_pixels": pixels,
                               "visible_facade_pixels": len(rows),
                               "facade_bounds_xyxy_px": [float(wall_x0), fy0, float(wall_x1), wall_y1]})
        if len(houses) != 1:
            raise ValueError(f"{name} must see one complete red-roof farmhouse, found {len(houses)} complete and {len(roofs)} roof candidates")
        try:
            raw_projection = projected_landmark(client, camera, landmark, width, height)
        except ValueError as error:
            raw_projection = str(error)
        measurements[name] = {"native_actor_name": landmark["actor_name"], "raw_reported_pose_projection": raw_projection,
                              **houses[0]}
    return measurements


def aim_initial_pitch(task):
    """Center the measured landmark vertically from the entire starting formation."""
    from itertools import product

    site = task["site"]
    landmark = site["landmark"]
    heading = math.radians(site["heading_deg"])
    forward = math.cos(heading), math.sin(heading)
    corners = list(product(landmark["bounds_x_ned_m"], landmark["bounds_y_ned_m"], landmark["bounds_z_ned_m"]))
    bearings = []
    for agent in task["agents"].values():
        x, y, z = agent["start"]["world_ned_m"]
        for tx, ty, tz in corners:
            along = (tx - x) * forward[0] + (ty - y) * forward[1]
            if along <= 0.0:
                raise ValueError("Starting formation overlaps the landmark's measured approach span")
            bearings.append(math.degrees(math.atan2(tz - z, along)))
    return -(min(bearings) + max(bearings)) / 2.0
