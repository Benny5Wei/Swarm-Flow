"""Surveyed City Sample bridge pier and travel-relative route geometry."""
import math

ORIGIN_UE_CM = [-72172.265625, -38796.578125, 599.999755859375]
MAP_ASSET = "/Game/Map/Big_City_LVL"
GROUND_Z_NED_M = 5.35
FLIGHT_Z_NED_M = 1.55
HEADING_DEG = 16.0
PIER_CENTER_NED_M = [566.391, 273.513]
PIER_RADIUS_M = 1.2
PIER_HEIGHT_M = 5.749
PIER_ACTOR = "FastGeoSurrogateActor0"


def pier_coordinates(site, world_ned_m):
    x, y = site["pier"]["center_ned_m"]
    heading = math.radians(site["heading_deg"])
    dx, dy = world_ned_m[0] - x, world_ned_m[1] - y
    cos, sin = math.cos(heading), math.sin(heading)
    return dx * cos + dy * sin, -dx * sin + dy * cos


def pier_ned(site, along_m, right_m, z_ned_m):
    x, y = site["pier"]["center_ned_m"]
    heading = math.radians(site["heading_deg"])
    cos, sin = math.cos(heading), math.sin(heading)
    return [x + along_m * cos - right_m * sin, y + along_m * sin + right_m * cos, z_ned_m]


def city_pier_site():
    site = {
        "site_id": "CITYSAMPLE_CURBSIDE_PIER_LEFT_BYPASS",
        "ground_z_ned_m": GROUND_Z_NED_M,
        "heading_deg": HEADING_DEG,
        "bypass_side": "left",
        "finish_along_m": PIER_RADIUS_M + 2.0,
        "pier": {
            "label": "First roadside bridge pier",
            "actor_name": PIER_ACTOR,
            "center_ned_m": PIER_CENTER_NED_M,
            "radius_m": PIER_RADIUS_M,
            "height_m": PIER_HEIGHT_M,
        },
    }
    lateral = -6.1
    for key, along, right in (
        ("start", -19.0, 0.0), ("approach", -7.0, lateral), ("abreast", 0.0, lateral),
        ("clear_pier", 6.0, lateral), ("goal", 13.0, lateral),
    ):
        site[f"{key}_center_ned_m"] = pier_ned(site, along, right, FLIGHT_Z_NED_M)
    return site


def overview_view(site):
    return {
        "eye_ned_m": pier_ned(site, -26.0, -16.0, 0.0),
        "look_ned_m": pier_ned(site, -3.0, -3.0, FLIGHT_Z_NED_M),
        "hfov_deg": 94.0,
        "size_px": [1280, 720],
    }


def minimum_jerk(progress):
    u = min(1.0, max(0.0, progress))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def bypass_center(site, progress):
    """Transition laterally before approach and after clearance while moving forward."""
    start, approach, clear, goal = [
        pier_coordinates(site, site[f"{key}_center_ned_m"])
        for key in ("start", "approach", "clear_pier", "goal")
    ]
    along = start[0] + progress * (goal[0] - start[0])
    turn_start = site.get("turn_start_along_m", start[0])
    if not start[0] <= turn_start < approach[0]:
        raise ValueError("The lateral transition must start before the approach station")
    entry = minimum_jerk((along - turn_start) / (approach[0] - turn_start))
    exit_ = minimum_jerk((along - clear[0]) / (goal[0] - clear[0]))
    right = start[1] + entry * (approach[1] - start[1]) + exit_ * (goal[1] - clear[1])
    return pier_ned(site, along, right, site["start_center_ned_m"][2])


def draw_pier_route(canvas, task, agents, trace, x, y, width, height):
    import cv2
    import numpy as np

    site = task["site"]
    start = pier_coordinates(site, site["start_center_ned_m"])
    goal = pier_coordinates(site, site["goal_center_ned_m"])
    scale = min((width - 38) / (goal[0] - start[0] + 8.0), (height - 47) / 19.0)
    origin = (x + width / 2.0, y + (height + 20) / 2.0)

    def pixels(along, right):
        return round(origin[0] + along * scale), round(origin[1] + right * scale)

    cv2.rectangle(canvas, (x, y), (x + width, y + height), (22, 27, 35), -1)
    cv2.putText(canvas, "TOP VIEW  |  LEFT ABOVE, RIGHT BELOW", (x + 10, y + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (176, 188, 204), 1, cv2.LINE_AA)
    nominal = np.array([pixels(*pier_coordinates(site, bypass_center(site, k / 40)))
                        for k in range(41)], dtype=np.int32)
    cv2.polylines(canvas, [nominal], False, (58, 92, 82), 2, cv2.LINE_AA)
    finish = site["finish_along_m"]
    cv2.line(canvas, pixels(finish, -8.0), pixels(finish, 8.0), (52, 211, 153), 1, cv2.LINE_AA)
    cv2.circle(canvas, pixels(0.0, 0.0), round(site["pier"]["radius_m"] * scale), (248, 113, 113), -1)
    if len(trace) >= 2:
        points = np.array([pixels(*pier_coordinates(site, p)) for p in trace], dtype=np.int32)
        cv2.polylines(canvas, [points], False, (56, 189, 248), 2, cv2.LINE_AA)
    for (name, agent), color in zip(agents.items(), ((87, 222, 255), (52, 211, 153), (255, 209, 102), (223, 154, 246))):
        point = pixels(*pier_coordinates(site, agent["position_world_ned_m"]))
        cv2.circle(canvas, point, 5, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, name[-1], (point[0] + 6, point[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def check_initial_pier_view(task, agents, images, episode):
    import cv2
    from landmark_framing import projection

    site = task["site"]
    radius = site["pier"]["radius_m"]
    ground = site["ground_z_ned_m"]
    top = ground - site["pier"]["height_m"]
    # Sample the cylinder rim at both ends of the surveyed shaft.
    points = [
        pier_ned(site, radius * math.cos(a), radius * math.sin(a), z)
        for z in (ground, top) for a in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
    ]
    for name, agent in agents.items():
        view = agent["camera"]
        projected = [projection(p, view["position_world_ned_m"], view["quaternion_xyzw"], view["hfov_deg"])
                     for p in points]
        if any(not p["in_frame"] or not (0.04 < p["u"] < 0.96 and 0.04 < p["v"] < 0.96) for p in projected):
            raise ValueError(f"{name} initial frame cuts off the surveyed pier shaft")
    for name, image in images.items():
        if not cv2.imwrite(str(episode / f"initial_{name}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Cannot save first frame for {name}")
