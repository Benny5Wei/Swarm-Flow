"""Select and freeze a discrete native floe for the Arctic left bypass."""
from statistics import mean

from unrealzoo_bypass_survey import actors_near, measure_landmark


def select_floe(client, spec, step_wait):
    survey = spec["floe_survey"]
    candidates = actors_near(client, survey["actor_pattern"], survey["center_ned_m"], survey["radius_m"])
    measurements = []
    rejected = {}
    for candidate in candidates:
        try:
            result = measure_landmark(client, [candidate], step_wait, single_component=True)
        except ValueError as error:
            rejected[candidate[0]] = str(error)
            continue
        x, y = result["bounds_x_ned_m"], result["bounds_y_ned_m"]
        spans = (x[1] - x[0], y[1] - y[0])
        height = spec["site"]["ground_z_ned_m"] - result["top_z_ned_m"]
        if all(2.5 <= span <= 35.0 for span in spans) and 0.15 <= height <= 10.0:
            measurements.append(result)
        else:
            rejected[candidate[0]] = f"extent {spans}, height {height:.2f} m"
    if not measurements:
        raise RuntimeError(f"No existing discrete floe found near the floating ice survey point: {rejected}")
    result = max(measurements, key=lambda item: item["visible_plan_area_m2"])
    result["survey_candidate_plan_areas_m2"] = {
        record["actors"][0]: record["visible_plan_area_m2"] for record in measurements
    }
    return result


def freeze_floe_site(spec, result):
    site = spec["site"]
    z = spec["parameters"]["flight_z_ned_m"]
    x0, x1 = result["bounds_x_ned_m"]
    y0, y1 = result["bounds_y_ned_m"]
    cx, cy = mean((x0, x1)), mean((y0, y1))
    left = y0 - 5.5
    site.update(
        site_id=f"ARCTIC_NATIVE_FLOE_{result['actors'][0]}_LEFT_BYPASS_V2",
        start_center_ned_m=[x0 - 18.0, cy, z],
        approach_center_ned_m=[x0 - 7.0, left, z],
        abreast_center_ned_m=[cx, left, z],
        clear_landmark_center_ned_m=[x1 + 5.0, left, z],
        goal_center_ned_m=[x1 + 10.0, left, z],
        landmark={
            "label": "Notched floe straight ahead", "landmark_name_zh": "正前方带缺口的浮冰",
            "actor_name": result["actors"][0], "center_ned_m": [cx, cy],
            "bounds_x_ned_m": [x0, x1], "bounds_y_ned_m": [y0, y1],
            "bounds_z_ned_m": [result["top_z_ned_m"], site["ground_z_ned_m"]],
            "left_edge_y_ned_m": y0,
        },
    )
    spec["overview_camera"].update(
        eye_ned_m=[x0 - 19.0, left - 28.0, z - 24.0],
        look_ned_m=[cx, cy, z + 2.0],
    )
    return spec
