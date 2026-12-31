"""Measure a registered native person's silhouette in synchronized depth."""
import math

import numpy as np


def person_silhouette(depth_m, eye, target, project, minimum_height_px, minimum_area_px):
    """Reject occlusions or planar backgrounds at the known person range."""
    image_height, image_width = depth_m.shape[:2]
    target = np.array(target, dtype=float)
    eye = np.array(eye, dtype=float)
    plane = target[:2] - eye[:2]
    if np.linalg.norm(plane) <= 0.01:
        return {"person_framed": False, "person_depth_pixel_count": 0, "person_depth_height_px": 0}
    cross = np.r_[np.array([-plane[1], plane[0]]) / np.linalg.norm(plane), 0.0]
    points = [target + offset * cross + [0.0, 0.0, dz] for offset in (-0.58, 0.58) for dz in (-0.68, 0.66)]
    projected = [project(point) for point in points]
    if not all(point["in_frame"] for point in projected):
        return {"person_framed": False, "person_depth_pixel_count": 0, "person_depth_height_px": 0}
    x0 = math.floor(min(point["u"] for point in projected) * (image_width - 1))
    x1 = math.ceil(max(point["u"] for point in projected) * (image_width - 1))
    y0 = math.floor(min(point["v"] for point in projected) * (image_height - 1))
    y1 = math.ceil(max(point["v"] for point in projected) * (image_height - 1))
    if x1 - x0 < 12 or y1 - y0 < minimum_height_px:
        return {"person_framed": False, "person_depth_pixel_count": 0, "person_depth_height_px": 0}

    region = depth_m[y0:y1 + 1, x0:x1 + 1]
    # The camera is aimed directly at the body. The difference between axial
    # and radial range is small here, bounded by the projection check above.
    distance = math.dist(eye, target)
    near = np.isfinite(region) & (np.abs(region - distance) <= 0.46)
    margin = max(3, near.shape[1] // 5)
    center = near[:, margin:-margin]
    border = np.c_[near[:, :margin], near[:, -margin:]]
    ys, _ = np.where(center)
    n_pixels = int(np.count_nonzero(center))
    span = int(ys.max() - ys.min() + 1) if len(ys) else 0
    return {
        "person_framed": bool(n_pixels >= minimum_area_px and span >= minimum_height_px
                              and border.mean() < 0.70 * center.mean()),
        "person_depth_pixel_count": n_pixels,
        "person_depth_height_px": span,
    }
