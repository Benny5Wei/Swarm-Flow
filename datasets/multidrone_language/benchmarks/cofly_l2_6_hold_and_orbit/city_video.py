"""Calibrated City Sample overview and synchronized trajectory composition."""
from itertools import zip_longest
import math

import av
import cosysairsim as air
import cv2
import numpy as np

from city_scene import PERIMETER_CAMERAS, probe_site
from landmark_framing import rotate
from runtime import CameraRig
from tools.cofly_eval.trajectory_minimap import (
    Landmark, MinimapCardRenderer, TrajectorySeries,
)
from tools.cofly_eval.video_compose import DEMO_H, DEMO_W, DRONE_COLORS_BGR


HFOV = 82.0
VIEW_SIZE = (1280, 720)
DEPTH_CHECK_INTERVAL_S = 2.0
POSE_TOLERANCE_M = 0.35


def xyz(value):
    return np.array([value.x_val, value.y_val, value.z_val])


def xyzw(value):
    return [value.x_val, value.y_val, value.z_val, value.w_val]


def look_rotation(eye, target):
    x, y, z = np.asarray(target) - eye
    return air.euler_to_quaternion(0.0, -math.atan2(z, math.hypot(x, y)), math.atan2(y, x))


def screen_coordinates(point, eye, orientation, hfov, aspect):
    forward, right, down = rotate(orientation, np.asarray(point) - eye, inverse=True)
    if forward <= 0:
        return None
    half_width = forward * math.tan(math.radians(hfov / 2))
    return 0.5 + right / (2 * half_width), 0.5 + down * aspect / (2 * half_width), forward


def inside(view, margin=0.025):
    return view is not None and all(margin <= value <= 1.0 - margin for value in view[:2])


def is_native_roof_hit(hit, landmark_name):
    return hit is not None and (hit["actor"] == landmark_name
                                or hit["object"].startswith("FastGeoSurrogateActor"))


def survey_overview(client, work, origin, landmark, paths, facade_points):
    """Measure the native roof and find a view with a clear line to every sampled flight position."""
    roof_work = work / "overview-roof"
    roof_work.mkdir()
    x, y, _ = landmark["center_ned_m"]
    high, low = landmark["target_z_ned_m"] - 300, landmark["target_z_ned_m"] + 30
    radius = landmark["radius_m"]
    offset = 0.14 * radius
    positions = [(x,y),(x+offset,y),(x-offset,y),(x,y+offset),(x,y-offset)]
    rays = [[[a,b,high],[a,b,low]] for a,b in positions]
    hits = probe_site(client,roof_work,origin,{},{"roof":rays})["roof"]
    heights = [high + h["fraction"] * (low - high) if is_native_roof_hit(h, landmark["name"]) else None
               for h in hits]
    top = heights[0]
    facade_z = min(point[2] for point in facade_points)
    if (top is None or not 4.0 <= facade_z - top <= 3.0 * radius
            or sum(z is not None and abs(z - top) <= radius and z <= facade_z - 2.0 for z in heights[1:]) < 2):
        raise RuntimeError(f"Roof probe did not match the measured footprint of {landmark['name']}: {hits}")
    roof = np.array([x,y,top])
    track = np.array([p for route in paths.values() for p in route[::5]])
    all_points = np.vstack((track, roof))
    center = (all_points.max(axis=0) + all_points.min(axis=0)) / 2
    center[2] = np.mean(track[:, 2])
    above = min(all_points[:, 2])
    candidates = []
    for height in (115.0, 155.0, 205.0):
        for north, east in ((-40.0,-48.0),(-40.0,48.0),(-15.0,0.0),(-70.0,0.0),(12.0,0.0)):
            eye = np.array([center[0] + north, center[1] + east, above - height])
            q = xyzw(look_rotation(eye, center))
            if all(inside(screen_coordinates(p, eye, q, HFOV, 16 / 9)) for p in all_points):
                candidates.append(eye)
    sightlines = {}
    roof_end = roof + [0,0,2]
    for index, eye in enumerate(candidates):
        sightlines[f"aircraft_{index}"] = [[eye.tolist(), p.tolist()] for p in track]
        sightlines[f"roof_{index}"] = [[eye.tolist(), roof_end.tolist()]]
    sight_work = work / "overview-sightlines"
    sight_work.mkdir()
    evidence = probe_site(client, sight_work, origin, {}, sightlines)
    visible_eyes = []
    for index, eye in enumerate(candidates):
        roof_hit, = evidence[f"roof_{index}"]
        aircraft = evidence[f"aircraft_{index}"]
        if (is_native_roof_hit(roof_hit,landmark["name"])
                and math.dist(roof,eye + (roof_end-eye)*roof_hit["fraction"]) <= 4.0
                and all(h is None or h["fraction"] >= 0.995 for h in aircraft)):
            visible_eyes.append(eye)
    if not visible_eyes:
        raise RuntimeError(f"No clear overview of the native tower and {len(track)} route samples; see {sight_work}")
    return visible_eyes,center,roof,track


class CityOverview:
    """Place the external camera in world NED and verify the camera actually rendered that view."""

    def __init__(self, client, homes, eye, target, roof):
        self.client = client
        self.lead = next(iter(homes))
        self.home = np.array(homes[self.lead])
        self.eye, self.roof = eye, roof
        self.q = look_rotation(eye, target)
        # ExternalLocal camera commands are not in the aircraft telemetry's frame.
        rig = CameraRig(client, homes)
        self.offset = rig.offset
        pose = air.Pose(air.Vector3r(*(eye - rig.offset)), self.q)
        client.simSetCameraPose("overview", pose, vehicle_name=self.lead)
        client.simSetCameraFov("overview", HFOV, vehicle_name=self.lead)
        self.last_depth_s = -math.inf

    def inspect(self, image, agents, stamp, time_s, final, *, covered=False):
        info = self.client.simGetCameraInfo("overview", vehicle_name=self.lead)
        eye = self.home + xyz(info.pose.position)
        orientation = xyzw(info.pose.orientation)
        if (math.dist(eye, self.eye) > POSE_TOLERANCE_M
                or abs(np.dot(orientation, xyzw(self.q))) < math.cos(math.radians(1.0))
                or abs(info.fov - HFOV) > 1.0):
            raise RuntimeError(f"Overview pose did not match its calibrated world pose at {time_s:.2f}s: {eye.tolist()}")
        if np.std(image[::16, ::16].mean(axis=2)) < 4.0:
            raise RuntimeError(f"The live overview image is blank at {time_s:.2f}s")
        h, w = image.shape[:2]
        points = {} if covered else {name: row["position_world_ned_m"] for name, row in agents.items()}
        if not covered:
            points["tower"] = self.roof
        screen = {name: screen_coordinates(point, eye, orientation, info.fov, w / h)
                  for name, point in points.items()}
        if not all(inside(view) for view in screen.values()):
            out = [name for name, view in screen.items() if not inside(view)]
            raise RuntimeError(f"Overview clipped {out} at {time_s:.2f}s")
        depth_checked = not covered and (final or time_s - self.last_depth_s >= DEPTH_CHECK_INTERVAL_S)
        if depth_checked:
            self.check_depth(screen, eye, orientation, w / h, stamp, time_s)
            self.last_depth_s = time_s
        return {
            "position_world_ned_m": eye.tolist(),
            "quaternion_xyzw": orientation,
            "hfov_deg": float(info.fov),
            "size_px": [w, h],
            "simulation_timestamp_ns": stamp,
            "depth_checked": depth_checked,
        }, screen

    def check_depth(self, screen, eye, orientation, scene_aspect, stamp, time_s):
        request = air.ImageRequest("overview", air.ImageType.DepthPlanar, True, False)
        depth, = self.client.simGetImages([request], vehicle_name=self.lead)
        if (depth.time_stamp != stamp or math.dist(self.home + xyz(depth.camera_position), eye) > POSE_TOLERANCE_M
                or abs(np.dot(xyzw(depth.camera_orientation), orientation)) < math.cos(math.radians(1.0))):
            raise RuntimeError(f"Overview RGB and depth refer to different poses or times at {time_s:.2f}s")
        samples = np.asarray(depth.image_data_float, dtype=np.float32).reshape(depth.height, depth.width)
        for name, (u, v, expected) in screen.items():
            v = 0.5 + (v - 0.5) * (depth.width / depth.height) / scene_aspect
            if not 0.025 <= v <= 0.975:
                raise RuntimeError(f"Overview depth camera clipped {name} at {time_s:.2f}s")
            x, y = int(u * depth.width), int(v * depth.height)
            patch = samples[y - 1:y + 2, x - 1:x + 2]
            measured = float(np.median(patch))
            # A nearer surface along the line to a pawn hides it even if it projects inside the frame.
            tolerance = 3.0 if name == "tower" else 1.0
            if (not math.isfinite(measured) or measured < expected - tolerance
                    or name == "tower" and abs(measured - expected) > tolerance):
                raise RuntimeError(f"Overview blocked at {time_s:.2f}s for {name}: "
                                   f"visible depth {measured:.2f}m vs expected {expected:.2f}m")


class PerimeterViews:
    """Capture three independent, synchronized views of the tower from outside the orbit."""

    def __init__(self, rig, stamp, *, covered=False):
        self.rig = rig
        self.covered = covered
        self.views = {}
        self.requests = [air.ImageRequest(name, air.ImageType.Scene, False, False) for name in PERIMETER_CAMERAS]
        for name, bearing in zip(PERIMETER_CAMERAS, (0, 120, 240), strict=True):
            self.place(name, bearing, stamp)

    def place(self, name, bearing, stamp):
        rig = self.rig
        target = rig.roof if self.covered else rig.roof + [0, 0, 45]
        if self.covered:
            distance, heights, offsets, tolerance = 17, (3, 1, -0.5), (0, -20, 20, -35, 35), 2.5
        else:
            distance, heights, offsets, tolerance = 145, (75, 120, 165), (0, -20, 20), 5.0
        for height in heights:
            for change in offsets:
                angle = math.radians(bearing + change)
                eye = rig.roof + [distance * math.cos(angle), distance * math.sin(angle), -height]
                rotation = look_rotation(eye, target)
                pose = air.Pose(air.Vector3r(*(eye - rig.offset)), rotation)
                rig.client.simSetCameraPose(name, pose, vehicle_name=rig.lead)
                rig.client.simSetCameraFov(name, 78, vehicle_name=rig.lead)
                depth, = rig.client.simGetImages(
                    [air.ImageRequest(name, air.ImageType.DepthPlanar, True, False)], vehicle_name=rig.lead
                )
                info = rig.client.simGetCameraInfo(name, vehicle_name=rig.lead)
                if depth.time_stamp != stamp or abs(info.fov - 78) > 1:
                    raise RuntimeError(f"Unsynchronized exterior camera {name}")
                u, v, expected = screen_coordinates(rig.roof, eye, xyzw(rotation), info.fov, depth.width / depth.height)
                x, y = int(u * depth.width), int(v * depth.height)
                surface = np.asarray(depth.image_data_float).reshape(depth.height, depth.width)
                measured = float(np.median(surface[y - 1:y + 2, x - 1:x + 2]))
                if abs(measured - expected) <= tolerance:
                    self.views[name] = dict(position_world_ned_m=eye.tolist(), quaternion_xyzw=xyzw(rotation),
                                            hfov_deg=float(info.fov), bearing_deg=(bearing + change) % 360,
                                            measured_roof_depth_m=measured)
                    return
        raise RuntimeError(f"No unoccluded view of the tower in the {bearing} degree sector")

    def capture(self, stamp):
        photos = self.rig.client.simGetImages(self.requests, vehicle_name=self.rig.lead)
        frames = {}
        for (name, view), photo in zip(self.views.items(), photos, strict=True):
            pos = self.rig.home + xyz(photo.camera_position)
            if (photo.time_stamp != stamp or (photo.width, photo.height) != (480, 270)
                    or math.dist(pos, view["position_world_ned_m"]) > POSE_TOLERANCE_M
                    or abs(np.dot(xyzw(photo.camera_orientation), view["quaternion_xyzw"])) < math.cos(math.radians(1))):
                raise RuntimeError(f"Exterior camera {name} is out of sync or moved")
            frame = np.frombuffer(photo.image_data_uint8, np.uint8).reshape(270, 480, 3)
            if np.std(frame[::8, ::8].mean(axis=2)) < 4:
                raise RuntimeError(f"Blank exterior camera {name}")
            frames[name] = frame
        return frames


def fit_image(canvas, image, x, y, width, height):
    """Fit a native image into a tile with one uniform scale. Return the drawn rectangle."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    scaled_w, scaled_h = round(w * scale), round(h * scale)
    x += (width - scaled_w) // 2
    y += (height - scaled_h) // 2
    canvas[y:y + scaled_h, x:x + scaled_w] = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    return x, y, scaled_w, scaled_h


class TrajectoryViews:
    """Three orthogonal panels using the same measured NED telemetry and existing minimap renderer."""

    def __init__(self, names, planned_positions, roof, hz):
        self.names = tuple(names)
        self.draw_every = max(1, round(hz / 5))
        self.axes = (
            (0, 1, 1, "TOP  |  EAST / NORTH"),
            (2, 1, -1, "FRONT  |  EAST / UP"),
            (2, 0, -1, "SIDE  |  NORTH / UP"),
        )
        self.cards = []
        bounds = np.vstack((planned_positions, roof))
        for vertical, horizontal, sign, _ in self.axes:
            v, u = sign * bounds[:, vertical], bounds[:, horizontal]
            margin = 8.0
            landmark = Landmark("Tower", sign * roof[vertical], roof[horizontal])
            series = TrajectorySeries(self.names, [], {n: [] for n in self.names}, [landmark],
                                      (v.min() - margin, v.max() + margin, u.min() - margin, u.max() + margin))
            self.cards.append(MinimapCardRenderer(series, card_width=410, card_height=298,
                                                  show_reference_track=False, alpha=1.0))

    def add(self, canvas, rows, frame_index, time_s, final, *, stacked=False):
        keep = frame_index % self.draw_every == 0 or final
        for index, (renderer, (vertical, horizontal, sign, title)) in enumerate(zip(self.cards, self.axes, strict=True)):
            series = renderer.series
            series.times_s.append(time_s)
            min_v, max_v, min_u, max_u = series.bounds_ne
            for name, row in rows.items():
                pos, vel = row["pos_ned_m"], row["vel_ned_mps"]
                yaw = row["yaw_deg"] if index == 0 else math.degrees(math.atan2(vel[horizontal], sign * vel[vertical]))
                v, u = sign * pos[vertical], pos[horizontal]
                series.tracks[name].append((v, u, yaw))
                min_v, max_v = min(min_v, v), max(max_v, v)
                min_u, max_u = min(min_u, u), max(max_u, u)
            bounds = (min_v, max_v, min_u, max_u)
            if bounds != series.bounds_ne:
                lo_v, hi_v, lo_u, hi_u = bounds
                series.bounds_ne = (lo_v - 4.0, hi_v + 4.0, lo_u - 4.0, hi_u + 4.0)
                renderer._update_geometry(series.bounds_ne)
            card = renderer.render_card(len(series.times_s) - 1)
            card[3:24, 2:-2] = (18, 22, 30)
            cv2.putText(card, title, (11, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (236, 242, 248), 1, cv2.LINE_AA)
            if not keep:
                series.times_s.pop()
                for track in series.tracks.values():
                    track.pop()
            if stacked:
                fit_image(canvas, card, 1132, 44 + 246 * index, 296, 220)
            else:
                left = 12 + 422 * index
                canvas[770:1068, left:left + 410] = card


def compose_frame(images, rows, projected, views, index, time_s, final, *, phase=""):
    canvas = np.full((DEMO_H, DEMO_W, 3), (18, 22, 30), dtype=np.uint8)
    main = cv2.cvtColor(images["overview"], cv2.COLOR_RGB2BGR)
    exterior = PERIMETER_CAMERAS[0] in images
    overview_size = (1440, 810) if exterior else VIEW_SIZE
    left, top, width, height = fit_image(canvas, main, 0, 0, *overview_size)
    for slot, name in enumerate(rows):
        color = DRONE_COLORS_BGR[slot]
        if name in projected:
            u, v, _ = projected[name]
            px, py = left + round(u * width), top + round(v * height)
            cv2.circle(canvas, (px, py), 6, (18, 22, 30), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)
        y = slot * 270
        fpv = cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR)
        x = overview_size[0]
        fit_image(canvas, fpv, x, y, DEMO_W - x, 270)
        cv2.rectangle(canvas, (x, y), (x + 120, y + 24), (18, 22, 30), -1)
        cv2.putText(canvas, f"{name} FPV", (x + 9, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.49, color, 1, cv2.LINE_AA)
    if exterior:
        for slot, name in enumerate(PERIMETER_CAMERAS):
            x = slot * 480
            canvas[810:, x:x + 480] = cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR)
            cv2.rectangle(canvas, (x, 810), (x + 132, 835), (18, 22, 30), -1)
            cv2.putText(canvas, f"EXTERIOR  {slot + 1}", (x + 12, 828), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, (235, 240, 248), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 775), (645, 809), (18, 22, 30), -1)
    suffix = f"   |   {phase}" if phase else ""
    cv2.putText(canvas, f"LIVE OVERVIEW   |   {time_s:.2f} s{suffix}", (16, 798 if exterior else 748),
                cv2.FONT_HERSHEY_SIMPLEX, 0.61, (235, 240, 248), 1, cv2.LINE_AA)
    views.add(canvas, rows, index, time_s, final, stacked=exterior)
    return canvas


def verify_video(video, frames):
    """Decode the finished composite and confirm every displayed time uses the recorded joint sample."""
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, (picture, row) in enumerate(zip_longest(container.decode(stream), frames)):
            if picture is None or row is None or (picture.width, picture.height) != (DEMO_W, DEMO_H):
                raise RuntimeError(f"Wrong encoded frame count or resolution at composite frame {index}")
            if abs(float(picture.time) - row["time_s"]) > 0.001:
                raise RuntimeError(f"Composite frame {index} does not match its simulation timestamp")
