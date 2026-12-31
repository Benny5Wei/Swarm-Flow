"""Launch a streamed City Sample scene and run bounded native geometry probes."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import cosysairsim as air
from msgpackrpc.error import TransportError
import numpy as np

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from runtime import SCENES, launch_args_for, settings_for
from capture_streaming import wait_ready
from landmark_framing import xyz

PERIMETER_CAMERAS = ("perimeter_a", "perimeter_b", "perimeter_c")


@contextmanager
def owned_city(work, names, starts, heading, target, port, gpu, startup_timeout=2400.0, *, perimeter=False):
    work.mkdir(parents=True, exist_ok=False)
    req = {
        "scene_id": "citysample",
        "capture": {"fpv_native_resolution": "640×360"},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": heading},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", starts[n]))} for n in names],
    }
    token = uuid.uuid4().hex
    settings = settings_for(req, dict.fromkeys(names, heading))
    if perimeter:
        cameras = settings["Vehicles"]["Drone1"]["Cameras"]
        for name in PERIMETER_CAMERAS:
            scene = dict(cameras["overview"]["CaptureSettings"][0], Width=480, Height=270, FOV_Degrees=78)
            cameras[name] = dict(cameras["overview"], CaptureSettings=[scene])
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    settings_path.write_text(json.dumps(settings))
    request_path = work / "streaming-request.json"
    request_path.write_text(json.dumps({
        "schema": "capture-region-streaming-v1", "nonce": token, "result_path": str(work / "streaming-response.json"),
        "radius_m": 220.0, "center_world_ned_m": target,
    }))
    args = launch_args_for(SCENES["citysample"], settings_path, work / "ue.log",
                           capture=req["capture"], streaming_request=request_path)
    if perimeter:
        # Keep all eight cameras at their native resolutions on shared GPUs.
        args = [arg.replace("r.TSR.History.ScreenPercentage=200", "r.TSR.History.ScreenPercentage=100")
                    .replace("r.AirSim.SceneCaptureSupersample=2", "r.AirSim.SceneCaptureSupersample=1")
                if arg.startswith("-dpcvars=") else arg for arg in args]
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix=cofly_l2_{port}", f"-graphicsadapter={gpu}"])
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"City Sample exited {game.returncode}; see {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    pass
                client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=min(1200, startup_timeout))
                settings = json.loads(client.getSettingsString())
                break
            except (OSError, TransportError):
                if client is not None:
                    client.client.close()
                    client = None
                time.sleep(0.5)
        else:
            raise TimeoutError("City Sample RPC startup timed out")
        if settings["BenchmarkInstance"] != token or set(client.listVehicles()) != set(names):
            raise RuntimeError("Unexpected City Sample instance")
        client.simPause(True)
        loaded = wait_ready(request_path, game, timeout=startup_timeout)
        yield client, loaded["coordinate_frame"]["origin_ue_cm"]
    finally:
        if client is not None:
            client.client.close()
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


UE_PROBE = r'''
import json
import math
from pathlib import Path
import unreal as u

req = json.loads(Path(__REQUEST__).read_text())
world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
ignore = u.GameplayStatics.get_all_actors_of_class(world, u.Pawn)
origin = req["origin"]

def ue(point):
    x, y, z = point
    return u.Vector(origin[0] + 100*x, origin[1] + 100*y, origin[2] - 100*z)

def hit(a, b, radius):
    args = (u.TraceTypeQuery.ECC_VISIBILITY, True, ignore, u.DrawDebugTrace.NONE, False)
    h = u.SystemLibrary.sphere_trace_single(world, ue(a), ue(b), radius*100, *args) if radius else u.SystemLibrary.line_trace_single(world, ue(a), ue(b), *args)
    if h:
        data = h.to_dict()
        actor = data["hit_actor"]
        return {"actor": actor.get_actor_label(), "object": actor.get_name(), "fraction": float(data["time"])}

result = {
    "blocked_paths": [{"name": name, "from": a, "to": b, "hit": h}
                      for name, points in req["paths"].items() for a, b in zip(points, points[1:])
                      if (h := hit(a, b, 0.8))],
    "visibility": {label: [hit(eye, target, 0.0) for eye, target in rays]
                   for label, rays in req["visibility"].items()},
}
output = Path(req["response"])
tmp = output.with_suffix(".tmp")
tmp.write_text(json.dumps(result, indent=2))
tmp.replace(output)
'''


def probe_site(client, work, origin, paths, visibility):
    request, script, output = (work / f"route-probe.{ext}" for ext in ("json", "py", "result.json"))
    request.write_text(json.dumps({"origin": origin, "paths": paths, "visibility": visibility, "response": str(output)}))
    script.write_text(UE_PROBE.replace("__REQUEST__", repr(str(request))))
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("City Sample rejected route probe")
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline and not output.exists():
        time.sleep(0.1)
    if not output.exists():
        raise TimeoutError("City Sample route probe did not return")
    result = json.loads(output.read_text())
    if result["blocked_paths"]:
        raise RuntimeError(f"City Sample route has accumulated obstruction hits: {result['blocked_paths'][:5]}")
    return result["visibility"]


class CityFleet:
    def __init__(self, client, origins, overview, pitch, hfov):
        self.client = client
        self.origins = origins
        self.hfov = hfov
        self.pitch = None
        self.set_pitches(dict.fromkeys(origins, pitch))
        for name in origins:
            client.simSetCameraFov("0", hfov, vehicle_name=name)
            client.enableApiControl(True, vehicle_name=name)
            if not client.armDisarm(True, vehicle_name=name):
                raise RuntimeError(f"Could not arm {name}")
        self.lead = next(iter(origins))
        eye = np.asarray(overview["eye_ned_m"])
        dx, dy, dz = np.asarray(overview["look_at_ned_m"]) - eye
        pose = air.Pose(air.Vector3r(*map(float, eye - origins[self.lead])),
                        air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx)))
        client.simSetCameraPose("overview", pose, vehicle_name=self.lead)
        client.simSetCameraFov("overview", overview["hfov_deg"], vehicle_name=self.lead)

    def set_pitches(self, pitches):
        if pitches == self.pitch:
            return
        for name, angle in pitches.items():
            if self.pitch is not None and angle == self.pitch[name]:
                continue
            pose = air.Pose(air.Vector3r(), air.euler_to_quaternion(0.0, math.radians(angle), 0.0))
            self.client.simSetCameraPose("0", pose, vehicle_name=name)
        self.pitch = pitches

    def observations(self, lost=None):
        data = {}
        stamps = []
        for name, origin in self.origins.items():
            state = self.client.getMultirotorState(vehicle_name=name)
            kin = self.client.simGetGroundTruthKinematics(vehicle_name=name)
            collision = self.client.simGetCollisionInfo(vehicle_name=name)
            q = kin.orientation
            data[name] = {
                "position_world_ned_m": (np.asarray(origin) + [kin.position.x_val, kin.position.y_val, kin.position.z_val]).tolist(),
                "velocity_world_ned_mps": [kin.linear_velocity.x_val, kin.linear_velocity.y_val, kin.linear_velocity.z_val],
                "quaternion_xyzw": [q.x_val, q.y_val, q.z_val, q.w_val],
                "collision": bool(collision.has_collided),
                "collision_object": collision.object_name,
                "collision_timestamp": int(collision.time_stamp),
                "landed_state": int(state.landed_state),
            }
            if name == lost:
                data[name]["camera_lost"] = True
            stamps.append(int(state.timestamp))
        if len(set(stamps)) != 1 or not self.client.simIsPause():
            raise RuntimeError(f"Unsynchronized City Sample vehicle state: {stamps}")
        return stamps[0], data

    def stage(self, starts, heading, output):
        """Start recording only after the native actors settle at the surveyed poses."""
        starts = {name: np.asarray(pose) for name, pose in starts.items()}
        headings = dict.fromkeys(starts, heading)
        observations = []
        consecutive = 0
        for _ in range(100):
            stamp, agents = self.observations()
            native = {name: xyz(self.client.simGetObjectPose(name, ned=True).position) for name in starts}
            observations.append({"simulation_timestamp_ns": stamp, "agents": agents, "native_positions": native})
            stable = all(
                math.dist(native[name], starts[name]) <= 0.25
                and math.dist(native[name], row["position_world_ned_m"]) <= 0.15
                and math.hypot(*row["velocity_world_ned_mps"]) <= 0.25
                and not row["collision"]
                for name, row in agents.items()
            )
            consecutive = consecutive + 1 if stable else 0
            if consecutive == 8:
                break
            self.command(agents, starts, headings, starts, 0.1)
        output.write_text(json.dumps(observations, indent=2), encoding="utf-8")
        if consecutive < 8:
            raise RuntimeError("Native actors did not reach stable collision-free staging positions")

    def images(self, stamp, agents, lost=None):
        images = {}
        for name, origin in (*self.origins.items(), ("overview", self.origins[self.lead])):
            if name == lost:
                continue
            camera = "overview" if name == "overview" else "0"
            response, = self.client.simGetImages([air.ImageRequest(camera, air.ImageType.Scene, False, False)],
                                                 vehicle_name=self.lead if name == "overview" else name)
            if response.time_stamp != stamp:
                raise RuntimeError(f"Unsynchronized {name} camera: {response.time_stamp} != {stamp}")
            images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape(response.height, response.width, 3)
            if name in agents:
                pos, q = response.camera_position, response.camera_orientation
                agents[name]["camera"] = {
                    "position_world_ned_m": (np.asarray(origin) + [pos.x_val, pos.y_val, pos.z_val]).tolist(),
                    "quaternion_xyzw": [q.x_val, q.y_val, q.z_val, q.w_val],
                    "size_px": [response.width, response.height],
                    "hfov_deg": self.hfov,
                    "simulation_timestamp_ns": stamp,
                }
        if lost:
            images[lost] = np.zeros_like(images["overview"])
        return images

    def command(self, agents, positions, yaws, next_positions, step, maximum_speed=7.5, lost=None):
        for name in agents:
            if name == lost:
                continue
            pos = np.asarray(agents[name]["position_world_ned_m"])
            feedforward = (next_positions[name] - positions[name]) / step
            velocity = 0.90 * feedforward + 2.5 * (positions[name] - pos)
            speed = float(np.linalg.norm(velocity))
            if speed > maximum_speed:
                velocity *= maximum_speed / speed
            self.client.moveByVelocityAsync(*velocity.tolist(), 0.4,
                                            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                                            yaw_mode=air.YawMode(False, yaws[name]), vehicle_name=name)
        self.client.simContinueForTime(step)
