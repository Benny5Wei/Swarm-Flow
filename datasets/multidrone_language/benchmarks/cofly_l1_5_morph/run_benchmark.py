"""Launch Big_City_LVL on CFS UE 5.8.3 and record CoFly-S L1-5 deliverables."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import av

from controller import capture, motion_duration, reference_pose
from evaluator import DATA, body_slot_to_ned, evaluate, heading_axes, load_task_spec, roster, score_run, write_json

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    import cosysairsim as air  # noqa: E402
    from runtime import SCENES, launch_args_for, settings_for  # noqa: E402
except ImportError:  # Offline CPU environments without AirSim/runtime deps
    air = None
    SCENES = None
    launch_args_for = None
    settings_for = None

UE_CITY_PROBE_SOURCE = (Path(__file__).with_name("city_probe_ue.py")).read_text(encoding="utf-8")


def probe_city_site(client, task, work):
    probe_source = work / "ue_city_probe_mod.py"
    runner = work / "ue_city_probe_run.py"
    req_path = work / "ue_city_probe_req.json"
    res_path = work / "ue_city_probe_res.json"
    probe_source.write_text(UE_CITY_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_city_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    site = task["site"]
    passage = site["passage"]
    duration = motion_duration(task)
    sample_ts = [duration * k / 220.0 for k in range(221)]
    paths = {name: [reference_pose(task, name, t)[0].tolist() for t in sample_ts] for name in roster(task)}
    heading = site["heading_deg"]
    origin = site["origin_ned_m"]
    width_limit = task["criteria"]["abreast_min_lateral_span_m"]
    entry = passage["forward_range_m"][0]

    def cross_sections(stations):
        return [[body_slot_to_ned(origin, heading, [forward, right, 0.0])
                 for right in (0.0, -width_limit, width_limit)] for forward in stations]

    stamp = uuid.uuid4().hex
    write_json(req_path, {
        "stamp": stamp,
        "response": str(res_path),
        "ue_origin_cm": task["frame"]["ue_origin_cm"],
        "paths": paths,
        "wall_cross_sections": cross_sections(passage["survey_forward_m"]),
        "entrance_cross_sections": cross_sections([entry + distance for distance in (2.0, 4.5, 6.0, 8.0, 10.0)]),
        "forward_xy": heading_axes(heading)[0],
        "camera_tangent_half_fov": math.tan(math.radians(task["camera_mount"]["hfov_deg"] / 2.0)),
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected City Sample alley probe")
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            result = json.loads(res_path.read_text(encoding="utf-8"))
            if result["stamp"] == stamp:
                return result
        time.sleep(0.05)
    raise TimeoutError("UE City Sample alley probe timed out")


def apply_city_site(task, probe):
    if "error" in probe:
        raise RuntimeError(f"UE City Sample alley probe failed: {probe['error']}")
    if probe["path_hits"]:
        raise RuntimeError(f"Alley route obstructed: {probe['path_hits'][:4]}")
    criteria = task["criteria"]
    low, high = probe["route_agl_range_m"]
    if not criteria["min_agl_m"] <= low <= high <= criteria["max_agl_m"]:
        raise RuntimeError(f"Alley route AGL range is {low:.2f} to {high:.2f} m")
    widths = [section["width_m"] for section in probe["wall_cross_sections"] if section["width_m"] is not None]
    if sum(width < criteria["abreast_min_lateral_span_m"] for width in widths) < 3:
        raise RuntimeError(f"Measured alley walls do not constrain the required transverse formation: {widths}")
    anchors = probe["first_fpv_native_anchors_ned_m"]
    if any(len(anchors[name]) < 2 for name in roster(task)):
        raise RuntimeError(f"Alley entrance is not visible between both walls: {anchors}")
    ground_z = probe["ground_z_ned_m"]
    task["site"]["ground_z_ned_m"] = ground_z
    task["parameters"]["nominal_agl_m"] = ground_z - task["parameters"]["flight_z_ned_m"]
    task["site"]["passage"]["first_fpv_native_anchors_ned_m"] = anchors


@contextmanager
def owned_scene(task, work, *, graphics_adapter=1, port=0, saveddirsuffix="cofly_l1_5_city_v3",
                startup_timeout=1800, settle_seconds=15.0, rpc_timeout=300):
    scene = SCENES[task["scene_id"]]
    heading = float(task["site"]["heading_deg"])
    names = roster(task)
    spawn_origins = {n: reference_pose(task, n, 0.0)[0].tolist() for n in names}
    req = {
        "scene_id": task["scene_id"],
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": heading},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, {n: heading for n in names})
    if port == 0:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(SettingsVersion=1.2, ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    from capture_streaming import wait_ready

    request = work / "stream-request.json"
    write_json(request, {
        "schema": "capture-region-streaming-v1", "nonce": token, "radius_m": 150.0,
        "result_path": str(work / "stream-response.json"),
        "center_world_ned_m": task["overview_camera"]["look_ned_m"],
    })
    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"], streaming_request=request)
    # Load the dense alley block before its first Vulkan scene capture.
    args.extend(["-Multiprocess", "-unattended", "-NoAsyncLoadingThread", f"-saveddirsuffix={saveddirsuffix}_{port}"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Loading City UE 5.8.3 for CoFly-S L1-5 on port {port} (gpu={graphics_adapter}); log {work / 'ue.log'}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"City exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"City RPC startup timed out after {startup_timeout}s")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Unexpected game instance")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected {names}, got {client.listVehicles()}")
        wait_ready(request, game, timeout=startup_timeout)
        time.sleep(settle_seconds)
        client.simPause(True)
        yield client, spawn_origins
    finally:
        if client is not None:
            client.client.close()
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=30)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def verify_deliverables(out_dir):
    spec = load_task_spec(out_dir / "task_spec.json")
    traj = json.loads((out_dir / "trajectory.json").read_text(encoding="utf-8"))
    frames = traj["frames"] if isinstance(traj, dict) else traj
    res = evaluate(spec, frames)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    if res != metrics or not res["success"]:
        raise RuntimeError("metrics.json disagrees with offline evaluator or failed")

    mp4 = out_dir / "demo_video.mp4"
    with av.open(str(mp4)) as container:
        decoded = 0
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != (1920, 1080):
                raise RuntimeError(f"Unexpected demo_video frame size: {(frame.width, frame.height)}")
            decoded += 1
        if decoded != len(frames):
            raise RuntimeError(f"demo_video frame count {decoded} != trajectory frames {len(frames)}")
    print(f"Deliverables verified: frames={len(frames)}, mp4_bytes={mp4.stat().st_size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graphics-adapter", type=int, default=1)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--saveddirsuffix", type=str, default="cofly_l1_5_city_v3")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--settle-seconds", type=float, default=15.0)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if args.evaluate_only:
        res = score_run(args.output_dir, spec_path=args.spec)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("Choose an empty --output-dir to preserve previous runs")
    task = load_task_spec(args.spec)
    work = Path(tempfile.mkdtemp(prefix="l1-5-city-morph-"))
    try:
        with owned_scene(
            task, work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saveddirsuffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            probe = probe_city_site(client, task, work)
            write_json(args.output_dir / "scene.json", probe)
            apply_city_site(task, probe)
            write_json(args.output_dir / "task_spec.json", task)
            print(f"Verified native alley walls and swept route. AGL range: {probe['route_agl_range_m']}", flush=True)
            capture(client, task, work, spawn_origins, out_dir=args.output_dir.resolve())
        verify_deliverables(args.output_dir.resolve())
    finally:
        if args.keep_work:
            print(f"Kept work directory {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
