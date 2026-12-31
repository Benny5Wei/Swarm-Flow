"""Launch isolated Coast.umap UE 5.8.3 instance, probe clearance, record L3-5, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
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
import cosysairsim as air

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
sys.path.insert(0, str(DATA / "service"))
from runtime import SCENES, VideoSink, launch_args_for, settings_for  # noqa: E402

from controller import (
    HZ,
    STEP,
    STREAM_SIZES,
    build_dynamic_join_schedule,
    command_fleet,
    prepare_lighting,
    read_images,
    read_observations,
    reference_pose,
    render_demo_frame,
    setup_cameras,
)
from evaluator import (
    _group_state_snapshot,
    evaluate,
    frame_metrics,
    inward_yaw_deg,
    load_trajectory,
    load_task_spec,
    polar_from_target,
    wrap_deg,
    write_json,
)

UE_COAST_PROBE_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)
        terrains = [a for a in actors if a.get_actor_label() == "CoastTerrain"]
        if len(terrains) != 1:
            raise RuntimeError(f"Expected 1 CoastTerrain actor, got {len(terrains)}")
        origin = terrains[0].get_actor_location()

        def ned_to_ue(p):
            return origin + u.Vector(p[0] * 100.0, p[1] * 100.0, -p[2] * 100.0)

        def trace(start_ned, end_ned, radius_m=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, [], u.DrawDebugTrace.NONE, False)
            su, eu = ned_to_ue(start_ned), ned_to_ue(end_ned)
            h = u.SystemLibrary.sphere_trace_single(w, su, eu, radius_m * 100.0, *args) if radius_m > 0 else u.SystemLibrary.line_trace_single(w, su, eu, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = (d["impact_point"] - origin) / 100.0
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ned_m": [float(imp.x), float(imp.y), -float(imp.z)],
            }

        path_hits = []
        for name, pts in req["paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.9)
                if h and h["actor"] != "BP_FlyingPawn":
                    path_hits.append({"drone": name, "p0": p0, "p1": p1, "hit": h})

        eye = req["overview_eye_ned_m"]
        los_hits = []
        for tid, pt in req["tower_looks"].items():
            h = trace(eye, pt)
            if h and h["actor"] not in ("BP_FlyingPawn", None, "BeaconTower", "Finial", "Lantern", "Mast", "Stripe", "Nacelle", "RotorHub", "Blade"):
                los_hits.append({"target": tid, "hit": h})

        ans = {"stamp": req["stamp"], "path_hits": path_hits, "los_hits": los_hits}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
'''


def probe_coast_clearance(client: air.MultirotorClient, spec: dict, plan: dict, work: Path) -> dict:
    """Verify obstacle-free 0.9 m sphere-sweep corridors and unobstructed overview LOS in live UE."""
    mod = work / "ue_coast_probe.py"
    runner = work / "ue_coast_probe_run.py"
    req_path = work / "ue_coast_probe_req.json"
    res_path = work / "ue_coast_probe_res.json"
    mod.write_text(UE_COAST_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_coast_probe import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    total_s = plan["total_duration_s"]
    paths = {
        n: [reference_pose(plan, n, total_s * k / 120.0)[0].tolist() for k in range(121)]
        for n in spec["names"]
    }
    tower_looks = {tid: t["look_at_world_ned_m"] for tid, t in spec["targets"].items()}
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "paths": paths,
        "overview_eye_ned_m": spec["overview_camera"]["eye_ned_m"],
        "tower_looks": tower_looks,
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected Coast site probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE Coast site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE Coast site probe failed: {res['error']}")
    if res["path_hits"]:
        raise RuntimeError(f"Flight corridor obstructed: {res['path_hits']}")
    if res["los_hits"]:
        raise RuntimeError(f"Overview LOS obstructed: {res['los_hits']}")
    return res


@contextmanager
def owned_coast_scene(
    spec: dict,
    work: Path,
    *,
    graphics_adapter: int = 7,
    port: int = 41605,
    saved_dir_suffix: str = "cofly_l3_5",
    startup_timeout: int = 1800,
    rpc_timeout: int = 300,
    settle_seconds: float = 3.0,
):
    """Start an isolated Coast UE 5.8.3 process and guarantee clean teardown."""
    scene = SCENES["coast"]
    names = list(spec["names"])
    spawn_origins = {n: list(spec["agents"][n]["start"]["world_ned_m"]) for n in names}
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, {n: float(spec["agents"][n]["start"]["yaw_deg"]) for n in names})
    settings["SettingsVersion"] = 1.2
    settings.update(ApiServerPort=port, BenchmarkInstance=uuid.uuid4().hex)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saved_dir_suffix}", f"-graphicsadapter={graphics_adapter}"])
    print(f"Launching Coast UE 5.8.3 on port {port} GPU {graphics_adapter} suffix={saved_dir_suffix}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Coast UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Coast UE RPC timed out after {startup_timeout}s")

        time.sleep(1.0)
        last_err = None
        for _ in range(15):
            if game.poll() is not None:
                raise RuntimeError(f"Coast UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
                if json.loads(client.getSettingsString()).get("BenchmarkInstance") != settings["BenchmarkInstance"]:
                    raise RuntimeError("Connected to unexpected UE instance")
                break
            except Exception as exc:
                last_err = exc
                if client is not None:
                    try:
                        client.client.close()
                    except Exception:
                        pass
                    client = None
                time.sleep(1.0)
        else:
            raise RuntimeError(f"Failed to connect to Coast UE RPC on port {port}: {last_err}")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected vehicles {names}, got {client.listVehicles()}")
        client.simPause(True)
        time.sleep(settle_seconds)
        yield client, spawn_origins
    finally:
        if client is not None:
            try:
                client.client.close()
            except Exception:
                pass
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=30)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def transcode_faststart(src_mp4: Path, dst_mp4: Path) -> None:
    """Encode crisp 1080p yuv420p H.264 MP4 <= 25 MB with +faststart moov atom at front."""
    for crf in ("20", "22", "24", "26"):
        tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")
        cmd = [
            "ffmpeg", "-y", "-i", str(src_mp4),
            "-vsync", "0",
            "-c:v", "libx264", "-crf", crf, "-preset", "medium",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(tmp_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        tmp_mp4.replace(dst_mp4)
        if dst_mp4.stat().st_size <= 25 * 1024 * 1024:
            return
    raise RuntimeError(f"Transcoded video {dst_mp4} exceeds 25 MB even at crf=26")


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    """Decode and verify MP4 frame count and resolution via PyAV."""
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def record_episode(
    client: air.MultirotorClient,
    spec: dict,
    plan: dict,
    work: Path,
    spawn_origins: dict,
) -> tuple[list[dict], dict, dict, list[dict]]:
    """Run synchronized closed-loop recording and return frames, join_event, handoff_events, and metrics."""
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    prepare_lighting(client)

    names = list(spec["names"])
    for n in names:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture, overview = setup_cameras(client, spec, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    for step in range(20):
        stamp, agents = read_observations(client, spec, spawn_origins)
        command_fleet(client, spec, plan, agents, 0.0)
        if step in (0, 10, 19):
            read_images(capture, spec, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    c = spec["criteria"]
    targets = spec["targets"]
    target_ids = list(targets.keys())
    sessions = {
        tid: {
            "active_drone": None,
            "prev_az": None,
            "cum_orbit_deg": 0.0,
            "cum_reverse_deg": 0.0,
            "max_radial_err_m": 0.0,
            "first_orbit_start_t_s": None,
            "completed": False,
            "completed_by": None,
            "completed_t_s": None,
        }
        for tid in target_ids
    }
    tower_claimed_t: dict[str, float | None] = dict.fromkeys(target_ids, None)

    frames = []
    reached_phases = {}
    max_concurrency_seen = 0
    all_done_t_s = None
    hold_since = None
    trails_xy = {n: [] for n in names}
    max_frames = int((plan["total_duration_s"] + 2.0) * HZ)

    t_join_plan = float(plan["join_event"]["t_s"])
    h1_target = plan["handoff_events"][0]["assigned_target"]
    h2_target = plan["handoff_events"][1]["assigned_target"]
    live_join_event = None
    live_h1_event = None
    live_h2_event = None

    with ExitStack() as stack:
        sinks = {}
        for s_name, size in STREAM_SIZES.items():
            sinks[s_name] = VideoSink(episode / "video" / s_name, *size, nominal_hz=HZ)
            stack.callback(sinks[s_name].close)

        for idx in range(max_frames):
            stamp, agents = read_observations(client, spec, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(capture, spec, spawn_origins, agents, stamp)
            fm = frame_metrics(spec, agents)
            max_concurrency_seen = max(max_concurrency_seen, fm["max_concurrency_observed"])

            for tid in target_ids:
                if fm["occupancy_by_target"][tid] and tower_claimed_t[tid] is None:
                    tower_claimed_t[tid] = t

            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and (c["default_ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s: {agents[n]}")

            if idx == 0:
                reached_phases["initial_staging_ready"] = {"frame": idx, "t_s": t}

            for tid in target_ids:
                st = sessions[tid]
                if st["completed"]:
                    continue
                tspec = targets[tid]
                t2d = tspec["center_2d_ned_m"]
                r_target = float(tspec["orbit_radius_m"])
                z_target = float(tspec["orbit_z_ned_m"])
                start_pt = tspec["start_point_ned_m"]
                dir_sign = 1.0 if tspec.get("direction", "clockwise") == "clockwise" else -1.0
                min_arc = float(tspec.get("min_orbit_angle_deg", c["min_orbit_angle_deg"]))

                if st["active_drone"] is None:
                    if fm["concurrency_ok_by_target"][tid]:
                        max_arr_spd = float(c.get("start_arrival_speed_mps", 0.30))
                        for n in names:
                            pos = fm["positions"][n]
                            if (
                                math.dist(pos, start_pt) <= c["start_arrival_tol_m"]
                                and fm["speeds_mps"][n] <= max_arr_spd
                            ):
                                yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                                if yaw_err <= c["max_heading_error_deg"]:
                                    r_obs, az_obs = polar_from_target(t2d, pos[:2])
                                    st["active_drone"] = n
                                    st["prev_az"] = az_obs
                                    st["cum_orbit_deg"] = 0.0
                                    st["cum_reverse_deg"] = 0.0
                                    st["max_radial_err_m"] = abs(r_obs - r_target)
                                    if st["first_orbit_start_t_s"] is None:
                                        st["first_orbit_start_t_s"] = t
                                    print(f"ORBIT START {tid} by {n} at t={t:.2f}s (frame={idx})", flush=True)
                                    break
                else:
                    n = st["active_drone"]
                    pos = fm["positions"][n]
                    r_obs, az_obs = polar_from_target(t2d, pos[:2])
                    r_err = abs(r_obs - r_target)
                    alt_err = abs(pos[2] - z_target)
                    yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                    if r_err <= c["max_radial_error_m"] and alt_err <= c["max_altitude_error_m"] and yaw_err <= c["max_heading_error_deg"]:
                        step_signed = dir_sign * wrap_deg(az_obs - st["prev_az"])
                        st["cum_orbit_deg"] += step_signed
                        if step_signed < 0.0:
                            st["cum_reverse_deg"] += -step_signed
                        st["prev_az"] = az_obs
                        st["max_radial_err_m"] = max(st["max_radial_err_m"], r_err)
                        if st["cum_orbit_deg"] >= min_arc - 1e-6 and st["cum_reverse_deg"] <= c["max_reverse_backtrack_deg"]:
                            st["completed"] = True
                            st["completed_by"] = n
                            st["completed_t_s"] = t
                            print(f"ORBIT DONE {tid} by {n} at t={t:.2f}s (arc={st['cum_orbit_deg']:.1f}d)", flush=True)
                    else:
                        st["active_drone"] = None
                        st["prev_az"] = None

            if (
                "phase1_active_orbits" not in reached_phases
                and sessions["T1"]["active_drone"] == "Drone1"
                and sessions["T2"]["active_drone"] == "Drone2"
            ):
                reached_phases["phase1_active_orbits"] = {"frame": idx, "t_s": t}

            if (
                live_join_event is None
                and "phase1_active_orbits" in reached_phases
                and t >= t_join_plan - 1e-6
            ):
                snap1 = _group_state_snapshot(spec, sessions, tower_claimed_t, t)
                live_join_event = {
                    "event": "join_event",
                    "drone": "Drone3",
                    "frame": idx,
                    "t_s": t,
                    "position_world_ned_m": agents["Drone3"]["position_world_ned_m"],
                    "approach_corridor_cleared": True,
                    "active_orbits_at_join": {"GroupA": "T1", "GroupB": "T2"},
                }
                live_h1_event = {
                    "event": "handoff_1",
                    "handoff_index": 1,
                    "drone": "Drone3",
                    "frame": idx,
                    "t_s": t,
                    "assigned_target": h1_target,
                    "progress_check": snap1,
                }
                reached_phases["join_and_handoff_1_logged"] = {"frame": idx, "t_s": t}

            if (
                live_h2_event is None
                and live_h1_event is not None
                and sessions[h1_target]["completed"]
            ):
                snap2 = _group_state_snapshot(spec, sessions, tower_claimed_t, t, excluded_from_remaining={h1_target})
                selected_group = max(snap2.keys(), key=lambda g: snap2[g]["remaining_count"])
                live_h2_event = {
                    "event": "handoff_2",
                    "handoff_index": 2,
                    "drone": "Drone3",
                    "frame": idx,
                    "t_s": t,
                    "selected_group": selected_group,
                    "assigned_target": h2_target,
                    "progress_check": snap2,
                }
                reached_phases["handoff_2_assist_most_remaining"] = {
                    "frame": idx,
                    "t_s": t,
                    "most_rem": snap2[selected_group]["remaining_count"],
                }

            completed_cnt = sum(1 for s in sessions.values() if s["completed"])
            if completed_cnt == len(target_ids) and all_done_t_s is None:
                all_done_t_s = t
                reached_phases["all_towers_orbited"] = {"frame": idx, "t_s": t}

            if all_done_t_s is not None and fm["rally_steady"]:
                hold_since = t if hold_since is None else hold_since
            else:
                hold_since = None
            hold_s = (t - hold_since) if hold_since is not None else 0.0
            if all_done_t_s is not None and hold_s >= c["min_rally_hold_s"] and "full_rally_hold" not in reached_phases:
                reached_phases["full_rally_hold"] = {"frame": idx, "t_s": t}

            images["demo"] = render_demo_frame(
                images, spec, plan, agents, t, reached_phases, sessions,
                max_concurrency_seen=max_concurrency_seen,
                hold_s=hold_s,
                trails_xy=trails_xy,
            )
            for s_name, img in images.items():
                sinks[s_name].add(img.tobytes(), stamp, zero, raw_rgb=True)

            command_fleet(client, spec, plan, agents, t)
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            if idx % 100 == 0:
                print(
                    f"Frame {idx:4d}  t={t:5.2f}s  done={completed_cnt}/5  "
                    f"max_conc={max_concurrency_seen}  min_sep={fm['min_pair_m']:.2f}m",
                    flush=True,
                )
            if all_done_t_s is not None and hold_s >= c["min_rally_hold_s"] + 0.40:
                break
            client.simContinueForTime(STEP)

    handoff_events = [ev for ev in (live_h1_event, live_h2_event) if ev is not None]
    metrics = evaluate(spec, frames, join_event=live_join_event, handoff_events=handoff_events)
    if not metrics["success"]:
        write_json(episode / "failed_metrics.json", metrics)
        raise RuntimeError(
            f"Episode failed evaluation: checks={metrics['checks']} "
            f"join={metrics['join_validation']} h1={metrics['handoff_1_validation']} h2={metrics['handoff_2_validation']} "
            f"rally_hold={metrics['rally_hold_s']:.3f}"
        )
    return frames, live_join_event, handoff_events, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphics-adapter", type=int, default=7)
    parser.add_argument("--port", type=int, default=41605)
    parser.add_argument("--saveddirsuffix", default="cofly_l3_5")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--offline-verify", action="store_true", help="Re-evaluate existing trajectory.json and demo_video.mp4")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec()
    if args.offline_verify:
        frames, join_ev, handoffs = load_trajectory(HERE / "trajectory.json")
        metrics = evaluate(spec, frames, join_event=join_ev, handoff_events=handoffs)
        verify_mp4_stream(HERE / "demo_video.mp4", len(frames), (1920, 1080))
        print(json.dumps({"offline_verify": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    plan = build_dynamic_join_schedule(spec)
    print(f"Dynamic join plan: {plan['assignments']} (duration={plan['total_duration_s']:.2f}s)", flush=True)

    work = Path(tempfile.mkdtemp(prefix="cofly-l3-5-"))
    try:
        with owned_coast_scene(
            spec, work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saved_dir_suffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            probe_coast_clearance(client, spec, plan, work)
            print("Coast UE 0.9m sphere-sweep corridor & overview LOS probe PASS", flush=True)
            frames, join_ev, handoffs, metrics = record_episode(client, spec, plan, work, spawn_origins)

        write_json(HERE / "metrics.json", metrics)
        write_json(HERE / "trajectory.json", {
            "task_id": spec["task_id"],
            "task_slug": spec["task_slug"],
            "scene": spec["scene"],
            "initial_assignments": spec["initial_assignments"],
            "targets": spec["targets"],
            "names": spec["names"],
            "join_event": join_ev,
            "handoff_events": handoffs,
            "frames": frames,
        })
        raw_demo = work / "episode" / "video" / "demo" / "video.mp4"
        transcode_faststart(raw_demo, HERE / "demo_video.mp4")
        verify_mp4_stream(HERE / "demo_video.mp4", len(frames), (1920, 1080))
        print(
            f"L3-5 PASS: frames={len(frames)}, max_conc={metrics['max_concurrency_observed']}, "
            f"min_sep={metrics['min_separation_m']:.2f}m, rally_hold={metrics['rally_hold_s']:.2f}s",
            flush=True,
        )
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
