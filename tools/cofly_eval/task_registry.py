"""Task registry and non-privileged metadata adapter for CoFly-S evaluation suites."""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from functools import cache
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_ROOT = REPO_ROOT / "datasets/multidrone_language/benchmarks"
SERVICE_ROOT = REPO_ROOT / "datasets/multidrone_language/service"

# 9 diverse, visually grounded representative tasks (3 L1 + 3 L2 + 3 L3)
# spanning AirSim UE 5.8.3 (Coast, SoulCity, Forest, CitySample) and
# UnrealZoo UE 5.7 (ContainerYard_Night, AncientRuins), 2..5 drones.
SELECTED_9_TASKS: tuple[str, ...] = (
    "L1-1",
    "L1-3b",
    "L1-8b",
    "L2-9",
    "L2-11",
    "L2-17",
    "L3-1",
    "L3-5",
    "L3-13",
)

# Pure qualitative scene hints with ZERO coordinates, target IDs, or hidden flags.
NON_PRIVILEGED_SCENE_HINTS: dict[str, str] = {
    "coast": "海滨风场场景（含红白灯塔、近岸风机、海岸线与开阔海面）",
    "canyon": "红岩峡谷河道场景（峡谷中央有巨型砂岩柱分隔左右两条河道）",
    "forest": "林间森林空地场景（林间高耸木质瞭望塔及周边林地）",
    "citysample": "现代城市大道装卸区场景（路边划定停泊区及周边城市建筑）",
    "cargo_port": "夜间集装箱货港场景（东坪起降区、多列集装箱垛、货轮与岸桥）",
    "ridge_ruins": "山地古迹遗迹场景（山脊遗迹庭院、石拱门、山坡与西侧平地）",
    "snow_village": "雪地村庄湖畔道路场景（湖畔道路及沿路地标设施）",
}

# Sensitive keys that must NEVER appear in zero-privilege pilot outputs.
PRIVILEGED_KEY_SUBSTRINGS: tuple[str, ...] = (
    "world_ned",
    "ue_cm",
    "ue_origin",
    "task_spec",
    "evaluator",
    "controller",
    "overview_camera",
    "target_berth",
    "berth_states",
    "open_side",
    "blocked_side",
    "passage_mode",
    "marker_azimuth",
    "changed_dock",
    "target_color",
    "expected_stack",
    "stack_colors",
    "alarm_order",
    "landmark_xy",
    "center_2d_ned",
    "center_world",
    "center_ned",
    "look_at_world",
    "anchor_samples",
    "goal_center",
    "scout_goal",
    "follower_goal",
    "verify_station",
    "milestones_zh",
    "milestone_order",
    "phase_order",
    "criteria",
    "semantic_plan",
    "suspects",
    "safe_park",
    "dropout",
    "scene_props",
    "scene_objects",
)


@dataclass
class TaskConfig:
    """Resolved internal benchmark configuration (contains privileged info; never pass directly to pilot)."""

    task_id: str
    task_slug: str
    level: str
    suite_dir: Path
    spec_path: Path
    evaluator_path: Path
    eval_support_tier: str
    backend: str  # "airsim" or "unrealzoo"
    scene_id: str
    map_asset: str
    hz: int
    dt_s: float
    drone_ids: tuple[str, ...]
    prompt_zh: str
    scene_hint: str
    ground_z_ned_m: float
    spawn_poses_ned_m: dict[str, dict[str, Any]]
    camera_mount: dict[str, Any]
    overview_camera: dict[str, Any]
    trajectory_format: str  # "dict" or "list"
    evaluator_cli_style: str
    raw_spec: dict[str, Any] = field(repr=False)
    internal_task: dict[str, Any] = field(repr=False)


def _load_module(mod_name: str, file_path: Path):
    """Import a standalone benchmark module cleanly without polluting global module state."""
    suite_dir = str(file_path.parent)
    added_suite = False
    if suite_dir not in sys.path:
        sys.path.insert(0, suite_dir)
        added_suite = True
    try:
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {file_path}")
        mod = importlib.util.module_from_spec(spec)
        # Register temporarily if helper imports sibling modules by name
        prev_ev = sys.modules.get("evaluator")
        if file_path.name == "evaluator.py":
            sys.modules["evaluator"] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            if file_path.name == "evaluator.py":
                if prev_ev is not None:
                    sys.modules["evaluator"] = prev_ev
                else:
                    sys.modules.pop("evaluator", None)
        return mod
    finally:
        if added_suite and suite_dir in sys.path:
            sys.path.remove(suite_dir)


@cache
def _suite_index() -> dict[str, Path]:
    suites = {}
    for base in sorted(BENCHMARKS_ROOT.glob("cofly_l[123]_*_*")):
        _, level, number, _ = base.name.split("_", 3)
        key = f"{level.upper()}-{number}"
        if (base / "evaluator.py").is_file() or (base / "task.py").is_file():
            suites[key] = base
        for variant in sorted(base.glob("variants/s[23]_*/evaluator.py")):
            suites[f"{key}__{variant.parent.name}"] = variant.parent
    return suites


def _support_tier(key: str, spec: dict[str, Any] | None = None) -> str:
    if spec and ("mission" in spec or "native_patrol" in spec):
        return "requires_dynamic_scene"
    task, _, variant = key.partition("__")
    if task in {"L3-2", "L3-9", "L3-11", "L3-12", "L3-14"} or (
        variant and task in {"L3-10", "L3-13"}
    ):
        return "requires_dynamic_scene"
    if task in {"L3-3", "L3-7", "L3-8"} or (
        variant and task in {"L2-9", "L2-11", "L3-1", "L3-6"}
    ):
        return "partial_static_scene"
    return "full"


def list_supported_tasks() -> list[dict[str, Any]]:
    rows = []
    for key, directory in _suite_index().items():
        spec_file = directory / "task_spec.json"
        spec = (json.loads(spec_file.read_text()) if spec_file.is_file()
                else _load_module("_cofly_task", directory / "task.py").make_task())
        rows.append({
            "task_id": key,
            "task_slug": directory.relative_to(BENCHMARKS_ROOT).as_posix(),
            "level": key.split("-")[0],
            "backend": _detect_backend(spec),
            "scene_id": _detect_scene_id(spec),
            "eval_support_tier": _support_tier(key, spec),
            "selected_9": key in SELECTED_9_TASKS,
        })
    return rows


def _resolve_suite_dir(task_key: str | Path) -> tuple[str, Path]:
    name = str(task_key).strip().lower()
    path = Path(task_key)
    if path.name in {"task.py", "task_spec.json", "evaluator.py"}:
        path = path.parent
    absolute = path.resolve()
    for key, directory in _suite_index().items():
        if name in (key.lower(), str(directory.relative_to(BENCHMARKS_ROOT)).lower()) or absolute == directory:
            return key, directory
    raise KeyError(f"Unknown CoFly-S benchmark task: {task_key!r}")


def _detect_backend(spec: dict[str, Any]) -> str:
    b = str(spec.get("backend") or spec.get("simulator") or "").strip().lower()
    if "unrealzoo" in b:
        return "unrealzoo"
    if "airsim" in b:
        return "airsim"
    sc = spec.get("scene")
    m = spec.get("map") or (sc.get("map") if isinstance(sc, dict) else sc) or ""
    if str(m).startswith("/Game/") or str(m) in {"Coast", "Canyon", "Forest", "Big_City_LVL"}:
        return "airsim"
    return "unrealzoo"


def _detect_map_asset(spec: dict[str, Any]) -> str:
    sc = spec.get("scene")
    if isinstance(sc, dict) and sc.get("map"):
        return str(sc["map"])
    if spec.get("map"):
        return str(spec["map"])
    if isinstance(sc, str):
        return sc
    return "/Game/Map/Big_City_LVL"


def _detect_scene_id(spec: dict[str, Any]) -> str:
    if spec.get("scene_id"):
        return str(spec["scene_id"]).lower()
    sc = spec.get("scene")
    if isinstance(sc, dict) and sc.get("scene_id"):
        return str(sc["scene_id"]).lower()
    m = _detect_map_asset(spec).lower()
    for token, sid in (
        ("coast", "coast"),
        ("canyon", "canyon"),
        ("forest", "forest"),
        ("big_city", "citysample"),
        ("containeryard", "cargo_port"),
        ("ancientruins", "ridge_ruins"),
        ("postsoviet", "snow_village"),
    ):
        if token in m:
            return sid
    return "unknown"


def _detect_evaluator_cli_style(evaluator_path: Path) -> str:
    txt = evaluator_path.read_text(encoding="utf-8")
    if "from native_change import" in txt and "cli(" in txt:
        return "named"
    if "def score_directory(" in txt and "add_argument(" not in txt:
        return "module"
    if "--task-spec" in txt:
        return "named" if "--trajectory" in txt else "score_task_spec"
    if "add_subparsers" in txt and re.search(r'add_parser\(\s*["\']score["\']', txt):
        # Check if score subparser takes "directory" vs "trajectory"
        m = re.search(r'(?:scorer|p_score)\s*=\s*sub\.add_parser\("score".*?\n(.*?)(?:\n\s*args\s*=|\Z)', txt, re.S)
        block = m.group(1) if m else txt
        if '"directory"' in block or "'directory'" in block:
            return "score_dir"
        return "score_traj"
    if 'parser.add_argument("directory"' in txt:
        return "positional_dir"
    return "positional"


def _detect_trajectory_format(suite_dir: Path, evaluator_path: Path) -> str:
    txt = evaluator_path.read_text(encoding="utf-8")
    # The surveyed-corridor scorer requires a frames object even if an older recording is a list.
    if "from review_score import" in txt:
        return "dict"
    tj = suite_dir / "trajectory.json"
    if tj.is_file():
        # Peek first non-whitespace char without loading huge files if possible
        with tj.open("r", encoding="utf-8") as fh:
            head = fh.read(256).lstrip()
        if head.startswith("["):
            return "list"
        if head.startswith("{"):
            return "dict"
    if 'if isinstance(data, list)' in txt or 'if isinstance(raw, list)' in txt:
        return "list"
    return "dict"


def _resolve_internal_task_and_spawns(
    suite_dir: Path,
    raw_spec: dict[str, Any],
    ev_mod: Any,
) -> tuple[dict[str, Any], tuple[str, ...], dict[str, dict[str, Any]], float]:
    """Build internal task dict and resolve exact staging spawn poses per drone."""
    internal_task: dict[str, Any]
    if hasattr(ev_mod, "make_task"):
        try:
            internal_task = ev_mod.make_task()
        except TypeError:
            internal_task = dict(raw_spec)
    elif hasattr(ev_mod, "build_task_manifest"):
        try:
            internal_task = ev_mod.build_task_manifest(raw_spec)
        except TypeError:
            internal_task = dict(raw_spec)
    elif hasattr(ev_mod, "load_task_spec"):
        try:
            internal_task = ev_mod.load_task_spec(suite_dir / "task_spec.json")
        except TypeError:
            internal_task = dict(raw_spec)
    else:
        internal_task = dict(raw_spec)

    t = internal_task
    site = t.get("site", {})
    corridor = t.get("corridor", {})
    staging = t.get("staging", {})
    ground_sources = (site, t.get("bay", {}), staging, corridor, t.get("criteria", {}), t.get("terrain", {}))
    ground_z = next((
        float(source[key]) for source in ground_sources
        for key in ("ground_z_ned_m", "default_ground_z_ned_m", "ridge_courtyard_ground_ned_m")
        if key in source
    ), 0.0)

    agents = t.get("agents")
    names = t.get("names") or getattr(ev_mod, "NAMES", ())
    heading = float(site.get("heading_deg", corridor.get("heading_deg", 0.0)))
    positions = t.get("initial_state", {}).get("spawn_positions_ned_m") or corridor.get("spawn_ned_m")
    milestones = t.get("milestones")
    slots = (
        t.get("default_nominal_phases", {}).get("staging")
        or t.get("stations", {}).get("staging")
        or t.get("stations", {}).get("pre_occlusion")
        or t.get("phases", {}).get("staging")
        or t.get("reference_plan", {}).get("phases", {}).get("staging")
        or t.get("staging_zone", {}).get("staging")
        or (milestones.get("initial_staging") if isinstance(milestones, dict) else None)
    )
    if hasattr(ev_mod, "expected_slot_positions") and "orbit" in t:
        positions = ev_mod.expected_slot_positions(t, float(t["orbit"]["start_az_ned_deg"]))
        heading = float(t["formation"]["fixed_yaw_deg"])
    elif isinstance(agents, dict) and all("start" in a for a in agents.values()):
        slots = {n: a["start"] for n, a in agents.items()}
    elif isinstance(agents, dict) and all("start_ned_m" in a for a in agents.values()):
        positions = {n: a["start_ned_m"] for n, a in agents.items()}
    elif "scout_start_ned_m" in site:
        center = site["follower_staging_center_ned_m"]
        points = [site["scout_start_ned_m"]]
        points.extend([a + b for a, b in zip(center, offset)] for offset in site["follower_staging_offsets_ned_m"])
        positions = {f"Drone{i}": point for i, point in enumerate(points, 1)}
    elif hasattr(ev_mod, "initial_slot_positions") and "initial_azimuths_deg" in t.get("orbit", {}):
        slots = {
            n: {"world_ned_m": pos, "yaw_deg": (t["orbit"]["initial_azimuths_deg"][n] % 360) - 180}
            for n, pos in ev_mod.initial_slot_positions(t).items()
        }
    elif "polar_slots" in staging:
        target = t["target"]
        slots = {
            n: {
                "world_ned_m": ev_mod.polar_point_ned(
                    target["center_2d_ned_m"], a["start_polar"]["radius_m"],
                    a["start_polar"]["az_deg"], target["orbit_z_ned_m"]
                ),
                "yaw_deg": (a["start_polar"]["az_deg"] % 360) - 180,
            }
            for n, a in agents.items()
        }
    elif "slots" in staging:
        slots = dict(zip(names, staging["slots"], strict=True))
    elif "Drone1" in staging:
        slots = staging
    elif "staging_side_offsets_m" in corridor:
        positions = {}
        for n, offset in zip(t["drones"]["names"], corridor["staging_side_offsets_m"], strict=True):
            xy = [
                corridor["origin_ned_m"][i] + corridor["forward_unit_xy"][i] * corridor["upstream_s_m"]
                + corridor["channel_side_unit_xy"][i] * offset for i in range(2)
            ]
            positions[n] = [*xy, corridor["flight_z_ned_m"]]
    elif not positions and "staging_s_m" in corridor:
        start, _, forward, lateral = ev_mod.corridor_axes(t)
        center = start + corridor["staging_s_m"] * forward
        drones = t["drones"]
        offsets = drones["west_lane_offsets_m"] + drones["east_lane_offsets_m"]
        positions = {
            n: [*(center + offset * lateral), corridor["cruise_z_ned_m"]]
            for n, offset in zip(drones["names"], offsets, strict=True)
        }
    elif not slots and not positions and "formations" in t:
        formation = t["formations"].get("diamond_4") or t["formations"]["column"]
        center = site.get("start_center_ned_m") or site["origin_ned_m"]
        positions = {
            n: ev_mod.body_slot_to_ned(center, heading, offset)
            for n, offset in formation["slots_body_m"].items()
        }

    if positions:
        slots = {n: {"world_ned_m": pos, "yaw_deg": heading} for n, pos in positions.items()}
    if not slots:
        raise ValueError(f"Could not resolve initial spawn poses for {suite_dir.name}")
    spawns = {
        n: {"pos_ned_m": list(map(float, slot["world_ned_m"])), "yaw_deg": float(slot.get("yaw_deg", heading))}
        for n, slot in slots.items()
    }
    drone_ids = tuple(spawns)
    return internal_task, drone_ids, spawns, ground_z


def _resolve_camera_mount(spec: dict[str, Any], internal_task: dict[str, Any]) -> dict[str, Any]:
    cam = internal_task.get("camera_mount") or internal_task.get("camera") or spec.get("camera_mount") or spec.get("camera") or {}
    pitch = float(cam.get("pitch_deg", cam.get("mount_pitch_deg", -6.0)))
    hfov = float(cam.get("hfov_deg", 86.0))
    size_px = list(cam.get("size_px", [1280, 720]))
    return {"pitch_deg": pitch, "hfov_deg": hfov, "size_px": size_px}


def _resolve_overview_camera(spec: dict[str, Any], internal_task: dict[str, Any]) -> dict[str, Any]:
    ov = (
        internal_task.get("overview_camera_world")
        or internal_task.get("overview_camera")
        or spec.get("overview_camera")
        or {}
    )
    if "eye_ned_m" in ov and "look_ned_m" in ov:
        eye = [float(v) for v in ov["eye_ned_m"]]
        look = [float(v) for v in ov["look_ned_m"]]
        dx, dy, dz = (b - a for a, b in zip(eye, look))
        yaw = math.degrees(math.atan2(dy, dx))
        pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        return {
            "position_world_ned_m": eye,
            "look_at_world_ned_m": look,
            "rotation_pyr_deg": [pitch, yaw, 0.0],
            "hfov_deg": float(ov.get("hfov_deg", 80.0)),
            "size_px": list(ov.get("size_px", [1280, 720])),
        }
    if "position_world_ned_m" in ov:
        pos = [float(v) for v in ov["position_world_ned_m"]]
        look = [float(v) for v in ov.get("look_at_world_ned_m", ov.get("look_at_ned_m", [0.0, 0.0, 0.0]))]
        dx, dy, dz = (b - a for a, b in zip(pos, look))
        yaw = math.degrees(math.atan2(dy, dx))
        pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        return {
            "position_world_ned_m": pos,
            "look_at_world_ned_m": look,
            "rotation_pyr_deg": list(ov.get("rotation_pyr_deg", [pitch, yaw, 0.0])),
            "hfov_deg": float(ov.get("hfov_deg", 80.0)),
            "size_px": list(ov.get("size_px", [1280, 720])),
        }
    if "ue_cm" in ov:
        ue = ov["ue_cm"]
        pos = [float(ue[0]) / 100.0, float(ue[1]) / 100.0, -float(ue[2]) / 100.0]
        return {
            "position_world_ned_m": pos,
            "ue_cm": [float(v) for v in ue],
            "rotation_pyr_deg": [float(v) for v in ov.get("rotation_pyr_deg", [-25.0, 0.0, 0.0])],
            "hfov_deg": float(ov.get("hfov_deg", 86.0)),
            "size_px": list(ov.get("size_px", [1280, 720])),
        }
    return {
        "position_world_ned_m": [-25.0, 0.0, -35.0],
        "rotation_pyr_deg": [-25.0, 0.0, 0.0],
        "hfov_deg": 80.0,
        "size_px": [1280, 720],
    }


def resolve_task_config(task_key: str | Path) -> TaskConfig:
    task_id, suite_dir = _resolve_suite_dir(task_key)
    spec_path = suite_dir / "task_spec.json"
    evaluator_path = suite_dir / ("evaluator.py" if spec_path.is_file() else "task.py")
    ev_mod = _load_module(f"_cofly_ev_{suite_dir.name}", evaluator_path)
    raw_spec = json.loads(spec_path.read_text()) if spec_path.is_file() else ev_mod.make_task()
    backend = _detect_backend(raw_spec)
    scene_id = _detect_scene_id(raw_spec)
    map_asset = _detect_map_asset(raw_spec)
    internal_task, drone_ids, spawns, ground_z = _resolve_internal_task_and_spawns(suite_dir, raw_spec, ev_mod)
    hz = int(internal_task.get("hz") or raw_spec.get("hz") or (10 if backend == "unrealzoo" else 20))
    level = task_id.split("-")[0]

    prompt_zh = str(
        raw_spec.get("prompt_zh")
        or raw_spec.get("instruction_zh")
        or raw_spec.get("instruction")
        or ""
    ).strip()
    scene_hint = NON_PRIVILEGED_SCENE_HINTS.get(
        scene_id, "三维仿真户外/港口环境（基于机载第一视角图像自主感知导航）"
    )

    return TaskConfig(
        task_id=task_id,
        task_slug=suite_dir.relative_to(BENCHMARKS_ROOT).as_posix(),
        eval_support_tier=_support_tier(task_id, raw_spec),
        level=level,
        suite_dir=suite_dir,
        spec_path=evaluator_path if evaluator_path.name == "task.py" else spec_path,
        evaluator_path=evaluator_path,
        backend=backend,
        scene_id=scene_id,
        map_asset=map_asset,
        hz=hz,
        dt_s=1.0 / hz,
        drone_ids=drone_ids,
        prompt_zh=prompt_zh,
        scene_hint=scene_hint,
        ground_z_ned_m=ground_z,
        spawn_poses_ned_m=spawns,
        camera_mount=_resolve_camera_mount(raw_spec, internal_task),
        overview_camera=_resolve_overview_camera(raw_spec, internal_task),
        trajectory_format="list" if evaluator_path.name == "task.py" else _detect_trajectory_format(suite_dir, evaluator_path),
        evaluator_cli_style="jsonl" if evaluator_path.name == "task.py" else _detect_evaluator_cli_style(evaluator_path),
        raw_spec=raw_spec,
        internal_task=internal_task,
    )
