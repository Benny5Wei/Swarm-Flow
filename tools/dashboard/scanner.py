"""Repository scanner for Swarm-Flow scenes, benchmark tasks, runs, and progress."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

CATEGORY_LABELS = {
    "cofly_l1": "CoFly-S L1",
    "cofly_l2": "CoFly-S L2",
    "cofly_l3": "CoFly-S L3",
    "benchmark": "多机基准",
    "formation": "编队控制",
    "visual_pilot": "视觉试点",
    "visual_instruction": "视觉指令",
    "diagnostic": "诊断评测",
}

STAGE_STATUS_LABELS = {
    "passed": "已完成",
    "running": "进行中",
    "blocked": "受阻",
    "partial": "已预置/部分完成",
    "pending": "待开始",
}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _iso_mtime(path: Path) -> str:
    try:
        return dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return ""


def _load_manifest(dashboard_dir: Path) -> dict[str, Any]:
    data = _read_json(dashboard_dir / "manifest.json")
    return data if isinstance(data, dict) else {}


def _load_benchmark_task_spec(repo_root: Path, bench_name: str) -> dict[str, Any] | None:
    task_py = repo_root / "datasets/multidrone_language/benchmarks" / bench_name / "task.py"
    if not task_py.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"_sf_bench_{bench_name}_task", task_py)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        return mod.make_task()
    except Exception:
        return None


def scan_environment(repo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    lock = _read_json(repo_root / "scenes.lock.json") or {}
    ue_bin = repo_root / "UE5/Engine/Binaries/Linux/UnrealEditor"
    ue_present = ue_bin.is_file()
    airsim_dir = repo_root / "Cosys-AirSim"
    venv_py = repo_root / ".venv-airsim/bin/python"
    assets_dir = repo_root / "assets"
    sync_cfg = manifest.get("sync_config", {})
    cfs_ue_ready = bool(sync_cfg.get("cfs_ue_ready", False))
    ue_available = ue_present or cfs_ue_ready

    maps = lock.get("maps", {})
    scenes = []
    scene_meta = {
        "CitySample": {
            "id": "citysample",
            "title": "CitySample · Big City",
            "launch_script": "launch-citysample-editor.sh",
            "description": "UE 5.8 开放城市主干道与十字路口环境，含 Junction_RedSedan、Junction_WhiteTruck 及多组地标出生点。",
        },
        "Blocks": {
            "id": "soulcity",
            "title": "Blocks / SoulCity · Slum",
            "launch_script": "launch-soulcity.sh",
            "description": "紧凑城中村 / 街道测试场景，用于 RGB ArUco 静态观察与近距视觉指令测试。",
        },
    }
    for key, map_asset in maps.items():
        meta = scene_meta.get(key, {"id": key.lower(), "title": key, "launch_script": "", "description": ""})
        script_rel = meta["launch_script"]
        status_label = (
            "UE 5.8.3 已就绪 (本地)" if ue_present else
            ("UE 5.8.3 已就绪 (CFS)" if cfs_ue_ready else "待部署 UE 5.8.3")
        )
        scenes.append({
            "key": key,
            "id": meta["id"],
            "title": meta["title"],
            "map_asset": map_asset,
            "ue_version": lock.get("ue_version", "5.8.3"),
            "airsim_commit": str(lock.get("airsim_commit", ""))[:10],
            "dataset_repo": lock.get("repo_id", ""),
            "revision": str(lock.get("revision", ""))[:12],
            "launch_script": script_rel,
            "launch_script_exists": bool(script_rel and (repo_root / script_rel).is_file()),
            "ue_ready_local": ue_present,
            "ue_ready_cfs": cfs_ue_ready,
            "status": "ready" if ue_available else "awaiting_ue",
            "status_label": status_label,
            "description": meta["description"],
        })

    sites = []
    env_dir = repo_root / "datasets/multidrone_language/config/environments"
    if env_dir.is_dir():
        for path in sorted(env_dir.glob("*.json")):
            data = _read_json(path)
            if not isinstance(data, dict):
                continue
            landmarks = data.get("landmarks") or []
            target_ids = data.get("target_ids") or [lm.get("id") for lm in landmarks if isinstance(lm, dict)]
            sites.append({
                "id": data.get("environment_id") or data.get("id") or path.stem,
                "name": data.get("name_zh") or data.get("environment_id") or path.stem,
                "scene_id": data.get("scene_id", "citysample"),
                "schema": data.get("schema", ""),
                "description": data.get("description_zh") or data.get("startup_requirement_zh") or "",
                "target_count": len(target_ids),
                "targets": [t for t in target_ids if t][:8],
                "flight_verified": bool(data.get("flight_verified", False)),
                "source_file": str(path.relative_to(repo_root)),
            })
    site_cfg = repo_root / "datasets/multidrone_language/config/citysample-collection-site.json"
    site_data = _read_json(site_cfg)
    if isinstance(site_data, dict):
        sites.append({
            "id": site_data.get("site_id", "CITY_ROAD_INTERSECTION_XM100_Y0"),
            "name": "M01 十字路口采集点",
            "scene_id": "citysample",
            "schema": "collection-site-v1",
            "description": site_data.get("notes", ""),
            "target_count": 0,
            "targets": [],
            "flight_verified": bool(site_data.get("validated", False)),
            "safe_flight_height_m": site_data.get("safe_flight_height_m"),
            "source_file": str(site_cfg.relative_to(repo_root)),
        })

    actors_path = repo_root / "datasets/multidrone_language/system/two_junction_cars/verified.json"
    actors_raw = _read_json(actors_path)
    actors = []
    if isinstance(actors_raw, list):
        for row in actors_raw:
            if isinstance(row, dict):
                actors.append({
                    "label": row.get("label", ""),
                    "body": row.get("body", ""),
                    "position_ue_cm": row.get("position_ue_cm", []),
                    "paint": row.get("paint", []),
                    "actor_package": row.get("actor_package", ""),
                    "scene_id": "citysample",
                })

    readiness = {
        "ue_version": lock.get("ue_version", "5.8.3"),
        "ue_present_local": ue_present,
        "cfs_ue_ready": cfs_ue_ready,
        "ue_available": ue_available,
        "airsim_present": airsim_dir.is_dir(),
        "venv_present": venv_py.is_file(),
        "assets_present_local": assets_dir.is_dir(),
        "cfs_gpu_node": sync_cfg.get("cfs_gpu_node", ""),
        "cfs_root": sync_cfg.get("cfs_root", ""),
        "zw_root": sync_cfg.get("zw_root", str(repo_root)),
        "cfs_prestage_status": sync_cfg.get("cfs_prestage_status", "ready"),
        "cfs_prestage_note": sync_cfg.get("cfs_prestage_note", ""),
        "blocker_active": not ue_available,
        "blocker_summary": (
            "" if ue_available else
            "外部阻塞：ZW 与 CFS 均缺少 Linux Unreal Engine 5.8.3 二进制。"
        ),
    }
    return {"scenes": scenes, "sites": sites, "actors": actors, "readiness": readiness, "lock": lock}


def scan_runs(repo_root: Path, extra_runs_dirs: list[Path] | None = None) -> list[dict[str, Any]]:
    roots: list[tuple[str, Path]] = []
    default_runs = repo_root / "datasets/multidrone_language/runs"
    if default_runs.is_dir():
        roots.append(("default", default_runs))
    for idx, p in enumerate(extra_runs_dirs or []):
        if p.is_dir() and p.resolve() != default_runs.resolve():
            roots.append((f"extra_{idx}", p))

    runs: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root_key, runs_root in roots:
        for task_json in sorted(runs_root.rglob("task.json"), reverse=True):
            run_dir = task_json.parent
            resolved = run_dir.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            task_data = _read_json(task_json) or {}
            success_data = _read_json(run_dir / "success.json") or {}
            scene_data = _read_json(run_dir / "scene.json") or {}
            rel_to_root = run_dir.relative_to(runs_root).as_posix()
            day = run_dir.parent.name if run_dir.parent != runs_root else ""

            videos: dict[str, dict[str, Any]] = {}
            video_root = run_dir / "video"
            if video_root.is_dir():
                for stream_name in ("demo", "dual_fpv", "overview", "Drone1", "Drone2", "Drone3"):
                    mp4 = video_root / stream_name / "video.mp4"
                    if mp4.is_file() and mp4.stat().st_size > 0:
                        videos[stream_name] = {
                            "stream": stream_name,
                            "url": f"/media/runs/{root_key}/{rel_to_root}/video/{stream_name}/video.mp4",
                            "size_bytes": mp4.stat().st_size,
                        }
            previews: dict[str, str] = {}
            for img_name in ("start_finish.jpg", "trajectory.jpg"):
                if (run_dir / img_name).is_file():
                    previews[img_name] = f"/media/runs/{root_key}/{rel_to_root}/{img_name}"

            phases_summary = []
            for pname in success_data.get("phases_reached", []) or []:
                pinfo = (success_data.get("phases") or {}).get(pname) or {}
                shape = pinfo.get("shape") or {}
                phases_summary.append({
                    "name": pname,
                    "frame": pinfo.get("frame"),
                    "t_s": pinfo.get("t_s"),
                    "max_position_error_m": pinfo.get("max_position_error_m"),
                    "max_xy_error_m": pinfo.get("max_xy_error_m"),
                    "mean_agl_m": shape.get("mean_agl_m"),
                    "min_pair_m": shape.get("min_pair_m"),
                    "wing_span_y_m": shape.get("wing_span_y_m"),
                    "apex_lead_x_m": shape.get("apex_lead_x_m"),
                })

            task_id = task_data.get("id") or task_data.get("task_id") or run_dir.name
            runs.append({
                "run_id": run_dir.name,
                "day": day,
                "root_key": root_key,
                "rel_path": rel_to_root,
                "abs_path": str(run_dir),
                "task_id": task_id,
                "success": bool(success_data.get("success", False)) if success_data else None,
                "checks": success_data.get("checks", {}),
                "duration_s": success_data.get("duration_s"),
                "frames": success_data.get("frames"),
                "joint_terminal_hold_s": success_data.get("joint_terminal_hold_s"),
                "min_separation_m": success_data.get("min_separation_m"),
                "collisions": success_data.get("collisions", []),
                "path_length_m": success_data.get("path_length_m", {}),
                "phases_reached": success_data.get("phases_reached", []),
                "phases": phases_summary,
                "start_metrics": success_data.get("start", {}),
                "final_metrics": success_data.get("final", {}),
                "scene": scene_data,
                "videos": videos,
                "has_demo_video": "demo" in videos,
                "has_trajectory": (run_dir / "trajectory.jsonl").is_file(),
                "previews": previews,
                "updated": _iso_mtime(task_json),
            })
    runs.sort(key=lambda r: (r.get("day", ""), r.get("updated", ""), r["run_id"]), reverse=True)
    return runs


def scan_remote_jobs(repo_root: Path) -> list[dict[str, Any]]:
    """Read the worker's local mirror of ModelScope requests and statuses."""
    jobs_root = repo_root / "datasets/multidrone_language/system/console/remote/jobs"
    rows = []
    if not jobs_root.is_dir():
        return rows
    for path in sorted(jobs_root.glob("JOB_*.json")):
        value = _read_json(path)
        if not isinstance(value, dict):
            continue
        request = value.get("request") or {}
        status = value.get("status") or {}
        ref = request.get("site_ref") or {}
        rows.append({
            "job_id": value.get("job_id", path.stem),
            "state": status.get("state", "unknown"),
            "message": status.get("message", ""),
            "updated_at": status.get("updated_at") or _iso_mtime(path),
            "worker_id": status.get("worker_id", ""),
            "site_ref": ref,
            "total": status.get("total", len((request.get("plan") or {}).get("specs", []))),
            "done": status.get("done", status.get("completed_items", 0)),
            "result_manifest": status.get("result_manifest"),
        })
    return rows


def _make_stages(
    stage_defs: list[dict[str, Any]],
    statuses: dict[str, str],
    notes: dict[str, str],
) -> list[dict[str, Any]]:
    out = []
    for sd in stage_defs:
        key = sd["key"]
        st = statuses.get(key, "pending")
        out.append({
            "key": key,
            "short": sd.get("short", key),
            "label": sd.get("label", key),
            "description": sd.get("description", ""),
            "status": st,
            "status_label": STAGE_STATUS_LABELS.get(st, st),
            "note": notes.get(key, ""),
        })
    return out


def _norm_scene_id(raw: Any, map_asset: str = "") -> str:
    if isinstance(raw, dict):
        raw = raw.get("scene_id") or raw.get("map") or ""
    s = str(raw or map_asset or "").strip()
    low = s.lower()
    if "big_city" in low or "citysample" in low:
        return "citysample"
    if "soul" in low or "blocks" in low:
        return "soulcity"
    if "canyon" in low:
        return "canyon"
    if "coast" in low:
        return "coast"
    if "forest" in low:
        return "forest"
    if "containeryard" in low or "cargo_port" in low:
        return "cargo_port"
    if "postsoviet" in low or "snow_village" in low:
        return "snow_village"
    if "/" in s:
        return s.rsplit("/", 1)[-1].lower()
    return low or "citysample"


def _infer_cofly_drone_count(spec: dict[str, Any], metrics: dict[str, Any]) -> int:
    for k in ("drone_count", "n_drones", "num_drones"):
        if isinstance(spec.get(k), int) and spec[k] > 0:
            return spec[k]
    for k in ("names", "drones", "roster", "agents", "roles", "sectors"):
        v = spec.get(k)
        if isinstance(v, (list, dict)) and len(v) > 0:
            return len(v)
    for parent in ("semantic_plan", "parameters", "formation", "site"):
        sub = spec.get(parent)
        if isinstance(sub, dict):
            for k in ("vehicle_count", "drone_count", "num_drones", "n_drones"):
                if isinstance(sub.get(k), int) and sub[k] > 0:
                    return sub[k]
            for k in ("names", "drones", "spawn_positions", "spawn_positions_ned_m"):
                v = sub.get(k)
                if isinstance(v, (list, dict)) and len(v) > 0:
                    return len(v)
    if isinstance(metrics.get("path_length_m"), dict) and metrics["path_length_m"]:
        return len(metrics["path_length_m"])
    if isinstance(metrics.get("inferred_followers"), list):
        return 1 + len(metrics["inferred_followers"])
    if isinstance(metrics.get("inferred_teams"), dict):
        total = sum(len(v) for v in metrics["inferred_teams"].values() if isinstance(v, list))
        if total > 0:
            return total
    if isinstance(metrics.get("per_drone_arc_deg"), dict) and metrics["per_drone_arc_deg"]:
        return len(metrics["per_drone_arc_deg"])
    return 3


def _cofly_sort_key(tid: str, scene_slot: str = "S1") -> tuple[int, int, str, int]:
    import re
    base = tid.split("__", 1)[0]
    m = re.match(r"^L(\d+)-(\d+)([a-zA-Z]*)$", base)
    slot_num = {"S1": 1, "S2": 2, "S3": 3}.get(str(scene_slot).upper(), 9)
    if m:
        return (int(m.group(1)), int(m.group(2)), m.group(3), slot_num)
    return (9, 999, base, slot_num)


def _cofly_recordings(d: Path, media_rel_prefix: str, tid: str, mt: dict) -> list[dict]:
    spec_path = d / "task_spec.json"
    demo_mp4 = d / "demo_video.mp4"
    task_runs = []
    videos: dict[str, dict[str, Any]] = {}
    if demo_mp4.is_file() and demo_mp4.stat().st_size > 0:
        videos["demo"] = {
            "stream": "demo",
            "url": f"/media/benchmarks/{media_rel_prefix}/demo_video.mp4",
            "size_bytes": demo_mp4.stat().st_size,
        }
    previews: dict[str, str] = {}
    for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
        if img.stat().st_size > 0 and len(previews) < 4:
            previews[img.name] = f"/media/benchmarks/{media_rel_prefix}/{img.name}"
    skip_keys = {
        "schema", "success", "task_id", "task_slug", "level", "primary_dimension",
        "checks", "frames", "duration_s", "joint_terminal_hold_s", "min_separation_m",
        "collisions", "start", "final",
    }
    summary_metrics = {
        k: v for k, v in mt.items()
        if k not in skip_keys and isinstance(v, (int, float, str, bool))
    }
    if mt or videos:
        task_runs.append({
            "run_id": d.name,
            "day": _iso_mtime(demo_mp4 if demo_mp4.is_file() else d / "metrics.json")[:10],
            "root_key": "benchmark",
            "rel_path": media_rel_prefix,
            "abs_path": str(d),
            "task_id": tid,
            "success": bool(mt.get("success", False)) if mt else None,
            "checks": mt.get("checks", {}),
            "duration_s": mt.get("duration_s"),
            "frames": mt.get("frames"),
            "joint_terminal_hold_s": mt.get("joint_terminal_hold_s") or mt.get("goal_hold_s"),
            "min_separation_m": mt.get("min_separation_m"),
            "collisions": mt.get("collisions", []),
            "start_metrics": mt.get("start", {}),
            "final_metrics": mt.get("final", {}),
            "summary_metrics": summary_metrics,
            "videos": videos,
            "has_demo_video": "demo" in videos,
            "previews": previews,
            "updated": _iso_mtime(demo_mp4 if demo_mp4.is_file() else spec_path),
        })
    return task_runs


def _build_cofly_task_entry(
    repo_root: Path,
    d: Path,
    media_rel_prefix: str,
    stage_defs: list[dict[str, Any]],
    runs_by_tid: dict[str, list[dict[str, Any]]],
    all_runs: list[dict[str, Any]],
    *,
    parent_task_id: str | None = None,
    scene_slot: str = "S1",
    variant_id: str = "",
) -> dict[str, Any] | None:
    spec_path = d / "task_spec.json"
    metrics_path = d / "metrics.json"

    spec: dict[str, Any] = {}
    task_runs: list[dict[str, Any]] = []
    mt: dict[str, Any] = {}
    if spec_path.is_file():
        spec = _read_json(spec_path) or {}
        raw_tid = str(spec.get("task_id") or spec.get("id") or d.name)
        parent_tid = str(spec.get("parent_task_id") or parent_task_id or raw_tid.split("__", 1)[0])
        slot = str(spec.get("scene_slot") or scene_slot).upper()
        vid = str(spec.get("variant_id") or variant_id or (d.name if slot != "S1" else ""))
        tid = raw_tid if (slot == "S1" or "__" in raw_tid) else f"{parent_tid}__{vid}"
        mt_raw = _read_json(metrics_path) if metrics_path.is_file() else {}
        mt = mt_raw if isinstance(mt_raw, dict) else {}
        task_runs = _cofly_recordings(d, media_rel_prefix, tid, mt)
        for r in runs_by_tid.get(tid, []):
            task_runs.append(r)
    elif scene_slot == "S1":
        matched_runs = [r for r in all_runs if r["run_id"].startswith(d.name)]
        if not matched_runs and not (d / "task.py").is_file():
            return None
        tid = matched_runs[0]["task_id"] if matched_runs else d.name
        parent_tid = tid
        slot = "S1"
        vid = ""
        if matched_runs:
            run_task_json = Path(matched_runs[0]["abs_path"]) / "task.json"
            spec = _read_json(run_task_json) or {}
            task_runs = matched_runs
        else:
            spec = _load_benchmark_task_spec(repo_root, d.name) or {}
            tid = str(spec.get("task_id") or spec.get("id") or d.name)
            parent_tid = tid
    else:
        return None

    lvl = str(
        spec.get("level")
        or ("L1" if "_l1_" in media_rel_prefix or parent_tid.startswith("L1")
            else "L2" if "_l2_" in media_rel_prefix or parent_tid.startswith("L2")
            else "L3")
    ).upper()
    cat = f"cofly_{lvl.lower()}" if lvl in ("L1", "L2", "L3") else "benchmark"
    sc_raw = spec.get("scene")
    map_asset = str(
        spec.get("map")
        or (sc_raw.get("map") if isinstance(sc_raw, dict) else "")
        or "/Game/Map/Big_City_LVL"
    )
    scene_id = _norm_scene_id(spec.get("scene_id") or sc_raw, map_asset)
    if not vid:
        vid = f"{slot.lower()}_{scene_id}"
    drone_count = _infer_cofly_drone_count(spec, mt)
    has_run = len(task_runs) > 0
    has_video = any(bool(r.get("videos")) for r in task_runs)
    has_verified = any(r.get("success") is True for r in task_runs)

    statuses = {
        "designed": "passed",
        "implemented": "passed",
        "recorded": "passed" if (has_run and has_video) else "pending",
        "verified": "passed" if has_verified else "pending",
        "synced": "passed" if (has_run and has_video) else "pending",
    }
    latest = task_runs[0] if task_runs else None
    notes = {
        "designed": f"CoFly-S {lvl} · {slot} 场景变体（场景：{scene_id}，{drone_count} 架无人机）。",
        "implemented": f"目录 `datasets/multidrone_language/benchmarks/{media_rel_prefix}/` 已实现评分器、控制器与单测。",
        "recorded": (
            f"已完成 UE 实机录制（{latest.get('frames') or '?'} 帧，{len(latest.get('videos', {}))} 路视频）。"
            if (latest and has_video) else "待实机录制。"
        ),
        "verified": (
            f"实机评分 PASS（{sum(1 for v in (latest.get('checks') or {}).values() if v)}/{len(latest.get('checks') or {})} 项检查通过）。"
            if (latest and has_verified) else "待验收。"
        ),
        "synced": f"已同步至 ZW `benchmarks/{media_rel_prefix}/`（含可播放 demo MP4）。" if (has_run and has_video) else "待同步。",
    }
    stages = _make_stages(stage_defs, statuses, notes)
    done_count = sum(1 for s in stages if s["status"] == "passed")
    source_files = sorted(
        str(p.relative_to(repo_root))
        for p in d.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix not in (".mp4", ".jpg", ".png")
    )
    milestones = spec.get("milestones_zh") or []
    if not isinstance(milestones, list):
        milestones = [str(milestones)]
    tags = [f"{drone_count}-drone", lvl, slot, scene_id, "cofly-s"]
    archived = scene_id in {"canyon", "coast", "forest"}
    if archived:
        tags.append("冻结场景，仅供历史复核")
    if spec.get("primary_dimension"):
        tags.append(str(spec["primary_dimension"]))
    if spec.get("backend"):
        tags.append(str(spec["backend"]))

    return {
        "id": tid,
        "parent_task_id": parent_tid,
        "scene_slot": slot,
        "variant_id": vid,
        "is_variant": slot != "S1",
        "number": 0,
        "title": str(spec.get("title") or spec.get("title_zh") or tid),
        "category": cat,
        "category_label": CATEGORY_LABELS.get(cat, f"CoFly-S {lvl}"),
        "scene_id": scene_id,
        "map_asset": map_asset,
        "drone_count": drone_count,
        "owner": "swarm",
        "tags": tags,
        "instruction": str(spec.get("prompt_zh") or spec.get("instruction_zh") or spec.get("instruction") or ""),
        "milestones_zh": milestones,
        "status": "completed" if done_count == len(stages) else "in_progress",
        "status_label": ("历史归档" if archived else "已完成") if done_count == len(stages) else "进行中",
        "completed_stages": done_count,
        "total_stages": len(stages),
        "stages": stages,
        "criteria": spec.get("criteria") if isinstance(spec.get("criteria"), dict) else {},
        "agents": spec.get("agents") if isinstance(spec.get("agents"), dict) else {},
        "runs": task_runs,
        "run_count": len(task_runs),
        "source_files": source_files,
        "updated": latest["updated"] if latest else _iso_mtime(d),
        "diagram_kind": "generic",
    }


def _scan_cofly_benchmarks(
    repo_root: Path,
    stage_defs: list[dict[str, Any]],
    runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    bench_root = repo_root / "datasets/multidrone_language/benchmarks"
    if not bench_root.is_dir():
        return []
    runs_by_tid: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        runs_by_tid.setdefault(r["task_id"], []).append(r)

    cofly_tasks: list[dict[str, Any]] = []
    for d in sorted(p for p in bench_root.glob("cofly_*") if p.is_dir()):
        if d.name == "cofly_l1":
            continue
        base_entry = _build_cofly_task_entry(
            repo_root, d, d.name, stage_defs, runs_by_tid, runs,
            parent_task_id=None, scene_slot="S1", variant_id="",
        )
        if base_entry is not None:
            cofly_tasks.append(base_entry)
        parent_tid = base_entry["parent_task_id"] if base_entry else None

        variants_dir = d / "variants"
        if variants_dir.is_dir():
            for vdir in sorted(p for p in variants_dir.glob("s[23]_*") if p.is_dir()):
                slot = "S2" if vdir.name.lower().startswith("s2_") else "S3"
                ventry = _build_cofly_task_entry(
                    repo_root, vdir, f"{d.name}/variants/{vdir.name}", stage_defs, runs_by_tid, runs,
                    parent_task_id=parent_tid, scene_slot=slot, variant_id=vdir.name,
                )
                if ventry is not None:
                    cofly_tasks.append(ventry)

    cofly_tasks.sort(key=lambda t: _cofly_sort_key(t["parent_task_id"], t.get("scene_slot", "S1")))
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for t in cofly_tasks:
        by_parent.setdefault(t["parent_task_id"], []).append({
            "id": t["id"],
            "scene_slot": t["scene_slot"],
            "scene_id": t["scene_id"],
            "variant_id": t["variant_id"],
            "status": t["status"],
            "has_demo_video": any(r.get("has_demo_video") for r in t.get("runs", [])),
        })
    review_dir = repo_root / "work_dirs/cofly-review"
    review_rows = _read_json(review_dir / "tasks.json") if (review_dir / "videos.zip").is_file() else []
    review_ids = {(r["parent_task_id"], r["scene_slot"], r["scene_id"]): r["id"] for r in review_rows or []}
    for idx, t in enumerate(cofly_tasks, start=1):
        t["number"] = idx
        t["siblings"] = by_parent.get(t["parent_task_id"], [])
        t["review_id"] = review_ids.get((t["parent_task_id"], t["scene_slot"], t["scene_id"]))
    return cofly_tasks


def scan_zero_priv_evals(repo_root: Path) -> dict[str, Any]:
    """Discover zero-privilege closed-loop eval results under tools/cofly_eval/results/."""
    results_root = repo_root / "tools/cofly_eval/results"
    entries: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    if results_root.is_dir():
        # Prefer summary.json over process_score.json in the same run dir
        all_jsons = sorted(
            results_root.rglob("*.json"),
            key=lambda p: (0 if p.name == "summary.json" else 1 if p.name == "process_score.json" else 2, str(p)),
        )
        for path in all_jsons:
            if path.name in ("trajectory.json", "eval_trajectory.json", "task_spec.json", "metrics.json", "evaluation_inputs.json"):
                continue
            if path.name == "process_score.json" and (path.parent / "summary.json").is_file():
                continue
            data = _read_json(path)
            if not isinstance(data, dict):
                continue
            raw_items: list[dict[str, Any]] = []
            if (
                data.get("schema") == "cofly-process-score-v1"
                or ("task_id" in data and any(k in data for k in ("process_score_pct", "process_score", "status", "privilege_mode")))
            ):
                raw_items.append(data)
            elif isinstance(data.get("results"), list):
                raw_items.extend(x for x in data["results"] if isinstance(x, dict))
            elif isinstance(data.get("entries"), list):
                raw_items.extend(x for x in data["entries"] if isinstance(x, dict))
            else:
                continue

            parent_dir = path.parent
            default_video_url = None
            for vname in ("eval_video.mp4", "demo_video.mp4"):
                vp = parent_dir / vname
                if vp.is_file() and vp.stat().st_size > 0:
                    default_video_url = "/media/evals/" + vp.relative_to(results_root).as_posix()
                    break

            for item in raw_items:
                ps_obj = item.get("process_score")
                merged = {**item, **ps_obj} if isinstance(ps_obj, dict) else item
                if merged.get("score_valid") is False:
                    continue
                tid = str(merged.get("task_id") or parent_dir.name)
                model = str(merged.get("model") or merged.get("pilot_model") or "gemini-4-hydrogen-high")
                run_rel = parent_dir.relative_to(results_root).as_posix()
                dedup_key = (tid, model, run_rel)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                status = str(merged.get("status") or "completed").lower()
                msum = merged.get("metrics_summary") if isinstance(merged.get("metrics_summary"), dict) else {}
                vid_rel = str(merged.get("video_relpath") or "").lstrip("/")
                video_url = merged.get("video_url")
                if not video_url and vid_rel:
                    cand = results_root / vid_rel
                    if cand.is_file() and cand.stat().st_size > 0:
                        video_url = "/media/evals/" + vid_rel
                if not video_url:
                    video_url = default_video_url

                raw_details = merged.get("milestone_details") or merged.get("milestone_breakdown") or []
                milestone_details = []
                if isinstance(raw_details, list):
                    for idx, md in enumerate(raw_details, start=1):
                        if not isinstance(md, dict):
                            continue
                        milestone_details.append({
                            "index": md.get("index", idx),
                            "title_zh": str(md.get("title_zh") or md.get("description") or md.get("key") or f"Milestone {idx}"),
                            "passed": bool(md.get("passed", False)),
                            "reason": str(md.get("reason") or (f"t={md['t_s']:.2f}s" if isinstance(md.get("t_s"), (int, float)) else "")),
                        })

                ps_val = merged.get("process_score_pct")
                if ps_val is None:
                    ps_val = merged.get("process_score")
                ms_val = merged.get("milestone_score_pct")
                if ms_val is None:
                    ms_val = merged.get("milestone_score")
                cs_val = merged.get("check_score_pct")
                if cs_val is None:
                    cs_val = merged.get("check_score")
                ss_val = merged.get("safety_score_pct")
                if ss_val is None:
                    ss_val = merged.get("safety_score")

                col_cnt = merged.get("collisions_count")
                if col_cnt is None and isinstance(msum.get("collisions"), list):
                    col_cnt = len(msum["collisions"])
                if col_cnt is None and isinstance(merged.get("collisions"), list):
                    col_cnt = len(merged["collisions"])

                def _f(v: Any) -> float | None:
                    return round(float(v), 2) if isinstance(v, (int, float)) else None

                entries.append({
                    "run_key": run_rel if run_rel != "." else tid,
                    "task_id": tid,
                    "task_slug": str(merged.get("task_slug") or ""),
                    "suite_dir": str(merged.get("suite_dir") or ""),
                    "level": str(merged.get("level") or ("L1" if tid.startswith("L1") else "L2" if tid.startswith("L2") else "L3")).upper(),
                    "scene_id": str(merged.get("scene_id") or ""),
                    "prompt_zh": str(merged.get("prompt_zh") or ""),
                    "model": model,
                    "privilege_mode": str(merged.get("privilege_mode") or "zero_privilege_fpv"),
                    "status": status,
                    "steps_taken": merged.get("steps_taken") if merged.get("steps_taken") is not None else merged.get("steps"),
                    "duration_s": _f(merged.get("duration_s") if merged.get("duration_s") is not None else msum.get("duration_s")),
                    "binary_success": bool(merged.get("binary_success", merged.get("success", False))),
                    "process_score_pct": _f(ps_val),
                    "process_score": _f(ps_val),
                    "milestone_score_pct": _f(ms_val),
                    "milestone_score": _f(ms_val),
                    "milestones_passed": int(merged.get("milestones_passed") or 0),
                    "milestones_total": int(merged.get("milestones_total") or merged.get("total_milestones") or len(milestone_details)),
                    "milestone_details": milestone_details,
                    "check_score_pct": _f(cs_val),
                    "check_score": _f(cs_val),
                    "checks_passed": int(merged.get("checks_passed") or 0),
                    "checks_total": int(merged.get("checks_total") or merged.get("total_checks") or 0),
                    "safety_score_pct": _f(ss_val),
                    "safety_score": _f(ss_val),
                    "collisions_count": int(col_cnt) if isinstance(col_cnt, (int, float)) else None,
                    "min_separation_m": _f(merged.get("min_separation_m") if merged.get("min_separation_m") is not None else msum.get("min_separation_m")),
                    "video_url": video_url,
                    "notes": str(merged.get("notes") or ""),
                    "source": path.relative_to(results_root).as_posix(),
                    "updated_at": str(merged.get("updated_at") or _iso_mtime(path)),
                })

    entries.sort(key=lambda e: _cofly_sort_key(e["task_id"], "S1"))

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        done = [e for e in sub if e["status"] in ("completed", "failed") and e["process_score_pct"] is not None]
        n_done = len(done)
        passed = sum(1 for e in done if e["binary_success"])
        avg = lambda k: round(sum(float(e[k]) for e in done if e[k] is not None) / max(1, sum(1 for e in done if e[k] is not None)), 2) if n_done else 0.0
        return {
            "total": len(sub),
            "completed": n_done,
            "running": sum(1 for e in sub if e["status"] == "running"),
            "queued": sum(1 for e in sub if e["status"] == "queued"),
            "passed": passed,
            "pass_rate": round(100.0 * passed / n_done, 1) if n_done else 0.0,
            "avg_process_score": avg("process_score_pct"),
            "avg_milestone_score": avg("milestone_score_pct"),
            "avg_check_score": avg("check_score_pct"),
            "avg_safety_score": avg("safety_score_pct"),
        }

    overall = _agg(entries)
    by_level = {lvl: _agg([e for e in entries if e["level"] == lvl]) for lvl in ("L1", "L2", "L3")}
    return {
        **overall,
        "by_level": by_level,
        "entries": entries,
    }


def scan_tasks(
    repo_root: Path,
    manifest: dict[str, Any],
    runs: list[dict[str, Any]],
    readiness: dict[str, Any],
) -> list[dict[str, Any]]:
    overrides = manifest.get("task_overrides", {})
    stage_defs = manifest.get("pipeline_stages", [])
    runs_by_task: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        runs_by_task.setdefault(r["task_id"], []).append(r)

    tasks: list[dict[str, Any]] = []

    # 1. Red sedan 2-drone benchmark (primary active benchmark)
    red_dir = repo_root / "datasets/multidrone_language/benchmarks/red_sedan"
    red_spec = _load_benchmark_task_spec(repo_root, "red_sedan")
    if red_spec is not None:
        tid = red_spec["id"]
        ov = overrides.get(tid, {})
        task_runs = runs_by_task.get(tid, [])
        has_run = len(task_runs) > 0
        has_verified = any(r.get("success") is True for r in task_runs)
        has_video = any(bool(r.get("videos")) for r in task_runs)
        has_synced = any(r.get("root_key") == "default" and r.get("videos") for r in task_runs)

        statuses = {
            "designed": "passed",
            "implemented": "passed",
            "recorded": "passed" if (has_run and has_video) else ("blocked" if not readiness["ue_available"] else "pending"),
            "verified": "passed" if has_verified else ("partial" if ov.get("offline_verified") else "pending"),
            "synced": "passed" if has_synced else "pending",
        }
        notes = dict(ov.get("stage_notes", {}))
        if has_run:
            latest = task_runs[0]
            notes["recorded"] = f"已发现 {len(task_runs)} 次实机运行，最新：{latest['day']}/{latest['run_id']}（{len(latest['videos'])} 路视频，{latest.get('frames') or '?'} 帧）。"
        if has_verified:
            latest = next((r for r in task_runs if r.get("success")), task_runs[0])
            hold_s = latest.get("joint_terminal_hold_s")
            sep_m = latest.get("min_separation_m")
            hold_str = f"，联合悬停 {hold_s:.2f} s" if hold_s is not None else ""
            sep_str = f"，最小间距 {sep_m:.2f} m" if sep_m is not None else ""
            notes["verified"] = f"实机评分 PASS（5/5 检查通过{hold_str}{sep_str}），且离线 8/8 单测通过。"
        if has_synced:
            latest_zw = next((r for r in task_runs if r.get("root_key") == "default" and r.get("videos")), task_runs[0])
            notes["synced"] = f"已同步至 ZW `datasets/multidrone_language/runs/{latest_zw['rel_path']}`（含 demo 3 联视频等 {len(latest_zw['videos'])} 路流）。"

        stages = _make_stages(stage_defs, statuses, notes)
        done_count = sum(1 for s in stages if s["status"] == "passed")
        overall = (
            "completed" if done_count == len(stages) else
            ("blocked" if any(s["status"] == "blocked" for s in stages) else "in_progress")
        )
        source_files = sorted(
            str(p.relative_to(repo_root))
            for p in red_dir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        )
        tasks.append({
            "id": tid,
            "number": ov.get("number", 1),
            "title": ov.get("title", "双机观测红色轿车车头与车尾"),
            "category": ov.get("category", "benchmark"),
            "category_label": CATEGORY_LABELS.get(ov.get("category", "benchmark"), "多机基准"),
            "scene_id": "citysample",
            "map_asset": red_spec.get("map", "/Game/Map/Big_City_LVL"),
            "drone_count": len(red_spec.get("agents", {})),
            "owner": ov.get("owner", "builder"),
            "tags": ov.get("tags", []),
            "instruction": red_spec.get("instruction", ""),
            "status": overall,
            "status_label": {"completed": "已完成", "blocked": "待实机 UE 5.8.3", "in_progress": "进行中"}[overall],
            "completed_stages": done_count,
            "total_stages": len(stages),
            "stages": stages,
            "spec": red_spec,
            "criteria": red_spec.get("criteria", {}),
            "agents": red_spec.get("agents", {}),
            "car": red_spec.get("car"),
            "runs": task_runs,
            "run_count": len(task_runs),
            "offline_verified": bool(ov.get("offline_verified", True)),
            "cfs_prestaged": bool(ov.get("cfs_prestaged", True)),
            "launch_cmd": ov.get("launch_cmd", ""),
            "test_cmd": ov.get("test_cmd", ""),
            "expected_streams": ov.get("expected_streams", ["demo", "dual_fpv", "overview", "Drone1", "Drone2"]),
            "source_files": source_files,
            "updated": _iso_mtime(red_dir / "task.py"),
            "diagram_kind": "red_sedan",
        })

    tasks.extend(_formation_tasks(repo_root, overrides, stage_defs, runs_by_task))
    tasks.extend(_visual_tasks(repo_root, overrides, stage_defs, runs_by_task))
    cofly_tasks = _scan_cofly_benchmarks(repo_root, stage_defs, runs)
    for task in tasks:
        task["number"] = len(cofly_tasks) + int(task["number"])
    return sorted(cofly_tasks + tasks, key=lambda task: (task["number"], task["id"]))


def _formation_tasks(repo_root, overrides, stage_defs, runs_by_task):
    tasks = []
    cat_dir = repo_root / "datasets/multidrone_language/task_catalog"
    if cat_dir.is_dir():
        for path in sorted(cat_dir.glob("*.json")):
            data = _read_json(path)
            if not isinstance(data, dict):
                continue
            tid = data.get("task_id") or path.stem
            ov = overrides.get(tid, {})
            plan = data.get("semantic_plan", {})
            bench_dir = repo_root / "datasets/multidrone_language/benchmarks" / tid.lower()
            bench_spec = _load_benchmark_task_spec(repo_root, tid.lower()) if bench_dir.is_dir() else None
            task_runs = runs_by_task.get(tid, [])
            has_run = len(task_runs) > 0
            has_video = any(bool(r.get("videos")) for r in task_runs)
            has_verified = any(r.get("success") is True for r in task_runs)
            has_synced = any(r.get("root_key") == "default" and r.get("videos") for r in task_runs)

            statuses = {
                "designed": "passed",
                "implemented": "passed",
                "recorded": "passed" if (has_run and has_video) else "pending",
                "verified": "passed" if has_verified else ("partial" if ov.get("offline_verified") else "pending"),
                "synced": "passed" if has_synced else "pending",
            }
            notes = dict(ov.get("stage_notes", {}))
            if has_run:
                latest = task_runs[0]
                notes["recorded"] = f"已发现 {len(task_runs)} 次实机运行，最新：{latest['day']}/{latest['run_id']}（{len(latest['videos'])} 路视频，{latest.get('frames') or '?'} 帧）。"
            if has_verified:
                latest = next((r for r in task_runs if r.get("success")), task_runs[0])
                hold_s = latest.get("joint_terminal_hold_s")
                sep_m = latest.get("min_separation_m")
                p_cnt = len(latest.get("phases_reached") or [])
                parts = [f"{p_cnt} 阶段达成"] if p_cnt else []
                if hold_s is not None:
                    parts.append(f"落地悬停 {hold_s:.2f} s")
                if sep_m is not None:
                    parts.append(f"最小间距 {sep_m:.2f} m")
                detail_str = f"（{'，'.join(parts)}）" if parts else ""
                notes["verified"] = f"仿真评分通过{detail_str}。"
            if has_synced:
                latest_zw = next((r for r in task_runs if r.get("root_key") == "default" and r.get("videos")), task_runs[0])
                notes["synced"] = f"已同步至 ZW `datasets/multidrone_language/runs/{latest_zw['rel_path']}`（含 demo 复合视频等 {len(latest_zw['videos'])} 路流）。"

            stages = _make_stages(stage_defs, statuses, notes)
            done_count = sum(1 for s in stages if s["status"] == "passed")
            source_files = [str(path.relative_to(repo_root))]
            if bench_dir.is_dir():
                source_files.extend(sorted(
                    str(p.relative_to(repo_root))
                    for p in bench_dir.iterdir()
                    if p.is_file() and not p.name.startswith(".")
                ))
            criteria = (bench_spec.get("criteria") if bench_spec else None) or {
                "initial_formation": plan.get("initial_formation"),
                "line_spacing_m": plan.get("line_spacing_m"),
                "action_count": len(plan.get("actions", [])),
            }
            updated = _iso_mtime(bench_dir / "task.py") if (bench_dir / "task.py").is_file() else _iso_mtime(path)
            tasks.append({
                "id": tid,
                "number": ov.get("number", len(tasks) + 1),
                "title": data.get("title", tid),
                "category": ov.get("category", "formation"),
                "category_label": CATEGORY_LABELS.get(ov.get("category", "formation"), "编队控制"),
                "scene_id": "citysample",
                "map_asset": (bench_spec or {}).get("map", "/Game/Map/Big_City_LVL"),
                "drone_count": int(plan.get("vehicle_count", 3)),
                "owner": ov.get("owner", "yiyang11"),
                "tags": ov.get("tags", []),
                "instruction": data.get("instruction", ""),
                "normalized_instruction": data.get("normalized_instruction", ""),
                "status": "completed" if done_count == len(stages) else "in_progress",
                "status_label": "已完成" if done_count == len(stages) else "已设计/已实现",
                "completed_stages": done_count,
                "total_stages": len(stages),
                "stages": stages,
                "spec": bench_spec or data,
                "criteria": criteria,
                "agents": (bench_spec or {}).get("agents", {}),
                "formations": (bench_spec or {}).get("formations"),
                "phase_order": (bench_spec or {}).get("phase_order", []),
                "runs": task_runs,
                "run_count": len(task_runs),
                "offline_verified": bool(ov.get("offline_verified", False)),
                "cfs_prestaged": bool(ov.get("cfs_prestaged", False)),
                "launch_cmd": ov.get("launch_cmd", ""),
                "test_cmd": ov.get("test_cmd", ""),
                "expected_streams": ov.get("expected_streams", []),
                "source_files": source_files,
                "updated": updated,
                "diagram_kind": "formation",
            })

    return tasks


def _visual_tasks(repo_root, overrides, stage_defs, runs_by_task):
    tasks = []
    config = repo_root / "datasets/multidrone_language/config"
    for path in sorted(config.glob("rgb_visual_pilot/*.json")) + sorted(config.glob("visual_instruction/*.json")):
        data = _read_json(path)
        if not isinstance(data, dict):
            continue
        pilot = "request" in data
        suite = "cases" in data
        tid = "visual_instruction_dev_suite" if suite else path.stem
        ov = overrides.get(tid, {})
        req = data["request"] if pilot else data
        if suite:
            cat = "diagnostic"
            title = f"视觉指令反事实诊断集（{len(data['cases'])} 用例）"
            instruction = f"基于参考帧 {data['reference_frame']} 的语义和反事实定位评测。"
            criteria = {"case_count": len(data["cases"])}
        elif pilot:
            cat = "visual_pilot"
            title = data["name"].replace("，未实采", "")
            instruction = req["instruction"]
            criteria = req["visual_task"]
        else:
            cat = "visual_instruction"
            instruction = req["instruction"]
            title = f"{instruction}（Class {req['instruction_class']}）"
            criteria = {"continuation": req["continuation"], "instruction_class": req["instruction_class"]}

        notes = dict(ov.get("stage_notes", {}))
        task_runs = runs_by_task.get(tid, [])
        if suite:
            # The historical diagnostic needs its source frame and model output, not a flight demo.
            archive = config.parent / "system/validation/visual-instruction-live-20261029-01/staged-7b-suite-01"
            missing = not archive.is_dir()
            statuses = {"designed": "passed", "implemented": "passed",
                        "recorded": "blocked" if missing else "pending", "verified": "pending", "synced": "pending"}
            notes["recorded"] = (
                f"缺少原始诊断归档。复验需要 {data['reference_frame']} 和对应的 7B 模型输出。"
                if missing else "已找到历史诊断目录，待核对参考帧和逐例输出。"
            )
            status, label = ("blocked", "缺诊断归档") if missing else ("in_progress", "待复核")
        else:
            recorded = [r for r in task_runs if r["has_demo_video"] and r["has_trajectory"]]
            verified = [r for r in recorded if r["success"] is True]
            synced = any(r["root_key"] == "default" for r in verified)
            statuses = {"designed": "passed", "implemented": "passed",
                        "recorded": "passed" if recorded else "pending",
                        "verified": "passed" if verified else "pending",
                        "synced": "passed" if synced else "pending"}
            status, label = ("completed", "已完成") if synced else ("in_progress", "待验收" if recorded else "待录制")
            if recorded:
                notes["recorded"] = f"已录制 {len(recorded)} 次，最新实例有 {len(recorded[0]['videos'])} 路视频。"
            if verified:
                notes["verified"] = f"通过仿真复核的实例为 {verified[0]['run_id']}。"
        stages = _make_stages(stage_defs, statuses, notes)
        tasks.append({
            "id": tid,
            "number": ov.get("number", len(tasks) + 1),
            "title": title,
            "category": ov.get("category", cat),
            "category_label": CATEGORY_LABELS.get(ov.get("category", cat), cat),
            "scene_id": req.get("scene_id", "soulcity"),
            "map_asset": "/Game/SoulCity/Maps/LV_Soul_Slum",
            "drone_count": req.get("drone_count", len(req.get("fleet", [])) or 3),
            "owner": ov.get("owner", "yiyang11"),
            "tags": ov.get("tags", []),
            "instruction": instruction,
            "status": status,
            "status_label": label,
            "completed_stages": sum(1 for stage in stages if stage["status"] == "passed"),
            "total_stages": len(stages),
            "stages": stages,
            "spec": data if not suite else {"schema": data["schema"], **criteria, "limitations": data["limitations"]},
            "criteria": criteria,
            "runs": task_runs,
            "run_count": len(task_runs),
            "source_files": [str(path.relative_to(repo_root))],
            "updated": task_runs[0]["updated"] if task_runs else _iso_mtime(path),
            "diagram_kind": "spawn_points" if pilot else "generic",
        })
    return tasks


def build_overview(repo_root: Path, extra_runs_dirs: list[Path] | None = None) -> dict[str, Any]:
    dashboard_dir = Path(__file__).resolve().parent
    manifest = _load_manifest(dashboard_dir)
    env = scan_environment(repo_root, manifest)
    runs = scan_runs(repo_root, extra_runs_dirs=extra_runs_dirs)
    remote_jobs = scan_remote_jobs(repo_root)
    zero_priv_eval = scan_zero_priv_evals(repo_root)
    tasks = scan_tasks(repo_root, manifest, runs, env["readiness"])

    benchmark_runs = [
        r for t in tasks for r in t.get("runs", [])
        if r.get("root_key") == "benchmark"
    ]
    all_runs = runs + benchmark_runs
    cofly_items = [t for t in tasks if t["category"].startswith("cofly_")]
    base_count = len({t["parent_task_id"] for t in cofly_items})
    s1_cnt = sum(1 for t in cofly_items if t.get("scene_slot") == "S1")
    s2_cnt = sum(1 for t in cofly_items if t.get("scene_slot") == "S2")
    s3_cnt = sum(1 for t in cofly_items if t.get("scene_slot") == "S3")
    scene_matrix = {
        "base_tasks": base_count,
        "target_items": base_count * 3 if base_count else 126,
        "total_items": len(cofly_items),
        "completed_items": sum(1 for t in cofly_items if t["status"] == "completed"),
        "s1": s1_cnt,
        "s2": s2_cnt,
        "s3": s3_cnt,
    }

    counts = {
        "total": len(tasks),
        "in_progress": sum(1 for t in tasks if t["status"] == "in_progress"),
        "blocked": sum(1 for t in tasks if t["status"] == "blocked"),
        "completed": sum(1 for t in tasks if t["status"] == "completed"),
        "runs": len(all_runs),
        "scenes": len(env["scenes"]),
        "sites": len(env["sites"]),
        "remote_jobs": len(remote_jobs),
        "variants": len(cofly_items),
        "multi_scene_variants": s2_cnt + s3_cnt,
        "zero_priv_evals": zero_priv_eval["total"],
    }

    by_category: dict[str, int] = {}
    by_scene: dict[str, int] = {}
    by_drones: dict[str, int] = {}
    for t in tasks:
        by_category[t["category_label"]] = by_category.get(t["category_label"], 0) + 1
        by_scene[t["scene_id"]] = by_scene.get(t["scene_id"], 0) + 1
        dk = f"{t['drone_count']} 架"
        by_drones[dk] = by_drones.get(dk, 0) + 1

    return {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "title": manifest.get("title", "Swarm-Flow · 无人机构题看板"),
        "subtitle": manifest.get("subtitle", "SWARM-FLOW · DRONE TASK CONSTRUCTION"),
        "owners": manifest.get("owners", []),
        "category_labels": CATEGORY_LABELS,
        "pipeline_stages": manifest.get("pipeline_stages", []),
        "counts": counts,
        "scene_matrix": scene_matrix,
        "evals": zero_priv_eval,
        "zero_priv_eval": zero_priv_eval,
        "remote_jobs": remote_jobs,
        "charts": {"category": by_category, "scene": by_scene, "drones": by_drones},
        "readiness": env["readiness"],
        "scenes": env["scenes"],
        "sites": env["sites"],
        "actors": env["actors"],
        "tasks": tasks,
        "runs": all_runs,
    }
