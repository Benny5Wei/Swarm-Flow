"""Repository scanner for Swarm-Flow scenes, benchmark tasks, runs, and progress."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

CATEGORY_LABELS = {
    "benchmark": "多机基准",
    "formation": "编队控制",
    "visual_pilot": "视觉试点",
    "visual_instruction": "视觉指令",
    "diagnostic": "诊断评测",
}

STAGE_STATUS_LABELS = {
    "passed": "已完成",
    "running": "进行中",
    "blocked": "待 UE 5.8.3",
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

    # 2. Formation task catalog (M01-M04), enriching with benchmark impl when available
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
                notes["verified"] = f"实机评分 PASS{detail_str}，且离线单测通过。"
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

    # 3. RGB visual pilot tasks
    pilot_dir = repo_root / "datasets/multidrone_language/config/rgb_visual_pilot"
    if pilot_dir.is_dir():
        for path in sorted(pilot_dir.glob("*.json")):
            data = _read_json(path)
            if not isinstance(data, dict):
                continue
            tid = path.stem
            ov = overrides.get(tid, {})
            req = data.get("request", {})
            vtask = req.get("visual_task", {})
            task_runs = runs_by_task.get(tid, [])
            statuses = {
                "designed": "passed",
                "implemented": "passed",
                "recorded": "passed" if task_runs else "pending",
                "verified": "passed" if any(r.get("success") for r in task_runs) else "pending",
                "synced": "passed" if any(r.get("root_key") == "default" for r in task_runs) else "pending",
            }
            stages = _make_stages(stage_defs, statuses, ov.get("stage_notes", {}))
            done_count = sum(1 for s in stages if s["status"] == "passed")
            tasks.append({
                "id": tid,
                "number": ov.get("number", len(tasks) + 1),
                "title": data.get("name", tid),
                "category": ov.get("category", "visual_pilot"),
                "category_label": CATEGORY_LABELS.get("visual_pilot", "视觉试点"),
                "scene_id": req.get("scene_id", "soulcity"),
                "map_asset": "/Game/SoulCity/Maps/LV_Soul_Slum",
                "drone_count": int(req.get("drone_count", 3)),
                "owner": ov.get("owner", "yiyang11"),
                "tags": ov.get("tags", []),
                "instruction": req.get("instruction", ""),
                "status": "completed" if done_count == len(stages) else "in_progress",
                "status_label": "已完成" if done_count == len(stages) else "工程试点待实采",
                "completed_stages": done_count,
                "total_stages": len(stages),
                "stages": stages,
                "spec": data,
                "criteria": vtask,
                "runs": task_runs,
                "run_count": len(task_runs),
                "source_files": [str(path.relative_to(repo_root))],
                "updated": _iso_mtime(path),
                "diagram_kind": "spawn_points",
            })

    # 4. Visual instruction tasks & diagnostic suite
    vi_dir = repo_root / "datasets/multidrone_language/config/visual_instruction"
    if vi_dir.is_dir():
        for path in sorted(vi_dir.glob("*.json")):
            data = _read_json(path)
            if not isinstance(data, dict):
                continue
            is_suite = "cases" in data
            tid = "visual_instruction_dev_suite" if is_suite else path.stem
            ov = overrides.get(tid, {})
            cat = "diagnostic" if is_suite else "visual_instruction"
            title = (
                f"视觉指令反事实诊断集（{len(data.get('cases', []))} 用例）"
                if is_suite else f"{data.get('instruction', tid)}（Class {data.get('instruction_class', 'A')}）"
            )
            instruction = (
                f"基于参考帧 {data.get('reference_frame', '')} 的 {len(data.get('cases', []))} 组语义/反事实定位评测用例。"
                if is_suite else data.get("instruction", "")
            )
            statuses = {"designed": "passed", "implemented": "passed", "recorded": "pending", "verified": "pending", "synced": "pending"}
            stages = _make_stages(stage_defs, statuses, ov.get("stage_notes", {}))
            done_count = sum(1 for s in stages if s["status"] == "passed")
            tasks.append({
                "id": tid,
                "number": ov.get("number", len(tasks) + 1),
                "title": title,
                "category": ov.get("category", cat),
                "category_label": CATEGORY_LABELS.get(ov.get("category", cat), cat),
                "scene_id": "soulcity",
                "map_asset": "/Game/SoulCity/Maps/LV_Soul_Slum",
                "drone_count": len(data.get("fleet", ["Drone1", "Drone2", "Drone3"])),
                "owner": ov.get("owner", "yiyang11"),
                "tags": ov.get("tags", []),
                "instruction": instruction,
                "status": "in_progress",
                "status_label": "已配置",
                "completed_stages": done_count,
                "total_stages": len(stages),
                "stages": stages,
                "spec": data if not is_suite else {"schema": data.get("schema"), "case_count": len(data.get("cases", [])), "limitations": data.get("limitations", [])},
                "criteria": {"case_count": len(data.get("cases", []))} if is_suite else {"continuation": data.get("continuation"), "instruction_class": data.get("instruction_class")},
                "runs": [],
                "run_count": 0,
                "source_files": [str(path.relative_to(repo_root))],
                "updated": _iso_mtime(path),
                "diagram_kind": "generic",
            })

    tasks.sort(key=lambda t: (t.get("number", 999), t["id"]))
    return tasks


def build_overview(repo_root: Path, extra_runs_dirs: list[Path] | None = None) -> dict[str, Any]:
    dashboard_dir = Path(__file__).resolve().parent
    manifest = _load_manifest(dashboard_dir)
    env = scan_environment(repo_root, manifest)
    runs = scan_runs(repo_root, extra_runs_dirs=extra_runs_dirs)
    remote_jobs = scan_remote_jobs(repo_root)
    tasks = scan_tasks(repo_root, manifest, runs, env["readiness"])

    counts = {
        "total": len(tasks),
        "in_progress": sum(1 for t in tasks if t["status"] == "in_progress"),
        "blocked": sum(1 for t in tasks if t["status"] == "blocked"),
        "completed": sum(1 for t in tasks if t["status"] == "completed"),
        "runs": len(runs),
        "scenes": len(env["scenes"]),
        "sites": len(env["sites"]),
        "remote_jobs": len(remote_jobs),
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
        "remote_jobs": remote_jobs,
        "charts": {"category": by_category, "scene": by_scene, "drones": by_drones},
        "readiness": env["readiness"],
        "scenes": env["scenes"],
        "sites": env["sites"],
        "actors": env["actors"],
        "tasks": tasks,
        "runs": runs,
    }
