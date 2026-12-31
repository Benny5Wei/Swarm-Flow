"""Standardized Process Score (过程分) Calculator for CoFly-S L1/L2/L3 benchmarks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from .task_registry import REPO_ROOT, SELECTED_9_TASKS, TaskConfig, _load_module, resolve_task_config

# Progress counts achieved mission stages only. Diagnostics and flight safety do not earn progress.
SETUP_KEYS = set("""
    staging initial_staging initial_formation initial_formation_ready initial_column_formation
    initial_united_formation initial_diamond_formation initial_ready initial_staging_hover
    initial_positions_verified initial_orbit_formation initial_parallel_branches initial_watch_and_staging
    initial_abreast_formation initial_staging_ready initial_watch_and_window_occupied initial_split_formation
    dropout_triggered start_abreast_south_of_barn start_abreast_west_of_barn start_abreast_before_pier
    start_abreast_west_plateau start_abreast_south_side stable_start
""".split())
SAFETY_KEYS = set("""
    separation separation_maintained separation_and_downwash separation_and_downwash_safe
    min_separation_ok min_separation_ge_2m inter_drone_separation downwash_safe downwash_safety
    no_downwash_cone_overlap min_agl_safety agl_safety min_agl_ge_1m min_agl_ge_2m min_agl_ge_3m
    altitude_and_corridor altitude_and_corridor_clearance mast_clearance pillar_clearance_and_altitude
    tower_clearance pillar_clearance obstacle_clearance pier_clearance barrier_and_stack_clearance
    channel_clearance no_tunnel_or_truck_clipping safety separation_and_altitude within_surveyed_corridor
""".split())
COLLISION_KEYS = {
    "collision_free", "collision_free_runtime", "airborne_collision_free", "no_collisions",
    "zero_collisions", "collision_free_and_agl", "agl_and_collision_free", "safe_agl_and_collision_free",
}
TASK_CHECKS = set("""
    ordered_milestones_reached synchronized_group_arrival joint_hover_hold orbit_angle_completed
    terminal_hover_hold all_targets_inspected_within_deadline scout_observed_red_marker
    scout_cleared_marker_sector verifier_closeup_centered_hold scout_orbit_completed joint_terminal_hold
    complementary_observation converge_on_unique_target_van target_hover_hold scout_reached_los_vantage
    bypass_on_open_side column_through_constriction abreast_restored_downstream downstream_rejoin_and_hold
    s1_reported_and_breakpoint_held s1_verified_false_alarm_close_range breakpoint_resumed_after_false_alarm
    s2_reported_and_orbit_completed s2_verified_true_target_close_and_accurate post_confirm_rally_rendezvous_hold
    round1_west_boards_observed_before_removal east_beacon_observed_after_reveal first_shot_target_stack
    orbit_survey_complete closeup_verify_hold
""".split())

# Native corridor and reroute evaluators publish checks without a phase manifest.
NATIVE_CHECK_LABELS = {
    "L2-9": {
        "stable_start": "全队稳定就位。",
        "scout_reached_verified_view": "先导机前出看清路况。",
        "followers_wait_for_confirmation": "其余三机等待先导机确认路线。",
        "scout_is_first": "先导机率先进入通路。",
        "all_transited": "全队通过通路。",
        "terminal_joint_hold": "四机在地标后方会合悬停。",
    },
    "L2-16": {
        "stable_start": "全队稳定就位。",
        "parallel_advance": "左右两列持续前飞。",
        "merge_before_entry": "进入窄口前并成一列。",
        "alternating_order_preserved": "两列交替并入，保持列内顺序和间距。",
        "continuous_forward_transit": "通过时保持连续前飞。",
        "all_transited": "全队通过窄口。",
        "terminal_joint_hold": "保持纵队共同悬停。",
    },
    "L3-12": {
        "stable_start": "全队稳定就位。",
        "both_rows_observed": "看清并记住两处原定路线。",
        "update_outside_original_view": "原参照物离开视野后接收改道指令。",
        "first_choice_segment_1": "首次选择第一段路线正确。",
        "first_choice_segment_2": "首次选择第二段路线正确。",
        "first_batch_out_before_second_in": "两段均在前一批通过后再放行后一批。",
        "joint_terminal_hold": "全队会合悬停。",
    },
}

# These suites pair three public captions with three explicit checks.
HOLD_AND_ORBIT = ("start_abreast_south_side", "mobile_orbit_ccw_half_plus", "rejoin_abreast_south_side_hover")
CHECK_STAGES = {
    "L2-4__s3_snow_village": ("start_abreast_south_of_barn", "split_two_vs_two_around_barn", "rejoin_abreast_north_of_barn"),
    "L2-5__s2_farmstead": ("start_abreast_west_of_barn", "bypass_left_of_barn_in_column", "final_abreast_hover_east_of_barn"),
    "L2-5__s3_citysample": ("start_abreast_before_pier", "bypass_left_of_pier_in_column", "final_abreast_hover_after_pier"),
    "L2-6": HOLD_AND_ORBIT,
    "L2-6__s2_ridge_ruins": HOLD_AND_ORBIT,
    "L2-6__s3_industrial_plant": HOLD_AND_ORBIT,
}


def _find_python_executable() -> str:
    venv_py = REPO_ROOT / ".venv-airsim/bin/python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def run_unmodified_evaluator(
    task_cfg: TaskConfig,
    trajectory_path: Path,
    *,
    python_exe: str | None = None,
    spec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the suite's unmodified evaluator.py on trajectory_path and return parsed JSON metrics."""
    trajectory_path = Path(trajectory_path).resolve()
    if not trajectory_path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {trajectory_path}")

    py = python_exe or _find_python_executable()
    ev = str(task_cfg.evaluator_path)
    style = task_cfg.evaluator_cli_style
    if style == "module":
        module = _load_module("_cofly_score", task_cfg.evaluator_path)
        trajectory = json.loads(trajectory_path.read_text())
        spec = spec_override or task_cfg.raw_spec
        if task_cfg.task_id.partition("__")[0] == "L2-6":
            return module.evaluate(trajectory, task_spec=spec)
        return module.evaluate(spec, trajectory)

    with tempfile.TemporaryDirectory(prefix=f"cofly_eval_stage_{task_cfg.task_id}_") as tmp:
        stage_dir = Path(tmp)
        spec_file = stage_dir / "task_spec.json"
        if style == "jsonl":
            frames = json.loads(trajectory_path.read_text())
            (stage_dir / "task.json").write_text(json.dumps(spec_override or task_cfg.raw_spec))
            with (stage_dir / "trajectory.jsonl").open("w") as stream:
                for frame in frames:
                    print(json.dumps(frame), file=stream)
            cmd = [py, ev, "score", str(stage_dir)]
        elif spec_override is not None:
            spec_file.write_text(json.dumps(spec_override, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            shutil.copyfile(task_cfg.spec_path, spec_file)

        if style == "score_dir":
            staged_traj = stage_dir / "trajectory.json"
            shutil.copyfile(trajectory_path, staged_traj)
            cmd = [py, ev, "score", str(stage_dir)]
        elif style == "positional_dir":
            staged_traj = stage_dir / "trajectory.json"
            shutil.copyfile(trajectory_path, staged_traj)
            cmd = [py, ev, str(stage_dir), "--spec", str(spec_file)]
        elif style == "named":
            cmd = [py, ev, "--trajectory", str(trajectory_path), "--task-spec", str(spec_file)]
        elif style == "score_task_spec":
            cmd = [py, ev, "score", str(trajectory_path), "--task-spec", str(spec_file)]
        elif style == "score_traj":
            cmd = [py, ev, "score", str(trajectory_path), "--spec", str(spec_file)]
        elif style != "jsonl":
            cmd = [py, ev, str(trajectory_path), "--spec", str(spec_file)]

        proc = subprocess.run(
            cmd,
            cwd=str(task_cfg.suite_dir),
            capture_output=True,
            text=True,
            check=False,
        )

    stdout = (proc.stdout or "").strip()
    if not stdout:
        raise RuntimeError(
            f"Unmodified evaluator {ev} produced empty stdout (rc={proc.returncode}):\n{proc.stderr}"
        )
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        # Some evaluators print log lines before the final JSON object.
        start = stdout.find("{")
        end = stdout.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(stdout[start : end + 1])
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Failed to parse evaluator JSON output (rc={proc.returncode}): {exc}\n"
                    f"STDOUT:\n{stdout}\nSTDERR:\n{proc.stderr}"
                ) from exc
        raise RuntimeError(
            f"Evaluator did not emit JSON (rc={proc.returncode}):\nSTDOUT:\n{stdout}\nSTDERR:\n{proc.stderr}"
        )


def _legacy_labels(task_id: str, order: list[str], captions: list[str]) -> dict[str, str]:
    """Expand abbreviated public captions using the task's declared phase keys."""
    family = task_id.partition("__")[0]
    if len(order) == len(captions):
        return dict(zip(order, captions, strict=True))
    if family == "L1-1":
        approach, arrival, hold = captions
        return {
            "initial_staging": "全队在起点就位。",
            "fleet_approaches_landmark": approach,
            "fleet_arrives_at_landmark": arrival,
            "joint_hover_hold": hold,
        }
    if family == "L1-3":
        deploy, orbit, hold = captions
        return {
            "initial_staging": "全队在起点就位。",
            "ring_deployment": deploy,
            "orbit_90deg": "逆时针绕飞至四分之一圈。",
            "orbit_180deg": "逆时针绕飞至半圈。",
            "orbit_270deg": "逆时针绕飞至四分之三圈。",
            "orbit_360deg_hold": f"{orbit}。{hold}",
        }
    if family == "L1-3b":
        start, orbit, hold = captions
        return {
            "initial_formation_ready": start,
            "orbit_45deg": "保持队形顺时针绕飞至 45°。",
            "orbit_90deg": orbit,
            "terminal_hover_hold": hold,
        }
    if family == "L1-4b":
        start, bypass, hold = captions
        return {
            "initial_formation": start,
            "approach_pier": "保持队形接近树池。",
            "approach_landmark": "保持队形接近前方地标。",
            "pass_pier_right": bypass,
            "pass_landmark_right": bypass,
            "clear_pier_corridor": "尾机越过树池后缘。",
            "clear_landmark_corridor": "尾机越过地标后缘。",
            "restore_initial_heading": "全队回正航向。",
            "cross_finish_line_hold": hold,
        }
    caption_keys = order.copy()
    if family == "L3-6":
        caption_keys.insert(caption_keys.index("downstream_rejoin_hold"), "flight_safety")
    elif task_id.startswith("L3-7__"):
        caption_keys.remove("merged_column_established")
    labels = dict(zip(caption_keys, captions, strict=True))
    if task_id.startswith("L3-7__"):
        labels["merged_column_established"] = "两组严格交替并入单列纵队。"
    return labels


def milestone_labels(cfg: TaskConfig) -> dict[str, str]:
    spec = cfg.raw_spec
    task = cfg.internal_task
    native = NATIVE_CHECK_LABELS.get(cfg.task_id.partition("__")[0])
    order = list(
        CHECK_STAGES.get(cfg.task_id) or task.get("all_milestones") or task.get("milestone_order")
        or spec.get("milestone_order") or task.get("phase_order") or spec.get("phase_order")
        or task.get("milestones") or native or ()
    )
    labels = spec.get("milestones_zh_by_key")
    if not order:
        raise ValueError(f"No declared scoring stages for {cfg.task_id}")
    if not labels:
        labels = native if native and order == list(native) else _legacy_labels(cfg.task_id, order, spec["milestones_zh"])
    if len(set(order)) != len(order) or not all(labels.get(k) for k in order):
        raise ValueError(f"Incomplete milestone labels for {cfg.task_id}")
    return {key: labels[key] for key in order}


def _milestone_rows(cfg: TaskConfig, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    by_key = metrics.get("milestones") or {}
    phases = metrics.get("phases") or {}
    times = metrics.get("phase_timestamps_s") or {}
    reached = set(metrics.get("phases_reached") or [])
    rows = []
    for key, label in milestone_labels(cfg).items():
        phase = phases.get(key)
        info = by_key.get(key, phases.get(key, metrics.get("checks", {}).get(key)))
        passed = bool(info.get("passed", True)) if isinstance(info, dict) else bool(info)
        passed = passed or key in reached
        if key == "open_side_bypass":
            passed = passed and metrics.get("checks", {}).get("bypass_on_open_side", False)

        stamp = times.get(key)
        frame = None
        for record in (phase, info):
            if isinstance(record, dict):
                if record.get("t_s") is not None:
                    stamp = record["t_s"]
                frame = record.get("frame", frame)
        rows.append({
            "index": len(rows) + 1, "key": key, "description_zh": label, "passed": passed,
            "counts_for_progress": key not in SETUP_KEYS,
            "frame": frame if passed else None, "t_s": stamp if passed else None,
        })
    return rows


def compute_process_score(
    metrics: dict[str, Any],
    task_cfg: TaskConfig | str,
) -> dict[str, Any]:
    """Compute standardized Process Score (过程分) from unmodified evaluator.py output."""
    if isinstance(task_cfg, str):
        task_cfg = resolve_task_config(task_cfg)

    milestone_breakdown = _milestone_rows(task_cfg, metrics)
    stages = [row for row in milestone_breakdown if row["counts_for_progress"]]
    total_milestones = len(stages)
    milestones_passed = sum(row["passed"] for row in stages)
    milestone_score = 100.0 * milestones_passed / total_milestones if total_milestones else 0.0

    raw = metrics.get("checks", {})
    task_keys = TASK_CHECKS | {row["key"] for row in stages}
    checks = {k: bool(v) for k, v in raw.items() if k in task_keys}
    total_checks = len(checks)
    checks_passed = sum(checks.values())
    check_score = 100.0 * checks_passed / total_checks if total_checks else 0.0

    safety_checks = {k: bool(v) for k, v in raw.items() if k in SAFETY_KEYS}
    collision_checks = [v for k, v in raw.items() if k in COLLISION_KEYS]
    collisions = metrics.get("collisions")
    if collision_checks or collisions:
        safety_checks["collision_free"] = all(collision_checks) and not collisions
    safety_total = len(safety_checks)
    safety_passed = sum(safety_checks.values())
    safety_score = round(100.0 * safety_passed / safety_total, 2) if safety_total else None
    binary_success = 1 if bool(metrics.get("success", False)) else 0

    return {
        "schema": "cofly-process-score-v2",
        "task_id": task_cfg.task_id,
        "task_slug": task_cfg.task_slug,
        "level": task_cfg.level,
        "binary_success": binary_success,
        "process_score": round(milestone_score, 2),
        "task_progress_pct": round(milestone_score, 2),
        "eval_support_tier": task_cfg.eval_support_tier,
        "milestone_score": round(milestone_score, 2),
        "milestones_passed": milestones_passed,
        "total_milestones": total_milestones,
        "check_score": round(check_score, 2),
        "checks_passed": checks_passed,
        "total_checks": total_checks,
        "safety_score": safety_score,
        "safety_passed": safety_passed,
        "safety_total": safety_total,
        "weights": {
            "milestone": 1.0,
            "check": 0.0,
            "safety": 0.0,
        },
        "milestone_breakdown": milestone_breakdown,
        "check_breakdown": checks,
        "all_checks": raw,
        "safety_breakdown": safety_checks,
        "metrics_summary": {
            "duration_s": metrics.get("duration_s"),
            "frames": metrics.get("frames"),
            "min_separation_m": metrics.get("min_separation_m"),
            "min_agl_m": metrics.get("min_agl_m"),
            "collisions": metrics.get("collisions", []),
        },
    }


def format_process_score_report(score: dict[str, Any]) -> str:
    """Render a concise, auditable Markdown summary with per-milestone breakdown."""
    safety = "N/A" if score["safety_score"] is None else f"{score['safety_score']:.2f}%"
    lines = [
        f"### {score['task_id']} (`{score['task_slug']}`, {score['level']})",
        f"- **binary_success**: `{score['binary_success']}` | **process_score (`过程分`)**: **`{score['process_score']:.2f}/100`**",
        (
            f"- **milestone_score**: `{score['milestone_score']:.2f}%` "
            f"(`{score['milestones_passed']}/{score['total_milestones']}`) | "
            f"**check_score**: `{score['check_score']:.2f}%` "
            f"(`{score['checks_passed']}/{score['total_checks']}`) | "
            f"**safety_score**: `{safety}` "
            f"(`{score['safety_passed']}/{score['safety_total']}`)"
        ),
        "",
        "| # | Milestone Key | Status | Time (s) | Description |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in score.get("milestone_breakdown", []):
        st = "PASS" if row["passed"] else "MISS"
        ts = f"{row['t_s']:.2f}" if isinstance(row.get("t_s"), (int, float)) else "-"
        lines.append(f"| {row['index']} | `{row['key']}` | {st} | {ts} | {row['description_zh']} |")
    return "\n".join(lines)


def build_dashboard_summary(
    task_cfg: TaskConfig,
    *,
    status: str = "completed",
    process_score_data: dict[str, Any] | None = None,
    steps_taken: int = 0,
    duration_s: float | None = None,
    model: str = "gemini-4-hydrogen-high",
    privilege_mode: str = "zero_privilege_fpv",
    video_relpath: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build the #647 dashboard summary.json schema for tools/cofly_eval/results/<run>/."""
    ps = process_score_data or {}
    msum = ps.get("metrics_summary") if isinstance(ps.get("metrics_summary"), dict) else {}
    m_rows = ps.get("milestone_breakdown") or []
    milestone_details = [
        {
            "index": int(r.get("index", idx + 1)),
            "title_zh": str(r.get("description_zh") or r.get("key") or f"Milestone {idx + 1}"),
            "passed": bool(r.get("passed", False)),
            "reason": (f"t={r['t_s']:.2f}s" if isinstance(r.get("t_s"), (int, float)) else ("not_reached" if status == "completed" else "")),
        }
        for idx, r in enumerate(m_rows)
    ]
    if not milestone_details:
        for idx, row in enumerate(_milestone_rows(task_cfg, {})):
            title = row["description_zh"]
            milestone_details.append({
                "index": idx + 1,
                "title_zh": title,
                "passed": False,
                "reason": status,
            })

    cols = msum.get("collisions")
    col_count = len(cols) if isinstance(cols, list) else (0 if status == "completed" else None)
    eff_dur = duration_s if duration_s is not None else msum.get("duration_s")
    return {
        "task_id": task_cfg.task_id,
        "task_slug": task_cfg.task_slug,
        "level": task_cfg.level,
        "suite_dir": str(task_cfg.suite_dir.relative_to(REPO_ROOT)),
        "scene_id": task_cfg.scene_id,
        "prompt_zh": task_cfg.prompt_zh,
        "schema_version": "cofly-zero-privilege-v2",
        "eval_support_tier": task_cfg.eval_support_tier,
        "spec_sha256": task_cfg.raw_spec.get("spec_sha256"),
        "evaluator_sha256": task_cfg.raw_spec.get("evaluator_sha256"),
        "model": model,
        "privilege_mode": privilege_mode,
        "status": status,
        "steps_taken": int(steps_taken),
        "duration_s": round(float(eff_dur), 2) if isinstance(eff_dur, (int, float)) else None,
        "process_score_pct": ps.get("process_score", 0.0 if status == "failed" else None),
        "milestone_score_pct": ps.get("milestone_score", 0.0 if status == "failed" else None),
        "milestones_passed": int(ps.get("milestones_passed", 0)),
        "milestones_total": ps["total_milestones"] if ps else sum(k not in SETUP_KEYS for k in milestone_labels(task_cfg)),
        "milestone_details": milestone_details,
        "check_score_pct": ps.get("check_score", 0.0 if status == "failed" else None),
        "checks_passed": int(ps.get("checks_passed", 0)),
        "checks_total": int(ps.get("total_checks", 0)),
        "safety_score_pct": ps.get("safety_score", 0.0 if status == "failed" else None),
        "collisions_count": col_count,
        "min_separation_m": msum.get("min_separation_m"),
        "binary_success": bool(ps.get("binary_success", 0)),
        "video_relpath": video_relpath or f"{task_cfg.task_id}_hydrogen_zp/eval_video.mp4",
        "notes": notes,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


def write_queued_placeholders(
    results_root: Path | None = None,
    tasks: tuple[str, ...] = SELECTED_9_TASKS,
    *,
    overwrite: bool = False,
) -> list[Path]:
    """Write initial status='queued' summary.json placeholders for the 9 selected tasks."""
    root = results_root or (REPO_ROOT / "tools/cofly_eval/results")
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tid in tasks:
        cfg = resolve_task_config(tid)
        run_dir = root / f"{cfg.task_id}_hydrogen_zp"
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "summary.json"
        if summary_path.is_file() and not overwrite:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("status") in ("running", "completed"):
                written.append(summary_path)
                continue
        summary = build_dashboard_summary(
            cfg,
            status="queued",
            notes=f"Queued for zero-privilege {cfg.backend} ({cfg.scene_id}) closed-loop evaluation.",
        )
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(summary_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="CoFly-S task ID or slug (e.g., L1-1, cofly_l1_1_arrive)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--metrics", type=Path, help="Existing evaluator metrics.json path")
    group.add_argument("--trajectory", type=Path, help="Trajectory JSON path to run through unmodified evaluator.py")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write process_score.json")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown table instead of JSON")
    args = parser.parse_args()

    cfg = resolve_task_config(args.task)
    if args.metrics is not None:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    else:
        metrics = run_unmodified_evaluator(cfg, args.trajectory)

    result = compute_process_score(metrics, cfg)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.markdown:
        print(format_process_score_report(result))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
