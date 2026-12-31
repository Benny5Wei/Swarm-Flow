"""Unit and HTTP smoke tests for the Swarm-Flow Drone Task-Construction Dashboard."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from tools.dashboard.scanner import build_overview
from tools.dashboard.server import create_server, render_static_html

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_run(runs_root: Path) -> Path:
    run_dir = runs_root / "2026-12-16" / "red_sedan_front_rear_001"
    (run_dir / "video" / "demo").mkdir(parents=True, exist_ok=True)
    (run_dir / "video" / "dual_fpv").mkdir(parents=True, exist_ok=True)
    (run_dir / "task.json").write_text(json.dumps({
        "id": "citysample_red_sedan_front_rear_v1",
        "map": "/Game/Map/Big_City_LVL",
    }), encoding="utf-8")
    (run_dir / "success.json").write_text(json.dumps({
        "success": True,
        "checks": {
            "initial_both": True,
            "joint_terminal_hold": True,
            "continuous_synchronized_sampling": True,
            "separation": True,
            "collision_free": True,
        },
        "frames": 120,
        "duration_s": 8.4,
        "joint_terminal_hold_s": 1.25,
        "min_separation_m": 6.02,
        "collisions": [],
        "final": {
            "Drone1": {
                "car_local_pos_m": [6.18, 0.02, 2.51],
                "position_error_m": 0.03,
                "heading_error_deg": 0.85,
                "facing_dot": 0.9999,
                "speed_mps": 0.04,
                "visible_anchors": 5,
                "pass": True,
            },
            "Drone2": {
                "car_local_pos_m": [-6.21, -0.01, 2.49],
                "position_error_m": 0.02,
                "heading_error_deg": 1.10,
                "facing_dot": 0.9998,
                "speed_mps": 0.03,
                "visible_anchors": 5,
                "pass": True,
            },
        },
    }), encoding="utf-8")
    (run_dir / "video" / "demo" / "video.mp4").write_bytes(b"0123456789abcdef" * 8)
    (run_dir / "video" / "dual_fpv" / "video.mp4").write_bytes(b"fedcba9876543210" * 4)
    (run_dir / "start_finish.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    return run_dir


class DashboardScannerTests(unittest.TestCase):
    def test_visual_flight_requires_one_scored_recording_with_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "datasets/multidrone_language"
            config = data / "config/visual_instruction"
            config.mkdir(parents=True)
            tid = "bypass_left_house_A"
            source = REPO_ROOT / config.relative_to(root) / f"{tid}.json"
            (config / source.name).write_bytes(source.read_bytes())
            run = _write_synthetic_run(data / "runs")
            (run / "task.json").write_text(json.dumps({"id": tid}))
            self.assertEqual(build_overview(root)["tasks"][0]["status"], "in_progress")
            (run / "trajectory.jsonl").write_text('{"frame": 0}\n')
            task = build_overview(root)["tasks"][0]
            self.assertEqual(task["status"], "completed")
            self.assertEqual(task["runs"][0]["task_id"], tid)

    def test_variants_visible_without_primary_implementation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variant = root / "datasets/multidrone_language/benchmarks/cofly_l1_6_split_merge/variants/s2_citysample"
            variant.mkdir(parents=True)
            (variant / "task_spec.json").write_text(json.dumps({
                "task_id": "L1-6__s2_citysample", "parent_task_id": "L1-6", "scene_id": "citysample",
            }))
            (variant / "metrics.json").write_text('{"success": true}')
            ov = build_overview(root)
            self.assertEqual(ov["scene_matrix"]["target_items"], 3)
            self.assertEqual(ov["tasks"][0]["scene_slot"], "S2")
            self.assertEqual(ov["tasks"][0]["status"], "in_progress")

    def test_discovers_real_scenes_tasks_and_current_progress(self):
        ov = build_overview(REPO_ROOT)
        self.assertGreaterEqual(len(ov["scenes"]), 2)
        self.assertTrue(any(s["key"] == "CitySample" for s in ov["scenes"]))
        self.assertTrue(any(a["label"] == "Junction_RedSedan" for a in ov["actors"]))
        self.assertGreaterEqual(len(ov["tasks"]), 10)

        red = next(t for t in ov["tasks"] if t["id"] == "citysample_red_sedan_front_rear_v1")
        self.assertEqual(red["drone_count"], 2)
        self.assertEqual(red["agents"]["Drone1"]["role"], "front")
        self.assertEqual(red["agents"]["Drone2"]["role"], "rear")
        stage_map = {s["key"]: s["status"] for s in red["stages"]}
        self.assertEqual(stage_map["designed"], "passed")
        self.assertEqual(stage_map["implemented"], "passed")
        self.assertIn(stage_map["recorded"], ("blocked", "passed", "pending"))

    def test_auto_discovers_synthetic_run_and_advances_stages(self):
        baseline = build_overview(REPO_ROOT)
        baseline_count = len(baseline["runs"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_runs = Path(tmp)
            _write_synthetic_run(tmp_runs)
            ov = build_overview(REPO_ROOT, extra_runs_dirs=[tmp_runs])
            self.assertEqual(len(ov["runs"]), baseline_count + 1)
            red = next(t for t in ov["tasks"] if t["id"] == "citysample_red_sedan_front_rear_v1")
            self.assertGreaterEqual(red["run_count"], 1)
            stage_map = {s["key"]: s["status"] for s in red["stages"]}
            self.assertEqual(stage_map["recorded"], "passed")
            self.assertEqual(stage_map["verified"], "passed")
            syn = next(r for r in red["runs"] if r["root_key"] == "extra_0" and r["run_id"] == "red_sedan_front_rear_001")
            self.assertTrue(syn["has_demo_video"])
            self.assertAlmostEqual(syn["final_metrics"]["Drone1"]["facing_dot"], 0.9999, places=4)


class DashboardServerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.runs_dir = Path(self._tmp.name)
        _write_synthetic_run(self.runs_dir)
        self.srv = create_server(REPO_ROOT, host="127.0.0.1", port=0, extra_runs_dirs=[self.runs_dir], quiet=True)
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=3)
        self._tmp.cleanup()

    def _get(self, path: str, headers: dict[str, str] | None = None):
        opener = build_opener(ProxyHandler({}))
        req = Request(self.base + path, headers=headers or {})
        with opener.open(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()

    def test_api_routes_and_html_pages(self):
        status, _, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

        for route in ("/", "/progress/", "/tasks/", "/scenes/", "/runs/", "/task/citysample_red_sedan_front_rear_v1"):
            st, hdrs, html = self._get(route)
            self.assertEqual(st, 200)
            self.assertIn("text/html", hdrs.get("Content-Type", ""))
            self.assertIn(b"SWARM-FLOW", html)

        for asset in ("/static/dashboard.css", "/static/canvas.js", "/static/app.js"):
            st, _, data = self._get(asset)
            self.assertEqual(st, 200)
            self.assertGreater(len(data), 100)

        st, _, task_json = self._get("/api/tasks/citysample_red_sedan_front_rear_v1")
        self.assertEqual(st, 200)
        parsed = json.loads(task_json)
        self.assertEqual(parsed["task"]["id"], "citysample_red_sedan_front_rear_v1")

    def test_range_video_streaming_and_path_traversal_guard(self):
        video_url = "/media/runs/extra_0/2026-12-16/red_sedan_front_rear_001/video/demo/video.mp4"
        st, hdrs, chunk = self._get(video_url, headers={"Range": "bytes=0-15"})
        self.assertEqual(st, 206)
        self.assertEqual(chunk, b"0123456789abcdef")
        self.assertEqual(hdrs.get("Content-Range"), "bytes 0-15/128")

        # Suffix range (used by browsers to read MP4 moov atoms at EOF)
        st, hdrs, chunk = self._get(video_url, headers={"Range": "bytes=-16"})
        self.assertEqual(st, 206)
        self.assertEqual(chunk, b"0123456789abcdef")
        self.assertEqual(hdrs.get("Content-Range"), "bytes 112-127/128")

        # Open-ended range
        st, hdrs, chunk = self._get(video_url, headers={"Range": "bytes=120-"})
        self.assertEqual(st, 206)
        self.assertEqual(chunk, b"89abcdef")
        self.assertEqual(hdrs.get("Content-Range"), "bytes 120-127/128")

        # Invalid empty / zero-suffix ranges -> 416
        for bad_range in ("bytes=-", "bytes=-0", "bytes=999-1000"):
            with self.assertRaises(HTTPError) as ctx:
                self._get(video_url, headers={"Range": bad_range})
            self.assertEqual(ctx.exception.code, 416)

        with self.assertRaises(HTTPError) as ctx:
            self._get("/media/runs/extra_0/../../scenes.lock.json")
        self.assertEqual(ctx.exception.code, 404)

    def test_real_synced_run_and_demo_video_range_streaming(self):
        st, _, body = self._get("/api/overview")
        self.assertEqual(st, 200)
        ov = json.loads(body)
        self.assertFalse(ov["readiness"]["blocker_active"])
        red = next(t for t in ov["tasks"] if t["id"] == "citysample_red_sedan_front_rear_v1")
        default_runs = [r for r in red["runs"] if r["root_key"] == "default"]
        if not default_runs:
            self.skipTest("No synced default run present on disk")
        run = default_runs[0]
        self.assertEqual(red["status"], "completed")
        self.assertEqual(red["completed_stages"], 5)
        self.assertTrue(run["success"])
        self.assertTrue(run["has_demo_video"])
        self.assertGreater(run["final_metrics"]["Drone1"]["facing_dot"], 0.999)
        self.assertGreater(run["final_metrics"]["Drone2"]["facing_dot"], 0.999)

        demo_url = run["videos"]["demo"]["url"]
        demo_size = run["videos"]["demo"]["size_bytes"]
        st1, hdrs1, head = self._get(demo_url, headers={"Range": "bytes=0-15"})
        self.assertEqual(st1, 206)
        self.assertEqual(len(head), 16)
        self.assertEqual(hdrs1.get("Content-Range"), f"bytes 0-15/{demo_size}")

        st2, hdrs2, tail = self._get(demo_url, headers={"Range": "bytes=-16"})
        self.assertEqual(st2, 206)
        self.assertEqual(len(tail), 16)
        self.assertEqual(hdrs2.get("Content-Range"), f"bytes {demo_size - 16}-{demo_size - 1}/{demo_size}")

    def test_m01_live_run_and_demo_video_range_streaming(self):
        st, _, body = self._get("/api/tasks/M01")
        self.assertEqual(st, 200)
        m01 = json.loads(body)["task"]
        self.assertEqual(m01["id"], "M01")
        self.assertEqual(m01["drone_count"], 3)
        self.assertIn("datasets/multidrone_language/benchmarks/m01/task.py", m01["source_files"])
        self.assertIsNotNone(m01.get("formations"))

        default_runs = [r for r in m01["runs"] if r["root_key"] == "default"]
        if not default_runs:
            self.skipTest("No synced M01 default run present on disk")
        run = next((r for r in default_runs if r["run_id"].startswith("m01_line_triangle")), default_runs[0])
        self.assertEqual(m01["status"], "completed")
        self.assertEqual(m01["completed_stages"], 5)
        self.assertTrue(run["success"])
        self.assertEqual(len(run["phases_reached"]), 5)
        self.assertGreaterEqual(run["joint_terminal_hold_s"], 1.0)
        self.assertGreaterEqual(run["min_separation_m"], 2.0)
        for stream in ("demo", "overview", "Drone1", "Drone2", "Drone3"):
            self.assertIn(stream, run["videos"])

        demo_url = run["videos"]["demo"]["url"]
        demo_size = run["videos"]["demo"]["size_bytes"]
        st1, hdrs1, head = self._get(demo_url, headers={"Range": "bytes=0-15"})
        self.assertEqual(st1, 206)
        self.assertEqual(len(head), 16)
        self.assertEqual(hdrs1.get("Content-Range"), f"bytes 0-15/{demo_size}")

        st2, hdrs2, tail = self._get(demo_url, headers={"Range": "bytes=-16"})
        self.assertEqual(st2, 206)
        self.assertEqual(len(tail), 16)
        self.assertEqual(hdrs2.get("Content-Range"), f"bytes {demo_size - 16}-{demo_size - 1}/{demo_size}")

    def test_cofly_suites_and_benchmark_video_range_streaming(self):
        st, _, body = self._get("/api/overview")
        self.assertEqual(st, 200)
        ov = json.loads(body)
        cofly = [t for t in ov["tasks"] if t["category"].startswith("cofly_")]
        if not cofly:
            self.skipTest("No cofly_* benchmark suites present on disk")
        self.assertGreaterEqual(len(cofly), 42)
        with_demo = [t for t in cofly if any(r.get("has_demo_video") for r in t.get("runs", []))]
        self.assertEqual(len(with_demo), len(cofly))

        bench_vid_task = next(
            (t for t in cofly if any(r.get("root_key") == "benchmark" and r.get("has_demo_video") for r in t["runs"])),
            None,
        )
        self.assertIsNotNone(bench_vid_task)
        run = next(r for r in bench_vid_task["runs"] if r["root_key"] == "benchmark")
        demo_url = run["videos"]["demo"]["url"]
        demo_size = run["videos"]["demo"]["size_bytes"]
        st1, hdrs1, head = self._get(demo_url, headers={"Range": "bytes=0-15"})
        self.assertEqual(st1, 206)
        self.assertEqual(len(head), 16)
        self.assertEqual(hdrs1.get("Content-Range"), f"bytes 0-15/{demo_size}")

        st2, hdrs2, tail = self._get(demo_url, headers={"Range": "bytes=-16"})
        self.assertEqual(st2, 206)
        self.assertEqual(len(tail), 16)
        self.assertEqual(hdrs2.get("Content-Range"), f"bytes {demo_size - 16}-{demo_size - 1}/{demo_size}")

        with self.assertRaises(HTTPError) as ctx:
            self._get("/media/benchmarks/../../scenes.lock.json")
        self.assertEqual(ctx.exception.code, 404)

    def test_multi_scene_variants_and_zero_priv_eval_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp)
            s1_dir = fake_repo / "datasets/multidrone_language/benchmarks/cofly_l1_1_arrive"
            s2_dir = s1_dir / "variants/s2_industrial_plant"
            s3_dir = s1_dir / "variants/s3_cargo_port"
            eval_dir = fake_repo / "tools/cofly_eval/results/L1-1_hydrogen_zp"
            eval_q_dir = fake_repo / "tools/cofly_eval/results/L2-9_hydrogen_zp"
            for d in (s1_dir, s2_dir, s3_dir, eval_dir, eval_q_dir):
                d.mkdir(parents=True, exist_ok=True)
            (fake_repo / "scenes.lock.json").write_text('{"ue_version": "5.8.3", "maps": {}}', encoding="utf-8")

            for d, tid, slot, scene_id, title in (
                (s1_dir, "L1-1", "S1", "coast", "L1-1 抵近目标 S1"),
                (s2_dir, "L1-1__s2_industrial_plant", "S2", "industrial_plant", "L1-1 抵近目标 S2"),
                (s3_dir, "L1-1__s3_cargo_port", "S3", "cargo_port", "L1-1 抵近目标 S3"),
            ):
                (d / "task_spec.json").write_text(json.dumps({
                    "task_id": tid,
                    "parent_task_id": "L1-1",
                    "scene_slot": slot,
                    "variant_id": d.name,
                    "level": "L1",
                    "title": title,
                    "scene_id": scene_id,
                    "drone_count": 3,
                    "prompt_zh": f"三机抵近 {scene_id} 地标并悬停。",
                    "milestones_zh": ["起飞", "抵近", "悬停"],
                }), encoding="utf-8")
                (d / "metrics.json").write_text(json.dumps({
                    "success": True,
                    "checks": {"arrived": True, "hold": True},
                    "frames": 100,
                    "duration_s": 10.0,
                    "min_separation_m": 3.5,
                    "collisions": [],
                }), encoding="utf-8")
                (d / "demo_video.mp4").write_bytes(b"0123456789abcdef" * 4)

            (eval_dir / "summary.json").write_text(json.dumps({
                "task_id": "L1-1",
                "level": "L1",
                "suite_dir": "cofly_l1_1_arrive",
                "scene_id": "coast",
                "prompt_zh": "三机抵近红白灯塔并悬停。",
                "model": "gemini-4-hydrogen-high",
                "privilege_mode": "zero_privilege_fpv",
                "status": "completed",
                "steps_taken": 12,
                "duration_s": 18.5,
                "process_score_pct": 92.5,
                "milestone_score_pct": 100.0,
                "milestones_passed": 3,
                "milestones_total": 3,
                "milestone_details": [
                    {"index": 1, "title_zh": "起飞", "passed": True, "reason": "t=2.1s"},
                    {"index": 2, "title_zh": "抵近灯塔", "passed": True, "reason": "t=11.4s"},
                    {"index": 3, "title_zh": "稳态悬停", "passed": True, "reason": "hold=1.8s"},
                ],
                "check_score_pct": 80.0,
                "checks_passed": 4,
                "checks_total": 5,
                "safety_score_pct": 100.0,
                "collisions_count": 0,
                "min_separation_m": 3.42,
                "binary_success": True,
                "video_relpath": "L1-1_hydrogen_zp/eval_video.mp4",
                "notes": "Zero-privilege FPV closed-loop success.",
            }), encoding="utf-8")
            (eval_dir / "eval_video.mp4").write_bytes(b"fedcba9876543210" * 4)
            (eval_dir / "evaluation_inputs.json").write_text("{}", encoding="utf-8")
            (eval_dir / "alias.mp4").symlink_to("evaluation_inputs.json")
            (s1_dir / "evaluator.py").write_text("pass", encoding="utf-8")
            (s1_dir / "preview.jpg").write_bytes(b"preview")
            mock_dir = eval_dir.parent / "L1-1_mock"
            mock_dir.mkdir()
            (mock_dir / "summary.json").write_text(json.dumps({
                "task_id": "L1-1",
                "status": "completed",
                "privilege_mode": "zero_privilege_fpv",
                "score_valid": False,
                "process_score_pct": 0.0,
            }), encoding="utf-8")
            (eval_q_dir / "summary.json").write_text(json.dumps({
                "task_id": "L2-9",
                "level": "L2",
                "scene_id": "canyon",
                "model": "gemini-4-hydrogen-high",
                "privilege_mode": "zero_privilege_fpv",
                "status": "queued",
                "milestones_total": 4,
            }), encoding="utf-8")

            ov = build_overview(fake_repo)
            self.assertEqual(ov["scene_matrix"]["s1"], 1)
            self.assertEqual(ov["scene_matrix"]["s2"], 1)
            self.assertEqual(ov["scene_matrix"]["s3"], 1)
            self.assertEqual(ov["scene_matrix"]["total_items"], 3)
            self.assertEqual(ov["counts"]["multi_scene_variants"], 2)

            s2_task = next(t for t in ov["tasks"] if t["id"] == "L1-1__s2_industrial_plant")
            self.assertEqual(s2_task["scene_slot"], "S2")
            self.assertEqual([sb["scene_slot"] for sb in s2_task["siblings"]], ["S1", "S2", "S3"])
            self.assertEqual(
                s2_task["runs"][0]["videos"]["demo"]["url"],
                "/media/benchmarks/cofly_l1_1_arrive/variants/s2_industrial_plant/demo_video.mp4",
            )

            zp = ov["evals"]
            self.assertEqual(zp["total"], 2)
            self.assertEqual(zp["completed"], 1)
            self.assertEqual(zp["queued"], 1)
            self.assertEqual(zp["passed"], 1)
            self.assertAlmostEqual(zp["avg_process_score"], 92.5)
            self.assertEqual(zp["entries"][0]["video_url"], "/media/evals/L1-1_hydrogen_zp/eval_video.mp4")
            self.assertEqual(len(zp["entries"][0]["milestone_details"]), 3)

            srv = create_server(fake_repo, host="127.0.0.1", port=0, quiet=True)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                opener = build_opener(ProxyHandler({}))
                with opener.open(Request(base + "/evals/"), timeout=5) as r:
                    self.assertEqual(r.status, 200)
                with opener.open(Request(base + "/api/evals"), timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    ev_json = json.loads(r.read())
                    self.assertEqual(ev_json["total"], 2)
                with opener.open(base + "/media/benchmarks/cofly_l1_1_arrive/preview.jpg", timeout=5) as r:
                    self.assertEqual(r.read(), b"preview")
                for path in (
                    "/media/benchmarks/cofly_l1_1_arrive/evaluator.py",
                    "/media/benchmarks/cofly_l1_1_arrive/task_spec.json",
                    "/media/evals/L1-1_hydrogen_zp/evaluation_inputs.json",
                    "/media/eval/L1-1_hydrogen_zp/alias.mp4",
                ):
                    with self.subTest(path=path):
                        with self.assertRaises(HTTPError) as denied:
                            opener.open(base + path, timeout=5)
                        self.assertEqual(denied.exception.code, 404)
                with opener.open(Request(base + s2_task["runs"][0]["videos"]["demo"]["url"], headers={"Range": "bytes=0-15"}), timeout=5) as r:
                    self.assertEqual(r.status, 206)
                    self.assertEqual(r.read(), b"0123456789abcdef")
                with opener.open(Request(base + zp["entries"][0]["video_url"], headers={"Range": "bytes=-16"}), timeout=5) as r:
                    self.assertEqual(r.status, 206)
                    self.assertEqual(r.read(), b"fedcba9876543210")
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3)

    def test_static_html_export(self):
        html = render_static_html(REPO_ROOT, extra_runs_dirs=[self.runs_dir])
        self.assertIn("window.__SWARMFLOW_STATIC_DATA__", html)
        self.assertIn("citysample_red_sedan_front_rear_v1", html)
        self.assertIn("Junction_RedSedan", html)


if __name__ == "__main__":
    unittest.main()
