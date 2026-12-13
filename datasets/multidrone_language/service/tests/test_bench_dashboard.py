import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from bench_dashboard import BenchDashboard
from bench_job import BenchJob
from bench_snapshot import snapshot


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def episode(path, passed=True):
    write(path / "task.json", {"id": "task-a", "instruction": "A"})
    write(path / "success.json", {"success": passed, "frames": 18})
    (path / "trajectory.jsonl").write_text("{}\n")
    (path / "video").mkdir()
    (path / "video/clip.mp4").write_bytes(b"fixture")


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.day = self.root / "runs/2026-12-09"
        self.day.mkdir(parents=True)
        probe = patch("bench_snapshot.gpu_inventory", return_value=[])
        probe.start()
        self.addCleanup(probe.stop)

    def test_parallel_generators_publish_once_and_report_failure_or_lost_process(self):
        with BenchJob(self.root, "task-a", "Task A", self.day / "one") as first:
            with self.assertRaisesRegex(ValueError, "failure fixture"):
                with BenchJob(self.root, "task-a", "Task A", self.day / "two") as second:
                    first.stage("加载")
                    second.stage("复核")
                    rows = snapshot(self.root)["jobs"]
                    self.assertEqual({row["id"] for row in rows}, {first.id, second.id})
                    self.assertEqual({row["status"] for row in rows}, {"running"})
                    raise ValueError("failure fixture")
            ready = self.root / "private"
            episode(ready)
            before_publish = first.record.copy()
            first.publish(ready)
        # A reader can observe the atomic rename before the generator updates its ledger.
        write(first.path, before_publish)
        rows = {row["id"]: row for row in snapshot(self.root)["jobs"]}
        self.assertEqual(set(rows), {first.id, second.id})
        self.assertEqual((rows[first.id]["status"], rows[first.id]["frames"]), ("completed", 18))
        self.assertEqual((rows[second.id]["stage"], rows[second.id]["note"]), ("复核", "failure fixture"))
        write(second.path, dict(second.record, status="running", process_token="previous-boot"))
        rows = {row["id"]: row for row in snapshot(self.root)["jobs"]}
        self.assertEqual(rows[second.id]["status"], "interrupted")

    def test_existing_instances_batches_and_evaluations_have_distinct_counts(self):
        episode(self.day / "old")
        episode(self.day / "rejected", passed=False)
        episode(self.day / ".staging")
        write(self.day / "partial/task.json", {"id": "task-a"})
        write(self.day / "other/task.json", [])
        directory = self.root / "system/console/batches/BATCH_example"
        write(directory.with_suffix(".json"), {"manifest": {"items": [
            {"case_id": "a", "task_id": "M01"}, {"case_id": "b", "task_id": "M02"}]}})
        write(directory / "summary.json", {"status": "running", "mode": "real", "total": 2, "completed_items": 1,
                                            "auto_qa_failed": 1, "items": [{"case_id": "a", "status": "auto_qa_failed"}]})
        write(self.root / "evaluation/suite/metrics.json", {"L3-A": {"samples": 12}})
        write(self.root / "evaluation/suite/L3-A/design.json", {"code": "L3-A"})
        data = snapshot(self.root)
        self.assertEqual(len(data["warnings"]), 1)
        outcomes = {row["instance"]: row["status"] for row in data["jobs"] if row["kind"] == "bench"}
        self.assertEqual(outcomes, {"old": "completed", "rejected": "failed", "partial": "incomplete"})
        batch, = [row for row in data["jobs"] if row["kind"] == "batch"]
        self.assertEqual((batch["status"], batch["done"], batch["total"]), ("unknown", 1, 2))
        self.assertEqual(batch["tasks"]["M01"]["failed"], 1)
        self.assertEqual(len([row for row in data["jobs"] if row["kind"] == "evaluation"]), 1)

    def test_ssh_refresh_is_single_flight_and_preserves_last_success_on_disconnect(self):
        write(self.root / "config/bench-nodes.json", {"nodes": [
            {"id": "remote", "ssh_host": "gpu", "data_root": "/data with spaces"}]})
        board = BenchDashboard(self.root)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def remote(_node):
            started.set()
            release.wait(3)
            return {"jobs": [{"id": "same", "status": "running"}], "gpus": [], "warnings": [],
                    "updated_at": "2026-12-08T00:00:00+00:00"}
        def wait_done():
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                with board.lock:
                    if "remote" not in board.pending:
                        return
                time.sleep(.01)
            self.fail("SSH worker did not finish")
        with patch("bench_dashboard.ssh_snapshot", side_effect=remote) as fetch:
            result = board.view()["nodes"]
            self.assertTrue(started.wait(1))
            self.assertEqual([n["status"] for n in result], ["online", "connecting"])
            board.view()
            self.assertEqual(fetch.call_count, 1)
            release.set()
            wait_done()
        board.next_poll["remote"] = 0
        with patch("bench_dashboard.ssh_snapshot", side_effect=OSError("offline")):
            board.view()
            wait_done()
        local, cached = board.view()["nodes"]
        self.assertEqual(local["status"], "online")
        self.assertEqual((cached["status"], cached["jobs"][0]["id"], cached["error"]), ("offline", "same", "offline"))
        self.assertEqual(cached["updated_at"], "2026-12-08T00:00:00+00:00")

    def test_preview_is_scoped_to_a_published_run(self):
        episode(self.day / "one")
        image = self.day / "one/start_finish.jpg"
        image.write_bytes(b"fixture")
        board = BenchDashboard(self.root)
        self.assertEqual(board.preview("2026-12-09", "one"), image)
        with self.assertRaises(FileNotFoundError):
            board.preview("2026-12-09", "..")
        image.unlink()
        image.symlink_to(self.root / "private.jpg")
        with self.assertRaises(FileNotFoundError):
            board.preview("2026-12-09", "one")


if __name__ == "__main__":
    unittest.main()
