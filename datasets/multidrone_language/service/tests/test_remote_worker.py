"""Offline recovery checks for the headless ModelScope worker."""
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools import remote_worker
from modelscope_sync import SCHEMA, digest


class RemoteWorkerRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="remote-worker-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "datasets" / "multidrone_language"
        self.root.mkdir(parents=True)
        self.job_id = "JOB_0123456789abcdef"
        self.site_ref = {"id": "SITE_0123456789abcdef", "revision": 1, "sha256": "a" * 64}
        self.request = {"schema": SCHEMA, "job_id": self.job_id, "created_at": "2026-12-17T00:00:00+00:00",
                        "requested_by": "test-user", "site": dict(self.site_ref), "site_ref": self.site_ref,
                        "plan": {"site_ref": self.site_ref, "specs": [{"case_id": "CASE_1"}]},
                        "scene_lock": {}}
        self.request["request_sha256"] = digest(self.request)

    def test_job_maps_to_a_stable_batch_id(self):
        expected = "BATCH_0123456789abcdef"
        self.assertEqual(remote_worker.batch_id_for_job(self.job_id), expected)
        self.assertEqual(remote_worker.batch_id_for_job(self.job_id), expected)
        with self.assertRaises(ValueError):
            remote_worker.batch_id_for_job("JOB_invalid")

    def test_interrupted_batch_resumes_with_its_persisted_id(self):
        batch_id = "BATCH_fedcba9876543210"
        batches = Mock()
        batches.cancel = threading.Event()
        batches.create.return_value = {"id": batch_id}
        batches.detail.side_effect = [
            {"summary": {"status": "interrupted"}, "resumable": True, "running": False},
            {"summary": {"status": "completed_pending_review", "items": [], "total": 1,
                          "completed_items": 1, "status_counts": {}}, "running": False},
        ]
        app = SimpleNamespace(cancel=threading.Event(), portal=SimpleNamespace(batches=batches),
                              scenes=SimpleNamespace(stop=Mock()))
        current_status = {"state": "running", "batch_id": batch_id}

        with patch.object(remote_worker, "verify_imported_site"), \
                patch.object(remote_worker, "copy_site"), \
                patch.object(remote_worker, "App", return_value=app), \
                patch.object(remote_worker, "collect_result", return_value={"files": []}), \
                patch.object(remote_worker, "upload_tree"), \
                patch.object(remote_worker, "status") as status_update:
            remote_worker.process_request(self.root, self.request, current_status)

        batches.create.assert_called_once()
        self.assertEqual(batches.create.call_args.kwargs["ident"], batch_id)
        self.assertTrue(batches.start.call_args.args[1]["resume"])
        self.assertTrue(batches.start.call_args.kwargs["site_consent"])
        self.assertEqual(status_update.call_args.args[1], "completed")
        app.scenes.stop.assert_called_once()
