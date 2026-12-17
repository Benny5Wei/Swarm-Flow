"""Offline persistence tests for the ModelScope-backed remote queue."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modelscope_sync as sync


class RemoteSyncRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="modelscope-queue-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.site = {"id": "SITE_0123456789abcdef", "revision": 1, "sha256": "a" * 64}
        self.plan = {"site_ref": {key: self.site[key] for key in ("id", "revision", "sha256")},
                     "specs": [{"case_id": "CASE_1"}]}

    def enqueue_and_restart(self):
        sync.RemoteSync(self.root).enqueue(self.site, self.plan, "test-user")
        return sync.RemoteSync(self.root)

    def test_restart_restores_unpublished_jobs_and_retries_upload(self):
        restarted = self.enqueue_and_restart()
        job_id = next(iter(restarted.pending))
        record = restarted._read(job_id)
        self.assertNotIn("synced_at", record)

        with patch.object(sync, "download_json", return_value=None), \
                patch.object(sync, "upload_json") as upload:
            restarted._upload(job_id)

        self.assertEqual(upload.call_count, 2)
        self.assertTrue(restarted._read(job_id).get("synced_at"))
        self.assertNotIn(job_id, restarted.pending)
        self.assertFalse(sync.RemoteSync(self.root).pending)

    def test_retry_does_not_overwrite_worker_progress(self):
        restarted = self.enqueue_and_restart()
        job_id = next(iter(restarted.pending))
        request = restarted._read(job_id)["request"]
        remote_status = {"schema": sync.SCHEMA, "job_id": job_id, "state": "running",
                         "updated_at": sync.utc(), "request_sha256": request["request_sha256"]}

        with patch.object(sync, "download_json", side_effect=[request, remote_status]), \
                patch.object(sync, "upload_json") as upload:
            restarted._upload(job_id)

        upload.assert_not_called()
        self.assertEqual(restarted._read(job_id)["status"]["state"], "running")
        self.assertTrue(restarted._read(job_id).get("synced_at"))
