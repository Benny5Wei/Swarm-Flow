"""Exercise the review HTTP flow and independent publication channels without a live repository."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import threading
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler
from zipfile import ZipFile

from tools.dashboard.reviews import Conflict, encode, revision
from tools.dashboard.review_sync import ModelScope, PATHS, RemoteFile, ReviewSync
from tools.dashboard.server import create_server


class Remote:
    def __init__(self):
        self.objects = {}
        self.listings = 0
        self.reads = []
        self.versioned = True

    def files(self):
        self.listings += 1
        return {k: RemoteFile(len(v), revision(v.hex()) if self.versioned else None)
                for k, v in self.objects.items()}

    def read(self, path, entry=None):
        self.reads.append(path)
        return json.loads(self.objects[path])

    def upload(self, path, data):
        self.objects[path] = data.read_bytes() if isinstance(data, Path) else data

    def download(self, path, entry, target):
        target.write_bytes(self.objects[path])


class ArchiveDownloadTests(unittest.TestCase):
    def setUp(self):
        self.payload = b"seventeen letters"
        self.entry = RemoteFile(len(self.payload), "pinned")
        self.client = ModelScope()
        self.client.api = Mock()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "videos.zip"

    @patch("tools.dashboard.review_sync.PART_BYTES", 4)
    def test_disjoint_parts_are_reassembled_in_order(self):
        def part(repo, kind, name, revision, headers):
            self.assertEqual(revision, "pinned")
            interval = headers["Range"].removeprefix("bytes=")
            start, last = map(int, interval.split("-"))
            response = Mock(status_code=206, headers={"Content-Range": f"bytes {interval}/{self.entry.size}"})
            response.iter_content.return_value = [self.payload[start:last + 1]]
            return nullcontext(response)

        self.client.api.legacy.download_stream.side_effect = part
        self.client.download("archive", self.entry, self.path)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(self.client.api.legacy.download_stream.call_count, 5)

    @patch("tools.dashboard.review_sync.PART_BYTES", 4)
    def test_server_ignores_range(self):
        response = Mock(status_code=200)
        response.iter_content.return_value = [self.payload]
        self.client.api.legacy.download_stream.return_value = nullcontext(response)
        self.client.download("archive", self.entry, self.path)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(self.client.api.legacy.download_stream.call_count, 1)

    @patch("tools.dashboard.review_sync.PART_BYTES", 4)
    def test_wrong_range_is_rejected(self):
        response = Mock(status_code=206, headers={"Content-Range": "bytes 1-4/17"})
        self.client.api.legacy.download_stream.return_value = nullcontext(response)
        with self.assertRaises(IOError):
            self.client.download("archive", self.entry, self.path)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.server = create_server(Path(tmp.name), port=0, quiet=True)
        self.addCleanup(self.server.server_close)
        self.store = self.server.reviews
        self.store.root.mkdir(parents=True)
        self.store.catalog.write_text('[{"id":"L2-7-S1","video_file":"demo.mp4"}]')
        with ZipFile(self.store.archive, "w") as videos:
            videos.writestr("demo.mp4", b"film")
        self.sync = self.server.sync
        self.sync.remote = Remote()
        self.run_dir = self.sync.evals.results / "L1-1_astra_zp"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "summary.json").write_bytes(encode(dict(
            task_id="L1-1", status="completed", privilege_mode="zero_privilege_fpv", model="astra",
            process_score_pct=62, notes="local-only", score_valid=True,
        )))
        (self.run_dir / "eval_video.mp4").write_bytes(b"replay")
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.opener = build_opener(ProxyHandler({}))
        self.task = self.request()["tasks"][0]
        self.data = dict(task_id=self.task["id"], version=self.task["version"], reviewer="评审甲",
                         comment="00:12 桥墩遮挡", verdict="需修改", expected_updated_at="")

    def request(self, data=None, path="/api/review", origin=None):
        req = Request(self.base + path, data=json.dumps(data).encode() if data else None,
                      headers={"Content-Type": "application/json", "Origin": origin or self.base})
        with self.opener.open(req, timeout=3) as response:
            return json.load(response)

    def sync_action(self, kind, action):
        start = self.request({"kind": kind, "action": action}, "/api/sync")
        self.assertTrue(start["busy"])
        deadline = monotonic() + 3
        while monotonic() < deadline:
            state = self.request(path="/api/sync")
            if not state["busy"]:
                return state[kind]
            sleep(0.01)
        self.fail("同步超时")

    def test_review_history_and_conflicts(self):
        req = Request(self.base + self.task["video_url"], headers={"Range": "bytes=1-2"})
        with self.opener.open(req, timeout=3) as response:
            self.assertEqual(response.read(), b"il")
        with self.assertRaises(HTTPError) as denied:
            self.request(self.data, origin="http://other")
        self.assertEqual(denied.exception.code, 403)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(self.request, [self.data, dict(self.data, reviewer="乙")])
        self.assertEqual(sorted([len(a["reviews"]), len(b["reviews"])]), [1, 2])
        with self.assertRaises(HTTPError) as stale:
            self.request(self.data)
        self.assertEqual(stale.exception.code, 409)
        latest = next(r for r in self.request()["reviews"] if r["reviewer"] == "评审甲")
        self.request(dict(self.data, verdict="通过", expected_updated_at=latest["updated_at"]))
        self.assertEqual(len(json.loads(self.store.opinions.read_text())), 3)
        self.store.catalog.write_text('[{"id":"L2-7-S1","video_file":"demo.mp4","title":"新版"}]')
        self.assertNotEqual(self.task["version"], self.request()["tasks"][0]["version"])
        with self.assertRaises(Conflict):
            self.store.save(self.data)

    def test_layout_links_original_until_video_or_prompt_changes(self):
        self.store.save(self.data)
        item, = json.loads(self.store.catalog.read_text())
        with ZipFile(self.store.archive, "w") as archive:
            archive.writestr("demo.mp4", b"same flight with a new layout")
            video = archive.getinfo("demo.mp4")
        item["presentation"] = {"source_version": self.task["version"],
                                "render_version": revision([item, video.CRC, video.file_size])}
        self.store.catalog.write_bytes(encode([item]))
        rendered = self.request()["tasks"][0]
        self.assertEqual(rendered["original_version"], self.task["version"])
        self.assertNotEqual(rendered["version"], self.task["version"])
        self.assertNotIn("original_version", self.store.publication("tasks")["tasks"][0])
        self.store.catalog.write_bytes(encode([dict(item, instruction="新任务")]))
        self.assertNotIn("original_version", self.request()["tasks"][0])
        self.store.catalog.write_bytes(encode([item]))
        with ZipFile(self.store.archive, "w") as archive:
            archive.writestr("demo.mp4", b"different flight")
        self.assertNotIn("original_version", self.request()["tasks"][0])

    def test_sync_isolated_and_read_back(self):
        with self.assertRaises(HTTPError):
            self.request({"kind": "all", "action": "upload"}, "/api/sync")
        self.assertEqual(self.sync.sync_one("tasks", "check")[0], "pending")
        self.assertFalse(self.sync.remote.objects)
        self.sync.sync_one("tasks", "upload")
        before = dict(self.sync.remote.objects)
        self.assertNotIn(PATHS["reviews"], before)
        self.store.save(self.data)
        self.sync.sync_one("reviews", "upload")
        for path, value in before.items():
            self.assertEqual(self.sync.remote.objects[path], value)
        reviews = self.sync.remote.read(PATHS["reviews"])["reviews"]
        self.assertNotIn("reviewer", reviews[0])
        self.assertEqual(reviews[0]["comment"], self.data["comment"])
        self.sync.remote.objects[PATHS["reviews"]] = b'{"reviews":[{"other":true}]}'
        with self.assertRaises(Conflict):
            self.sync.sync_one("reviews", "check")
        self.sync.remote.objects[PATHS["reviews"]] = b"invalid json"
        self.assertEqual(self.sync_action("reviews", "upload")["state"], "synced")
        self.assertEqual(self.sync.remote.read(PATHS["reviews"])["reviews"], reviews)
        self.assertEqual(self.sync.sync_one("tasks", "check")[0], "synced")

    def test_eval_sync_round_trip_and_isolation(self):
        self.assertEqual(self.sync_action("evals", "upload")["state"], "synced")
        manifest = self.sync.remote.read(PATHS["evals"])
        self.assertEqual(set(self.sync.remote.objects), {PATHS["evals"], manifest["video_archive"]})
        self.assertNotIn("notes", manifest["entries"][0])
        video = self.run_dir / "eval_video.mp4"
        video.write_bytes(b"edited")
        self.assertEqual(self.sync.status()["evals"]["state"], "pending")
        self.assertEqual(self.sync_action("evals", "download")["state"], "synced")
        self.assertEqual(video.read_bytes(), b"replay")
        self.assertEqual(self.sync_action("evals", "check")["state"], "synced")
        self.assertEqual(self.store.records(), [])

    def test_invalid_eval_manifest_cannot_overwrite_files(self):
        self.sync.sync_one("evals", "upload")
        remote = self.sync.remote
        manifest = remote.read(PATHS["evals"])
        manifest["entries"][0]["run_key"] = "../other"
        remote.objects[PATHS["evals"]] = encode(manifest)
        self.assertEqual(self.sync_action("evals", "download")["state"], "conflict")
        self.assertEqual((self.run_dir / "eval_video.mp4").read_bytes(), b"replay")

    def test_check_reuses_verified_versions_across_restarts(self):
        remote = self.sync.remote
        for kind in PATHS:
            self.sync.sync_one(kind, "upload")
        for receipt in self.sync.saved.values():
            del receipt["remote_revision"]
        remote.reads.clear()
        remote.listings = 0
        self.sync.run(list(PATHS), "check")
        self.assertEqual(remote.listings, 1)
        self.assertCountEqual(remote.reads, PATHS.values())
        remote.reads.clear()
        restarted = ReviewSync(self.store, remote)
        restarted.run(list(PATHS), "check")
        self.assertEqual(remote.listings, 2)
        self.assertEqual(remote.reads, [])
        self.assertTrue(all(restarted.status()[kind]["state"] == "synced" for kind in PATHS))
        self.store.save(self.data)
        restarted.run(["reviews"], "check")
        self.assertEqual(restarted.status()["reviews"]["state"], "pending")
        self.assertEqual(remote.reads, [])
        del remote.objects[self.store.archive_name]
        self.assertEqual(restarted.sync_one("tasks", "check")[0], "pending")

    def test_remote_changes_and_unversioned_files(self):
        self.store.save(self.data)
        self.sync.sync_one("reviews", "upload")
        remote = self.sync.remote
        path = PATHS["reviews"]
        remote.reads.clear()
        changed = remote.objects[path].replace(b"00:12", b"00:13")
        remote.objects[path] = changed
        with self.assertRaises(Conflict):
            self.sync.sync_one("reviews", "check")
        self.assertEqual(remote.reads, [path])
        self.assertEqual(remote.objects[path], changed)
        remote.versioned = False
        self.sync.run(["reviews"], "check")
        self.assertEqual(self.sync.status()["reviews"]["state"], "conflict")
        self.assertEqual(remote.reads, [path, path])

    def test_download_reviews_reuses_local_names_and_preserves_backup(self):
        self.store.save(self.data)
        before = self.store.opinions.read_bytes()
        publication = self.store.publication("reviews")
        known = publication["reviews"][0]
        publication["reviews"].append(dict(known, reviewer_id="deadbeefcafed00d", comment="远端意见"))
        publication["reviews"].insert(0, dict(known, reviewer_id="首轮", verdict="历史意见", updated_at=None))
        self.sync.remote.objects[PATHS["reviews"]] = encode(publication)

        result = self.sync_action("reviews", "download")

        self.assertEqual(result["state"], "synced")
        reviews = self.request()["reviews"]
        self.assertEqual([r["reviewer"] for r in reviews], ["评审员-首轮", "评审甲", "评审员-deadbeef"])
        self.assertEqual(self.store.publication("reviews"), publication)
        backup, = self.store.root.glob("backups/reviews-*/reviews.json")
        self.assertEqual(backup.read_bytes(), before)

    def test_download_tasks_overwrites_catalog_and_video_as_a_batch(self):
        self.sync.sync_one("tasks", "upload")
        self.store.save(self.data)
        opinions = self.store.opinions.read_bytes()
        self.store.catalog.write_text('[{"id":"L2-8-S1","video_file":"draft.mp4"}]')
        with ZipFile(self.store.archive, "w") as videos:
            videos.writestr("draft.mp4", b"draft")
        previous_archive = self.store.archive.read_bytes()
        previous_catalog = self.store.catalog.read_bytes()
        self.assertEqual(self.sync_action("tasks", "download")["state"], "synced")
        self.assertEqual(self.request()["tasks"][0], self.task)
        self.assertEqual(self.store.opinions.read_bytes(), opinions)
        with self.opener.open(self.base + self.task["video_url"], timeout=3) as response:
            self.assertEqual(response.read(), b"film")
        backup, = self.store.root.glob("backups/tasks-*")
        self.assertEqual((backup / "tasks.json").read_bytes(), previous_catalog)
        self.assertEqual((backup / "videos.zip").read_bytes(), previous_archive)

    def test_download_tasks_rejects_untrusted_archive(self):
        self.sync.sync_one("tasks", "upload")
        remote = self.sync.remote
        publication = self.store.publication("tasks")
        before = self.store.catalog.read_bytes(), self.store.archive.read_bytes()
        path = PATHS["tasks"]
        archive = publication["video_archive"]
        remote.objects[path] = encode(dict(publication, video_archive="cofly-s/../other.zip"))
        self.assertEqual(self.sync_action("tasks", "download")["state"], "conflict")
        remote.objects[path] = encode(publication)
        remote.objects[archive] = b"0" * publication["video_bytes"]
        self.assertEqual(self.sync_action("tasks", "download")["state"], "error")
        self.assertEqual((self.store.catalog.read_bytes(), self.store.archive.read_bytes()), before)
        self.assertFalse((self.store.root / "backups").exists())

    def test_download_does_not_replace_concurrent_review_write(self):
        remote = self.sync.remote
        remote.objects[PATHS["reviews"]] = encode({"reviews": []})
        read = remote.read

        def read_while_saving(path, entry):
            self.store.save(self.data)
            return read(path, entry)

        remote.read = read_while_saving
        result = self.sync_action("reviews", "download")
        self.assertEqual(result["state"], "conflict")
        self.assertIn("本地文件已有更新", result["message"])
        self.assertEqual(self.request()["reviews"][0]["reviewer"], self.data["reviewer"])

    def test_task_replacement_rolls_back_on_second_file_failure(self):
        self.sync.sync_one("tasks", "upload")
        self.store.catalog.write_text('[{"id":"L2-7-S1","video_file":"demo.mp4","title":"保留本地"}]')
        before = self.store.catalog.read_bytes(), self.store.archive.read_bytes()
        replace = Path.replace

        def fail_video_replace(source, target):
            if target == self.store.archive:
                raise OSError("test failure")
            return replace(source, target)

        with patch.object(Path, "replace", fail_video_replace):
            self.assertEqual(self.sync_action("tasks", "download")["state"], "error")
        self.assertEqual((self.store.catalog.read_bytes(), self.store.archive.read_bytes()), before)

    def test_listing_failure_does_not_expose_provider_details(self):
        def fail():
            raise OSError("sensitive details")

        self.sync.remote.files = fail
        self.sync.run(list(PATHS), "check")
        for kind in PATHS:
            channel = self.sync.status()[kind]
            self.assertEqual(channel["state"], "error")
            self.assertNotIn("sensitive", channel["message"])
        self.assertFalse(self.sync.busy)
