"""Exercise the review HTTP flow and both publication channels without a live repository."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler
from zipfile import ZipFile

from tools.dashboard.reviews import Conflict
from tools.dashboard.review_sync import PATHS
from tools.dashboard.server import create_server


class Remote:
    def __init__(self):
        self.objects = {}

    def files(self):
        return {k: len(v) for k, v in self.objects.items()}

    def read(self, path):
        return json.loads(self.objects[path])

    def upload(self, path, data):
        self.objects[path] = data.read_bytes() if isinstance(data, Path) else data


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

    def test_sync_isolated_and_read_back(self):
        with self.assertRaises(HTTPError):
            self.request({"kind": "all", "action": "upload"}, "/api/sync")
        self.assertEqual(self.sync.sync_one("tasks", False)[0], "pending")
        self.assertFalse(self.sync.remote.objects)
        self.sync.sync_one("tasks", True)
        before = dict(self.sync.remote.objects)
        self.assertNotIn(PATHS["reviews"], before)
        self.store.save(self.data)
        self.sync.sync_one("reviews", True)
        for path, value in before.items():
            self.assertEqual(self.sync.remote.objects[path], value)
        reviews = self.sync.remote.read(PATHS["reviews"])["reviews"]
        self.assertNotIn("reviewer", reviews[0])
        self.assertEqual(reviews[0]["comment"], self.data["comment"])
        self.sync.remote.objects[PATHS["reviews"]] = b'{"reviews":[{"other":true}]}'
        with self.assertRaises(Conflict):
            self.sync.sync_one("reviews", True)
        self.assertEqual(self.sync.sync_one("tasks", False)[0], "synced")
