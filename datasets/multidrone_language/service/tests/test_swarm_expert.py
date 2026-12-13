"""Offline tests for the isolated SwarmCV expert manager; no AirSim is launched."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_expert import PRESET, SwarmExpertManager, SwarmInputError


class SwarmExpertManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manager = SwarmExpertManager(self.root, workspace_root=self.root / "workspace", python=self.root / "python")

    def tearDown(self):
        self.tmp.cleanup()

    def test_start_body_is_fixed_preset_only(self):
        for body in [
            {},
            {"preset": "other", "safety_confirmed": True},
            {"preset": PRESET, "safety_confirmed": False},
            {"preset": PRESET, "safety_confirmed": True, "port": 41461},
            {"preset": PRESET, "safety_confirmed": True, "command": "anything"},
        ]:
            with self.subTest(body=body), self.assertRaises(SwarmInputError):
                self.manager._validate_start(body)
        self.manager._validate_start({"preset": PRESET, "safety_confirmed": True})

    def test_episode_listing_and_artifact_boundary(self):
        ident = "EXPERT_SWARM_D3_20261018T120000Z"
        directory = self.root / "expert_episodes" / ident
        directory.mkdir(parents=True)
        manifest = {"id": ident, "status": "completed", "quality_pass": True, "created_at_utc": "2026-10-18T12:00:00Z"}
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (directory / "quality_report.json").write_text("{}\n", encoding="utf-8")
        self.assertEqual(self.manager.episodes()[0]["id"], ident)
        self.assertEqual(self.manager.artifact(ident, ["quality_report.json"]), directory / "quality_report.json")
        with self.assertRaises(PermissionError):
            self.manager.artifact(ident, ["..", "outside.json"])
        with self.assertRaises(PermissionError):
            self.manager.artifact(ident, ["video.mp4"])
        with self.assertRaises(KeyError):
            self.manager.artifact("../../bad", ["manifest.json"])

    def test_idle_status_declares_isolation_and_no_rgb(self):
        status = self.manager.status()
        self.assertFalse(status["busy"])
        self.assertEqual(status["endpoint"], "127.0.0.1:41471")
        self.assertEqual(status["collection_endpoint_untouched"], "127.0.0.1:41461")
        self.assertFalse(status["rgb_available"])


if __name__ == "__main__":
    unittest.main()
