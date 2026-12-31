"""Unit tests for tools.cofly_eval.trajectory_minimap."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from tools.cofly_eval.trajectory_minimap import (
    MinimapCardRenderer,
    detect_bl_box_replace_rect,
    detect_minimap_rect,
    discover_all_video_targets,
    has_minimap_tag,
    load_trajectory_series,
    overlay_video_with_minimap,
)


class TrajectoryMinimapTests(unittest.TestCase):
    def test_01_discover_all_135_video_targets(self) -> None:
        targets = discover_all_video_targets()
        self.assertEqual(len(targets), 135)
        counts: dict[str, int] = {}
        seen_videos: set[Path] = set()
        for t in targets:
            counts[t.kind] = counts.get(t.kind, 0) + 1
            self.assertTrue(t.video_path.is_file(), f"Missing video: {t.video_path}")
            self.assertGreater(t.video_path.stat().st_size, 0, f"Empty video: {t.video_path}")
            self.assertTrue(t.traj_path.is_file(), f"Missing traj: {t.traj_path}")
            self.assertGreater(t.traj_path.stat().st_size, 0, f"Empty traj: {t.traj_path}")
            resolved = t.video_path.resolve()
            self.assertNotIn(resolved, seen_videos, f"Duplicate video path: {resolved}")
            seen_videos.add(resolved)

        self.assertEqual(counts.get("S1", 0) + counts.get("S1-legacy", 0), 42)
        self.assertEqual(counts.get("S2", 0), 42)
        self.assertEqual(counts.get("S3", 0), 42)
        self.assertEqual(counts.get("EVAL", 0), 9)

    def test_02_parse_all_135_trajectories_zero_failures(self) -> None:
        targets = discover_all_video_targets()
        self.assertEqual(len(targets), 135)
        for t in targets:
            series = load_trajectory_series(t.traj_path, t.spec_path)
            self.assertGreaterEqual(len(series.drone_ids), 1, f"No drones in {t.target_id}")
            self.assertGreaterEqual(len(series.times_s), 1, f"No frames in {t.target_id}")
            self.assertEqual(len(series.bounds_ne), 4)
            self.assertTrue(all(math.isfinite(v) for v in series.bounds_ne))

    def test_03_schema_variants_and_yaw_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. JSONL schema with quaternion_xyzw (+90 deg yaw)
            s45 = math.sin(math.radians(45.0))
            c45 = math.cos(math.radians(45.0))
            jl = root / "traj.jsonl"
            jl.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "frame": 0,
                                "t_s": 0.0,
                                "agents": {
                                    "Drone1": {
                                        "position_world_ned_m": [0.0, 0.0, -5.0],
                                        "quaternion_xyzw": [0.0, 0.0, s45, c45],
                                    }
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "frame": 1,
                                "t_s": 0.1,
                                "agents": {
                                    "Drone1": {
                                        "position_world_ned_m": [0.0, 2.0, -5.0],
                                        "quaternion_xyzw": [0.0, 0.0, s45, c45],
                                    }
                                },
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            s_jl = load_trajectory_series(jl)
            self.assertEqual(s_jl.drone_ids, ("Drone1",))
            pt0 = s_jl.tracks["Drone1"][0]
            assert pt0 is not None
            self.assertAlmostEqual(pt0[2], 90.0, places=2)

            # 2. List schema with pos_ned_m and no yaw (path tangent fallback -> East=+90)
            jlist = root / "traj_list.json"
            jlist.write_text(
                json.dumps(
                    [
                        {"frame": 0, "time_s": 0.0, "agents": {"Drone1": {"pos_ned_m": [10.0, 0.0, -4.0]}}},
                        {"frame": 1, "time_s": 0.5, "agents": {"Drone1": {"pos_ned_m": [10.0, 5.0, -4.0]}}},
                    ]
                ),
                encoding="utf-8",
            )
            s_list = load_trajectory_series(jlist)
            pt_l0 = s_list.tracks["Drone1"][0]
            assert pt_l0 is not None
            self.assertAlmostEqual(pt_l0[2], 90.0, places=2)

            # 3. Dict schema with position_ue_cm fallback
            jdict = root / "traj_ue.json"
            jdict.write_text(
                json.dumps(
                    {
                        "hz": 10,
                        "targets": {"T1": {"center_2d_ned_m": [20.0, 10.0]}},
                        "frames": [
                            {"frame": 0, "agents": {"Drone1": {"position_ue_cm": [1000.0, 500.0, 800.0], "yaw_deg": 0.0}}},
                            {"frame": 1, "agents": {"Drone1": {"position_ue_cm": [1500.0, 500.0, 800.0], "yaw_deg": 0.0}}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            s_dict = load_trajectory_series(jdict)
            self.assertEqual(len(s_dict.landmarks), 1)
            self.assertAlmostEqual(s_dict.tracks["Drone1"][1][0], 15.0, places=3)  # type: ignore[index]

    def test_04_minimap_render_shape_and_layout_placement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tj = Path(td) / "traj.json"
            tj.write_text(
                json.dumps(
                    {
                        "frames": [
                            {
                                "frame": i,
                                "t_s": i * 0.1,
                                "agents": {
                                    "Drone1": {"position_world_ned_m": [i * 1.5, i * 0.5, -10.0], "yaw_deg": 18.0},
                                    "Drone2": {"position_world_ned_m": [i * 1.2, -i * 0.7, -10.0], "yaw_deg": -30.0},
                                },
                            }
                            for i in range(20)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            series = load_trajectory_series(tj)
            renderer = MinimapCardRenderer(series, card_size=268)
            card = renderer.render_card(10.5)
            self.assertEqual(card.shape, (268, 268, 3))
            self.assertEqual(card.dtype, np.uint8)

            # Fullscreen frame -> true bottom-left (16, 1080-16-268 = 796)
            full_frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
            rect_full = detect_minimap_rect(full_frame, card_size=268, margin=16)
            self.assertEqual(rect_full, (16, 796, 268, 268))

            # Split-HUD frame -> bottom-left of overview viewport (16, 764-16-268 = 480)
            hud_frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
            hud_frame[0:44, :] = 24
            hud_frame[764:1080, 0:1280] = 22
            rect_hud = detect_minimap_rect(hud_frame, card_size=268, margin=16)
            self.assertEqual(rect_hud, (16, 480, 268, 268))

            # Dark overview band at 708..760 (e.g. night CargoPort water) must not trigger 704 split
            dark_water_hud = hud_frame.copy()
            dark_water_hud[708:760, 20:1260] = 50
            self.assertEqual(detect_minimap_rect(dark_water_hud, card_size=268, margin=16), (16, 480, 268, 268))

            # True 720 split-HUD (e.g. S2/S3 L2-15/16/17) -> (16, 720-16-268 = 436)
            hud_720 = hud_frame.copy()
            hud_720[720:764, 0:1280] = 22
            self.assertEqual(detect_minimap_rect(hud_720, card_size=268, margin=16), (16, 436, 268, 268))

            # Bottom-left box replacement rect leaves >= 8px margin before middle telemetry HUD
            hud_bl = hud_frame.copy()
            hud_bl[836:840, 574:1200] = 180
            rx, ry, rw, rh = detect_bl_box_replace_rect(hud_bl)
            self.assertEqual((rx, ry), (8, 828))
            self.assertLessEqual(rx + rw, 566)
            self.assertGreaterEqual(rw, 550)

            before = full_frame.copy()
            renderer.overlay_on_frame(full_frame, 10.5, rect_full)
            # Outside rect unchanged; inside rect blended
            self.assertTrue(np.array_equal(full_frame[:790, :], before[:790, :]))
            self.assertFalse(np.array_equal(full_frame[796:1064, 16:284], before[796:1064, 16:284]))

    def test_05_video_roundtrip_and_idempotency_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp4 = root / "sample.mp4"
            tj = root / "traj.json"

            n_frames = 12
            tj.write_text(
                json.dumps(
                    {
                        "frames": [
                            {
                                "frame": i,
                                "t_s": i * 0.1,
                                "agents": {
                                    "Drone1": {"position_world_ned_m": [float(i), float(i) * 0.5, -8.0], "yaw_deg": 25.0}
                                },
                            }
                            for i in range(n_frames)
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Create tiny 1920x1080 mp4 via ffmpeg rawvideo pipe
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "1920x1080",
                "-r",
                "10",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            frame = np.full((1080, 1920, 3), 90, dtype=np.uint8)
            for _ in range(n_frames):
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            self.assertEqual(proc.wait(), 0)
            self.assertFalse(has_minimap_tag(mp4))

            res1 = overlay_video_with_minimap(mp4, tj, max_size_mb=25.0)
            self.assertEqual(res1["status"], "rendered")
            self.assertLessEqual(res1["size_mb"], 25.0)
            self.assertTrue(has_minimap_tag(mp4))

            # Second run must skip idempotently without re-encoding
            res2 = overlay_video_with_minimap(mp4, tj, max_size_mb=25.0)
            self.assertEqual(res2["status"], "skipped_already_tagged")

            cap = cv2.VideoCapture(str(mp4))
            cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self.assertEqual(cnt, n_frames)


if __name__ == "__main__":
    unittest.main(verbosity=2)
