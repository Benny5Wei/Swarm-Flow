from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cosysairsim as air
import numpy as np

from city_run import CityOverview, TrajectoryViews, compose_frame, survey_overview
from city_video import HFOV, fit_image


class ExternalCameraClient:
    def __init__(self):
        self.home = np.array([-19.0, 14.0, -83.0])
        self.internal_offset = np.array([37.0, -24.0, 16.0])
        self.image_depth = 220.0
        self.stamp = 100_000_000
        self.fov = 55.0
        self.pose = None

    def simSetCameraPose(self, _, pose, vehicle_name):
        self.pose = pose

    def simSetCameraFov(self, _, fov, vehicle_name):
        self.fov = fov

    def simGetCameraInfo(self, _, vehicle_name):
        p = self.pose.position
        shift = self.internal_offset - self.home
        position = air.Vector3r(p.x_val + shift[0], p.y_val + shift[1], p.z_val + shift[2])
        return SimpleNamespace(pose=air.Pose(position, self.pose.orientation), fov=self.fov)

    def simGetImages(self, _, vehicle_name):
        pose = self.simGetCameraInfo("overview", vehicle_name).pose
        return [SimpleNamespace(time_stamp=self.stamp, camera_position=pose.position,
                                camera_orientation=pose.orientation, width=160, height=90,
                                image_data_float=np.full(160 * 90, self.image_depth, dtype=np.float32))]


class CityVideoTests(unittest.TestCase):
    def setUp(self):
        self.client = ExternalCameraClient()
        self.eye = np.array([-92.0, 50.0, -343.0])
        self.look = np.array([-47.0, 75.0, -190.0])
        delta = self.look - self.eye
        self.roof = self.eye + delta * (220.0 / np.linalg.norm(delta))
        self.agents = {
            f"Drone{i+1}": {"position_world_ned_m": (self.look + [0, i * 2.5 - 4, 0]).tolist()}
            for i in range(4)
        }
        self.image = np.empty((90, 160, 3), dtype=np.uint8)
        self.image[:, :80] = 50
        self.image[:, 80:] = 180

    def rig(self):
        homes = dict.fromkeys(self.agents, self.client.home)
        return CityOverview(self.client, homes, self.eye, self.look, self.roof)

    def test_calibrates_external_camera_and_checks_periodic_depth(self):
        rig = self.rig()
        camera, projection = rig.inspect(self.image, self.agents, self.client.stamp, 0.0, False)
        np.testing.assert_allclose(camera["position_world_ned_m"], self.eye)
        self.assertEqual(camera["hfov_deg"], HFOV)
        self.assertTrue(camera["depth_checked"])
        self.assertAlmostEqual(projection["tower"][2], 220.0)
        self.assertFalse(rig.inspect(self.image, self.agents, self.client.stamp, 0.1, False)[0]["depth_checked"])
        self.client.image_depth = 5
        with self.assertRaisesRegex(RuntimeError, "blocked"):
            rig.inspect(self.image, self.agents, self.client.stamp, 2.0, False)

    def test_rejects_relocated_camera_unsynchronized_depth_and_flat_rgb(self):
        rig = self.rig()
        with self.assertRaisesRegex(RuntimeError, "different poses or times"):
            rig.inspect(self.image, self.agents, self.client.stamp - 1, 0.0, False)
        with self.assertRaisesRegex(RuntimeError, "blank"):
            rig.inspect(np.zeros_like(self.image), self.agents, self.client.stamp, 0.0, False)
        self.client.internal_offset += [3.0, 0, 0]
        with self.assertRaisesRegex(RuntimeError, "calibrated world pose"):
            rig.inspect(self.image, self.agents, self.client.stamp, 3.0, False)

    def test_picks_visible_native_overview_from_trace_results(self):
        roof_height = -485.0 + 330.0 * 0.7106775641441345
        native_surface = {"actor":"Packed facade","object":"FastGeoSurrogateActor_15"}

        def trace(_, __, ___, paths, rays):
            self.assertFalse(paths)
            if "roof" in rays:
                return {"roof": [native_surface | {"fraction": 0.7106775641441345}] * 5}
            return {
                label: [native_surface | {"fraction": (roof_height-a[2]) / (b[2]-a[2])} for a,b in segments]
                if label.startswith("roof") else
                [{"actor": "Neighbor", "fraction": 0.3}] * len(segments) if label.endswith("_0") else
                [None] * len(segments)
                for label, segments in rays.items()
            }

        spec = {"center_ned_m": [-30.0,70.0,0.0], "target_z_ned_m": -185.0, "name": "Tower", "radius_m":47.44}
        paths = {name: [a["position_world_ned_m"]] for name, a in self.agents.items()}
        with patch("city_video.probe_site", side_effect=trace):
            eyes,center,roof,planned = survey_overview(self.client,MagicMock(),[0,0,0],spec,paths,[[-57,70,-185]])
        self.assertAlmostEqual(roof[2],roof_height)
        self.assertLess(eyes[0][2],roof[2])
        self.assertEqual(len(planned), 4)
        self.assertGreater(eyes[0][1],center[1])
        self.assertGreater(len(eyes),1)
        with patch("city_video.probe_site", return_value={"roof":[native_surface | {"fraction":0.71},None,None,None,None]}):
            with self.assertRaisesRegex(RuntimeError,"measured footprint"):
                survey_overview(self.client,MagicMock(),[0,0,0],spec,paths,[[-57,70,-185]])

    def test_layout_uses_orthogonal_measurements_and_native_aspect(self):
        canvas = np.zeros((270, 640, 3), dtype=np.uint8)
        rect = fit_image(canvas, np.full((720, 1280, 3), 170, dtype=np.uint8), 0, 0, 640, 270)
        self.assertEqual(rect, (80, 0, 480, 270))
        self.assertTrue(np.all(canvas[:, 80:560] == 170))
        self.assertTrue(np.all(canvas[:, :80] == 0))

        rows = {n: {"pos_ned_m":r["position_world_ned_m"], "vel_ned_mps":[0,0,0], "yaw_deg":0}
                for n,r in self.agents.items()}
        rig = self.rig()
        _, projected = rig.inspect(self.image, self.agents, self.client.stamp, 0.0, False)
        track = [r["pos_ned_m"] for r in rows.values()]
        views = TrajectoryViews(rows, track, self.roof, 20)
        images = dict.fromkeys(rows, self.image) | {"overview": self.image}
        frame = compose_frame(images, rows, projected, views, 0, 0.0, False)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertTrue(all(np.std(frame[770:1068, x:x + 410]) > 10 for x in (12, 434, 856)))
        self.assertEqual(views.cards[0].series.tracks["Drone1"][0][:2], (-47.0, 71.0))
        self.assertEqual(views.cards[1].series.tracks["Drone1"][0][:2], (190.0, 71.0))
        self.assertEqual(views.cards[2].series.tracks["Drone1"][0][:2], (190.0, -47.0))


if __name__ == "__main__":
    unittest.main()
