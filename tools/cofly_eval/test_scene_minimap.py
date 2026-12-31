"""Asset-independent checks for the upper-right replay map."""

import unittest

import numpy as np

from tools.cofly_eval.scene_minimap import MiniMap


class SceneMinimapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.tile = self.frame[80:450, 1510:1880]
        self.photo = np.zeros((500, 500, 3), np.uint8)
        self.positions = np.array(
            [
                [62, 0, -6],
                [0, 62, -6],
                [-62, 0, -6],
                [0, -62, -6],
                [44, 44, -12],
                [-44, 44, -12],
                [-44, -44, -12],
                [44, -44, -12],
            ]
        )
        half_yaw = np.tile(np.arange(4), 2) * np.pi / 4
        self.quats = np.zeros((8, 4))
        self.quats[:, 2] = np.sin(half_yaw)
        self.quats[:, 3] = np.cos(half_yaw)

    def test_north_up_photo_registration_and_team_dots(self) -> None:
        # At 0.5 m/px the feature is 20 m north and 15 m east of (5, 10).
        self.photo[207:214, 277:284] = 255
        overlay = MiniMap(self.photo, (5, 10), 0.5, self.positions[None])
        overlay.draw(self.frame, self.positions, self.quats, 0)
        self.assertGreater(self.tile[135, 235].min(), 100)
        for x, y in [(185, 61), (309, 185), (185, 309), (61, 185)]:
            np.testing.assert_array_equal(self.tile[y, x], MiniMap.COLORS[0])
        for x, y in [(273, 97), (273, 273), (97, 273), (97, 97)]:
            np.testing.assert_array_equal(self.tile[y, x], MiniMap.COLORS[-1])
        self.tile.fill(0)
        self.assertFalse(self.frame.any())

    def test_heading_follows_attitude_even_while_hovering(self) -> None:
        overlay = MiniMap(self.photo, (0, 0), 0.5, self.positions[None])
        directions = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]] * 2)
        for step in range(2):
            quats = np.roll(self.quats, 2 * step, axis=0)
            overlay.draw(self.frame, self.positions, quats, step / 24)
            labels = np.rint(overlay._project(self.positions[:, :2]) + overlay.offsets)
            # A pixel inside each triangular arrowhead beyond the circular label.
            tips = labels.astype(int) + directions * (17 if step == 0 else -17)
            for (x, y), color in zip(tips, MiniMap.COLORS):
                np.testing.assert_array_equal(self.tile[y, x], color)

    def test_stacked_drones_keep_separate_labels_and_seek_resets_layout(self) -> None:
        stack = self.positions.copy()
        stack[:, :2] = 0
        overlay = MiniMap(self.photo, (0, 0), 0.5, stack[None])
        overlay.draw(self.frame, stack, self.quats, 0)
        first = self.tile.copy()
        for i, offset in enumerate(overlay.offsets):
            for other in overlay.offsets[:i]:
                self.assertGreater(np.linalg.norm(offset - other), 28)
        overlay.draw(self.frame, stack, self.quats, 1 / 24)
        overlay.draw(self.frame, stack, self.quats, 0)
        np.testing.assert_array_equal(first, self.tile)
