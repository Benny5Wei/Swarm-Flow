import math
import unittest

from swarmcv.core.frames import enu_to_ned, ned_to_enu, yaw_enu_to_ned, yaw_ned_to_enu


class CoordinateFrameTests(unittest.TestCase):
    def test_position_round_trip(self):
        original = (1.5, -2.0, -3.25)
        self.assertEqual(enu_to_ned(ned_to_enu(original)), original)

    def test_yaw_round_trip(self):
        for yaw in (-math.pi, -1.0, 0.0, 0.75, math.pi - 1e-6):
            actual = yaw_enu_to_ned(yaw_ned_to_enu(yaw))
            self.assertAlmostEqual(math.sin(actual), math.sin(yaw), places=8)
            self.assertAlmostEqual(math.cos(actual), math.cos(yaw), places=8)
