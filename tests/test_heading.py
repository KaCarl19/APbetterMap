import unittest

import math

import cv2
import numpy as np

from bsm.heading import HeadingTracker, angle_delta, estimate_heading, silhouette_heading
from bsm.locator import CENTER, FRAME_SIZE


class HeadingTrackerTests(unittest.TestCase):
    def setUp(self):
        self.heading = HeadingTracker()

    def test_intermittent_missing_frames_keep_arrow(self):
        for i, measured in enumerate([90, None, 91, None, 89, None]):
            self.assertEqual(self.heading.update(measured, i / 15, "map"), 90)

    def test_timeout_and_recovery(self):
        self.assertEqual(self.heading.update(90, 0, "map"), 90)
        self.assertEqual(self.heading.update(None, 1.9, "map"), 90)
        self.assertIsNone(self.heading.update(None, 2.1, "map"))
        self.assertEqual(self.heading.update(180, 2.2, "map"), 180)

    def test_single_reversal_is_rejected_and_real_turn_is_accepted(self):
        self.heading.update(10, 0, "map")
        self.assertEqual(self.heading.update(190, .07, "map"), 10)
        self.assertEqual(self.heading.update(11, .14, "map"), 10)
        self.assertEqual(self.heading.update(185, .21, "map"), 10)
        self.assertEqual(self.heading.update(190, .28, "map"), 190)

    def test_angle_wraparound(self):
        self.heading.update(350, 0, "map")
        result = self.heading.update(10, .065, "map")
        self.assertLess(abs(angle_delta(result, 0)), 10)

    def test_location_context_reset(self):
        self.heading.update(45, 0, "map")
        self.assertIsNone(self.heading.update(None, .1, "other"))
        self.heading.update(30, .2, "other")
        self.assertIsNone(self.heading.update(None, .3, None))
        self.assertIsNone(self.heading.update(None, .4, "other"))

class ArrowSilhouetteTests(unittest.TestCase):
    @staticmethod
    def frame(angle):
        frame = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8)
        vertices = np.array([[0, -12], [7, 5], [0, 11], [-7, 5]], dtype=np.float32)
        radians = math.radians(angle)
        rotation = np.array([[math.cos(radians), -math.sin(radians)],
                             [math.sin(radians), math.cos(radians)]])
        points = np.rint(vertices @ rotation.T + CENTER).astype(np.int32)
        cv2.fillConvexPoly(frame, points, (160, 220, 245))
        return frame

    def test_full_circle_including_opposite_directions(self):
        for angle in range(0, 360, 15):
            with self.subTest(angle=angle):
                measured = estimate_heading(self.frame(angle))
                self.assertIsNotNone(measured)
                self.assertLessEqual(abs(angle_delta(measured, angle)), 8)

    def test_ambiguous_symmetric_shape_rejected(self):
        mask = np.zeros((29, 29), np.uint8)
        cv2.ellipse(mask, (14, 14), (5, 10), 0, 0, 360, 1, -1)
        self.assertIsNone(silhouette_heading(mask))

    def test_missing_arrow_rejected(self):
        self.assertIsNone(estimate_heading(np.zeros((290, 310, 3), np.uint8)))


if __name__ == "__main__":
    unittest.main()
