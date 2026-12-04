import unittest
from unittest.mock import Mock, patch

import numpy as np

from bsm.locator import Fix, Tracker


class HudRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.matcher = Mock()
        self.fix = Fix("xysg", 100, 100, 1.74, .8, .2)
        self.tracker = Tracker(self.matcher, "xysg")
        self.tracker.lock(self.fix, 1.)
        self.tracker.visible = self.tracker.matchable = True
        self.frame = np.full((290, 310, 3), 120, dtype=np.uint8)

    @patch("bsm.locator.minimap_visible", return_value=False)
    @patch("bsm.locator.visibility_quadrants", return_value=(.9, .8, .1, .1))
    def test_partial_ring_needs_current_strong_match(self, *_):
        self.matcher.reacquire.return_value = self.fix
        result, state, _ = self.tracker.step(self.frame, 1.1)
        self.assertEqual((result, state), (self.fix, "已定位"))

    @patch("bsm.locator.minimap_visible", return_value=False)
    @patch("bsm.locator.visibility_quadrants", return_value=(.9, .8, .1, .1))
    def test_far_or_ambiguous_match_never_restores(self, *_):
        self.matcher.reacquire.return_value = Fix("xysg", 800, 900, 1.74, .8, .2)
        self.assertIsNone(self.tracker.step(self.frame, 1.1)[0])
        self.matcher.reacquire.return_value = Fix("xysg", 100, 100, 1.74, .8, .01)
        self.assertIsNone(self.tracker.step(self.frame, 1.2)[0])

    @patch("bsm.locator.minimap_visible", return_value=False)
    @patch("bsm.locator.visibility_quadrants", return_value=(.1, .1, .1, .1))
    def test_hidden_hud_does_not_match(self, *_):
        self.assertIsNone(self.tracker.step(self.frame, 1.1)[0])
        self.matcher.reacquire.assert_not_called()
