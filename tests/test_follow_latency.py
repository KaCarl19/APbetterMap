import unittest
from unittest.mock import Mock, patch

import numpy as np

from bsm.config import normalize_hz
from bsm.locator import Fix, Tracker
from bsm.overlay import cached_view_offset


class FollowLatencyTests(unittest.TestCase):
    def test_tracking_limit(self):
        self.assertEqual(normalize_hz(60), 60)
        self.assertEqual(normalize_hz(120), 60)

    def test_viewport_offsets(self):
        self.assertEqual(cached_view_offset((100, 100), (110, 95), 2, 64), (84, 54))
        self.assertIsNone(cached_view_offset((100, 100), (133, 100), 2, 64))
        self.assertEqual(cached_view_offset(None, None, 1, 64), (64, 64))

    def test_short_hud_loss_uses_fast_confirmation(self):
        matcher = Mock()
        fix = Fix("xysg", 100, 100, 1.74, .55, .09)
        matcher.reacquire.return_value = None
        matcher.continuity.return_value = fix
        tracker = Tracker(matcher, "xysg")
        tracker.lock(fix, 1.)
        tracker.visible = tracker.matchable = True
        tracker.step(None, 1.05)
        self.assertEqual(tracker.hud_relock_until, 4.)
        frame = np.zeros((290, 310, 3), dtype=np.uint8)
        with patch("bsm.locator.minimap_visible", return_value=True), \
             patch("bsm.locator.fog_mask", return_value=np.zeros((290,310), np.uint8)):
            self.assertIsNone(tracker.step(frame, 1.2)[0])
            self.assertIsNone(tracker.step(frame, 1.3)[0])
            self.assertEqual(tracker.step(frame, 1.4)[0], fix)
        self.assertEqual(matcher.continuity.call_count, 3)

    def test_long_loss_keeps_normal_confirmation_interval(self):
        tracker = Tracker(Mock(), "xysg")
        fix = Fix("xysg", 100, 100, 1.74, .55, .09)
        tracker.lock(fix, 1.)
        tracker.matcher.continuity.return_value = fix
        tracker.hud_relock_until = 4.
        tracker.try_continuity_relock(None, 5.)
        self.assertEqual(tracker.next_continuity, 5.5)
