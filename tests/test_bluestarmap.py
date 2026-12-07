import math
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from bsm.capture import game_title_fallback, scaled_roi
from bsm.locator import CENTER, FRAME_SIZE, Fix, Matcher, Tracker, minimap_visible
from bsm.mapdata import LEVELS, ROOT, SIZE, MapData, cache_paths, read_image, tile_pixel


class CoordinatesTest(unittest.TestCase):
    def test_tile_extremes(self):
        self.assertEqual(tile_pixel(-16,-16), (0, 0))
        self.assertEqual(tile_pixel(15, 15, 255, 255), (SIZE-1, SIZE-1))
        self.assertEqual(tile_pixel(-1, 2, 11, 7), (3851, 4615))

    def test_roi_scaled_with_client_origin(self):
        self.assertEqual(scaled_roi(0,0,2560,1440),
                         dict(left=40, top=20, width=310, height=290))
        self.assertEqual(scaled_roi(-900,100,1280,720),
                         dict(left=-880, top=110, width=155, height=145))
        self.assertIsNone(scaled_roi(0,0,50,1440))
        self.assertIsNone(scaled_roi(0,0,0,0))


class GameFallbackTest(unittest.TestCase):
    def test_requires_exact_title_game_class_and_minimum_client_size(self):
        self.assertTrue(game_title_fallback("AzurPromilia", "UnrealWindow", 640, 360))
        # 日服等区服的窗口名带后缀（评论区反馈：日服后面多了 JP）。
        for title in ("AzurPromiliaJP", "AzurPromilia JP", "AzurPromilia (JP)", "azurpromilia_jp"):
            with self.subTest(title=title):
                self.assertTrue(game_title_fallback(title, "UnrealWindow", 1280, 720))
        for args in (
            ("AzurPromiliaSetup", "UnrealWindow", 1280, 720),
            ("AzurPromilia-Update", "UnrealWindow", 1280, 720),
            ("AzurPromilia Launcher", "UnrealWindow", 1280, 720),
            ("AzurPromilia", "CabinetWClass", 1280, 720),
            ("AzurPromilia", "UnrealWindow", 639, 720),
            ("AzurPromilia", "UnrealWindow", 1280, 359),
        ):
            with self.subTest(args=args):
                self.assertFalse(game_title_fallback(*args))


class TrackerTest(unittest.TestCase):
    def test_single_missing_frame_recovers_only_with_fresh_match(self):
        origin = Fix("xysg", 100, 200, 1.74, .8, .2)
        moved = Fix("xysg", 110, 200, 1.74, .8, .2)
        for missing in (1, 2):
            with self.subTest(missing=missing):
                matcher = Mock()
                tracker = Tracker(matcher)
                tracker.visible = tracker.matchable = True
                tracker.lock(origin, 0)
                with patch("bsm.locator.minimap_visible", return_value=False):
                    for i in range(missing):
                        self.assertIsNone(tracker.step(object(), .1 * (i + 1))[0])
                        self.assertFalse(tracker.matchable)
                matcher.continuity.return_value = moved if missing == 1 else None
                matcher.reacquire.return_value = None
                with patch("bsm.locator.minimap_visible", return_value=True):
                    fix = tracker.step(object(), .3)[0]
                self.assertEqual(fix, moved if missing == 1 else None)
                if missing == 1:
                    matcher.reacquire.assert_not_called()
                else:
                    matcher.reacquire.assert_called_once()

    @patch("bsm.locator.minimap_visible", return_value=True)
    def test_local_failure_holds_then_recovers_or_expires(self, _):
        anchor = Fix("xysg", 100, 200, 1.74, .70, .15)
        recovered = Fix("xysg", 120, 200, 1.74, .55)
        matcher = Mock()
        matcher.local.side_effect = [None, None, recovered, None, None]
        matcher.reacquire.return_value = None
        tracker = Tracker(matcher)
        self.assertEqual(tracker.offer_global(anchor, 0), anchor)
        frame = object()
        self.assertEqual(tracker.step(frame, .2)[:2], (anchor, "跟踪中(弱)"))
        self.assertEqual(tracker.step(frame, .8)[:2], (anchor, "跟踪中(弱)"))
        self.assertGreater(matcher.local.call_args_list[1].args[2],
                           matcher.local.call_args_list[0].args[2])
        self.assertEqual(tracker.step(frame, .9)[:2], (recovered, "已定位"))
        self.assertEqual(tracker.step(frame, 1.5)[:2], (recovered, "跟踪中(弱)"))
        self.assertEqual(tracker.step(frame, 2.0)[:2], (None, "未定位"))
        self.assertIsNone(tracker.anchor)
        self.assertTrue(tracker.search_due(2.0))

    def test_weak_global_votes_must_agree_across_frames(self):
        tracker = Tracker(Mock())
        first = Fix("xysg", 100, 200, 1.74, .60, .09)
        far = Fix("xysg", 500, 200, 1.74, .60, .09)
        near = Fix("xysg", 590, 200, 1.74, .60, .09)
        self.assertIsNone(tracker.offer_global(first, 0))
        self.assertIsNone(tracker.offer_global(far, 1))
        self.assertIsNone(tracker.anchor)
        self.assertEqual(tracker.offer_global(near, 2), near)

    @patch("bsm.locator.minimap_visible", return_value=True)
    def test_scope_fallback_and_backoff_reset_on_visibility_change(self, _):
        matcher = Mock()
        matcher.reacquire.return_value = None
        tracker = Tracker(matcher)
        tracker.offer_global(Fix("xysg", 100, 200, 1.74, .8, .2), 0)
        self.assertIsNone(tracker.step(object(), 2)[0])
        matcher.reacquire.assert_called_once()
        self.assertTrue(tracker.search_due(2))
        self.assertEqual(tracker.search_region, "xysg")
        tracker.finish_search(None, 2, "xysg")
        self.assertTrue(tracker.search_due(3))
        self.assertIsNone(tracker.search_region)
        tracker.finish_search(None, 3, None)
        self.assertFalse(tracker.search_due(4))
        self.assertTrue(tracker.search_due(5))
        tracker.finish_search(None, 5, None)
        self.assertFalse(tracker.search_due(8))
        tracker.step(None, 8)
        tracker.step(object(), 8.2)
        self.assertTrue(tracker.search_due(8.2))
        self.assertEqual(tracker.search_region, "xysg")


class LocalizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        cache = ROOT / "maps" / "cache"
        if not all(path.is_file() for level in LEVELS for path in cache_paths(cache, "xysg", level)):
            raise unittest.SkipTest("缺少新芽山谷地图缓存")
        cls.data = MapData.__new__(MapData)
        cls.data.region, cls.data.cache = "xysg", cache
        cls.data.tiles = cache.parent / "tiles" / "xysg"
        cls.data._load_cache()
        cls.matcher = Matcher({"xysg": cls.data})

    def test_synthetic_map_crop(self):
        scale = 1.74
        for x, y in ((3237, 6129), (5095, 5013)):
            with self.subTest(x=x, y=y):
                transform = np.float32([[scale, 0, x-scale*CENTER[0]],
                                        [0, scale, y-scale*CENTER[1]]])
                frame = cv2.warpAffine(self.data.image, transform, FRAME_SIZE,
                                       flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
                seed = Fix("xysg", x-16, y+12, scale, 1)
                local = self.matcher.local(frame, seed, 35)
                global_fix = self.matcher.global_search(frame, (scale,))
                for fix in (local, global_fix):
                    self.assertIsNotNone(fix)
                    self.assertLessEqual(math.hypot(fix.x-x, fix.y-y), 3)

    def test_real_sample_anchors(self):
        anchors = {"mini_0000.png": (3238, 6128), "mini_0040.png": (3332, 5424),
                   "mini_0200.png": (5654, 4856)}
        for name, (x, y) in anchors.items():
            with self.subTest(name=name):
                crop = read_image(ROOT / "samples" / name)
                self.assertTrue(minimap_visible(crop))
                fix = self.matcher.global_search(crop, (1.70, 1.74, 1.78))
                self.assertIsNotNone(fix)
                self.assertLessEqual(math.hypot(fix.x-x, fix.y-y), 5)
                self.assertGreater(fix.margin, .1)

    def test_loading_screen_resets_track_and_keeps_ring_gate_closed(self):
        tracker = Tracker(self.matcher)
        samples = ROOT / "samples" / "seq5"
        first = read_image(samples / "0847.png")
        tracker.offer_global(self.matcher.global_search(first, (1.70,)), 0)
        fix, state, _ = tracker.step(read_image(samples / "0848.png"), .2)
        self.assertEqual(state, "已定位")
        self.assertIsNotNone(fix)
        hidden = read_image(samples / "0594.png")
        self.assertEqual(tracker.step(hidden, .4)[1], "小地图不可见")
        self.assertIsNone(tracker.anchor)

    def test_reacquires_after_distant_teleport(self):
        scale = 1.74
        x, y = 5095, 5013
        left, top = x - 300, y - 300
        crop = self.data.original_crop(left, top, x + 300, y + 300)
        transform = np.float32([[scale, 0, x-left-scale*CENTER[0]],
                                [0, scale, y-top-scale*CENTER[1]]])
        frame = cv2.warpAffine(crop, transform, FRAME_SIZE,
                               flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        tracker = Tracker(self.matcher)
        tracker.offer_global(Fix("xysg", 3237, 6129, scale, .8, .2), 0)
        with patch("bsm.locator.minimap_visible", return_value=True):
            self.assertIsNone(tracker.step(frame, 1.2)[0])
        self.assertEqual(tracker.step(None, 1.4)[1], "小地图不可见")
        with patch("bsm.locator.minimap_visible", return_value=True):
            self.assertIsNone(tracker.step(frame, 2)[0])
        self.assertTrue(tracker.search_due(2))
        scope = tracker.search_region
        self.assertEqual(scope, "xysg")
        vote = self.matcher.global_search(frame, (scale,), scope)
        fix = tracker.finish_search(vote, 2, scope)
        self.assertIsNotNone(fix)
        self.assertLessEqual(math.hypot(fix.x-x, fix.y-y), 3)


if __name__ == "__main__":
    unittest.main()
