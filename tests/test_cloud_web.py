"""官方网页云游戏：自动识别标签页、去掉浏览器界面后定位、悬浮窗盖在画面上也能校准。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import app
from bsm import capture, config
from bsm.automark import exp_popup_region
from bsm.calibrate import calibrate_cloud_minimap, prior_circle
from test_round41 import mock_windows
from test_round42 import stream

PAGE = ("chrome.exe", "Chrome_WidgetWin_1", "云·蓝色星原 - Google Chrome", (1500, 845), 11)
NEWS = ("chrome.exe", "Chrome_WidgetWin_1", "新闻 - Google Chrome", (1500, 845), 11)
NATIVE = ("AzurPromilia.exe", "UnrealWindow", "蓝色星原：旅谣", (1280, 720), 12)
GAME = (220, 125, 1280, 720)


def browser_frame():
    """带标签栏、地址栏和侧栏文字的浏览器窗口，游戏画面在右下。"""
    frame = np.full((845, 1500, 3), (36, 33, 32), np.uint8)
    for y in range(18, 125, 34):
        for x in range(10, 1440, 90):
            cv2.putText(frame, "Tab text", (x, y), 0, .45, (230, 230, 230), 1, cv2.LINE_AA)
    for y in range(155, 845, 28):
        cv2.putText(frame, "Sidebar item", (6, y), 0, .45, (230, 230, 230), 1, cv2.LINE_AA)
    x, y, width, height = GAME
    frame[y:y+height, x:x+width] = stream(width, height)
    return frame


class CloudWebTests(unittest.TestCase):
    def test_only_the_game_tab_is_recognised(self):
        for title in ("云·蓝色星原 - Google Chrome", "云·蓝色星原 — Mozilla Firefox",
                      "云·蓝色星原 和另外 3 个页面 - 个人 - Microsoft​ Edge"):
            self.assertTrue(capture.cloud_game_page(title), title)
        for title in ("云·蓝色星原 - Google 搜索", "云·蓝色星原 试玩_哔哩哔哩_bilibili", "蓝色星原云游戏 - 百度",
                      "新闻", "云·别的游戏"):
            self.assertFalse(capture.cloud_game_page(title), title)
        with mock_windows({1: PAGE, 2: NEWS}):
            self.assertEqual(capture.find_cloud_page(), 1)
        with mock_windows({2: NEWS}):
            self.assertIsNone(capture.find_cloud_page())

    def test_viewport_is_found_beside_toolbar_and_sidebar(self):
        detection, _, viewport = calibrate_cloud_minimap(browser_frame())
        np.testing.assert_allclose(viewport, GAME, atol=6)
        x, y, radius = prior_circle(1280, 720)
        np.testing.assert_allclose(detection[:3], (x + GAME[0], y + GAME[1], radius), atol=.04 * radius)

    def run_capture(self, windows, overlay=None):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(config, "PATH", Path(directory) / "config.json"))
        self.enterContext(patch("mss.mss"))
        self.enterContext(patch.object(capture, "ancestor", side_effect=lambda hwnd, _: 1))
        self.enterContext(patch.object(capture, "window_from_point"))
        self.enterContext(patch.object(capture, "window_client", side_effect=lambda hwnd: hwnd and (0, 0, 1500, 845)))
        frame = browser_frame()
        source = capture.Capture()
        source.overlay_rect = overlay
        source._grab = lambda roi: frame[roi["top"]:roi["top"]+roi["height"],
                                         roi["left"]:roi["left"]+roi["width"]].copy()
        with mock_windows(windows, front=1):
            image, state = source.grab(0)
        return source, image, state

    def test_page_is_used_automatically_and_layout_check_keeps_calibration(self):
        source, image, state = self.run_capture({1: PAGE})
        self.assertIsNone(state)
        self.assertIsNotNone(image)
        self.assertTrue(source.cloud)
        self.assertEqual(source.cloud_diagnostics["window_type"], "云游戏窗口")
        circle = source.circle
        with mock_windows({1: PAGE}, front=1):
            for now in (2.5, 5, 7.5):  # 每 2 秒重看一次画面位置，没变就不能重新校准
                self.assertIsNone(source.grab(now)[1])
                self.assertIs(source.circle, circle)
        with mock_windows({1: NEWS}, front=1):  # 切到别的标签页
            self.assertEqual(source.grab(9)[1], "未找到游戏")

    def test_native_client_wins(self):
        with mock_windows({1: PAGE, 2: NATIVE}):
            self.assertEqual(capture.find_game(), 2)

    def test_overlay_over_the_picture_does_not_block_calibration(self):
        source, _, state = self.run_capture({1: PAGE}, overlay=(1100, 200, 300, 300))
        self.assertIsNone(state)
        self.assertIsNotNone(source.circle)

    def test_overlay_on_the_minimap_is_not_calibrated(self):
        source, _, state = self.run_capture({1: PAGE}, overlay=(230, 130, 200, 200))
        self.assertEqual(state, "小地图不可见")

    def test_mask_overlay_returns_frame_with_hidden_part_blank(self):
        source = capture.Capture.__new__(capture.Capture)
        source._window_snapshot = 1, (0, 0, 100, 80), None
        source.overlay_rect = 90, 70, 50, 50
        source._grab = lambda roi: np.full((80, 100, 3), 200, np.uint8)
        with patch.object(capture, "foreground", return_value=1):
            self.assertIsNone(source.grab_client())
            frame = source.grab_client(mask_overlay=True)
        self.assertFalse(frame[70:, 90:].any())
        self.assertTrue((frame[:70] == 200).all())

    def test_auto_mark_regions_follow_the_game_picture(self):
        source = capture.Capture.__new__(capture.Capture)
        source.cloud, source.viewport = True, GAME
        source.grab_client = Mock(return_value=None)
        sampler = app.SweepSampler(source, Mock())
        sampler.ocr = Mock(unavailable=False)
        sampler.sample_auto(1, (1, (50, 60, 1500, 845), None), Mock(), 1, (True, None))
        x, y, width, height = exp_popup_region(1280, 720)
        self.assertEqual(source.grab_client.call_args_list[0].kwargs["region"],
                         (GAME[0] + x, GAME[1] + y, width, height))


if __name__ == "__main__":
    unittest.main()
