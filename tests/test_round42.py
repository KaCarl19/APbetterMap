import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from bsm import capture, config, diagnose
from bsm.calibrate import calibrate_cloud_minimap, calibrate_minimap, game_viewport, prior_circle
from bsm.ui import MapWindow
from test_round41 import mock_windows


WINDOWS = {
    1: ("chrome.exe", "Chrome_WidgetWin_1", "云·蓝色星原", (1280, 720), 11),
    2: ("chrome.exe", "Chrome_WidgetWin_1", "新闻", (1920, 1080), 12),
    3: ("explorer.exe", "CabinetWClass", "文件夹", (1280, 720), 13),
    4: ("Taskmgr.exe", "TaskManagerWindow", "任务管理器", (1280, 720), 14),
    5: ("python.exe", "TkTopLevel", "地图", (1280, 720), capture.os.getpid()),
    6: ("client.exe", "Other", "", (1280, 720), 16),
    7: ("client.exe", "Tool", "工具", (1280, 720), 17),
    8: ("client.exe", "Other", "小窗口", (640, 359), 18),
    9: ("client.exe", "Other", "串流", (1280, 720), 19),
}
PREFERENCE = {"exe_stem": "chrome", "class": "Chrome_WidgetWin_1", "title": "蓝色星原"}


def stream(width, height):
    rng = np.random.default_rng(42)
    texture = rng.integers(25, 130, (48, 80, 3), dtype=np.uint8)
    frame = cv2.resize(texture, (width, height), interpolation=cv2.INTER_LINEAR)
    x, y, r = prior_circle(width, height)
    cv2.circle(frame, (round(x * 16), round((y - height / 1440) * 16)), round(r * .996 * 16),
               (235, 235, 235), max(1, round(height / 720)), cv2.LINE_AA, shift=4)
    return frame


class WindowPickerTests(unittest.TestCase):
    def test_filter_and_browser_reselection(self):
        with mock_windows(WINDOWS, front=2), patch.object(capture, "window_style",
                                                        side_effect=lambda hwnd, _: 128 if hwnd == 7 else 0):
            likely, other = capture.game_window_choices()
            self.assertEqual([row[0] for row in likely], [1])
            self.assertEqual([row[0] for row in other], [2, 9])
            self.assertIsNone(capture.find_game())
            self.assertEqual(capture.find_cloud_page(), 1)
            self.assertEqual(capture.find_game(PREFERENCE), 1)
        with mock_windows({2: WINDOWS[2]}):
            self.assertEqual(capture.find_game(PREFERENCE), 2)

    def test_manual_pick_holds_the_selected_generic_tab(self):
        small = ("chrome.exe", "Chrome_WidgetWin_1", "串流", (1280, 720), 21)
        preference = capture.GameWindowPreference(PREFERENCE, title="串流")
        preference.picked_hwnd = 10
        with mock_windows({2: WINDOWS[2], 10: small}):
            self.assertEqual(capture.find_game(preference), 10)
            self.assertEqual(capture.find_game(dict(preference)), 2)

    def test_branded_cloud_client_requires_manual_pick(self):
        cloud = ("AzurPromiliaCloud.exe", "OtherWindow", "云·蓝色星原", (1280, 720), 21)
        with mock_windows({10: cloud}):
            self.assertIsNone(capture.find_game())
            self.assertEqual(capture.find_game({"exe_stem": "AzurPromiliaCloud", "class": "OtherWindow",
                                                "title": "云·蓝色星原"}), 10)

    def test_inline_picker(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.geometry("700x600")
        window = MapWindow.__new__(MapWindow)
        window.canvas = tk.Canvas(root)
        window.canvas.pack(fill="both", expand=True)
        window.canvas.winfo_width = lambda: 700
        window.canvas.winfo_height = lambda: 600
        window.game_window_card = None
        window.store = Mock(data={"game_window": PREFERENCE})
        window.worker = Mock(game_window=None)
        root.update_idletasks()
        choices = ([(1, "chrome", "Chrome_WidgetWin_1", "云·蓝色星原", 1280, 720)],
                   [(2, "chrome", "Chrome_WidgetWin_1", "新闻", 1920, 1080)])
        with (patch("bsm.ui.game_window_choices", return_value=choices) as scan,
              patch("bsm.ui.tk.Toplevel", side_effect=AssertionError("unexpected popup"))):
            window.choose_game_window()
            root.update_idletasks()
            self.assertIs(window.game_window_card.master, window.canvas)
            rows = window.game_window_rows
            rows.winfo_width = lambda: 480
            window.draw_game_window_choices()

            def labels():
                return [rows.itemcget(item, "text") for item in rows.find_all() if rows.type(item) == "text"]

            self.assertIn("当前", labels())
            self.assertIn("chrome.exe · 1280×720 · 网页", labels())
            self.assertNotIn("新闻", labels())
            window.toggle_other_game_windows()
            root.update_idletasks()
            self.assertIn("新闻", labels())
            self.assertEqual(labels().count("当前"), 1)
            scan.return_value = ([], [])
            window.refresh_game_window_choices()
            root.update_idletasks()
            self.assertIn("未检测到游戏窗口，打开游戏后点「刷新」", labels())
            self.assertEqual(window.close_game_window_card(), "break")
            self.assertIsNone(window.game_window_card)


class CloudCalibrationTests(unittest.TestCase):
    def test_toolbar_and_letterbox_even_after_jpeg(self):
        for width, height, top, colour, quality in (
            (1920, 1080, 120, 170, None), (1600, 900, 150, 0, None),
            (1920, 1080, 120, 170, 40), (1600, 900, 150, 0, 40),
        ):
            with self.subTest(width=width, quality=quality):
                native = stream(width, height)
                frame = np.full((1200, width, 3), colour, np.uint8)
                frame[top:top+height] = native
                if quality:
                    _, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                detection, _, viewport = calibrate_cloud_minimap(frame)
                np.testing.assert_allclose(viewport, (0, top, width, height), atol=3)
                self.assertIsNotNone(detection)
                x, y, radius = prior_circle(width, height)
                np.testing.assert_allclose(detection[:3], (x, y + top, radius), atol=.03*radius)
                if quality is None:
                    result, _ = calibrate_minimap(native)
                    self.assertEqual(detection, (result[0], result[1] + top, *result[2:]))

    def test_pillarbox_and_fallback(self):
        native = stream(1280, 720)
        frame = np.full((960, 1600, 3), (29, 38, 52), np.uint8)
        frame[120:840, 160:1440] = native
        self.assertEqual(game_viewport(frame), (160, 120, 1280, 720))
        textured = cv2.resize(native[:, ::-1], (1600, 960))
        textured[120:840, 160:1440] = native
        self.assertIsNone(game_viewport(textured))
        result, _, viewport = calibrate_cloud_minimap(textured)
        self.assertIsNone(viewport)
        self.assertIsNotNone(result)
        x, y, radius = prior_circle(1280, 720)
        np.testing.assert_allclose(result[:3], (x + 160, y + 120, radius), atol=.03*radius)

    def test_toolbar_with_textured_tabs(self):
        frame = np.full((840, 1280, 3), 170, np.uint8)
        frame[12:50] = stream(1280, 720)[:38]
        frame[120:] = stream(1280, 720)
        self.assertEqual(game_viewport(frame), (0, 120, 1280, 720))

    def test_capture_recovers_and_does_not_write_native_cache(self):
        native = stream(1280, 720)
        frames = []
        for top in (120, 0):
            frame = np.zeros((840, 1280, 3), np.uint8)
            frame[top:top+720] = native
            frames.append(frame)
        with (TemporaryDirectory() as directory, mock_windows({1: WINDOWS[1]}),
              patch.object(config, "PATH", Path(directory) / "config.json"),
              patch("mss.mss"), patch.object(capture, "window_client", return_value=(0, 0, 1280, 840)),
              patch.object(capture, "ancestor", return_value=1),
              patch.object(capture, "window_from_point")):
            source = capture.Capture()
            source.preferred_window = capture.GameWindowPreference(PREFERENCE)
            for now, frame, top in zip((0, 11), frames, (120, 0)):
                source._grab = lambda roi: frame[roi["top"]:roi["top"]+roi["height"],
                                                 roi["left"]:roi["left"]+roi["width"]]
                image, state = source.grab(now)
                self.assertIsNone(state)
                self.assertIsNotNone(image)
                self.assertEqual(source.preferred_window.diagnostics["viewport_rect"], (0, top, 1280, 720))
            source.report("已定位", 12)
            self.assertEqual(config.load()["calibration"], {})
            root = Path(directory)
            snapshot = (image, True, True, source.preferred_window.diagnostics)
            bundle = diagnose.export(snapshot, directory=root, temp_directory=root, log_path=root / "log")
            data = json.loads((bundle / "diag.json").read_text(encoding="utf-8"))
            self.assertEqual(data["window_type"], "云游戏窗口")
            self.assertEqual(data["viewport_rect"], [0, 0, 1280, 720])
            self.assertEqual(data["window_class"], PREFERENCE["class"])
            self.assertEqual(data["window_exe_stem"], "chrome")
            self.assertNotIn("window_title", data)  # 第 48 轮：诊断不再包含窗口标题


class CloudPageTitleTests(unittest.TestCase):
    def test_video_and_guide_tabs_are_not_likely_games(self):
        from bsm.capture import cloud_page, web_browser
        self.assertTrue(cloud_page("云·蓝色星原 - Google Chrome"))
        self.assertTrue(cloud_page("蓝色星原云游戏"))
        self.assertFalse(cloud_page("【蓝色星原：旅谣】免费开源的实时地图工具_哔哩哔哩_bilibili"))
        self.assertFalse(cloud_page("蓝色星原攻略 - 百度"))
        self.assertTrue(web_browser("chrome"))
        self.assertFalse(web_browser("Claude"))
