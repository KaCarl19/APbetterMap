"""Unit tests for manual target window selection (cloud gaming / streaming)."""
from contextlib import ExitStack
from itertools import count
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np

import app
from bsm import capture, config, migrate, ui, widgets
from bsm.store import UserStore
from bsm.theme import C, set_palette


class _FakeHotkey:
    def __init__(self):
        self.events = SimpleQueue()
        self.combo = None

    def start(self, combo):
        self.combo = combo
        return True

    def stop(self):
        self.combo = None


class ManualCaptureTests(unittest.TestCase):
    def test_list_candidate_windows_filters_and_sorts(self):
        windows = {
            10: dict(visible=True, iconic=False, pid=100, w=1920, h=1080,
                     cls="Chrome_WidgetWin_1", title="云·蓝色星原 - Edge", exe=r"C:\Browser\msedge.exe"),
            11: dict(visible=True, iconic=False, pid=200, w=1280, h=720,
                     cls="UnrealWindow", title="AzurPromilia", exe=r"D:\Game\AzurPromilia.exe"),
            12: dict(visible=True, iconic=False, pid=300, w=1280, h=720,
                     cls="Progman", title="Program Manager", exe=r"C:\Windows\explorer.exe"),
            13: dict(visible=True, iconic=False, pid=999, w=1280, h=720,
                     cls="TkTopLevel", title="APbetterMap", exe=r"D:\Map\python.exe"),
            14: dict(visible=True, iconic=False, pid=400, w=500, h=400,
                     cls="SmallWin", title="太小的窗口", exe=r"C:\Tools\small.exe"),
            15: dict(visible=True, iconic=True, pid=500, w=1920, h=1080,
                     cls="Chrome_WidgetWin_1", title="已最小化浏览器", exe=r"C:\Browser\chrome.exe"),
            16: dict(visible=False, iconic=False, pid=600, w=1920, h=1080,
                     cls="HiddenWin", title="隐藏窗口", exe=r"C:\Tools\hidden.exe"),
            17: dict(visible=True, iconic=False, pid=700, w=1600, h=900,
                     cls="SDL_app", title="Moonlight 串流", exe=r"C:\Stream\moonlight.exe"),
            18: dict(visible=True, iconic=False, pid=800, w=1280, h=720,
                     cls="NoTitle", title="   ", exe=r"C:\Tools\notitle.exe"),
        }

        def fake_enum(callback, _):
            for hwnd in windows:
                callback(hwnd, 0)
            return True

        def fake_pid(hwnd, out):
            out._obj.value = windows[hwnd]["pid"]
            return 1

        def fake_rect(hwnd, out):
            out._obj.left = out._obj.top = 0
            out._obj.right = windows[hwnd]["w"]
            out._obj.bottom = windows[hwnd]["h"]
            return True

        def fake_class(hwnd, buf, _):
            buf.value = windows[hwnd]["cls"]
            return len(buf.value)

        def fake_title(hwnd, buf, _):
            buf.value = windows[hwnd]["title"]
            return len(buf.value)

        def fake_open(_, __, pid):
            return pid

        def fake_image(handle, _, buf, size):
            for info in windows.values():
                if info["pid"] == handle:
                    buf.value = info["exe"]
                    size._obj.value = len(buf.value)
                    return True
            return False

        with (patch.object(capture.sys, "platform", "win32"),
              patch.object(capture, "enum_windows", side_effect=fake_enum),
              patch.object(capture, "visible", side_effect=lambda h: windows[h]["visible"]),
              patch.object(capture, "iconic", side_effect=lambda h: windows[h]["iconic"]),
              patch.object(capture, "window_pid", side_effect=fake_pid),
              patch.object(capture, "client_rect", side_effect=fake_rect),
              patch.object(capture, "window_class", side_effect=fake_class),
              patch.object(capture, "window_title", side_effect=fake_title),
              patch.object(capture, "open_process", side_effect=fake_open),
              patch.object(capture, "process_image", side_effect=fake_image),
              patch.object(capture, "close_handle")):
            result = capture.list_candidate_windows(exclude_pid=999)

        self.assertEqual([item[0] for item in result], [11, 10, 17])
        self.assertEqual(result[0], (11, "AzurPromilia", "AzurPromilia.exe", 1280, 720))
        self.assertEqual(result[1], (10, "云·蓝色星原 - Edge", "msedge.exe", 1920, 1080))
        self.assertEqual(result[2], (17, "Moonlight 串流", "moonlight.exe", 1600, 900))

    def test_manual_hwnd_isolation_and_lifecycle(self):
        with TemporaryDirectory() as temp:
            cfg_path = Path(temp) / "config.json"
            with patch.object(config, "PATH", cfg_path):
                config.save_calibration("1920x1080", (200.0, 150.0, 100.0))
                source = capture.Capture()
                source.screen_factory = Mock(return_value=Mock())
                source._grab = Mock(return_value=np.zeros((220, 220, 3), dtype=np.uint8))

                source.set_manual_hwnd(4242)
                with (patch.object(capture, "find_game") as find_game,
                      patch.object(capture, "is_window", return_value=True),
                      patch.object(capture, "foreground", return_value=4242),
                      patch.object(capture, "window_client", return_value=(0, 0, 1920, 1080)),
                      patch.object(capture, "calibrate_minimap", return_value=((210.0, 170.0, 95.0, 1.0), "hough")),
                      patch.object(capture, "window_from_point", return_value=4242),
                      patch.object(capture, "ancestor", return_value=4242),
                      patch.object(capture, "save_calibration") as save_cal):
                    frame, state = source.grab(1.0)
                    self.assertIsNotNone(frame)
                    self.assertIsNone(state)
                    find_game.assert_not_called()
                    # Should calibrate freshly instead of loading native 1920x1080 cache
                    self.assertEqual(source.circle, (210.0, 170.0, 95.0))
                    # Successful fix in manual mode must NOT overwrite config.json calibration
                    source.report("已定位", 2.0)
                    save_cal.assert_not_called()

                    # reset_calibration in manual mode resets in-memory circle without deleting config.json entry
                    self.assertTrue(source.reset_calibration(3.0))
                    self.assertIsNone(source.circle)
                    self.assertEqual(config.load()["calibration"]["1920x1080"], [200.0, 150.0, 100.0])

                # Minimized / invisible manual window
                with (patch.object(capture, "is_window", return_value=True),
                      patch.object(capture, "foreground", return_value=0),
                      patch.object(capture, "window_client", return_value=None)):
                    self.assertEqual(source.grab(4.0), (None, "目标窗口不可见"))

                # Closed manual window
                with patch.object(capture, "is_window", return_value=False):
                    self.assertEqual(source.grab(5.0), (None, "已选窗口已关闭"))

                # Reset back to auto mode calls find_game() again
                source.set_manual_hwnd(None)
                with (patch.object(capture, "find_game", return_value=None) as find_game,
                      patch.object(capture, "foreground", return_value=0),
                      patch.object(capture, "window_client", return_value=None)):
                    self.assertEqual(source.grab(6.0), (None, "未找到游戏"))
                    find_game.assert_called_once()

    def test_grab_client_returns_none_when_screen_uninitialized(self):
        with TemporaryDirectory() as temp:
            with patch.object(config, "PATH", Path(temp) / "config.json"):
                source = capture.Capture()
        source._window_snapshot = (101, (0, 0, 1280, 720), (10, 10, 120, 120))
        with patch.object(capture, "foreground", return_value=101):
            self.assertIsNone(source.grab_client())


class ManualWorkerTests(unittest.TestCase):
    def test_worker_applies_manual_window_and_polls_closed_at_one_hz(self):
        worker = app.LiveWorker(15, None)
        worker.set_target_window(7788)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, True]
        cap = Mock(window_snapshot=(None, None, None), client_key=None, circle=None,
                   circle_source="default", is_foreground=False)

        def fake_grab(now, calibrating, *, defer_recovery=False):
            if cap.grab.call_count == 1:
                worker.set_target_window(None)
                return None, "已选窗口已关闭"
            return None, "未找到游戏"

        cap.grab.side_effect = fake_grab
        with patch.object(app, "perf_counter", side_effect=count(step=.01)):
            worker.track(cap, Mock(levels={}), Mock())

        self.assertEqual([call.args[0] for call in cap.set_manual_hwnd.call_args_list], [7788, None])
        self.assertEqual(worker.stop.wait.call_count, 2)
        self.assertAlmostEqual(worker.stop.wait.call_args_list[0].args[0], 1, places=1)

    def test_calibration_reset_message_in_manual_mode(self):
        worker = app.LiveWorker(5, None)
        worker.set_target_window(5566)
        worker.calibration_reset.set()
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, True]
        cap = Mock(window_snapshot=(None, None, None), client_key=None, circle=None,
                   circle_source="default", is_foreground=False)
        cap.reset_calibration.return_value = False
        cap.grab.return_value = None, "目标窗口不可见"
        with patch.object(app, "perf_counter", side_effect=count(step=.01)):
            worker.track(cap, Mock(levels={}), Mock())
        notices = [payload for kind, payload in worker.drain() if kind == "tracking_notice"]
        self.assertEqual(notices, ["未找到目标窗口，无法重置小地图校准"])


class ManualWindowUITests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.temp = Path(stack.enter_context(TemporaryDirectory())).resolve()
        install = self.temp / "install"
        install.mkdir()
        stack.enter_context(patch.object(config, "PATH", install / "config.json"))
        stack.enter_context(patch.object(ui, "UserStore", lambda: UserStore(install / "data" / "user.json")))
        stack.enter_context(patch.object(ui, "dark_title"))
        stack.enter_context(patch.object(ui, "ancestor"))
        stack.enter_context(patch.object(migrate, "_user_folders", return_value=()))
        stack.callback(set_palette, C.name)
        stack.callback(widgets.set_scale, widgets.SCALE)
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.tk.call("tk", "scaling", 96 / 72)
        self.addCleanup(self.root.destroy)
        self.worker = app.LiveWorker(5, "xysg")
        self.win = ui.MapWindow(self.root, config.load(), self.worker, Mock(), _FakeHotkey(), _FakeHotkey())
        self.errors = []
        self.root.report_callback_exception = lambda *err: self.errors.append(err)
        self.addCleanup(lambda: self.assertFalse(self.errors, self.errors))
        self.root.update_idletasks()

    def test_picker_bind_theme_switch_reset_and_search_hint(self):
        candidates = [
            (1001, "云·蓝色星原 - Edge", "msedge.exe", 1920, 1080),
            (1002, "Moonlight 串流", "moonlight.exe", 1280, 720),
        ]
        with patch.object(ui, "list_candidate_windows", return_value=candidates):
            self.win.open_target_window_picker()
            self.root.update_idletasks()
            self.assertEqual(self.win.target_picker.winfo_manager(), "place")
            self.assertEqual(len(self.win.target_list.rows), 2)
            self.assertEqual(self.win.target_list.selected, 0)

            # Theme toggle while picker is open should recolor cleanly
            self.win.toggle_theme()
            self.assertEqual(C.name, "light")
            self.assertEqual(self.win.target_picker.cget("bg"), C.PANEL)

            # Bind second candidate
            self.win._select_target_candidate(1)
            self.win.confirm_target_window()
            self.assertEqual(self.win.manual_target_hwnd, 1002)
            self.assertEqual(self.worker.manual_hwnd, 1002)
            self.assertTrue(self.win.target_window_button.on)
            self.assertEqual(self.win.target_window_button.label, "已选窗口")
            self.assertFalse(self.win.target_picker.winfo_manager())

            # Closed / invisible manual states reset stuck search hint cleanly
            self.win.searching_since = 0.0
            self.win.last_searching_frame = 20.0
            self.assertIsNone(self.win.search_hint(None, "已选窗口已关闭", 21.0))
            self.assertIsNone(self.win.searching_since)

            self.win.searching_since = 0.0
            self.win.last_searching_frame = 20.0
            self.assertIsNone(self.win.search_hint(None, "目标窗口不可见", 21.0))
            self.assertIsNone(self.win.searching_since)

            # Reset back to auto mode
            self.win.open_target_window_picker()
            self.win.reset_target_window()
            self.assertIsNone(self.win.manual_target_hwnd)
            self.assertIsNone(self.worker.manual_hwnd)
            self.assertFalse(self.win.target_window_button.on)
            self.assertEqual(self.win.target_window_button.label, "选择窗口")


if __name__ == "__main__":
    unittest.main()
