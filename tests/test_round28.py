from concurrent.futures import Future
import ctypes
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from queue import Queue
import unittest
from unittest.mock import Mock, patch

import cv2
from mss.exception import ScreenShotError
import numpy as np

import app
from bsm import assets, capture, config, locator
from bsm.calibrate import crop_roi
from bsm.diagnose import export, log_tail
from bsm.ui import MapWindow


class Round28Tests(unittest.TestCase):
    def test_jitter_preserves_pending_vote(self):
        circle = (193., 165., 123.)
        fix = locator.Fix("xysg", 100, 200, 1.74, .9, .2)
        worker = app.LiveWorker(5, None)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, True]
        source = Mock(circle=circle, client_key=None, circle_source="prior",
                      logged_calibration=None, is_foreground=True, last_good=0,
                      window_snapshot=(1, None, None))

        def grab(now, _, *, defer_recovery):
            if now > 0:
                capture.Capture._use_circle(source, "2560x1440", (193.7, 165.4, 123.2), "prior")
            return object(), None

        source.grab.side_effect = grab
        future = Future()
        future.set_result((fix, 5))
        matcher = Mock(levels={"xysg": None})
        matcher.local.return_value = fix
        with (patch.object(app, "perf_counter", side_effect=count(step=.1)),
              patch.object(app, "estimate_heading", return_value=None),
              patch.object(locator, "minimap_visible", return_value=True)):
            worker.track(source, matcher, Mock(**{"submit.return_value": future}))
        self.assertIs(source.circle, circle)
        self.assertEqual(worker.diagnostic_snapshot[3]["search_outcomes"][-1]["outcome"], "accepted")
        changed = (195., 165., 123.)
        self.assertIs(capture.stable_circle(circle, changed), changed)
        self.assertIsNone(capture.stable_circle(circle, None))

    def test_slow_pair_schedules_immediate_confirmation_and_checks_distance(self):
        vote = locator.Fix("xysg", 100, 200, 1.74, .58, .07)
        for x, accepted in [(105, True), (900, False)]:
            tracker = locator.Tracker(Mock())
            tracker.last_search_s = 2.7
            self.assertIsNone(tracker.finish_search(vote, 1, None, completed=3.7))
            self.assertTrue(tracker.search_due(3.7))
            second = locator.Fix("xysg", x, 200, 1.74, .58, .07)
            self.assertEqual(bool(tracker.finish_search(second, 3.7, None, completed=6.4)), accepted)

    def test_stale_drop_advances_scope_and_backoff(self):
        tracker = locator.Tracker(Mock())
        tracker.last_fix = locator.Fix("xysg", 100, 200, 1.74, .8, .2)
        self.assertEqual(tracker.search_region, "xysg")
        tracker.finish_search(None, 1, "xysg", completed=12)
        self.assertIsNone(tracker.search_region)
        tracker.finish_search(None, 12, None, completed=23)
        self.assertFalse(tracker.search_due(24))
        self.assertTrue(tracker.search_due(25))

    def test_singleton_requires_pair(self):
        singleton = locator.Matcher.best([locator.Fix("xysg", 100, 200, 1.74, .95)])
        self.assertIsNone(singleton.margin)
        tracker = locator.Tracker(Mock())
        self.assertIsNone(tracker.offer_global(singleton, 1))
        self.assertEqual(tracker.offer_global(singleton, 2), singleton)

    def test_stale_calibration_bypasses_cache_tries_default_and_hough(self):
        with (patch.object(capture, "load", return_value={"calibration": {}}),
              patch.object(capture.Capture, "_grab", return_value=object()),
              patch.object(capture, "calibrate_minimap") as calibrate,
              patch.object(capture, "save_calibration") as save):
            source = capture.Capture()
            source.circle = (200, 175, 130)
            source.check_cache = True
            calibrate.side_effect = [((210, 170, 126, 12), "hough"), ((193, 165, 123, 12), "prior")]
            args = (0, 0, 2560, 1440, "2560x1440")
            source._calibrate(*args, recover=True)
            self.assertEqual(source.circle_source, "hough")
            self.assertTrue(calibrate.call_args.kwargs["prefer_hough"])
            self.assertIsNone(calibrate.call_args.args[2])
            source._calibrate(*args, recover=True)
            self.assertIsNone(source.circle)
            self.assertEqual(source.circle_source, "default")
            source._calibrate(*args, recover=True)
            self.assertFalse(calibrate.call_args.kwargs["prefer_hough"])
            self.assertEqual(source.circle_source, "prior")
            save.assert_not_called()

    def test_reset_calibration_only_for_current_size(self):
        with TemporaryDirectory() as temp, patch.object(config, "PATH", Path(temp) / "config.json"):
            config.save_calibration("2560x1440", (193, 165, 123))
            config.save_calibration("1920x1080", (145, 124, 92))
            source = capture.Capture()
            source.client_key = 1, 2560, 1440
            self.assertTrue(source.reset_calibration(10))
            self.assertEqual(source.next_calibration, 10)
            self.assertEqual(config.load()["calibration"], {"1920x1080": [145, 124, 92]})

    def test_wide_probe_requires_strong_or_pair_and_local_verification(self):
        matcher = Mock()
        tracker = locator.Tracker(matcher)
        weak = locator.Fix("xysg", 100, 200, 1.92, .60, .08)
        matcher.global_search.return_value = weak
        with self.assertLogs(level="INFO") as logs:
            vote, _ = app.timed_search(matcher, object(), "xysg", locator.WIDE_SCALES)
        self.assertIn("1.92", logs.output[0])
        self.assertEqual(matcher.global_search.call_args.args[1:], (locator.WIDE_SCALES, "xysg"))
        matcher.local.return_value = weak
        self.assertIsNone(tracker.verify_search(vote, object(), 1.2, 1, "xysg"))
        self.assertEqual(tracker.verify_search(vote, object(), 2.2, 2, "xysg"), weak)
        self.assertEqual(tracker.search_outcome, "paired")
        tracker.lose()
        strong = locator.Fix("xysg", 100, 200, 1.92, .75, .18)
        matcher.local.return_value = None
        self.assertIsNone(tracker.verify_search(strong, object(), 3.2, 3, "xysg"))
        self.assertEqual(tracker.search_outcome, "verify-failed")
        matcher.local.return_value = strong
        self.assertEqual(tracker.verify_search(strong, object(), 4.2, 4, "xysg"), strong)

    def test_manual_region_missing_searches_auto_and_notifies(self):
        worker = app.LiveWorker(5, "fls")
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, True]
        source = Mock(circle=None, client_key=None, circle_source="default",
                      last_good=0, is_foreground=False, window_snapshot=(None, None, None))
        source.grab.return_value = object(), None
        executor = Mock()
        with (patch.object(locator, "minimap_visible", return_value=True),
              patch.object(app, "perf_counter", return_value=1)):
            worker.track(source, Mock(levels={"xysg": None}), executor)
        self.assertIn(("region_unavailable", (0, "fls")), list(worker.drain()))
        self.assertIsNone(executor.submit.call_args.args[3])

    def test_game_names(self):
        for name in ("AzurPromilia", "azurpromiliaJP ", "Azur Promilia (TW)",
                     "Azur_Promilia［JP］", "Azur-Promilia_KR", "AzurPromilia-SEA2",
                     "AzurPromilia-Win64-Shipping", "AzurPromiliaJP-Win64-Shipping",
                     "Azur Promilia (JP)_shipping", "Azur_Promilia_win64"):
            with self.subTest(name=name):
                self.assertTrue(capture.is_game_name(name))
        for suffix in ("[JP)", "(JP]", "TW)", "[TW", "（JP)", "setup", "update", "patch",
                       "launch", "launcher", "helper", "config", "repair", "crash", "report",
                       "uninst", "demo", "helper-Win64-Shipping"):
            with self.subTest(suffix=suffix):
                self.assertFalse(capture.is_game_name(f"AzurPromilia-{suffix}"))

    def test_exe_matched_splash_cannot_win(self):
        def enumerate_windows(callback, data):
            for hwnd in (1, 2):
                callback(hwnd, data)

        def client_rect(hwnd, pointer):
            pointer._obj.right, pointer._obj.bottom = (639, 360) if hwnd == 1 else (640, 360)
            return True

        def process_image(_, __, path, ___):
            path.value = r"C:\Game\AzurPromiliaJP-Win64-Shipping.exe"
            return True

        with patch.multiple(capture, enum_windows=enumerate_windows, foreground=lambda: 1,
                            visible=lambda _: True, iconic=lambda _: False, window_pid=Mock(),
                            client_rect=client_rect, open_process=Mock(return_value=1),
                            process_image=process_image, close_handle=Mock()):
            self.assertEqual(capture.find_game(), 2)
        self.assertTrue(capture.game_title_fallback("Azur Promilia (JP)", "UnrealWindow", 640, 360))
        self.assertFalse(capture.game_title_fallback("AzurPromilia", "OtherWindow", 640, 360))

    def test_grab_reopens_mss_after_backoff(self):
        with patch.object(capture, "load", return_value={"calibration": {}}):
            source = capture.Capture()
        first, second = Mock(), Mock()
        source.screen_factory = Mock(side_effect=[first, second])
        source._grab_window = Mock(side_effect=[ScreenShotError("display"), (None, "未找到游戏")])
        self.assertEqual(source.grab(1), (None, "抓屏失败"))
        self.assertEqual(source.grab(1.1), (None, "抓屏失败"))
        first.close.assert_called_once()
        self.assertEqual(source.grab(1.5), (None, "未找到游戏"))
        self.assertIs(source.screen, second)

    def test_outside_roi_zero_filled(self):
        frame = np.ones((30, 50, 3), dtype=np.uint8)
        for x, y in [(-40, 10), (55, 10), (10, -20), (10, 40)]:
            result = crop_roi(frame, (x, y, x+15, y+10))
            self.assertEqual(result.shape, (10, 15, 3))
            self.assertFalse(result.any())

    def test_diagnostics_export_masks_crop_and_sanitizes_log(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / "fake.log"
            home = r"C:\Users\Example"
            log.write_text("EXPIRED\n" * 30 + "ok\n" * 196
                           + f"opened {home}/map.png\nwindow title: private title\n"
                             "LAN 192.168.1.1 token=secret\ncoordinates=(100, 200)\n",
                           encoding="utf-8")
            frame = np.full((290, 310, 3), 123, dtype=np.uint8)
            blocked = root / "blocked"
            blocked.touch()
            folder = export((frame, True, True, {"circle": (193, 165, 123),
                                                "frame_age_ms": 800,
                                                "capture_flags": {"fullscreen": True},
                                                "recent_transitions": [{"ago_ms": 400, "visible": False}],
                                                "window_title": "private title", "x": 100}),
                            directory=blocked, temp_directory=root / "fallback",
                            log_path=log, home=home)
            self.assertEqual(folder.parent, root / "fallback")
            self.assertEqual({p.name for p in folder.iterdir()}, {"minimap.png", "diag.json", "log.txt"})
            png = cv2.imdecode(np.frombuffer((folder / "minimap.png").read_bytes(), dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            self.assertEqual(png.shape, frame.shape)
            self.assertFalse(png[0, 0].any())
            self.assertTrue((png[145, 153] == 123).all())
            self.assertTrue((frame == 123).all())
            data = json.loads((folder / "diag.json").read_text(encoding="utf-8"))
            self.assertEqual(data["image_stats"]["mean_luma"], 123)
            self.assertEqual(data["schema_version"], 2)
            self.assertEqual(data["frame_age_ms"], 800)
            self.assertEqual(data["capture_flags"], {"fullscreen": True})
            self.assertEqual(data["recent_transitions"], [{"ago_ms": 400, "visible": False}])
            self.assertNotIn("window_title", data)
            self.assertNotIn("x", data)
            tail = (folder / "log.txt").read_text(encoding="utf-8")
            self.assertEqual(len(tail.splitlines()), 200)
            self.assertIn("opened map.png", tail)
            for private in (home, "private title", "192.168.1.1", "secret", "100, 200", "EXPIRED"):
                self.assertNotIn(private, tail)

    def test_auto_hint_debounces_one_frame(self):
        window = MapWindow.__new__(MapWindow)
        window.searching_since = window.last_searching_frame = None
        window.choice = "auto"
        window.worker = Mock(diagnostic_snapshot=(None, True, True, {"circle": (1, 2, 3)}))
        window.diagnostic_buttons = Mock()
        window.diagnostic_buttons.winfo_manager.return_value = ""
        window.status_label = Mock()
        self.assertIsNone(window.search_hint(None, "搜索中", 0))
        self.assertIsNone(window.search_hint(None, "搜索中", 14.8))
        self.assertIsNone(window.search_hint(None, "正在校准小地图", 14.9))
        self.assertIn("HDR", window.search_hint(None, "搜索中", 15.1))
        window.diagnostic_buttons.pack_forget.reset_mock()
        window.worker.diagnostic_snapshot = (None, False, False, {})
        self.assertIn("保存诊断", window.search_hint(None, "小地图不可见", 16))
        window.diagnostic_buttons.pack_forget.assert_not_called()
        window.expire_search_hint(75.2)
        window.diagnostic_buttons.pack_forget.assert_called_once()

    def test_diagnostic_redacts_paths_network_addresses_and_coordinates(self):
        lines = [
            r'  File "D:\Private Folder\project\code.py", line 42, in main',
            r'{"path":"E:\\secret folder\\nested\\image.png"}',
            r'open \\private-host\private share\record.txt failed',
            r'open \\?\D:\private\folder\extended.txt',
            "open /private/folder/unix.log",
            "open file:///D:/Private%20Folder/private/trace.py?secret=value",
            "time 2026-08-03 20:10:15",
            "LAN ::1", "mapped ::ffff:192.168.0.1", "peer fe80::abcd%eth0",
            "ssh+custom://hidden.example/secret", "coords x=-19.1 y=+25",
            "point (-303.3, -610)", "point -303.3 -610",
        ]
        with TemporaryDirectory() as temp:
            log = Path(temp) / "fake.log"
            log.write_text("\n".join(lines), encoding="utf-8")
            result = log_tail(log)
        for expected in ('File "code.py", line 42', '"image.png"', "record.txt",
                         "extended.txt", "unix.log", "trace.py", lines[6]):
            self.assertIn(expected, result)
        for private in ("D:", "E:", "Private", "private", "secret", "::", "hidden.example",
                        "-303", "-610", "-19", "+25", "eth0"):
            self.assertNotIn(private, result)

    def test_diagnostic_encoding_error_is_oserror_and_ui_logs_failure(self):
        frame = np.full((290, 310, 3), 123, dtype=np.uint8)
        with patch("bsm.diagnose.cv2.imencode", side_effect=cv2.error("encode")):
            with self.assertRaises(OSError):
                export((frame, True, True, {}))
        window = MapWindow.__new__(MapWindow)
        window.worker = Mock(diagnostic_snapshot=(frame, True, True, {}), events=Queue())
        window.tracking_notice = Mock()
        with (patch("bsm.diagnose.export", side_effect=RuntimeError("unexpected")),
              self.assertLogs(level="ERROR")):
            window.save_diagnostic()  # 第 48 轮：在后台线程写，结果通过事件回到界面
            kind, payload = window.worker.events.get(timeout=10)
        self.assertEqual(kind, "diagnostic_saved")
        window.finish_diagnostic(*payload)
        window.tracking_notice.assert_called_once_with("保存诊断失败，请查看日志")

    def test_partial_assets_reload_and_report_count(self):
        worker = app.LiveWorker(5, None)
        worker.asset_thread = Mock()
        worker.asset_thread.is_alive.return_value = False
        worker.load_maps = Mock(return_value={"xysg": object()})
        worker.report_missing_assets = Mock()
        def download(*_, report_failures):
            report_failures(2)

        with patch.object(app, "download_bundle"), patch.object(app, "download_all", side_effect=download):
            worker.download_assets(Event())
        self.assertEqual(worker.reload_requested(), worker.load_maps.return_value)
        worker.load_maps.assert_called_once()
        self.assertIn(("assets_ready", "2 个素材下载失败，可重试"), list(worker.drain()))

    def test_poi_failure_allows_later_file_to_download(self):
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("first.js", "second.js")]
            failure_count = Mock()
            with (patch.object(assets, "_pois", return_value=[(p, "") for p in paths]),
                  patch.object(assets, "_fetch", side_effect=[OSError("bad file"), 1]) as fetch,
                  self.assertLogs(level="WARNING")):
                self.assertEqual(assets.download_all(Mock(), Event(), regions=(),
                                                     report_failures=failure_count), 1)
            self.assertEqual([call.args[0] for call in fetch.call_args_list], paths)
            failure_count.assert_called_once_with(1)

    def test_watchdog_replaces_stuck_search_and_shuts_down_both_executors(self):
        worker = app.LiveWorker(5, None)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False] * 4 + [True]
        source = Mock(circle=None, client_key=None, circle_source="default", last_good=0,
                      is_foreground=True, window_snapshot=(None, None, None))
        source.grab.return_value = object(), None
        old, replacement = Mock(), Mock()
        old.submit.return_value = Future()
        replacement.submit.return_value = Future()
        clock = (t for start in (0, 9, 11, 14) for t in (start,) * 3)
        with (patch.object(app, "perf_counter", side_effect=clock),
              patch.object(app, "SearchExecutor", return_value=replacement),
              patch.object(locator, "minimap_visible", return_value=True),
              self.assertLogs(level="WARNING") as logs):
            worker.track(source, Mock(levels={"xysg": None}), old)
        old.submit.assert_called_once()
        replacement.submit.assert_called_once()
        for executor in (old, replacement):
            executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(worker.diagnostic_snapshot[3]["search_outcomes"][-1]["outcome"], "timeout")

    def test_retry_keeps_button_while_failed_thread_unwinds(self):
        worker = app.LiveWorker(5, None)
        worker.thread = Mock()
        worker.thread.is_alive.return_value = True
        worker.report_worker_failed()
        window = MapWindow.__new__(MapWindow)
        window.worker = worker
        window.retry_tracking = Mock()
        window.tracking_notice = Mock()
        window.retry_worker()
        worker.thread.join.assert_called_once_with(timeout=.1)
        window.retry_tracking.pack_forget.assert_not_called()
        self.assertFalse(worker.map_retry.is_set())

    def test_fatal_startup_displays_native_error(self):
        native = Mock()
        with (patch.object(app.sys, "argv", ["app.py"]),
              patch.object(app, "run_window", side_effect=RuntimeError("Tk 初始化失败")),
              patch.object(ctypes, "windll", native, create=True),
              self.assertLogs(level="ERROR")):
            app.main()
        native.user32.MessageBoxW.assert_called_once_with(
            None, r"蓝原更好的地图启动失败：Tk 初始化失败，详见 logs\bsm.log",
            "蓝原更好的地图", 0x10)

    def test_reenabled_sampling_clears_pause_and_error_history(self):
        worker = app.LiveWorker(5, None)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, True]
        for feature in worker.sampling_errors:
            worker.sampling_paused.add(feature)
            worker.sampling_errors[feature].append(1)
            worker.resume_sampling.put(feature)
        source = Mock(circle=None, client_key=None, circle_source="default",
                      is_foreground=False, window_snapshot=(None, None, None))
        source.grab.return_value = None, "未找到游戏"
        worker.sweep_active.set()
        with (patch.object(app, "SweepSampler") as sampler,
              patch.object(app, "perf_counter", return_value=2)):
            worker.track(source, Mock(levels={}), Mock())
        self.assertFalse(worker.sampling_paused)
        self.assertFalse(any(worker.sampling_errors.values()))
        sampler.return_value.sample.assert_called_once()
        sampler.return_value.sample_auto.assert_called_once()

    def test_retry_restarts_exited_worker(self):
        worker = app.LiveWorker(5, None)
        worker.run = Mock()
        worker.start()
        first = worker.thread
        first.join(timeout=1)
        worker.retry()
        worker.thread.join(timeout=1)
        self.assertIsNot(first, worker.thread)
        self.assertEqual(worker.run.call_count, 2)
