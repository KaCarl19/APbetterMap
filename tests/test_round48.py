import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import app
from bsm import assets, capture, diagnose, kibo_catch, mapdata, regions, sweep, ui


class Round48Tests(unittest.TestCase):
    def test_t1_coalesces_telemetry_and_budgets_ordered_actions(self):
        worker = app.LiveWorker(15, None)
        for i in range(200):
            worker.events.put(("frame", i))
            worker.events.put(("roi", i))
        for i in range(70):
            worker.events.put(("sweep_fix", i))
        worker.events.put(("sweep_catch", 70))
        first = list(worker.drain())
        rest = list(worker.drain())
        self.assertEqual(len(first), app.POLL_EVENT_LIMIT)
        self.assertEqual(first[:2], [("frame", 199), ("roi", 199)])
        self.assertEqual([value for _, value in first[2:] + rest], list(range(71)))

    def test_t2_foreground_loss_breaks_coverage_and_discards_catch_anchor(self):
        source = Mock(is_foreground=True)
        sampler = app.SweepSampler(source, SimpleQueue())
        snapshot = (1, (0, 0, 1280, 720), (0, 0, 120, 120))
        with patch.object(app, "detect_mount_state", return_value=None):
            sampler.sample(1, snapshot, object(), 7)
        source.is_foreground = False
        sampler.sample(1.1, snapshot, object(), 7)
        self.assertIsNone(sampler.anchor)
        self.assertEqual(sampler.events.get()[0], "sweep_fix")
        self.assertEqual(sampler.events.get(), ("sweep_break", 7))
        self.assertTrue(sampler.events.empty())

    def test_t3_short_gap_teleport_starts_a_new_segment(self):
        tracker = sweep.SweepTracker()
        grid = tracker.grid("xysg")
        with patch.object(grid, "mark_segment") as mark:
            for x, now in [(1000, 1), (1250, 1.1), (1255, 1.2)]:
                tracker.record("xysg", x, 1000, mono=now)
        self.assertEqual(mark.call_args_list[1].args[:2], ((1250, 1000), (1250, 1000)))
        self.assertEqual(mark.call_args_list[2].args[:2], ((1250, 1000), (1255, 1000)))

    def test_t4_same_size_monitor_dpi_invalidate_calibration(self):
        with patch.object(capture, "load", return_value={"calibration": {}}), patch("mss.mss"):
            source = capture.Capture()
        source._calibrate = Mock()
        source.hwnd, source.next_find = 99, 100
        with (patch.object(capture, "window_client", return_value=(0, 0, 800, 600)),
              patch.object(capture, "foreground", return_value=99),
              patch.object(capture, "monitor_from_window", side_effect=[1, 2, 2]),
              patch.object(capture, "get_monitor_info", return_value=False),
              patch.object(source, "window_dpi", side_effect=[96, 96, 144]),
              patch.object(capture, "capture_roi", return_value=(None, None))):
            keys = []
            for now in [1, 1.1, 1.2]:
                source._grab_window(now, Mock(), False)
                keys.append(source.client_key)
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(source._calibrate.call_count, 3)

    def test_t5_dark_fullscreen_and_persistent_failure_hint(self):
        health = capture.CaptureHealth()
        dark = np.zeros((20, 20, 3), np.uint8)
        self.assertIsNone(health.update(0, dark, None, True, True, 1))
        self.assertIn("无边框", health.update(3, dark, None, True, True, 1))
        self.assertIsNone(health.update(4, dark, None, False, True, 1))
        self.assertIsNone(health.update(5, None, "抓屏失败", False, False, 1))
        self.assertIn("窗口化", health.update(8, None, "抓屏失败", False, False, 1))

    def test_t4_cloud_viewport_change_recalibrates_with_same_client_size(self):
        with patch.object(capture, "load", return_value={"calibration": {}}), patch("mss.mss"):
            source = capture.Capture()
        preference = capture.GameWindowPreference({"class": "Chrome_WidgetWin_1", "exe_stem": "chrome"})
        preference.hwnd = source.hwnd = 99
        source.preferred_window, source.next_find = preference, 100
        source._grab = Mock(return_value=np.full((10, 10, 3), 50, np.uint8))
        old_view, new_view = (0, 80, 1280, 720), (0, 40, 1280, 720)
        circle = (64, 113, 30, .9)
        with (patch.object(capture, "window_client", return_value=(0, 0, 1280, 840)),
              patch.object(capture, "foreground", return_value=99),
              patch.object(capture, "monitor_from_window", return_value=None),
              patch.object(source, "window_dpi", return_value=96),
              patch.object(capture, "capture_roi", return_value=(None, None)),
              patch.object(capture, "game_viewport", return_value=new_view),
              patch.object(capture, "calibrate_cloud_minimap", side_effect=[
                  (circle, "prior", old_view), (circle, "prior", new_view),
              ]) as calibrate):
            source._grab_window(1, Mock(), False)
            old_key = source.client_key
            source._grab_window(2, Mock(), False)
        self.assertEqual(old_key[-1], old_view)
        self.assertEqual(source.client_key[-1], new_view)
        self.assertEqual(source.client_key[:-1], old_key[:-1])
        self.assertEqual(calibrate.call_count, 2)

    def test_t6_missing_language_is_published_and_retried(self):
        sampler = app.SweepSampler(Mock(), SimpleQueue())
        engine = Mock()
        engine.try_create_from_language.side_effect = [None, object()]
        modules = {name: ModuleType(name) for name in (
            "winrt", "winrt.windows", "winrt.windows.media", "winrt.windows.media.ocr",
            "winrt.windows.globalization", "winrt.windows.graphics", "winrt.windows.graphics.imaging",
            "winrt.windows.security", "winrt.windows.security.cryptography", "winrt.windows.storage",
            "winrt.windows.storage.streams", "winrt.windows.foundation", "winrt.windows.foundation.collections",
        )}
        modules["winrt.windows.globalization"].Language = str
        modules["winrt.windows.media.ocr"].OcrEngine = engine
        modules["winrt.windows.graphics.imaging"].SoftwareBitmap = Mock()
        modules["winrt.windows.graphics.imaging"].BitmapPixelFormat = Mock()
        modules["winrt.windows.graphics.imaging"].BitmapAlphaMode = Mock()
        modules["winrt.windows.security.cryptography"].CryptographicBuffer = Mock()
        with (patch.dict("sys.modules", modules),
              patch.object(kibo_catch, "monotonic", side_effect=[0, 1, 31])):
            sampler.publish_ocr(True)
            self.assertIn("缺少中文 OCR 语言包", sampler.events.get()[1])
            sampler.publish_ocr(True)
            self.assertTrue(sampler.events.empty())
            sampler.publish_ocr(True)
        self.assertEqual(sampler.events.get(), ("ocr_capability", None))
        self.assertEqual(engine.try_create_from_language.call_count, 2)

    def test_t7_badge_pickup_mount_and_catch_rois_are_guarded(self):
        source = capture.Capture.__new__(capture.Capture)
        size = (1280, 720)
        source._window_snapshot = 1, (0, 0, *size), None
        source._grab = Mock()
        with patch.object(capture, "foreground", return_value=1):
            for roi in (app.exp_popup_region(*size), app.pickup_region(*size)):
                source.overlay_rect = roi
                self.assertIsNone(source.grab_client(region=roi))
            x, y = capture.mount_crop(*size)
            source.overlay_rect = x, y, 1, 1
            self.assertIsNone(source.grab_client(mount_only=True))
            self.assertIsNone(source.grab_client())
        source._grab.assert_not_called()

    def test_t8_export_uses_a_detached_snapshot_and_posts_result(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        frame = np.zeros((2, 2, 3), np.uint8)
        metadata = {"loaded_regions": ["xysg"]}
        window.worker = SimpleNamespace(diagnostic_snapshot=(frame, True, True, metadata),
                                        game_window=None, events=SimpleQueue())
        with (patch.object(ui, "Thread") as thread,
              patch.object(diagnose, "export", return_value="folder") as export):
            window.save_diagnostic()
            export.assert_not_called()
            frame[:] = 255
            metadata["loaded_regions"].clear()
            thread.call_args.kwargs["target"]()
            snapshot = export.call_args.args[0]
        self.assertFalse(snapshot[0].any())
        self.assertFalse(snapshot[0].flags.writeable)
        self.assertEqual(snapshot[3]["loaded_regions"], ["xysg"])
        self.assertEqual(window.worker.events.get(), ("diagnostic_saved", ("folder", True)))

    def test_diagnostic_exports_before_first_capture(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        window.worker = SimpleNamespace(diagnostic_snapshot=None, events=SimpleQueue())
        with (patch.object(ui, "Thread") as thread,
              patch.object(diagnose, "export", return_value="folder") as export):
            window.save_diagnostic()
            window.save_diagnostic()
            thread.assert_called_once()
            thread.call_args.kwargs["target"]()
        export.assert_called_once_with((None, False, False, {"tracker_state": "尚未生成抓屏快照"}))
        self.assertEqual(window.worker.events.get(), ("diagnostic_saved", ("folder", False)))

    def test_t9_diagnostic_omits_cloud_title(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            exported = diagnose.export((None, True, False, {
                "window_type": "云游戏窗口", "window_title": "Private account", "window_exe_stem": "chrome",
            }), directory=root, temp_directory=root, log_path=root / "missing.log")
            result = json.loads((exported / "diag.json").read_text(encoding="utf-8"))
        self.assertNotIn("window_title", result)
        self.assertEqual(result["window_exe_stem"], "chrome")

    def test_t10_retries_failed_template_after_refresh(self):
        worker = app.LiveWorker(15, None)
        worker.load_maps = Mock(return_value={})
        worker.report_missing_assets = Mock()
        frame = np.zeros((20, 20, 3), np.uint8)
        source = Mock(is_foreground=False, client_key=None, circle=None,
                      window_snapshot=(1, None, None))
        source.grab.return_value = frame, None
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, True]

        def refresh():
            self.assertTrue(worker.special_kibo_failed)
            worker.refresh_assets()

        worker.stop.wait.side_effect = lambda _: refresh() if worker.stop.wait.call_count == 1 else None
        with (patch.object(app, "Tracker") as tracker,
              patch.object(app.special_kibo, "load_template", side_effect=[OSError("missing"), object()]) as load,
              patch.object(app.special_kibo, "detect_score", return_value=(False, 0)),
              self.assertLogs(level="ERROR")):
            tracker.return_value.matchable = False
            tracker.return_value.step.return_value = None, "搜索中", None
            worker.track(source, Mock(levels={}), Mock())
        self.assertEqual(load.call_count, 2)
        self.assertFalse(worker.special_kibo_failed)

    def test_t11_waits_for_first_window_and_rejects_null_mutex(self):
        find = Mock(side_effect=[0, 0, 99])
        with patch.object(app, "sleep") as sleep:
            self.assertEqual(app.wait_for_existing_window(find), 99)
        self.assertEqual(sleep.call_count, 2)
        with self.assertRaises(OSError):
            app.acquire_instance_mutex(Mock(CreateMutexW=Mock(return_value=None)))
        self.assertIsNone(app.wait_for_existing_window(lambda: 0, timeout=0))

    def test_t12_stale_mount_fix_does_not_mutate_sweep(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        window.worker = Mock(drain=Mock(return_value=[("sweep_fix", (1, object(), True, 0))]))
        window.generation = 2
        window.detected_mounted = False
        window.sweep, window.refresh_move_info, window.root = Mock(), Mock(), Mock()
        window.expire_search_hint = Mock(side_effect=StopIteration)
        with self.assertRaises(StopIteration):
            window.poll()
        self.assertFalse(window.detected_mounted)
        window.refresh_move_info.assert_not_called()
        window.sweep.record.assert_not_called()

    def test_a1_boundary_only_failure_is_reported(self):
        with (TemporaryDirectory() as folder, patch.object(assets, "_fetch", side_effect=OSError("offline")),
              self.assertLogs(level="WARNING")):
            failure = Mock()
            result = assets.download_all(Mock(), Event(), root=Path(folder), regions=(),
                                         include_poi=False, include_regions=True, report_failures=failure)
        self.assertEqual(result, 0)
        failure.assert_called_once_with(1)

    def test_a2_phone_coalesces_revisions_without_encoding_on_tk(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        window.lan = Mock(next_sweep_action=Mock(side_effect=ui.Empty))
        window.worker = SimpleNamespace(events=SimpleQueue())
        window.store = SimpleNamespace(data={"show_spawn_range": False})
        window.sweep = sweep.SweepTracker()
        window.pois = window.source_pois = window.spawn_layers = {}
        window.shown_presets = Mock(return_value=())
        window.sweep_lan_key, window.spawn_revision = None, 0
        with patch.object(ui, "Thread") as thread:
            window.sync_lan_sweep(background=True)
            first = thread.call_args.kwargs["target"]
            window.sweep.version += 1
            window.sync_lan_sweep(background=True)
            window.sweep.version += 1
            window.sync_lan_sweep(background=True)
            thread.assert_called_once()
            window.lan.publish_explore.assert_not_called()
            first()
            window.sync_lan_sweep(background=True)
            self.assertEqual(thread.call_count, 2)
            thread.call_args.kwargs["target"]()
            window.sync_lan_sweep(background=True)
            self.assertEqual(thread.call_count, 2)

    def test_a3_route_clips_and_reuses_view_geometry(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        window.canvas, window.map_item = Mock(), 0
        window.drawing_items, window.drawings_dirty = {}, True
        window.region = "xysg"
        window.shown_drawings = Mock(return_value=[
            {"id": "crossing", "color": "white", "points": [(-1000, 40), (1000, 40)]},
            {"id": "hidden", "color": "white", "points": [(500, 500), (510, 510)]},
        ])
        screen = Mock(side_effect=lambda x, y: (x, y))
        view = "xysg", (50, 50), 1, 100, 100
        window.draw_drawings(screen, view)
        self.assertEqual(window.canvas.create_line.call_count, 2)
        self.assertEqual(window.canvas.create_line.call_args.args, (-20, 40, 119, 40))
        self.assertEqual(window.canvas.create_line.call_args.kwargs["arrow"], "none")
        screen.reset_mock()
        window.draw_drawings(screen, view)
        screen.assert_not_called()

    def test_a4_gallery_decodes_a_bounded_preview_and_ignores_closed_refresh(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        window.catch_viewer = None
        window.refresh_catch_viewer()
        with TemporaryDirectory() as folder, patch.object(ui, "Thread") as thread:
            root = Path(folder)
            snippet = Path("data/catches/2026-12-03/example.jpg")
            path = root / snippet
            path.parent.mkdir(parents=True)
            Image.new("RGB", (800, 600)).save(path)
            token = object()
            window.catch_preview_pending = token, snippet.as_posix(), (100, 80)
            window.catch_root = root
            window.worker = SimpleNamespace(events=SimpleQueue())
            window.start_catch_preview()
            self.assertTrue(window.worker.events.empty())
            thread.call_args.kwargs["target"]()
            event, (result_token, image, notice) = window.worker.events.get()
            self.assertEqual((event, result_token, notice), ("catch_preview", token, ""))
            self.assertEqual(image.size, (100, 75))

    def test_a5_pruning_runs_in_background_and_is_rate_limited(self):
        with (TemporaryDirectory() as folder, patch.object(sweep, "Thread") as thread,
              patch.object(sweep, "prune_catch_images") as prune):
            root = Path(folder)
            sweep.schedule_catch_prune(root, root / "new.jpg")
            sweep.schedule_catch_prune(root, root / "newer.jpg")
            thread.assert_called_once()
            prune.assert_not_called()
            thread.call_args.kwargs["target"]()
            prune.assert_called_once_with(root, root / "newer.jpg")

    def test_a6_search_debounces_and_caps_materialized_rows(self):
        window = ui.MapWindow.__new__(ui.MapWindow)
        hits = [SimpleNamespace(id=i, name="矿", category="点位") for i in range(245)]
        window.query = Mock(get=Mock(return_value="矿"))
        window.pois = {"xysg": Mock(search=Mock(return_value=hits))}
        window.region = "xysg"
        window.extra_points = lambda: ()
        window.root, window.search_list, window.set_list = Mock(), Mock(), Mock()
        window.search_map_filter, window.search_box, window.search_feedback = Mock(), Mock(), Mock()
        window.search_count = Mock()
        window.search_map_only, window.search_allowed_ids = False, None
        window.schedule_search()
        timer = window.search_timer
        window.schedule_search()
        window.root.after_cancel.assert_called_once_with(timer)
        window.set_list.assert_not_called()
        self.assertEqual(window.root.after.call_args.args[0], 150)
        window.root.after.call_args.args[1]()
        self.assertEqual(len(window.set_list.call_args.args[1]), 200)
        self.assertIn("还有 45 项", window.search_feedback.set.call_args.args[0])

    def test_a7_old_region_job_cannot_clear_new_pending_key(self):
        self.addCleanup(regions.forget_regions)
        with (patch.object(regions.threading, "Thread") as thread,
              patch.object(regions, "load_regions", return_value={}) as load):
            regions.regions_if_ready("synthetic")
            old = thread.call_args.kwargs["target"]
            regions.forget_regions()
            regions.regions_if_ready("synthetic")
            new = thread.call_args.kwargs["target"]
            old()
            self.assertIsNone(regions.regions_if_ready("synthetic"))
            self.assertEqual(thread.call_count, 2)
            new()
            self.assertEqual(regions.regions_if_ready("synthetic"), {})
            self.assertEqual(load.call_count, 2)

    def test_a8_partial_tile_stat_failure_invalidates_stamp(self):
        good = Mock(name="good", is_file=Mock(return_value=True),
                    stat=Mock(return_value=SimpleNamespace(st_size=1, st_mtime_ns=1)))
        bad = Mock(name="bad", is_file=Mock(return_value=True), stat=Mock(side_effect=PermissionError))
        good.name, bad.name = "-16_-16.png", "-15_-16.png"
        scan = Mock()
        scan.__enter__ = Mock(return_value=scan)
        scan.__exit__ = Mock(return_value=False)
        scan.__iter__ = Mock(return_value=iter([good, bad]))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / "cache"
            cache.mkdir()
            stamp = cache / "xysg.json"
            stamp.write_bytes(b"old")
            with (patch.object(mapdata, "ensure_native_tiles"), patch.object(mapdata.os, "scandir", return_value=scan),
                  patch.object(mapdata, "SIZE", 512), patch.object(mapdata, "imwrite_any"),
                  patch.object(mapdata, "read_image", return_value=np.ones((256, 256, 3), np.uint8))):
                self.assertEqual(mapdata.build_maps(root, regions=("xysg",)), ["xysg"])
            self.assertFalse(stamp.exists())
        self.assertEqual(bad.stat.call_count, 2)
