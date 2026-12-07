"""Round 51：保存的路线、标记分享、自定义提示音、手动选择小地图。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bsm import config
from bsm.capture import Capture
from bsm.store import (MARKER_PREFIX, SAVED_ROUTE_LIMIT, UserStore, decode_marker_code, delete_saved_route,
                       encode_marker_code, merge_markers, read_marker_file, sanitize, save_route_snapshot,
                       shown_saved_routes, toggle_saved_route, write_marker_file)
import test_ui_smoke as smoke

REGION = "xysg"
STROKE = {"id": "a" * 32, "color": "#F2C46D", "points": [[10.0, 10.0], [50.0, 60.0]]}


class SavedRouteStoreTests(unittest.TestCase):
    def test_save_toggle_delete_and_sanitize(self):
        data = sanitize({})
        entry = save_route_snapshot(data, REGION, "  早上 路线  ", [STROKE])
        self.assertEqual(entry["name"], "早上 路线")
        self.assertIsNot(entry["strokes"][0]["points"], STROKE["points"])
        toggle_saved_route(data, REGION, entry["id"])
        self.assertEqual(shown_saved_routes(data, REGION), (entry,))
        clean = sanitize(data)
        self.assertEqual(clean["saved_routes"][REGION][0]["name"], "早上 路线")
        self.assertEqual(clean["shown_saved"][REGION], [entry["id"]])
        self.assertEqual(delete_saved_route(data, REGION, entry["id"])[1], entry)
        self.assertEqual(shown_saved_routes(data, REGION), ())
        self.assertEqual(data["shown_saved"][REGION], [])

    def test_rejects_empty_name_empty_route_and_limit(self):
        data = sanitize({})
        with self.assertRaises(ValueError):
            save_route_snapshot(data, REGION, "   ", [STROKE])
        with self.assertRaises(ValueError):
            save_route_snapshot(data, REGION, "名", [])
        for i in range(SAVED_ROUTE_LIMIT):
            save_route_snapshot(data, REGION, f"r{i}", [STROKE])
        with self.assertRaises(ValueError):
            save_route_snapshot(data, REGION, "多一条", [STROKE])

    def test_sanitize_drops_bad_entries_and_unknown_shown_ids(self):
        raw = {"saved_routes": {REGION: [{"id": "x", "name": "坏", "strokes": [STROKE]},
                                         {"id": "b" * 32, "name": "", "strokes": [STROKE]},
                                         {"id": "c" * 32, "name": "好", "strokes": [STROKE]}],
                                "nowhere": []},
               "shown_saved": {REGION: ["c" * 32, "d" * 32]}}
        clean = sanitize(raw)
        self.assertEqual([e["name"] for e in clean["saved_routes"][REGION]], ["好"])
        self.assertEqual(clean["shown_saved"][REGION], ["c" * 32])

    def test_progress_export_import_merges_saved_routes(self):
        with TemporaryDirectory() as folder:
            source = UserStore(Path(folder) / "a" / "user.json")
            save_route_snapshot(source.data, REGION, "分享给自己", [STROKE])
            exported = Path(folder) / "progress.json"
            source.export_to(exported)
            target = UserStore(Path(folder) / "b" / "user.json")
            target.import_from(exported)
            target.import_from(exported)
            self.assertEqual([e["name"] for e in target.data["saved_routes"][REGION]], ["分享给自己"])


class MarkerShareTests(unittest.TestCase):
    MARKERS = [{"id": "1", "name": "宝箱", "x": 100.4, "y": 200.6}, {"id": "2", "name": "Boss", "x": 8000, "y": 5}]

    def test_code_round_trip(self):
        code = encode_marker_code(REGION, self.MARKERS)
        self.assertTrue(code.startswith(MARKER_PREFIX))
        region, items = decode_marker_code("  " + code + "\n")
        self.assertEqual(region, REGION)
        self.assertEqual(items, [{"name": "宝箱", "x": 100.0, "y": 201.0}, {"name": "Boss", "x": 8000.0, "y": 5.0}])

    def test_bad_codes_rejected(self):
        for text in ("", "APBR1:abc", MARKER_PREFIX + "!!", MARKER_PREFIX + "eJzLSM3JyQcABiwCFQ", None):
            with self.assertRaises(ValueError):
                decode_marker_code(text)
        with self.assertRaises(ValueError):
            encode_marker_code(REGION, [])

    def test_too_many_for_code(self):
        markers = [{"id": str(i), "name": f"标记{i}号点位", "x": i * 13 % 8192, "y": i * 71 % 8192}
                   for i in range(400)]
        with self.assertRaises(ValueError):
            encode_marker_code(REGION, markers)

    def test_file_round_trip_and_txt(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "m.apbmarks.json"
            write_marker_file(path, REGION, self.MARKERS)
            self.assertEqual(read_marker_file(path)[1][0], {"name": "宝箱", "x": 100.4, "y": 200.6})
            text = Path(folder) / "code.txt"
            text.write_text(encode_marker_code(REGION, self.MARKERS), encoding="utf-8")
            self.assertEqual(read_marker_file(text)[0], REGION)
            bad = Path(folder) / "bad.json"
            bad.write_text('{"kind": "APbetterMap-markers", "version": 1, "region": "xysg", '
                           '"markers": [{"name": "x", "x": -5, "y": 1}]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_marker_file(bad)

    def test_merge_skips_duplicates(self):
        current = [{"id": "1", "name": "宝箱", "x": 100.0, "y": 200.0}]
        added, duplicates = merge_markers(current, [{"name": "宝箱", "x": 100.5, "y": 200.2},
                                                    {"name": "宝箱", "x": 300.0, "y": 200.0},
                                                    {"name": "宝箱", "x": 300.0, "y": 200.0}])
        self.assertEqual(duplicates, 2)
        self.assertEqual(len(added), 1)
        self.assertEqual(len(added[0]["id"]), 32)


class AlertSoundStoreTests(unittest.TestCase):
    def test_only_safe_names(self):
        self.assertEqual(sanitize({"alert_sound": "custom-1a2b3c4d.wav"})["alert_sound"], "custom-1a2b3c4d.wav")
        for bad in ("../x.wav", "a.mp3", "C:\\x.wav", 3, "a" * 50 + ".wav"):
            self.assertEqual(sanitize({"alert_sound": bad})["alert_sound"], "")


class ManualMinimapConfigTests(unittest.TestCase):
    def test_clean(self):
        good = {"2560x1440": [200, 170, 120], "1920x1080": [5, 5, 100], "bad": [1, 2, 3],
                "1280x720": [100, 100, float("nan")]}
        self.assertEqual(config.clean_manual_minimap(good), {"2560x1440": [200.0, 170.0, 120.0]})
        cloud = {"cloud:1600x900": [120, 110, 70], "web:1600x900": [120, 110, 70], "cloud:800x600": [10, 10, 70]}
        self.assertEqual(config.clean_manual_minimap(cloud), {"cloud:1600x900": [120.0, 110.0, 70.0]})
        self.assertEqual(config.sanitize_settings({})["manual_minimap"], {})

    def test_save_and_ui_save_keeps_disk_value(self):
        with TemporaryDirectory() as folder, patch.object(config, "PATH", Path(folder) / "config.json"):
            config._write({"calibration": {"2560x1440": [1, 2, 3]}})
            manual = config.save_manual_minimap("2560x1440", (200, 170, 120))
            self.assertEqual(manual, {"2560x1440": [200.0, 170.0, 120.0]})
            self.assertEqual(config.load()["calibration"], {})
            stale = config.load()
            config.save_manual_minimap("2560x1440", None)
            config.save(stale)  # 界面拿着旧设置保存，不能把已删除的手动位置写回去
            self.assertEqual(config.load()["manual_minimap"], {})


class ManualMinimapCaptureTests(unittest.TestCase):
    def test_manual_circle_used_without_calibration(self):
        from bsm import capture
        with (patch("mss.mss"), patch.object(capture, "find_game", return_value=17),
              patch.object(capture, "window_client", return_value=(50, 100, 2560, 1440)),
              patch.object(capture, "foreground", return_value=17, create=True),
              patch.object(capture, "window_from_point", create=True),
              patch.object(capture, "ancestor", return_value=17, create=True),
              patch.object(capture, "load", return_value={"calibration": {},
                                                          "manual_minimap": {"2560x1440": [300, 250, 140]}}),
              patch.object(Capture, "_calibrate") as calibrate,
              patch.object(Capture, "_grab", return_value=np.zeros((10, 10, 3))) as grab):
            source = Capture()
            for now in range(0, 40, 3):
                source.grab(now)
                source.report("小地图不可见", now)
            calibrate.assert_not_called()
            self.assertEqual(source.circle, (300, 250, 140))
            self.assertEqual(source.circle_source, "manual")
            self.assertTrue(grab.called)
            with patch.object(config, "save_manual_minimap", return_value={}) as save:
                source.set_manual("2560x1440", None, 50)
            save.assert_called_once_with("2560x1440", None)
            source.grab(50)
            calibrate.assert_called()


class ManualMinimapAnyWindowTests(unittest.TestCase):
    def capture(self, manual, cloud):
        source = Capture.__new__(Capture)
        source.manual = manual
        source.client_key = (17, 1600, 900, None, 96, cloud, None)
        source.cloud = cloud
        return source

    def test_cloud_key_and_exact_match(self):
        source = self.capture({"cloud:1600x900": [120, 110, 70], "1600x900": [1, 1, 1]}, True)
        self.assertEqual(source.client_size(), "cloud:1600x900")
        self.assertEqual(source.manual_circle("cloud:1600x900"), ((120, 110, 70), "cloud:1600x900"))
        self.assertEqual(self.capture({}, False).client_size(), "1600x900")

    def test_same_aspect_scales_but_other_kind_or_aspect_does_not(self):
        source = self.capture({"cloud:1920x1080": [240, 216, 120], "1600x900": [5, 5, 5]}, True)
        circle, used = source.manual_circle("cloud:1600x900")
        self.assertEqual(used, "cloud:1920x1080")
        for got, expected in zip(circle, (200, 180, 100)):
            self.assertAlmostEqual(got, expected)
        self.assertEqual(source.manual_circle("cloud:1280x1024"), (None, None))
        self.assertEqual(self.capture({"cloud:1600x900": [9, 9, 9]}, False).manual_circle("1600x900"),
                         (None, None))

    def test_cloud_window_uses_manual_circle_without_calibration(self):
        from bsm import capture
        preference = capture.GameWindowPreference({"exe_stem": "chrome", "class": "Chrome_WidgetWin_1",
                                                   "title": "云游戏"})
        with (patch("mss.mss"), patch.object(capture, "find_game", return_value=17),
              patch.object(capture, "window_client", return_value=(0, 0, 1600, 900)),
              patch.object(capture, "foreground", return_value=17, create=True),
              patch.object(capture, "window_from_point", create=True),
              patch.object(capture, "ancestor", return_value=17, create=True),
              patch.object(capture, "game_viewport", return_value=None),
              patch.object(capture, "load", return_value={"calibration": {},
                                                          "manual_minimap": {"cloud:1600x900": [120, 110, 70]}}),
              patch.object(Capture, "_calibrate") as calibrate,
              patch.object(Capture, "_grab", return_value=np.zeros((10, 10, 3)))):
            source = Capture()
            source.preferred_window = preference
            preference.hwnd = 17
            for now in range(0, 30, 3):
                frame, state = source.grab(now)
                source.report(state or "搜索中", now)
            calibrate.assert_not_called()
            self.assertTrue(source.cloud)
            self.assertEqual((source.circle, source.circle_source), ((120, 110, 70), "manual"))
            self.assertNotEqual(state, "小地图不可见")


class DesktopTests(unittest.TestCase):
    setUp = smoke.UISmokeTests.setUp
    destroy = smoke.UISmokeTests.destroy
    check_callbacks = smoke.UISmokeTests.check_callbacks
    dispatch = smoke.UISmokeTests.dispatch
    flush_geometry = smoke.UISmokeTests.flush_geometry

    def test_save_route_list_toggle_and_overlay(self):
        window = self.win
        window.drawings(window.region).append(dict(STROKE))
        window.show_tab("routes")
        window.begin_save_route()
        self.assertTrue(window.saved_editor.winfo_manager())
        window.saved_name.set("跑图一号")
        window.commit_saved_name()
        entry = window.saved_routes()[0]
        self.assertEqual(entry["name"], "跑图一号")
        self.assertFalse(window.saved_editor.winfo_manager())
        self.assertEqual(len(window.saved_rows.winfo_children()), 1)
        window.toggle_saved(entry["id"])
        self.assertIn(entry, window.shown_presets(window.region))
        window.rename_saved_route(entry)
        window.saved_name.set("改名")
        window.commit_saved_name()
        self.assertEqual(window.saved_routes()[0]["name"], "改名")
        with patch("bsm.ui.messagebox.askyesno", return_value=True):
            window.delete_saved(entry)
        self.assertEqual(window.saved_routes(), [])

    def test_save_route_without_drawings(self):
        window = self.win
        window.begin_save_route()
        self.assertFalse(window.saved_editor.winfo_manager())
        self.assertIn("还没有路线", window.status.get())

    def test_marker_code_copy_and_paste(self):
        window = self.win
        window.store.add_marker(window.region, "测试点", 120, 340)
        window.copy_marker_code()
        code = self.root.clipboard_get()
        window.store.data["markers"][window.region] = []
        window.paste_marker_code()
        self.assertEqual([m["name"] for m in window.store.markers(window.region)], ["测试点"])
        window.paste_marker_code()
        self.assertEqual(len(window.store.markers(window.region)), 1)
        self.assertIn("重复", window.status.get())
        self.assertTrue(code.startswith(MARKER_PREFIX))

    def test_alert_sound_choose_and_reset(self):
        window = self.win
        source = Path(window.store.path).parent / "pick.wav"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"RIFF" + b"\0" * 4 + b"WAVE" + b"\0" * 40)
        with (patch("bsm.ui.filedialog.askopenfilename", return_value=str(source)),
              patch.object(window, "play_alert_sound")):
            window.choose_alert_sound()
        path = window.alert_sound_path()
        self.assertTrue(path.is_file())
        window.reset_alert_sound()
        self.assertEqual(window.store.data["alert_sound"], "")
        self.assertFalse(path.exists())
        bad = source.with_name("bad.wav")
        bad.write_bytes(b"ID3" + b"\0" * 60)
        with patch("bsm.ui.filedialog.askopenfilename", return_value=str(bad)):
            window.choose_alert_sound()
        self.assertEqual(window.store.data["alert_sound"], "")
        self.assertIn("WAV", window.status.get())

    def test_manual_minimap_picker(self):
        window = self.win
        window.start_manual_minimap()
        self.assertTrue(window.worker.minimap_shot.is_set())
        frame = np.zeros((720, 1280, 3), np.uint8)
        window.minimap_shot_waiting = False
        window.show_minimap_picker("1280x720", frame)
        card = window.minimap_picker
        view, state = card.picker_view, card.picker_state
        scale = float(view.cget("width")) / 1280
        self.dispatch(view, "<ButtonPress-1>", x=round(40 * scale), y=round(30 * scale))
        self.dispatch(view, "<B1-Motion>", x=round(160 * scale), y=round(150 * scale))
        x, y, r = state["circle"]
        self.assertAlmostEqual(r, 60, delta=2)
        self.dispatch(view, "<Right>")
        self.assertAlmostEqual(state["circle"][0], x + 1, delta=.01)
        window.close_minimap_picker = window.close_minimap_picker  # 保持真实关闭逻辑
        footer_buttons = [w for w in card.winfo_children()[-1].winfo_children() if hasattr(w, "label")]
        use = next(w for w in footer_buttons if w.label == "使用这个位置")
        self.assertTrue(use.enabled)
        use.command()
        size, circle = window.worker.manual_minimap.get_nowait()
        self.assertEqual(size, "1280x720")
        self.assertAlmostEqual(circle[2], r, delta=.1)
        self.assertIsNone(window.minimap_picker)
        self.assertFalse(window.minimap_shot_waiting)
        window.show_minimap_picker("cloud:1600x900", np.zeros((900, 1600, 3), np.uint8))
        self.assertIsNotNone(window.minimap_picker)
        window.close_minimap_picker()


    def test_tour_steps_skip_and_reopen(self):
        window = self.win
        window.store.data["onboarding_done"] = False
        window.store.data["dismissed_announcement_version"] = ""
        window.start_tour()
        steps = window.tour_steps()
        self.assertGreaterEqual(len(steps), 10)
        for title, text, target, tab in steps:
            self.assertTrue(title and text)
            self.assertTrue(tab is None or tab in window.tab_frames)
        for _ in range(len(steps) - 1):
            window.tour_move(1)
            self.assertIsNotNone(window.tour_card)
        self.assertEqual(window.tour_next.label, "完成")
        window.tour_move(-1)
        self.assertEqual(window.tour_index, len(steps) - 2)
        window.skip_tour()
        self.assertIsNone(window.tour_card)
        self.assertTrue(window.store.data["onboarding_done"])
        self.assertIsNotNone(window.announcement_card)  # 第一次跳过后接着弹公告
        self.assertIn("跳过", window.status.get())
        window.start_tour()
        self.assertIsNone(window.announcement_card)
        for _ in steps:
            window.tour_move(1)
        self.assertIsNone(window.tour_card)
        self.assertIn("完成", window.status.get())

    def test_first_run_schedules_tour_instead_of_announcement(self):
        window = self.win
        window.store.data["onboarding_done"] = False
        with patch.object(window.root, "after") as after:
            window.show_startup_announcement()
        after.assert_called_once_with(800, window.start_tour)


if __name__ == "__main__":
    unittest.main()
