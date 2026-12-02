from datetime import datetime, timedelta, timezone
from http.cookiejar import CookieJar
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from bsm.lan import LanServer
from bsm.poi import POIIndex, Point
from bsm.render import METERS_PER_PIXEL, viewport_image
from bsm.store import BEIJING, UserStore, sanitize, sweep_defaults
from bsm.sweep import (
    SCAN_INTERVAL_SECONDS,
    SWEEP_FOOT_RADIUS_METERS,
    SWEEP_RADIUS_METERS,
    SweepTracker,
    delete_catch_image,
    radius_px,
    save_catch_image,
    sweep_day_key,
)
import bsm.ui as ui


class SweepDayTests(unittest.TestCase):
    def test_day_key_rolls_over_at_four_am_beijing_time(self):
        before = datetime(2026, 12, 2, 3, 59, 59, tzinfo=BEIJING)
        at_four = datetime(2026, 12, 2, 4, 0, 0, tzinfo=BEIJING)
        self.assertEqual(sweep_day_key(before), "2026-12-01")
        self.assertEqual(sweep_day_key(at_four), "2026-12-02")

        utc_before = datetime(2026, 12, 1, 19, 59, 59, tzinfo=timezone.utc)
        utc_at_four = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(sweep_day_key(utc_before), "2026-12-01")
        self.assertEqual(sweep_day_key(utc_at_four), "2026-12-02")

    def test_ensure_fresh_day_and_from_data_clear_previous_day(self):
        day1 = datetime(2026, 12, 2, 3, 50, 0, tzinfo=BEIJING)
        day2 = datetime(2026, 12, 2, 4, 5, 0, tzinfo=BEIJING)
        tracker = SweepTracker(enabled=True, visible=False, day=sweep_day_key(day1))
        self.assertTrue(tracker.record("xysg", 1000, 1000, now=day1, mono=10.0))
        tracker.add_catch("xysg", 1000, 1000, name="异色小夜蝠", prefix="异色", shiny=True, now=day1)
        self.assertTrue(tracker.is_covered("xysg", 1000, 1000))
        self.assertEqual(len(tracker.catches), 1)

        self.assertFalse(tracker.ensure_fresh_day(now=day1 + timedelta(minutes=5)))
        self.assertTrue(tracker.ensure_fresh_day(now=day2))
        self.assertEqual(tracker.day, "2026-12-02")
        self.assertEqual(tracker.strokes, {})
        self.assertEqual(tracker.catches, [])
        self.assertFalse(tracker.is_covered("xysg", 1000, 1000))
        self.assertTrue(tracker.enabled)
        self.assertFalse(tracker.visible)

        reloaded = SweepTracker.from_data({
            "enabled": True, "visible": True, "auto_switch": True,
            "switch_interval": 3.5, "day": "2026-12-01",
            "strokes": {"xysg": [[[1000, 1000]]]},
            "catches": [{"id": "c1", "time": "03:50:00", "region": "xysg", "x": 1000, "y": 1000,
                         "name": "星彩", "prefix": "星彩", "shiny": False, "source": "auto"}],
        }, now=day2)
        self.assertEqual(reloaded.day, "2026-12-02")
        self.assertEqual(reloaded.strokes, {})
        self.assertEqual(reloaded.catches, [])
        self.assertTrue(reloaded.enabled)
        self.assertTrue(reloaded.auto_switch)
        self.assertEqual(reloaded.switch_interval, 3.5)


class SweepRecordingTests(unittest.TestCase):
    def test_radius_pixels_match_hundred_meters(self):
        for region in ("xysg", "fls", "xll"):
            self.assertAlmostEqual(radius_px(region), SWEEP_RADIUS_METERS / METERS_PER_PIXEL[region])

    def test_scan_mode_cooldown_and_manual_trigger(self):
        now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=BEIJING)
        tracker = SweepTracker(enabled=True, day=sweep_day_key(now))
        px_per_m = 1.0 / METERS_PER_PIXEL["xysg"]

        # First fix stamps a circle immediately.
        self.assertTrue(tracker.record("xysg", 1000, 1000, now=now, mono=10.0))
        self.assertAlmostEqual(tracker.scan_remaining(12.0), SCAN_INTERVAL_SECONDS - 2.0)

        # Walking 250m within 15s without切人 does NOT stamp intermediate coverage.
        mid_x = 1000 + 250 * px_per_m
        self.assertFalse(tracker.record("xysg", mid_x, 1000, now=now, mono=15.0))
        self.assertFalse(tracker.is_covered("xysg", mid_x, 1000))

        # Brief fix loss does not reset 15s scan cooldown.
        tracker.break_stroke()
        self.assertFalse(tracker.record("xysg", mid_x, 1000, now=now, mono=15.5))

        # Triggering 1/2/3 stamps immediately and resets cooldown.
        far_x = 1000 + 500 * px_per_m
        self.assertTrue(tracker.record("xysg", far_x, 1000, now=now, mono=16.0, scan_triggered=True))
        self.assertTrue(tracker.is_covered("xysg", far_x, 1000))
        self.assertFalse(tracker.is_covered("xysg", mid_x, 1000))

        # Triggering again within 2m resets cooldown without adding a duplicate point.
        self.assertFalse(tracker.record("xysg", far_x + px_per_m, 1000, now=now, mono=18.0, scan_triggered=True))
        self.assertEqual(len(tracker.strokes["xysg"]), 2)
        self.assertAlmostEqual(tracker.scan_remaining(20.0), SCAN_INTERVAL_SECONDS - 2.0)

        # Switching region stamps immediately without waiting for remaining cooldown.
        self.assertTrue(tracker.record("fls", 1200, 1200, now=now, mono=20.0))
        self.assertTrue(tracker.is_covered("fls", 1200, 1200))

        # Waiting >= 15s stamps automatically on next fix.
        after_x = 1000 + 750 * px_per_m
        self.assertTrue(tracker.record("fls", after_x, 1200, now=now, mono=36.0))
        self.assertTrue(tracker.is_covered("fls", after_x, 1200))

    def test_unmounted_35m_and_mounted_100m_upgrade(self):
        now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=BEIJING)
        tracker = SweepTracker(enabled=True, day=sweep_day_key(now))
        px_per_m = 1.0 / METERS_PER_PIXEL["xysg"]

        # Unmounted records 35m radius: covers 25m away, does NOT cover 60m away.
        self.assertTrue(tracker.record("xysg", 2000, 2000, now=now, mono=10.0, radius_m=SWEEP_FOOT_RADIUS_METERS))
        self.assertEqual(tracker.strokes["xysg"][-1], [[2000.0, 2000.0, 35.0]])
        self.assertTrue(tracker.is_covered("xysg", 2000 + 25 * px_per_m, 2000))
        self.assertFalse(tracker.is_covered("xysg", 2000 + 60 * px_per_m, 2000))

        # Mounting up at the same position (< 2m) upgrades to 100m without being skipped by dedup.
        self.assertTrue(tracker.record("xysg", 2000, 2000, now=now, mono=12.0,
                                       scan_triggered=True, radius_m=SWEEP_RADIUS_METERS))
        self.assertTrue(tracker.is_covered("xysg", 2000 + 60 * px_per_m, 2000))

    def test_catches_add_upgrade_undo_and_summary(self):
        now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=BEIJING)
        tracker = SweepTracker(enabled=True, day=sweep_day_key(now))
        c1 = tracker.add_catch("xysg", 1000, 1000, name="异色小夜蝠", prefix="异色", shiny=False, now=now)
        self.assertTrue(tracker.update_catch(c1["id"], shiny=True))
        tracker.add_catch("fls", 2000, 2000, name="星彩咕噜球", prefix="星彩", shiny=False, now=now)
        self.assertEqual(tracker.catch_summary(), {"total": 2, "shiny": 1, "star": 1, "variant": 1})
        tracker.undo_catch()
        self.assertEqual(tracker.catch_summary(), {"total": 1, "shiny": 1, "star": 0, "variant": 1})

    def test_stats_counts_and_uncovered_sorting(self):
        now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=BEIJING)
        tracker = SweepTracker(enabled=True, day=sweep_day_key(now))
        tracker.record("xysg", 1000, 1000, now=now)
        points = [
            Point("k1", "奇波1", "可捕捉奇波", 1050, 1000),
            Point("k2", "候选1", "奇波候选出生位置", 4000, 4000),
            Point("b1", "首领1", "地区首领", 1000, 1080),
            Point("b2", "首领2", "地区首领", 5000, 5000),
            Point("e1", "蛋1", "奇波蛋", 1020, 1020),
            Point("e2", "蛋候选1", "奇波蛋刷新候选", 6000, 6000),
            Point("c1", "宝箱1", "宝箱", 2000, 2000),
        ]
        st = tracker.stats("xysg", points)
        self.assertEqual(st["kibo"], (1, 2))
        self.assertEqual(st["boss"], (1, 2))
        self.assertEqual(st["egg"], (1, 2))
        # Without origin, bosses appear before kibo.
        self.assertEqual([p.id for p in st["uncovered"]], ["b2", "k2"])

        st_origin = tracker.stats("xysg", points, origin=(3900, 3900))
        self.assertEqual([p.id for p in st_origin["uncovered"]], ["k2", "b2"])


class SweepPersistenceAndRenderTests(unittest.TestCase):
    def test_store_sanitizes_and_excludes_from_export(self):
        self.assertEqual(sanitize({})["sweep"], sweep_defaults())
        sanitized_catches = sanitize({
            "sweep": {
                "catches": [{"id": "c1", "time": "03:50:00", "region": "xysg", "x": 1000, "y": 1000,
                             "name": "星彩", "prefix": "星彩", "shiny": False, "source": "auto",
                             "image": "data/catches/2026-12-02/120000_xysg_星彩_c1.jpg"},
                            {"id": "c2", "time": "03:51:00", "region": "xysg", "x": 1000, "y": 1000,
                             "name": "异色", "prefix": "异色", "shiny": False, "source": "auto",
                             "image": "../../evil.jpg"}],
            }
        })["sweep"]["catches"]
        self.assertEqual(len(sanitized_catches), 2)
        self.assertEqual(sanitized_catches[0]["image"], "data/catches/2026-12-02/120000_xysg_星彩_c1.jpg")
        self.assertEqual(sanitized_catches[1]["image"], "")

        # Catch screenshot save / overwrite / delete on Chinese path
        with TemporaryDirectory() as directory:
            root_dir = Path(directory)
            frame = np.full((120, 200, 3), (80, 140, 200), dtype=np.uint8)
            rel1 = save_catch_image(frame, "2026-12-02", "abc123", "xysg", "星彩蒜绒", root=root_dir)
            self.assertTrue(rel1.startswith("data/catches/2026-12-02/"))
            self.assertTrue((root_dir / rel1).is_file())
            rel2 = save_catch_image(frame, "2026-12-02", "abc123", "xysg", "星彩蒜绒",
                                    root=root_dir, existing_rel=rel1)
            self.assertEqual(rel1, rel2)
            self.assertFalse(delete_catch_image("../outside.jpg", root=root_dir))
            self.assertTrue(delete_catch_image(rel1, root=root_dir))
            self.assertFalse((root_dir / rel1).exists())

        cleaned = sanitize({
            "sweep": {
                "enabled": True,
                "visible": "bad",
                "auto_sprint": True,
                "day": "2026-12-02",
                "strokes": {
                    "xysg": [[[100, 200, 35], ["bad", 1], [-50, 99999, 100]], []],
                    123: [[[1, 2]]],
                },
            }
        })["sweep"]
        self.assertTrue(cleaned["enabled"])
        self.assertTrue(cleaned["visible"])
        self.assertTrue(cleaned["auto_sprint"])
        self.assertEqual(cleaned["day"], "2026-12-02")
        self.assertEqual(cleaned["strokes"], {"xysg": [[[100.0, 200.0, 35.0], [0.0, 8192.0]]]})

        with TemporaryDirectory() as directory:
            path = Path(directory) / "user.json"
            store = UserStore(path)
            store.data["sweep"] = cleaned
            store.set_done("xysg", "p1", True)
            store.save()
            self.assertEqual(UserStore(path).data["sweep"], cleaned)

            exported = Path(directory) / "export.json"
            store.export_to(exported)
            payload = json.loads(exported.read_text(encoding="utf-8"))
            self.assertNotIn("sweep", payload)

    def test_viewport_image_composites_sweep_mask_and_uncovered_dots(self):
        now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=BEIJING)
        tracker = SweepTracker(enabled=True, day=sweep_day_key(now))
        tracker.record("fls", 200, 200, now=now)
        mask = tracker.mask("fls")
        data = SimpleNamespace(
            display={8: np.full((1024, 1024, 3), 40, dtype=np.uint8)},
        )
        uncovered = (Point("b2", "首领2", "地区首领", 500, 500),
                     Point("k2", "奇波2", "可捕捉奇波", 600, 600))
        for theme in ("dark", "light"):
            image, x, y = viewport_image(data, (400, 400), 0.1, 160, 160,
                                         sweep_mask=mask, theme_name=theme, uncovered=uncovered)
            self.assertEqual(image.mode, "RGB")
            arr = np.asarray(image)
            self.assertFalse(np.all(arr == 40))


class SweepLanTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.server = LanServer(lambda: {}, root / "lan.json")
        self.server.publish_state(dict(region="xysg", fix=True, x=100, y=100, trail=[]))
        self.server.publish_pois("xysg", (), {}, set(), False)
        self.server.start(port=0, host="127.0.0.1")
        self.addCleanup(self.server.stop)
        self.base = f"http://127.0.0.1:{self.server.port}"
        self.opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
        with self.opener.open(Request(self.base + "/?k=" + self.server.token), timeout=3) as resp:
            resp.read()

    def test_api_sweep_get_post_and_sse(self):
        with self.opener.open(Request(self.base + "/api/sweep?region=xysg"), timeout=3) as resp:
            initial = json.load(resp)
        self.assertFalse(initial["enabled"])
        self.assertEqual(initial["version"], 0)

        headers = {"Content-Type": "application/json"}
        with self.opener.open(Request(
            self.base + "/api/sweep",
            data=b'{"region":"xysg","action":"toggle"}',
            headers=headers,
        ), timeout=3) as resp:
            self.assertEqual(resp.status, 202)
        self.assertEqual(self.server.next_sweep_action(), ("xysg", "toggle"))

        with self.assertRaises(HTTPError) as caught:
            self.opener.open(Request(
                self.base + "/api/sweep",
                data=b'{"region":"xysg","action":"bad"}',
                headers=headers,
            ), timeout=3)
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()

        with self.opener.open(Request(self.base + "/events"), timeout=3) as stream:
            # Skip initial state & pois events.
            for _ in range(6):
                stream.readline()
            self.server.publish_sweep("xysg", {
                "enabled": True, "visible": True, "radius_m": 100.0,
                "day": "2026-12-02", "strokes": [[[100, 100]]],
                "stats": {"kibo": [1, 2], "boss": [0, 1], "egg": [0, 0]},
            })
            self.assertEqual(stream.readline(), b"event: sweep\n")
            self.assertEqual(int(stream.readline()[6:]), 1)
            self.assertEqual(stream.readline(), b"\n")


class SweepUITests(unittest.TestCase):
    def test_window_sweep_controls_theme_and_lan_sync(self):
        import queue
        import tkinter as tk
        from threading import Event
        from unittest import mock

        class Worker:
            def __init__(self):
                self.events, self.selection, self.stop = queue.SimpleQueue(), queue.SimpleQueue(), Event()

            def drain(self):
                return iter(())

            def start_asset_download(self):
                return False

            def cancel_asset_download(self):
                pass

        with TemporaryDirectory() as directory:
            root = tk.Tk()
            root.withdraw()
            try:
                user_path = Path(directory) / "user.json"
                with mock.patch.object(ui, "UserStore", lambda: UserStore(user_path)):
                    window = ui.MapWindow(
                        root, {"region": "xysg", "zoom": 1, "geometry": "1000x700+0+0", "hz": 5},
                        Worker(), lambda *a, **k: None, None,
                    )
                window.pois["xysg"] = POIIndex([
                    Point("k1", "奇波1", "可捕捉奇波", 1050, 1000),
                    Point("b1", "首领1", "地区首领", 4000, 4000),
                ])
                window.fix = SimpleNamespace(region="xysg", x=1000.0, y=1000.0, score=0.95)
                window.chip.update_state("已定位", "ok")
                window.show_tab("sweep")
                window.toggle_sweep()
                self.assertTrue(window.sweep.enabled)
                self.assertIn("奇波覆盖：1 / 1", window.sweep_summary.get())
                self.assertIn("地区首领：0 / 1", window.sweep_summary.get())
                self.assertEqual([p.id for p in window.sweep_list.points], ["b1"])

                window.toggle_sweep_visibility()
                self.assertFalse(window.sweep.visible)
                window.toggle_auto_switch()
                self.assertTrue(window.sweep.auto_switch)
                self.assertIn("自动切人", window.auto_switch_btn.label)
                self.assertNotIn("自动123", window.auto_switch_btn.label)
                window.toggle_auto_sprint()
                self.assertTrue(window.sweep.auto_sprint)
                window.adjust_switch_interval(0.5)
                self.assertEqual(window.sweep.switch_interval, 3.3)
                window.manual_add_catch(prefix="异色", shiny=True)
                self.assertIn("今日特殊奇波：1 只", window.catch_summary_var.get())
                self.assertNotIn("/ 15", window.catch_summary_var.get())
                self.assertNotIn("/ 9", window.catch_summary_var.get())

                # Verify gallery window opens and closes cleanly with saved catch image
                with mock.patch.object(ui, "ROOT", Path(directory)):
                    sample = np.full((90, 160, 3), 120, dtype=np.uint8)
                    rel_img = save_catch_image(sample, window.sweep.day, "g1", "xysg", "星彩蒜绒", root=directory)
                    window.sweep.add_catch("xysg", 1050.0, 1000.0, name="星彩蒜绒", prefix="星彩",
                                           shiny=True, image=rel_img)
                    window.open_catch_gallery()
                    self.assertIsNotNone(window.catch_gallery)
                    self.assertTrue(window.catch_gallery.winfo_exists())
                    self.assertGreaterEqual(len(window._gallery_items), 1)
                    window.catch_gallery.destroy()
                    window.undo_last_catch()

                window.undo_last_catch()
                self.assertIn("今日特殊奇波：0 只", window.catch_summary_var.get())
                window.toggle_theme()

                # Cancel confirmation keeps strokes; confirm clears them
                with mock.patch.object(ui.messagebox, "askyesno", return_value=False):
                    window.confirm_clear_sweep_region()
                self.assertTrue(window.sweep.strokes.get("xysg"))
                with mock.patch.object(ui.messagebox, "askyesno", return_value=True):
                    window.confirm_clear_sweep_region()
                self.assertEqual(window.sweep.strokes, {})
                window.worker.stop.set()
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
