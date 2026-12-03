from datetime import datetime
from http.cookiejar import CookieJar
from io import BytesIO
import json
import math
from pathlib import Path
import queue
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

import cv2
import numpy as np
from PIL import Image

import app
from bsm.lan import LanServer
from bsm.locator import CENTER, FRAME_SIZE, Fix, RADIUS
from bsm.mapdata import ROOT
from bsm.minimap_kibo import (
    MinimapKiboHit,
    MinimapKiboTracker,
    RIM_ESTIMATE_METERS,
    SpecialKiboDetector,
)
from bsm.render import METERS_PER_PIXEL, special_kibo_pin
from bsm.store import BEIJING, UserStore, sanitize, sweep_defaults
from bsm.sweep import SweepTracker, sweep_day_key
import bsm.ui as ui


def _paste_special_icon(canvas_bgr, cx, cy, height_px):
    icon_path = ROOT / "assets" / "special_kibo.png"
    rgba = np.array(Image.open(icon_path).convert("RGBA"))
    ys, xs = np.where(rgba[:, :, 3] > 20)
    tight = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cut_bgr = cv2.cvtColor(tight[:, :, :3], cv2.COLOR_RGB2BGR)
    cut_a = tight[:, :, 3]
    th, tw = cut_bgr.shape[:2]
    w_ic = max(8, round(height_px * tw / th))
    ic_bgr = cv2.resize(cut_bgr, (w_ic, height_px), interpolation=cv2.INTER_AREA)
    ic_a = cv2.resize(cut_a, (w_ic, height_px), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x1 = int(round(cx - w_ic / 2.0))
    y1 = int(round(cy - height_px * 0.55))
    x2, y2 = x1 + w_ic, y1 + height_px
    roi = canvas_bgr[y1:y2, x1:x2].astype(np.float32)
    canvas_bgr[y1:y2, x1:x2] = (ic_bgr * ic_a[:, :, None] + roi * (1.0 - ic_a[:, :, None])).astype(np.uint8)


def _blank_minimap():
    frame = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), (48, 86, 44), dtype=np.uint8)
    cv2.circle(frame, CENTER, RADIUS, (220, 226, 232), 2, cv2.LINE_AA)
    return frame


class IconAssetsAndRenderTests(unittest.TestCase):
    def test_cutout_special_kibo_asset(self):
        special_path = ROOT / "assets" / "special_kibo.png"
        self.assertTrue(special_path.is_file())
        with Image.open(special_path) as im:
            self.assertEqual(im.mode, "RGBA")
            self.assertEqual(im.size, (256, 256))
            arr = np.array(im)
            self.assertEqual(int(arr[0, 0, 3]), 0)
            self.assertEqual(int(arr[0, -1, 3]), 0)
            self.assertEqual(int(arr[-1, 0, 3]), 0)
            self.assertEqual(int(arr[-1, -1, 3]), 0)
            self.assertGreater(int(arr[128, 128, 3]), 240)

    def test_special_kibo_pin_renders_and_falls_back(self):
        special_kibo_pin.cache_clear()
        pin26 = special_kibo_pin(26)
        pin35 = special_kibo_pin(35)
        self.assertEqual(pin26.size, (26, 26))
        self.assertEqual(pin35.size, (35, 35))
        self.assertEqual(pin26.mode, "RGBA")
        self.assertGreater(pin26.getchannel("A").getextrema()[1], 240)

        special_kibo_pin.cache_clear()
        with patch("bsm.render.special_kibo_icon_path", return_value=None):
            fallback = special_kibo_pin(28)
        self.assertEqual(fallback.size, (28, 28))
        self.assertGreater(fallback.getchannel("A").getextrema()[1], 240)
        special_kibo_pin.cache_clear()


class MinimapKiboDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = SpecialKiboDetector()

    def test_detects_single_and_four_simultaneous_icons_including_rim(self):
        frame = _blank_minimap()
        targets = [
            (CENTER[0] + 35, CENTER[1] - 25, 34, False),
            (CENTER[0] - 120, CENTER[1] + 4, 32, True),
            (CENTER[0] + 84, CENTER[1] + 82, 26, True),
            (CENTER[0] + 55, CENTER[1] + 48, 30, False),
        ]
        for cx, cy, h, _ in targets:
            _paste_special_icon(frame, cx, cy, h)

        hits = self.detector.detect(frame)
        self.assertEqual(len(hits), 4)
        for cx, cy, _, expected_rim in targets:
            matched = [h for h in hits if math.hypot(h.mx - cx, h.my - cy) <= 5.0]
            self.assertEqual(len(matched), 1, f"missing target at ({cx},{cy}), got {hits}")
            self.assertEqual(matched[0].on_rim, expected_rim)

    def test_detects_closely_adjacent_touching_icons(self):
        frame = _blank_minimap()
        _paste_special_icon(frame, CENTER[0] + 40, CENTER[1] - 20, 30)
        _paste_special_icon(frame, CENTER[0] + 64, CENTER[1] - 20, 30)
        hits = self.detector.detect(frame)
        self.assertEqual(len(hits), 2)

    def test_rejects_negative_backgrounds_water_and_partial_colors(self):
        self.assertEqual(self.detector.detect(_blank_minimap()), [])
        water = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), (170, 95, 20), dtype=np.uint8)
        self.assertEqual(self.detector.detect(water), [])
        purple_only = _blank_minimap()
        cv2.circle(purple_only, (CENTER[0] + 40, CENTER[1]), 14, (240, 140, 190), -1)
        self.assertEqual(self.detector.detect(purple_only), [])


class MinimapKiboTrackerTests(unittest.TestCase):
    @staticmethod
    def _hit(dx, dy, score=0.85):
        r = math.hypot(dx, dy)
        return MinimapKiboHit(
            mx=CENTER[0] + dx,
            my=CENTER[1] + dy,
            dx=float(dx),
            dy=float(dy),
            radius=r,
            angle=math.atan2(dy, dx),
            score=score,
            on_rim=r >= 98.0,
        )

    def test_rim_first_appearance_estimates_100m_and_refines_when_entering_interior(self):
        tracker = MinimapKiboTracker(confirm_hits=2)
        mpp = METERS_PER_PIXEL["xysg"]
        spots = []

        fix1 = Fix("xysg", 4000.0, 4000.0, 1.74, 0.85)
        self.assertEqual(tracker.update(fix1, [self._hit(118, 0)], now=1.0, existing_spots=spots), [])

        fix2 = Fix("xysg", 4000.0, 4000.0 - 15.0 / mpp, 1.74, 0.85)
        acts = tracker.update(fix2, [self._hit(118, 8)], now=1.25, existing_spots=spots)
        self.assertEqual(len(acts), 1)
        kind, tid, reg, sx, sy, est = acts[0]
        self.assertEqual((kind, reg, est), ("add", "xysg", True))
        self.assertAlmostEqual((sx - 4000.0) * mpp, RIM_ESTIMATE_METERS, delta=0.5)
        self.assertAlmostEqual((sy - 4000.0) * mpp, 0.0, delta=0.5)

        spot = {"id": "s1", "time": "12:00:00", "region": reg, "x": sx, "y": sy, "estimated": est}
        spots.append(spot)
        tracker.bind_spot(tid, "s1", est)

        fix3 = Fix("xysg", 4050.0, 4000.0, 1.74, 0.85)
        self.assertEqual(tracker.update(fix3, [self._hit(118, 0)], now=1.5, existing_spots=spots), [])

        fix4 = Fix("xysg", 4220.0, 4000.0, 1.74, 0.85)
        self.assertEqual(tracker.update(fix4, [self._hit(96, 0)], now=1.75, existing_spots=spots), [])
        fix5 = Fix("xysg", 4265.0, 4000.0, 1.74, 0.85)
        acts5 = tracker.update(fix5, [self._hit(72, 0)], now=2.0, existing_spots=spots)
        self.assertEqual(len(acts5), 1)
        self.assertEqual(acts5[0][0], "refine")
        self.assertEqual(acts5[0][2], "s1")
        self.assertFalse(acts5[0][5])
        self.assertAlmostEqual(acts5[0][3], 4265.0 + 72 * 1.74, delta=0.2)

    def test_multiple_simultaneous_special_kibo_never_collapse(self):
        tracker = MinimapKiboTracker(confirm_hits=2)
        fix = Fix("xysg", 4000.0, 4000.0, 1.74, 0.85)
        spots = []

        h1 = self._hit(118 * math.cos(0.0), 118 * math.sin(0.0))
        h2 = self._hit(118 * math.cos(0.49), 118 * math.sin(0.49))
        self.assertEqual(tracker.update(fix, [h1, h2], now=1.0, existing_spots=spots), [])
        acts = tracker.update(fix, [h1, h2], now=1.25, existing_spots=spots)
        self.assertEqual(len(acts), 2)
        for idx, act in enumerate(acts, 1):
            _, tid, reg, sx, sy, est = act
            sid = f"s{idx}"
            spots.append({"id": sid, "time": "12:00:00", "region": reg, "x": sx, "y": sy, "estimated": est})
            tracker.bind_spot(tid, sid, est)

        h3 = self._hit(40, 15)
        self.assertEqual(tracker.update(fix, [h1, h2, h3], now=1.5, existing_spots=spots), [])
        acts3 = tracker.update(fix, [h1, h2, h3], now=1.75, existing_spots=spots)
        self.assertEqual(len(acts3), 1)
        self.assertEqual(acts3[0][0], "add")
        self.assertFalse(acts3[0][5])

    def test_reappearance_deduplicates_and_manual_removal_suppresses_readd(self):
        tracker = MinimapKiboTracker(confirm_hits=2)
        fix = Fix("xysg", 4000.0, 4000.0, 1.74, 0.85)
        mpp = METERS_PER_PIXEL["xysg"]
        existing = [{
            "id": "old1",
            "time": "12:00:00",
            "region": "xysg",
            "x": round(4000.0 + 95.0 / mpp, 1),
            "y": 4000.0,
            "estimated": True,
        }]
        h = self._hit(118, 4)
        self.assertEqual(tracker.update(fix, [h], now=10.0, existing_spots=existing), [])
        self.assertEqual(tracker.update(fix, [h], now=10.25, existing_spots=existing), [])

        existing.clear()
        tracker.mark_spot_removed("old1")
        self.assertEqual(tracker.update(fix, [h], now=10.5, existing_spots=existing), [])
        self.assertEqual(tracker.update(fix, [h], now=10.75, existing_spots=existing), [])

    def test_roaming_kibo_and_fast_mount_blink_never_duplicate_single_marker(self):
        tracker = MinimapKiboTracker(confirm_hits=2)
        spots = []

        fix1 = Fix("xysg", 5700.0, 5328.0, 1.74, 0.9)
        h1 = self._hit((5754.9 - fix1.x) / 1.74, (5226.0 - fix1.y) / 1.74)
        self.assertEqual(tracker.update(fix1, [h1], now=1.0, existing_spots=spots), [])
        acts1 = tracker.update(fix1, [h1], now=1.25, existing_spots=spots)
        self.assertEqual(len(acts1), 1)
        _, tid1, reg, sx1, sy1, est1 = acts1[0]
        self.assertFalse(est1)
        spots.append({"id": "s1", "time": "14:55:58", "region": reg, "x": sx1, "y": sy1, "estimated": est1})
        tracker.bind_spot(tid1, "s1", est1)

        tracker.pause()

        fix2 = Fix("xysg", 5758.0, 5052.0, 1.74, 0.9)
        h2 = self._hit((5744.7 - fix2.x) / 1.74, (5114.8 - fix2.y) / 1.74)
        self.assertEqual(tracker.update(fix2, [h2], now=20.0, existing_spots=spots), [])
        acts2 = tracker.update(fix2, [h2], now=20.25, existing_spots=spots)
        self.assertEqual(len(acts2), 1)
        self.assertEqual(acts2[0][0], "refine")
        self.assertEqual(acts2[0][2], "s1")
        self.assertAlmostEqual(acts2[0][3], 5744.7, delta=0.2)
        self.assertAlmostEqual(acts2[0][4], 5114.8, delta=0.2)
        spots[0]["x"], spots[0]["y"] = acts2[0][3], acts2[0][4]
        self.assertEqual(len(spots), 1)

        fix3 = Fix("xysg", 5665.0, 5020.0, 1.74, 0.9)
        h3 = self._hit((5744.7 - fix3.x) / 1.74, (5114.8 - fix3.y) / 1.74)
        acts3 = tracker.update(fix3, [h3], now=21.75, existing_spots=spots)
        acts4 = tracker.update(fix3, [h3], now=22.0, existing_spots=spots)
        self.assertEqual([a for a in (*acts3, *acts4) if a[0] == "add"], [])
        self.assertEqual(len(spots), 1)

    def test_caught_spot_allows_subsequent_nearby_new_spawn_beyond_exact_radius(self):
        tracker = MinimapKiboTracker(confirm_hits=2)
        fix1 = Fix("xysg", 5750.0, 5120.0, 1.74, 0.9)
        h1 = self._hit(0.0, 0.0)
        tracker.update(fix1, [h1], now=1.0, existing_spots=[])
        acts1 = tracker.update(fix1, [h1], now=1.25, existing_spots=[])
        spots = [{"id": "s1", "time": "14:56:17", "region": "xysg",
                  "x": acts1[0][3], "y": acts1[0][4], "estimated": False}]
        tracker.bind_spot(acts1[0][1], "s1", False)
        tracker.mark_caught("xysg", 5748.0, 5036.0, existing_spots=spots)

        fix2 = Fix("xysg", 5750.0, 4980.0, 1.74, 0.9)
        h2 = self._hit(0.0, 12.0)
        tracker.update(fix2, [h2], now=15.0, existing_spots=spots)
        acts2 = tracker.update(fix2, [h2], now=15.25, existing_spots=spots)
        self.assertEqual(len(acts2), 1)
        self.assertEqual(acts2[0][0], "add")


class PersistenceWorkerLanAndUITests(unittest.TestCase):
    def test_store_and_sweep_persist_and_reset_special_spots(self):
        self.assertEqual(sanitize({})["sweep"], sweep_defaults())
        self.assertEqual(sweep_defaults()["special_spots"], [])
        cleaned = sanitize({
            "sweep": {
                "day": "2026-12-03",
                "special_spots": [
                    {"id": "bad"},
                    {"id": "sp1", "time": "13:10:00", "region": "xysg", "x": -10, "y": 99999, "estimated": True},
                ],
            }
        })["sweep"]["special_spots"]
        self.assertEqual(cleaned, [{
            "id": "sp1", "time": "13:10:00", "region": "xysg", "x": 0.0, "y": 8192.0, "estimated": True,
        }])

        day1 = datetime(2026, 12, 3, 3, 55, 0, tzinfo=BEIJING)
        day2 = datetime(2026, 12, 3, 4, 5, 0, tzinfo=BEIJING)
        st = SweepTracker(day=sweep_day_key(day1))
        sp = st.add_special_spot("xysg", 1234.5, 2345.6, estimated=True, now=day1)
        self.assertTrue(st.update_special_spot(sp["id"], x=1250.0, y=2360.0, estimated=False))
        self.assertEqual(st.special_spots[0]["x"], 1250.0)
        self.assertFalse(st.special_spots[0]["estimated"])
        reloaded = SweepTracker.from_data(st.to_data(), now=day1)
        self.assertEqual(len(reloaded.special_spots), 1)
        self.assertTrue(reloaded.ensure_fresh_day(now=day2))
        self.assertEqual(reloaded.special_spots, [])

    def test_worker_runs_minimap_kibo_detection_without_sweep_enabled(self):
        worker = app.LiveWorker(15, "xysg")
        self.assertFalse(worker.sweep_active.is_set())
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, True]

        capture = Mock()
        frame = np.full((64, 64, 3), 100, dtype=np.uint8)
        capture.grab.side_effect = [(frame, None), (frame, None)]
        capture.window_snapshot = (101, (0, 0, 1280, 720), (20, 10, 160, 160))
        capture.client_key = (101, 1280, 720)
        capture.circle = None
        capture.circle_source = "default"
        capture.is_foreground = True
        capture.last_good = 1.0
        capture.window_dpi.return_value = 96

        tracker = Mock()
        tracker.visible = True
        tracker.matchable = True
        tracker.provisional = False
        tracker.candidate = None
        tracker.temporal = None
        tracker.region = "xysg"
        fix = Fix("xysg", 4000.0, 4000.0, 1.74, 0.9)
        tracker.step.side_effect = [(fix, "已定位", "tracking"), (None, "搜索中", None)]

        sample_hit = MinimapKiboHit(260.0, 145.0, 107.0, 0.0, 107.0, 0.0, 0.82, True)
        matcher = Mock(levels={"xysg": object()})
        with (patch.object(app, "Tracker", return_value=tracker),
              patch.object(app, "detect_minimap_special_kibo", return_value=[sample_hit]) as det_mock,
              patch.object(app, "estimate_heading", return_value=0.0),
              patch.object(app, "perf_counter", side_effect=[1.0, 1.01, 1.02, 1.5, 1.51, 1.52])):
            worker.track(capture, matcher, Mock())

        det_mock.assert_called_once_with(frame)
        events = list(worker.drain())
        names = [e[0] for e in events]
        self.assertIn("minimap_kibo", names)
        self.assertIn("minimap_kibo_clear", names)

    def test_lan_serves_special_kibo_icon_and_spots(self):
        with TemporaryDirectory() as directory:
            server = LanServer(lambda: {}, Path(directory) / "lan.json")
            server.publish_state(dict(region="xysg", fix=True, x=100, y=100, trail=[]))
            server.publish_sweep("xysg", {
                "enabled": False,
                "visible": False,
                "special_spots": [{"id": "sp1", "time": "13:15:00", "region": "xysg",
                                   "x": 1500.0, "y": 1600.0, "estimated": True}],
            })
            server.start(port=0, host="127.0.0.1")
            self.addCleanup(server.stop)
            base = f"http://127.0.0.1:{server.port}"
            opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
            with opener.open(Request(base + "/?k=" + server.token), timeout=3) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("drawSpecialSpots", html)
            self.assertIn("/icons/special-kibo.png", html)
            with opener.open(Request(base + "/api/sweep?region=xysg"), timeout=3) as resp:
                data = json.load(resp)
            self.assertEqual(len(data["special_spots"]), 1)
            self.assertEqual(data["special_spots"][0]["id"], "sp1")
            with opener.open(Request(base + "/icons/special-kibo.png"), timeout=3) as resp:
                png_bytes = resp.read()
            im = Image.open(BytesIO(png_bytes))
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.size, (52, 52))

    def test_ui_renders_interactive_special_spots(self):
        import tkinter as tk

        class Worker:
            def __init__(self):
                self.events, self.stop = queue.SimpleQueue(), Event()
                self.selection = queue.SimpleQueue()
                self.sweep_active = Event()
                self.auto_done_options = False, None

            def drain(self):
                while True:
                    try:
                        yield self.events.get_nowait()
                    except queue.Empty:
                        return

        with TemporaryDirectory() as directory:
            root = tk.Tk()
            root.withdraw()
            try:
                user_path = Path(directory) / "user.json"
                worker = Worker()
                with (patch.object(ui, "UserStore", lambda: UserStore(user_path)),
                      patch.object(ui.MapWindow, "poll", lambda self: None)):
                    real_poll = ui.MapWindow.poll
                    w = ui.MapWindow(
                        root, {"region": "xysg", "zoom": 0.1, "geometry": "1000x700+0+0", "hz": 5},
                        worker, lambda *a, **k: None, Mock(events=queue.SimpleQueue()),
                        Mock(events=queue.SimpleQueue()),
                    )
                w.canvas.winfo_width = lambda: 600
                w.canvas.winfo_height = lambda: 500
                root.update_idletasks()

                w.sweep.set_enabled(False)
                w.sweep.set_visible(False)
                fix = Fix("xysg", 4000.0, 4000.0, 1.74, 0.9)
                hit_rim = MinimapKiboHit(CENTER[0] + 115.0, float(CENTER[1]), 115.0, 0.0, 115.0, 0.0, 0.85, True)
                worker.events.put(("minimap_kibo", (0, fix, (hit_rim,), 1.0)))
                worker.events.put(("minimap_kibo", (0, fix, (hit_rim,), 1.25)))
                with patch.object(root, "after", return_value=None):
                    ui.MapWindow.poll(w)
                w.draw()

                self.assertEqual(len(w.sweep.special_spots), 1)
                self.assertEqual(len(w.special_spot_items), 1)
                spot_item = next(iter(w.special_spot_items))
                sx, sy = w.canvas.coords(spot_item)
                w.hover(SimpleNamespace(x=sx, y=sy))
                self.assertEqual(w.canvas.itemcget(w.tooltip, "state"), "normal")
                self.assertIn("特殊奇波", w.canvas.itemcget(w.tooltip, "text"))
                self.assertIn("100m", w.canvas.itemcget(w.tooltip, "text"))

                w.right_click(SimpleNamespace(x=sx, y=sy))
                w.draw()
                self.assertEqual(w.sweep.special_spots, [])
                self.assertEqual(w.special_spot_items, {})
                worker.stop.set()
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
