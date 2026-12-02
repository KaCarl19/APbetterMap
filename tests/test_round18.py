from concurrent.futures import Future
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import app
from bsm import assets, capture, hotkey, lan, locator, mapdata, poi, render, store
from bsm.ui import MapWindow
from r18_fixtures import POINT, image_bytes, poi_bytes


class Round18Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def put(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_01_malformed_strokes_and_markers(self):
        path = self.put("user.json", b'{"drawings":{"xysg":[{"id":"bad","points":null},'
                        b'{"id":"good","points":[[1,2],[3,4]]}]},"markers":{"xysg":'
                        b'[null,{"id":"m","name":"ok","x":1,"y":2}]}}')
        with self.assertLogs(level="WARNING") as logs:
            profile = store.UserStore(path)
        self.assertEqual(len(logs.records), 2)
        self.assertEqual([s["id"] for s in profile.data["drawings"]["xysg"]], ["good"])
        self.assertEqual([m["id"] for m in profile.markers("xysg")], ["m"])

    def test_02_restores_corrupt_or_missing_primary(self):
        path = self.put("user.json", b"{")
        backup = self.put("user.json.bak", b'{"done":{"xysg":["p"]}}')
        for _ in range(2):
            self.assertEqual(store.UserStore(path).done("xysg"), {"p"})
            self.assertEqual(json.loads(path.read_bytes())["done"]["xysg"], ["p"])
            self.assertEqual(backup.read_bytes(), b'{"done":{"xysg":["p"]}}')
            path.unlink()

    def test_03_corrupt_or_wrong_size_cache_rebuilds(self):
        self.put("tiles/xysg/-16_-16.png", image_bytes())
        with patch.object(mapdata, "SIZE", 512):
            cache = self.root / "cache"
            mapdata.build_maps(self.root, regions=["xysg"])
            image, mask = mapdata.cache_paths(cache, "xysg", 2)
            for target, content in ((image, b"broken"), (mask, image_bytes((1, 1)))):
                target.write_bytes(content)
                self.assertEqual(mapdata.MapData("xysg", cache).display[2].shape, (256, 256, 3))
                self.assertTrue((cache / "xysg.json").is_file())

    def test_04_worker_offers_assets_and_retries_after_error(self):
        worker = app.LiveWorker(5, None)
        summary = {"tiles": {"xysg": {"missing": 1}}, "poi": {"missing": []}}

        def load_maps():
            if not worker.map_error:
                worker.map_error = "bad cache"
                worker.map_retry.set()
                return {}
            return {"xysg": object()}

        with (patch.object(worker, "load_maps", side_effect=load_maps) as load,
              patch.object(app, "missing_assets", return_value=summary),
              patch.object(app, "Matcher"), patch.object(app, "Capture"),
              patch.object(worker, "track") as track):
            worker.run()
        self.assertEqual(load.call_count, 2)
        track.assert_called_once()
        self.assertIn(("assets_missing", summary), list(worker.drain()))

    def test_05_invalid_download_rejected_and_existing_file_repaired(self):
        path = self.put("tiles/xysg/0_0.png", b"gateway page")
        self.put("tiles/xysg/0_0.png.404", b"")
        url = "https://example.invalid/tile"
        with (patch.object(assets, "REQUEST_GAP", 0),
              patch.object(assets, "_tiles", return_value=[(path, url)]),
              patch.object(assets, "urlopen", side_effect=lambda *a, **k: BytesIO(b"<html>"))):
            self.assertEqual(assets.missing_assets(self.root)["tiles"]["xysg"]["missing"], 1)
            with self.assertRaises(OSError):
                assets.download_all(Mock(), Event(), root=self.root, regions=["xysg"], include_poi=False)
            self.assertEqual(path.read_bytes(), b"gateway page")
            with patch.object(assets, "urlopen", side_effect=lambda *a, **k: BytesIO(image_bytes())):
                self.assertEqual(assets.download_all(Mock(), Event(), root=self.root,
                                                     regions=["xysg"], include_poi=False), 1)
        self.assertEqual(path.read_bytes(), image_bytes())

    def test_05_bundle_validates_each_member(self):
        self.put("poi/icons/chest.png", b"truncated")
        archive = BytesIO()
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("maps/poi/icons/chest.png", image_bytes((81, 62)))
            bundle.writestr("maps/tiles/xysg/0_0.png", image_bytes((32, 32)))
            bundle.writestr("maps/poi/tc-100000.js", poi_bytes([POINT, None]))
        content = archive.getvalue()
        release = {"assets": [{"name": "APbetterMap-assets-1.6.2.zip",
                               "url": "https://example.invalid/bundle", "size": len(content)}]}
        self.assertEqual(assets.download_bundle(Mock(), Event(), root=self.root, release=release,
                                                opener=lambda *a, **k: BytesIO(content)), 1)
        self.assertFalse((self.root / "tiles/xysg/0_0.png").exists())
        self.assertFalse((self.root / "poi/tc-100000.js").exists())
        self.assertEqual((self.root / "poi/icons/chest.png").read_bytes(), image_bytes((81, 62)))

    def test_06_malformed_pois_do_not_stop_worker(self):
        self.put("maps/poi/" + poi.FILES["xysg"], poi_bytes([POINT, None]))
        self.put("maps/poi/" + poi.FILES["fls"], poi_bytes([POINT]))
        worker = app.LiveWorker(5, None)
        with (patch.object(app, "ROOT", self.root), patch.object(poi, "ROOT", self.root),
              patch.object(poi, "decode", side_effect=[{"points": None}, {"points": [None, POINT]}]),
              patch.object(app, "build_maps", side_effect=lambda regions: regions),
              patch.object(app, "MapData"), patch.object(app, "Matcher"), patch.object(app, "Capture"),
              patch.object(app, "missing_assets", return_value={"tiles": {}, "poi": {"missing": []}}),
              patch.object(worker, "track") as track):
            worker.run()
        points = [payload for kind, payload in worker.drain() if kind == "pois"][-1]
        self.assertEqual(list(points), ["fls"])
        self.assertEqual([p.id for p in points["fls"].points], [POINT["id"]])
        track.assert_called_once()

    def test_07_route_limit_preserves_legacy_drawings(self):
        def stroke(i):
            return {"id": str(i), "points": [[0, 0], [20, 30]]}
        limit = store.MAX_STROKES
        path = self.put("user.json", json.dumps({"drawings": {
            "xysg": [stroke(i) for i in range(limit + 1)],
            "fls": [stroke(i) for i in range(limit - 1)]}}).encode())
        profile = store.UserStore(path)
        source = self.put("import.json", json.dumps({"drawings": {
            region: [stroke(limit + 1), stroke(limit + 2)] for region in ("xysg", "fls")}}).encode())
        profile.import_from(source)
        self.assertTrue(profile.import_routes_full)
        drawings = store.UserStore(path).data["drawings"]
        self.assertEqual(len(drawings["xysg"]), limit + 1)
        self.assertEqual(len(drawings["fls"]), limit)
        window = SimpleNamespace(canvas=Mock(), draw_mode="pen", stroke=None, map_coords=Mock(),
                                 status=Mock(), drawings=lambda: drawings["fls"])
        window.show_route_limit = lambda: MapWindow.show_route_limit(window)
        MapWindow.press(window, object())
        self.assertIsNone(window.stroke)
        window.map_coords.assert_not_called()
        window.status.set.assert_called_once_with(store.ROUTE_LIMIT_NOTICE)

    def test_08_tile_miss_not_cached(self):
        path = self.root / "tile.png"
        self.assertIsNone(mapdata.read_tile(path))
        path.write_bytes(b"wrong")
        self.assertIsNone(mapdata.read_tile(path))
        path.write_bytes(image_bytes())
        self.assertEqual(mapdata.read_tile(path).shape, (256, 256, 3))

    def test_09_native_tile_is_regenerated(self):
        path = self.put("native/village.webp", image_bytes(kind="WEBP"))
        mtime = path.stat().st_mtime_ns
        with patch.dict(mapdata.NATIVE, {"xll": (path.name, 256, 4096)}):
            for data in (b"broken", image_bytes((128, 128))):
                tile = self.put("tiles/xll/0_0.png", data)
                os.utime(tile, ns=(mtime, mtime))
                self.put("cache/xll.json", b"stamp")
                mapdata.ensure_native_tiles(self.root)
                self.assertEqual(mapdata.read_tile(tile).shape, (256, 256, 3))
                self.assertFalse((self.root / "cache/xll.json").exists())

    def test_10_truncated_pin_uses_fallback(self):
        with patch.object(render, "ICONS", self.root):
            self.addCleanup(render.pin.cache_clear)
            render.pin.cache_clear()
            expected = render.pin("宝箱").tobytes()
            render.pin.cache_clear()
            self.put("chest.png", b"truncated")
            self.assertEqual(render.pin("宝箱").tobytes(), expected)

    def test_11_visible_empty_tiles_stay_cached(self):
        html = (Path(__file__).resolve().parents[1] / "bsm/web/index.html").read_text(encoding="utf-8")
        layer = html[html.index("function tileLayer("):html.index("function drawPins(")]
        harness = """
const assert = require("node:assert/strict");
const SIZE = 8192, width = 3840, height = 2160, zoom = 0.5;
const state = {region:"xysg", tiles:"fixture"}, tiles = new Map(), visibleTiles = new Set();
let neededTiles, tileLoads = 0, needsDraw, requests = 0;
function screen(x, y) { return [x * zoom - 128, y * zoom - 968]; }
const ctx = {clearRect() {}};
async function fetch() { requests++; return {status:204}; }
async function paint() {
  neededTiles = [];
  visibleTiles.clear();
  tileLayer(3);
  tileLayer(1);
  trimTiles();
  await Promise.all(neededTiles.slice(0, 6).map(loadTile));
}
(async () => {
  for (let i = 0; i < 100; i++) await paint();
  assert(tiles.size > 128);
  const before = requests;
  for (let i = 0; i < 50; i++) await paint();
  assert.equal(requests, before);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js unavailable")
        subprocess.run([node, "-"], input=layer + harness, encoding="utf-8",
                       cwd=self.root, creationflags=0x08000000, check=True)

    def test_12_refresh_bumps_revision_and_clears_tile_cache(self):
        data = Mock()
        with patch.object(lan, "encode_tile", side_effect=[None, b"jpeg"]):
            server = lan.LanServer(lambda: {"xysg": data})
            self.assertIsNone(server.tile(data, 0, 0, 0))
            maps = {"xysg": data}
            window = Mock(lan=server, choice="xysg", fix=None, draw_deferred=False,
                          overlay_revision=0, current_tab="map")
            window.worker.drain.return_value = [("maps", maps)]
            old = server.tile_revision
            MapWindow.poll(window)
            self.assertEqual(window.maps, maps)
            self.assertNotEqual(server.tile_revision, old)
            self.assertEqual(server.tile(data, 0, 0, 0), b"jpeg")
            old = server.tile_revision
            window.worker.drain.return_value = [("assets_ready", None)]
            MapWindow.poll(window)
            self.assertNotEqual(server.tile_revision, old)
            self.assertEqual(server.tile.cache_info().currsize, 0)

    def test_13_prefers_usable_foreground_game(self):
        def enumerate_mock(callback, data):
            for hwnd in range(1, 6):
                callback(hwnd, data)

        def rect(hwnd, pointer):
            pointer._obj.right, pointer._obj.bottom = {
                1: (3840, 2160), 2: (1920, 1080), 3: (1280, 720),
                4: (3840, 2160), 5: (3840, 0)}[hwnd]
            return True

        def image(_, __, buf, ___):
            buf.value = "C:/AzurPromilia.exe"
            return True

        with patch.multiple(capture, enum_windows=enumerate_mock, visible=lambda hwnd: hwnd != 4,
                            iconic=lambda hwnd: hwnd == 1, window_pid=Mock(), client_rect=rect,
                            open_process=Mock(return_value=1), process_image=image, close_handle=Mock()):
            for foreground, selected in ((1, 2), (3, 3), (4, 2), (5, 2)):
                with patch.object(capture, "foreground", return_value=foreground):
                    self.assertEqual(capture.find_game(), selected)

    def test_14_slow_global_vote_needs_latest_frame_match(self):
        vote = locator.Fix("xysg", 100, 200, 1.74, .9, .2)
        hit = locator.Fix("xysg", 101, 202, 1.74, .75)
        newest = object()
        for delay, local, accepted in ((2, hit, True), (2, None, False), (5.1, hit, False)):
            with self.subTest(delay=delay, local=local):
                worker = app.LiveWorker(5, None)
                worker.stop = Mock()
                worker.stop.is_set.side_effect = [False, False, True]
                capture_mock = Mock(window_snapshot=(1, None, None))
                capture_mock.grab.side_effect = [(object(), None), (newest, None)]
                future = Future()
                future.set_result((vote, delay * 1000))
                executor = Mock()
                executor.submit.return_value = future
                matcher = Mock()
                matcher.local.return_value = local
                with (patch.object(locator, "minimap_visible", return_value=True),
                      patch.object(app, "estimate_heading", return_value=None),
                      patch.object(app, "perf_counter", side_effect=[0, 0, 0, delay, delay, delay])):
                    worker.track(capture_mock, matcher, executor)
                frames = [value for kind, value in worker.drain() if kind == "frame"]
                fix = frames[-1][1]
                if accepted:
                    self.assertEqual(fix, hit)
                else:
                    self.assertIsNone(fix)
                if delay <= 5:
                    self.assertIs(matcher.local.call_args.args[0], newest)
                else:
                    matcher.local.assert_not_called()

    def test_17_conflict_keeps_binding_and_acknowledges_success(self):
        calls = []
        queues = {}

        def bind(_, name, *args):
            return {
                "PeekMessageW": lambda *a: None,
                "RegisterHotKey": lambda _, __, ___, vk: calls.append(chr(vk)) or chr(vk) != "K",
                "UnregisterHotKey": lambda *a: calls.append("unregister"),
                "GetMessageW": lambda *a: queues[capture.thread_id()].get(timeout=3),
                "PostThreadMessageW": lambda thread, *a: queues[thread].put(0),
            }[name]

        def thread_id():
            ident = get_ident()
            queues.setdefault(ident, Queue())
            return ident

        key = hotkey.GlobalHotkey()
        window = SimpleNamespace(overlay_letter=Mock(), overlay_key_notice=Mock(), hotkey=key,
                                 overlay=SimpleNamespace(settings={"hotkey": "M"}), overlay_changed=Mock())
        with patch.multiple(capture, bind=bind, thread_id=thread_id):
            try:
                self.assertTrue(key.start("M"))
                original = key.binding
                window.overlay_letter.get.return_value = "K"
                MapWindow.apply_overlay_key(window)
                self.assertIs(key.binding, original)
                self.assertTrue(original.is_alive())
                window.overlay_letter.set.assert_called_with("M")
                window.overlay_key_notice.set.assert_called_with("快捷键被占用")
                window.overlay_changed.assert_not_called()
                self.assertEqual(window.overlay.settings["hotkey"], "M")
                window.overlay_letter.get.return_value = "J"
                MapWindow.apply_overlay_key(window)
                self.assertEqual(calls, ["M", "K", "J", "unregister"])
                self.assertEqual(window.overlay.settings["hotkey"], "J")
                window.overlay_changed.assert_called_once()
            finally:
                key.stop()
