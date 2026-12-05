from concurrent.futures import Future, ThreadPoolExecutor
from http.cookiejar import CookieJar
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

from bsm.lan import AcceptError, LanServer, LocalHTTPServer, SWEEP_CONFLICT, windows_lan_addresses
from bsm.overlay import clamp_rect
from bsm.poi import Point
from bsm.qr import cached_matrix
from bsm.sweep import SweepTracker
from bsm.ui import MapWindow


PAGE = Path(__file__).resolve().parents[1] / "bsm/web/index.html"


class Round49Tests(unittest.TestCase):
    def server(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        server = LanServer(token_path=Path(temp.name) / "token.json")
        self.addCleanup(server.stop)
        return server

    def test_p1_explicit_actions_legacy_toggle_and_live_conflict(self):
        server = self.server()
        server.start(port=0, host="127.0.0.1")
        base = f"http://127.0.0.1:{server.port}"
        opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
        with opener.open(base + "/?k=" + server.token, timeout=3) as response:
            response.read()

        def post(**payload):
            request = Request(base + "/api/sweep", data=json.dumps(dict(region="xysg", **payload)).encode(),
                              headers={"Content-Type": "application/json"})
            try:
                with opener.open(request, timeout=4) as response:
                    return response.status, response.read().decode()
            except HTTPError as error:
                with error:
                    return error.code, error.read().decode()

        window = MapWindow.__new__(MapWindow)
        window.lan, window.sweep = server, SweepTracker()
        window.store = SimpleNamespace(data={"show_spawn_range": False})
        window.toggle_sweep = Mock(side_effect=lambda: window.sweep.set_enabled(not window.sweep.enabled))
        window.sweep_changed = window.refresh_sweep_ui = Mock()
        for _ in range(2):
            self.assertEqual(post(action="record", done=False)[0], 202)
            window.apply_lan_sweep_action(server.next_sweep_action())
        window.toggle_sweep.assert_called_once()
        self.assertEqual(post(action="toggle")[0], 202)
        window.apply_lan_sweep_action(server.next_sweep_action())
        self.assertTrue(window.sweep.enabled)

        old = dict(day=window.sweep.day, revision=window.lan_sweep_revision(window.sweep, "xysg"))
        server.publish_sweep("xysg", old)
        self.assertEqual(post(action="clear"), (409, SWEEP_CONFLICT))
        def apply_queued_clear(pool, displayed, rollover=False):
            response = pool.submit(post, action="clear", **displayed)
            deadline = monotonic() + 1
            while not server._sweep_pending and monotonic() < deadline:
                sleep(.005)
            self.assertEqual(server._sweep_pending, 1)
            # Change the desktop state after the server has accepted the displayed revision.
            if rollover:
                with patch("bsm.sweep.sweep_day_key", return_value="2099-01-01"):
                    window.apply_lan_sweep_action(server.next_sweep_action())
            else:
                window.apply_lan_sweep_action(server.next_sweep_action())
            return response.result()

        with ThreadPoolExecutor() as pool:
            window.sweep.grid("xysg").mark_segment((1000, 1000), (1000, 1000), 90)
            self.assertEqual(apply_queued_clear(pool, old), (409, SWEEP_CONFLICT))
            current = dict(day=window.sweep.day, revision=window.lan_sweep_revision(window.sweep, "xysg"))
            server.publish_sweep("xysg", current)
            self.assertEqual(apply_queued_clear(pool, current), (200, ""))
            self.assertTrue(window.sweep.can_undo_clear("xysg"))
            current["revision"] = window.lan_sweep_revision(window.sweep, "xysg")
            server.publish_sweep("xysg", current)
            self.assertEqual(apply_queued_clear(pool, current, rollover=True), (409, SWEEP_CONFLICT))

    def test_p2_accept_failures_schedule_rebind(self):
        server = self.server()
        with (patch.object(LocalHTTPServer, "handle_request", side_effect=AcceptError),
              patch("bsm.lan.ACCEPT_FAILURE_LIMIT", 2),
              self.assertLogs(level="WARNING")):
            server.start(port=0, host="127.0.0.1")
            deadline = monotonic() + 2
            while not server.failed and monotonic() < deadline:
                sleep(.005)
        self.assertTrue(server.failed)
        self.assertTrue(server.stopped.is_set())
        self.assertIsNone(server.http)
        window = MapWindow.__new__(MapWindow)
        window.lan, window.lan_start, window.lan_retry_delay = server, None, .5
        window.lan_status, window.lan_card = Mock(), Mock()
        window.show_lan_links, window.start_lan = Mock(), Mock()
        window.poll_lan(10)
        self.assertEqual(window.lan_retry_at, 10.5)
        self.assertIs(window.lan_stopping, server)
        self.assertIn("\u6b63\u5728\u91cd\u65b0\u542f\u52a8", window.lan_status.set.call_args.args[0])
        window.poll_lan(10.5)
        window.start_lan.assert_called_once_with(show_card=True)

    def test_p3_preferred_adapter_and_selectable_qr_refresh(self):
        with patch("bsm.lan.subprocess.run", return_value=SimpleNamespace(
                stdout="2 10.1.0.1\n0 192.168.1.4\n1 172.16.1.4\n3 8.8.8.8\n")):
            addresses = windows_lan_addresses()
        self.assertEqual(addresses, ["192.168.1.4", "172.16.1.4", "10.1.0.1"])
        first, second = (f"http://{ip}:8765/?k=abcdefghijkl" for ip in addresses[:2])
        self.assertNotEqual(cached_matrix(first), cached_matrix(second))
        self.assertIs(cached_matrix(second), cached_matrix(second))
        window = MapWindow.__new__(MapWindow)
        window.lan = Mock(urls=Mock(return_value=[second]))
        window.lan_card, window.show_lan_links = Mock(), Mock()
        window.lan_discovery, window.lan_urls = None, [first]
        window.open_lan_card()
        window.poll_lan_discovery(40)
        window.lan_discovery[1].result(timeout=1)
        window.poll_lan_discovery(41)
        window.show_lan_links.assert_called_with([second])
        self.assertEqual(window.lan_discover_at, 70)

    def test_p4_markers_first_and_nearest_pois_after_old_cutoff(self):
        server = self.server()
        category = "\u4f20\u9001\u70b9"
        points = [Point(str(i), str(i), category, i, 0) for i in range(3100)]
        points.append(Point("marker", "marker", "\u81ea\u5b9a\u4e49\u6807\u8bb0", 0, 0))
        server.publish_pois("xysg", points, {category: True}, set())
        payload = server.poi_payload("xysg", (3100, 0))
        self.assertEqual(len(payload["points"]), 3000)
        self.assertEqual(payload["nearby"], 2999)
        self.assertEqual([p["id"] for p in payload["points"][:2]], ["marker", "3099"])

    def test_p5_drawings_presets_and_filter_notice(self):
        window = MapWindow.__new__(MapWindow)
        window.lan = self.server()
        window.sweep = SweepTracker()
        stroke = dict(color="#ff00ff", points=[[0, 0], [100, 100]])
        preset = dict(strokes=[stroke])
        window.store = SimpleNamespace(data={"drawings": {"xysg": [stroke]},
                                             "show_drawings": {"xysg": True}, "show_spawn_range": False})
        window.shown_presets = Mock(return_value=[preset])
        window.pois, window.source_pois = {}, {}
        window.sweep_lan_key, window.spawn_revision = None, 0
        window.map_catches = Mock(return_value=())
        window.sweep_stats = Mock(return_value=dict(kibo=(0, 0), boss=(0, 0), uncovered=()))
        window.sync_lan_sweep()
        self.assertEqual(window.lan.sweep_data["xysg"]["drawings"], (stroke,))
        self.assertEqual(window.lan.sweep_data["xysg"]["presets"], [preset])
        category = "\u4f20\u9001\u70b9"
        window.lan.publish_pois("xysg", [Point("p", "p", category, 0, 0)], {category: False}, set())
        self.assertTrue(window.lan.poi_payload("xysg")["filtered"])
        self.assertIn("\u6309\u7535\u8111\u7aef\u7b5b\u9009\u663e\u793a", PAGE.read_text(encoding="utf8"))

    def test_p6_heartbeat_uses_monotonic_elapsed_time(self):
        page = PAGE.read_text(encoding="utf8")
        self.assertIn("SSE_STALE_MS = 15000", page)
        self.assertIn("performance.now() - lastEvent", page)
        self.assertIn('addEventListener("visibilitychange"', page)
        self.assertIn('addEventListener("online"', page)

    def test_p7_stale_share_job_offers_copy(self):
        window = MapWindow.__new__(MapWindow)
        window.route_share_job = Future()
        window.route_share_job.set_result("share")
        window.route_share_context = "xysg", [], (1, "previous")
        window.region = "fls"
        window.drawings, window.write_route_clipboard = Mock(return_value=[]), Mock()
        window.route_clipboard_state = Mock(return_value=(2, "new link"))
        window.show_completed_share_code = Mock()
        window.finish_route_share_code()
        window.write_route_clipboard.assert_not_called()
        window.show_completed_share_code.assert_called_once_with("xysg", "share")

    def test_p8_320px_header_and_touch_target_rules(self):
        page = PAGE.read_text(encoding="utf8")
        self.assertRegex(page, r"button\s*\{\s*min-width:44px; min-height:44px")
        self.assertRegex(page, r"@media \(max-width:360px\)\s*\{\s*header \{ flex-wrap:wrap")
        for side in ("top", "right", "bottom", "left"):
            self.assertIn(f"env(safe-area-inset-{side})", page)

    def test_p9_overlay_client_and_work_area_and_narrow_card(self):
        self.assertEqual(clamp_rect((100, 900, 300, 300), (-200, -10, 1100, 1100),
                                    (0, 0, 1000, 960)), (100, 660, 300, 300))
        window = MapWindow.__new__(MapWindow)
        window.canvas = Mock(winfo_width=Mock(return_value=230), winfo_height=Mock(return_value=270))
        window.overlay_card = Mock()
        window.place_overlay_card()
        self.assertEqual(window.overlay_card.place.call_args.kwargs["width"], 214)
        self.assertEqual(window.overlay_card.place.call_args.kwargs["height"], 254)
