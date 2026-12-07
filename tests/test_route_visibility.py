"""Saved personal routes must not appear until the user chooses to show them."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from bsm.lan import LanServer
from bsm.store import UserStore, sanitize
from bsm.sweep import SweepTracker
from bsm.ui import MapWindow


def stroke(stroke_id="saved"):
    return {"id": stroke_id, "color": "#7fb8ff", "points": [[20, 40], [90, 40]], "label": "1"}


class RouteVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        path = self.folder / "user.json"
        # Legacy saves have route data but no explicit visibility preference.
        self.saved = {"drawings": {"xysg": [stroke()], "fls": [stroke("other")]},
                      "done": {"xysg": ["chest-1"]}, "shown_presets": {"xysg": []}}
        path.write_text(json.dumps(self.saved), encoding="utf-8")
        window = self.window = MapWindow.__new__(MapWindow)
        window.store = UserStore(path)
        window.region = "xysg"
        window.current_tab = "routes"
        window.my_routes_info = Mock()
        window.my_routes_show = Mock()
        window.refresh_preset_rows = Mock()
        window.refresh_saved_rows = Mock()
        window.request_draw = Mock()
        window.schedule_save = window.store.save
        window.overlay_revision = 0
        window.drawing_undo = deque()
        window.status = Mock()
        window.route_presets = {"preset": {"region": "xysg", "strokes": [stroke("preset")]}}
        window.draw_mode = None

    def test_legacy_save_starts_hidden_without_losing_routes_or_progress(self):
        window = self.window
        self.assertEqual(window.shown_drawings("xysg"), ())
        self.assertEqual(window.shown_drawings("fls"), ())
        window.refresh_routes_ui()
        window.my_routes_info.configure.assert_called_once_with(text="本图 1 条 · 已隐藏")
        window.my_routes_show.update_label.assert_called_once_with("显示我的路线", False)
        window.store.save()
        reopened = UserStore(window.store.path)
        self.assertEqual(reopened.data["drawings"], self.saved["drawings"])
        self.assertEqual(reopened.data["done"], self.saved["done"])
        self.assertEqual(reopened.data["show_drawings"], {})

    def test_toggle_is_per_region_persistent_and_independent_of_presets(self):
        window = self.window
        original = deepcopy(window.store.data["drawings"])
        window.toggle_drawings()
        window.toggle_preset("preset")
        self.assertEqual(window.shown_drawings("xysg"), original["xysg"])
        self.assertEqual(window.shown_drawings("fls"), ())
        self.assertTrue(UserStore(window.store.path).data["show_drawings"]["xysg"])
        window.toggle_drawings()
        self.assertEqual(window.shown_drawings("xysg"), ())
        self.assertEqual(len(window.shown_presets("xysg")), 1)
        self.assertEqual(window.store.data["drawings"], original)
        window.toggle_preset("preset")
        self.assertEqual(window.shown_presets("xysg"), ())
        self.assertFalse(UserStore(window.store.path).data["show_drawings"]["xysg"])

    def test_hiding_removes_existing_canvas_lines_without_panning(self):
        window = self.window
        window.canvas = Mock()
        window.canvas.create_line.side_effect = range(1, 20)
        window.map_item = 0
        window.drawing_items = {}
        view = ("xysg", (50, 50), 1, 100, 100)
        window.toggle_drawings()
        window.draw_drawings(lambda x, y: (x, y), view)
        self.assertEqual(len(window.drawing_items), 1)
        items = tuple(window.drawing_items["saved"])
        window.toggle_drawings()
        window.draw_drawings(lambda x, y: (x, y), view)
        self.assertEqual(window.drawing_items, {})
        for item in items:
            window.canvas.delete.assert_any_call(item)
        self.assertEqual(len(window.drawings()), 1)

    def test_phone_toggle_republishes_hidden_lines_and_preserves_presets(self):
        window = self.window
        window.lan = LanServer(lambda: {}, self.folder / "lan.json")
        window.sweep = SweepTracker()
        window.pois = window.source_pois = window.spawn_layers = {}
        window.spawn_revision = 0
        window.sweep_lan_key = None
        window.sweep_stats = Mock(return_value={"kibo": (0, 0), "boss": (0, 0), "uncovered": ()})
        window.map_catches = Mock(return_value=())
        window.toggle_preset("preset")
        window.sync_lan_sweep()
        self.assertEqual(window.lan.sweep_data["xysg"]["drawings"], ())
        window.toggle_drawings()
        window.sync_lan_sweep()
        self.assertEqual(window.lan.sweep_data["xysg"]["drawings"], (stroke(),))
        self.assertEqual(window.lan.sweep_data["fls"]["drawings"], ())
        window.toggle_drawings()
        window.sync_lan_sweep()
        self.assertEqual(window.lan.sweep_data["xysg"]["drawings"], ())
        self.assertEqual(len(window.lan.sweep_data["xysg"]["presets"]), 1)

    def test_copy_and_import_make_the_new_routes_visible(self):
        window = self.window
        window.copy_preset_to_mine(window.route_presets["preset"])
        self.assertEqual(len(window.shown_drawings("xysg")), 2)
        window.toggle_drawings()
        window.import_route_strokes({"xysg": [stroke("imported")]})
        self.assertEqual(len(window.shown_drawings("xysg")), 3)
        self.assertTrue(UserStore(window.store.path).data["show_drawings"]["xysg"])

    def test_visibility_rejects_invalid_values_and_regions(self):
        data = sanitize({"show_drawings": {"xysg": True, "fls": False, "xll": "true", "unknown": True}})
        self.assertEqual(data["show_drawings"], {"xysg": True, "fls": False})
        self.assertEqual(sanitize({"show_drawings": ["xysg"]})["show_drawings"], {})


if __name__ == "__main__":
    unittest.main()
