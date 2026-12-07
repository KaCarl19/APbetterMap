import json
import queue
import tempfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import tkinter as tk
import unittest
from unittest import mock

import bsm.ui as ui
from bsm.drawing import new_stroke, simplify
from bsm.store import DRAW_COLORS, UserStore, sanitize


class DrawingMathTests(unittest.TestCase):
    def test_simplify_keeps_shape_and_endpoints(self):
        line = [[i, 0.0] for i in range(100)] + [[99, i] for i in range(1, 50)]
        result = simplify(line, 1.0)
        self.assertEqual(result[0], [0, 0.0])
        self.assertEqual(result[-1], [99, 49])
        self.assertLessEqual(len(result), 4)  # 一条折线 -> 约 3 个点

    def test_tiny_scribble_is_dropped(self):
        self.assertIsNone(new_stroke([[100, 100], [101, 100]], DRAW_COLORS[1], zoom=1.0))
        stroke = new_stroke([[100, 100], [200, 100], [200, 200]], "#BAD", zoom=1.0)
        self.assertEqual(stroke["color"], DRAW_COLORS[0])  # 非法颜色回退默认
        self.assertEqual(len(stroke["points"]), 3)


class DrawingStoreTests(unittest.TestCase):
    def test_sanitize_and_merge_import(self):
        data = sanitize({"drawings": {"fls": [
            {"id": "a", "color": DRAW_COLORS[2], "points": [[1, 2], [3, 4], ["x", 5]]},
            {"id": "b", "color": "#000", "points": [[1, 2]]},           # 不足两点 -> 丢弃
            {"id": "", "points": [[1, 2], [3, 4]]},                     # 没有 id -> 丢弃
            {"id": "c", "points": [[-50, 9000], [10, 10]]}]}})          # 坐标夹到画布范围
        strokes = data["drawings"]["fls"]
        self.assertEqual([s["id"] for s in strokes], ["a", "c"])
        self.assertEqual(strokes[0]["points"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(strokes[1]["points"][0], [0.0, 8192.0])
        with tempfile.TemporaryDirectory() as directory:
            source = UserStore(Path(directory) / "a" / "user.json")
            source.data["drawings"] = {"xll": [{"id": "s1", "color": DRAW_COLORS[0], "points": [[1, 1], [9, 9]]}]}
            exported = Path(directory) / "progress.json"
            source.export_to(exported)
            self.assertIn("drawings", json.loads(exported.read_text(encoding="utf-8")))
            target = UserStore(Path(directory) / "b" / "user.json")
            target.import_from(exported)
            target.import_from(exported)  # 重复导入不重复
            self.assertEqual([s["id"] for s in target.data["drawings"]["xll"]], ["s1"])


class Worker:
    def __init__(self):
        self.events, self.selection, self.stop = queue.SimpleQueue(), queue.SimpleQueue(), Event()

    def drain(self):
        return iter(())


class NoHotkey:
    events = queue.SimpleQueue()

    def start(self, letter):
        pass


class DrawingWindowTests(unittest.TestCase):
    def test_saved_routes_visibility_matches_main_and_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            store = UserStore(Path(directory) / "user.json")
            store.data["drawings"]["xysg"] = [
                {"id": "saved", "color": DRAW_COLORS[0], "points": [[100, 100], [200, 100]]}]
            store.save()
            root = tk.Tk()
            root.withdraw()
            try:
                with mock.patch.object(ui, "UserStore", lambda: UserStore(store.path)):
                    win = ui.MapWindow(root, {"region": "auto", "zoom": 1.0, "geometry": "900x600+0+0", "hz": 5},
                                       Worker(), lambda *a, **k: None, NoHotkey())
                self.assertEqual(win.overlay.lines("xysg"), ())
                win.toggle_drawings()
                self.assertEqual(len(win.overlay.lines("xysg")), 1)
                win.toggle_drawings()
                self.assertEqual(win.overlay.lines("xysg"), ())
                win.set_draw_mode("pen")
                self.assertEqual(len(win.overlay.lines("xysg")), 1)
                win.store.data["drawings"]["fls"] = [
                    {"id": "other", "color": DRAW_COLORS[0], "points": [[100, 100], [200, 100]]}]
                self.assertEqual(win.overlay.lines("fls"), ())
                win.set_region("fls")
                self.assertEqual(len(win.overlay.lines("fls")), 1)
                win.toggle_drawings()
                self.assertIsNone(win.draw_mode)
                self.assertEqual(win.overlay.lines("fls"), ())
                self.assertEqual(len(win.drawings()), 1)
                win.worker.stop.set()
            finally:
                root.destroy()

    def test_draw_erase_undo_and_gestures_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = tk.Tk()
            root.withdraw()
            try:
                with mock.patch.object(ui, "UserStore", lambda: UserStore(Path(directory) / "user.json")):
                    win = ui.MapWindow(root, {"region": "auto", "zoom": 1.0, "geometry": "900x600+0+0", "hz": 5},
                                       Worker(), lambda *a, **k: None, NoHotkey())
                # 隐藏窗口里画布尺寸是 1x1：固定成 600x400、缩放 1.0，模拟正常显示
                mock.patch.object(win.canvas, "winfo_width", return_value=600).start()
                mock.patch.object(win.canvas, "winfo_height", return_value=400).start()
                win.preview_zoom = 1.0
                self.addCleanup(mock.patch.stopall)
                win.set_draw_mode("pen")
                ev = lambda x, y: SimpleNamespace(x=x, y=y, x_root=x, y_root=y)  # noqa: E731
                win.press(ev(100, 100))
                for x in range(110, 300, 10):
                    win.drag(ev(x, 100 + (x - 100) // 4))
                win.release(ev(300, 150))
                strokes = win.store.data["drawings"]["xysg"]
                self.assertEqual(len(strokes), 1)
                win.draw()
                root.update()
                self.assertEqual(len(win.drawing_items), 1)

                # 画线模式下双击不会去标记完成
                with mock.patch.object(win, "toggle_selected") as toggled:
                    win.double(ev(150, 110))
                    toggled.assert_not_called()

                win.set_draw_mode("eraser")
                win.erase_at(ev(200, 125))
                self.assertEqual(win.store.data["drawings"]["xysg"], [])
                win.undo_last()  # 画线模式下 Ctrl+Z 撤销的是画线
                self.assertEqual(len(win.store.data["drawings"]["xysg"]), 1)
                win.set_draw_mode("pen")
                win.press(ev(100, 100))
                win.drag(ev(130, 130))
                win.start_straight_segment(None)
                win.drag(SimpleNamespace(x=160, y=180, state=1))
                win.drag(SimpleNamespace(x=200, y=110, state=1))
                self.assertEqual(win.stroke[1:], [list(win.map_coords(ev(130, 130))),
                                                  list(win.map_coords(ev(200, 110)))])
                win.end_straight_segment()
                win.drag(ev(230, 150))
                win.release(ev(230, 150))
                straight = win.drawings()[-1]["points"][1:3]
                self.assertEqual(straight, [list(win.map_coords(ev(130, 130))),
                                            list(win.map_coords(ev(200, 110)))])
                win.undo_last()
                self.assertEqual(len(win.drawings()), 1)
                win.set_draw_mode(None)
                win.worker.stop.set()
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
