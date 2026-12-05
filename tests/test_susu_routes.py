"""Synthetic fixtures exercise conversion without downloading site data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.fetch_susu_routes import convert, project, table_rows, write_outputs


def fixture(scene=100):
    frame = dict(id=scene * 1000, mapSize=[8192, 8192], sceneSize=[2100, 2100],
                 mapOffset=[11, -44], mapRotation=0)
    if scene == 200:
        frame.update(mapSize=[2048, 2048], sceneSize=[350, 350],
                     mapOffset=[20, -2.2894], mapRotation=180)
    doc = dict(format="apmap/3", map=dict(areas=[], scenes=[dict(id=scene, canvas=frame)]),
               entities={"$col": ["kind", "name"], "c": [["mark", "challenge"], ["传送点", "挑战"]]},
               entityExtra={"challenge": {"$col": ["e", "end"], "c": [[1], [[10, 0, 20]]]}},
               spots={
                   "transfer": {"$col": ["sid", "e", "scene", "x", "y"],
                                "c": [["t"], [0], [scene], [100], [200]]},
                   "exploreChallenge": {"$col": ["sid", "e", "scene", "x", "y", "wx", "wz"],
                                        "c": [["a", "b"], [1, 1], [scene, scene], [300, 500],
                                              [400, 600], [11, 12], [-44, -43]]}})
    routes = dict(scenes={str(scene): dict(defaults=[dict(id=f"@egg/{scene}", segs=[
        dict(o=["a", "b"], s="t", v=["t"])])])})
    return doc, routes


def encode(doc, routes):
    data = json.dumps(doc).encode()
    route_doc = dict(routes, key=hashlib.sha256(data).hexdigest())
    return data, json.dumps(route_doc).encode()


class SusuRouteTests(unittest.TestCase):
    def test_delta_columns(self):
        self.assertEqual(table_rows({"$col": ["id", "x"], "c": [[20, 2, -1], [3, 5, 9]], "$d": ["id"]}),
                         [dict(id=20, x=3), dict(id=22, x=5), dict(id=21, x=9)])

    def test_bad_column_length(self):
        with self.assertRaisesRegex(ValueError, "Unequal"):
            table_rows({"$col": ["a", "b"], "c": [[1, 2], [3]]})

    def test_mixed_builds(self):
        data, routes = encode(*fixture())
        with self.assertRaisesRegex(ValueError, "different builds"):
            convert(data + b" ", routes)

    def test_teleport_break_and_challenge_exit(self):
        outputs, audit = convert(*encode(*fixture()))
        route = next(iter(outputs.values()))
        self.assertEqual(len(route["strokes"]), 2)
        for stroke in route["strokes"]:
            self.assertEqual(stroke["points"][0], [100, 200])
            self.assertEqual(len(stroke["points"]), 3)
        self.assertEqual(route["strokes"][0]["points"][1], [300, 400])
        self.assertAlmostEqual(route["strokes"][0]["points"][2][0], 4096 + 10 * 8192 / 2100, places=2)
        self.assertEqual(audit["routes"][0]["targets"], 2)
        self.assertEqual(audit["routes"][0]["endpoints"], 2)

    def test_village_offset_and_rotation(self):
        doc, routes = fixture(200)
        frame = doc["map"]["scenes"][0]["canvas"]
        self.assertEqual(project(frame, 20, -2.2894), [1024, 1024])
        x, y = project(frame, 21, -1.2894)
        self.assertLess(x, 1024)
        self.assertGreater(y, 1024)
        outputs, _ = convert(*encode(doc, routes))
        self.assertEqual(next(iter(outputs.values()))["strokes"][0]["points"][0], [3172, 3272])

    def test_unknown_point_rejected(self):
        doc, routes = fixture()
        routes["scenes"]["100"]["defaults"][0]["segs"][0]["o"][1] = "missing"
        with self.assertRaisesRegex(ValueError, "Missing point"):
            convert(*encode(doc, routes))

    def test_cross_scene_rejected(self):
        doc, routes = fixture()
        doc["spots"]["transfer"]["c"][2][0] = 101
        with self.assertRaisesRegex(ValueError, "Cross-scene"):
            convert(*encode(doc, routes))

    def test_invalid_legs_rejected(self):
        doc, routes = fixture()
        routes["scenes"]["100"]["defaults"][0]["segs"][0]["v"] = []
        with self.assertRaisesRegex(ValueError, "Invalid route legs"):
            convert(*encode(doc, routes))

    def test_out_of_bounds_rejected(self):
        doc, routes = fixture()
        doc["spots"]["transfer"]["c"][3][0] = 9000
        with self.assertRaisesRegex(ValueError, "Out-of-bounds"):
            convert(*encode(doc, routes))

    def test_all_collection_order_and_colors(self):
        doc, routes = fixture()
        doc["map"]["areas"] = [dict(id=100001, name="测试区域", sceneId=100)]
        routes["scenes"]["100"] = dict(all={"@all/100/100001": [[["b"], "t"], [["a"], "t"]]})
        outputs, _ = convert(*encode(doc, routes))
        route = next(iter(outputs.values()))
        self.assertEqual(route["name"], "全收集·测试区域")
        self.assertEqual(route["strokes"][0]["points"][1], [500, 600])
        self.assertEqual([s["color"] for s in route["strokes"]], ["#7fb8ff", "#b28cff"])

    def test_staging_failure_preserves_existing_output(self):
        outputs, audit = convert(*encode(*fixture()))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            path = root / next(iter(outputs))
            path.write_text("existing", encoding="utf-8")
            original = Path.write_text

            def failing_write(file, text, *args, **kwargs):
                if file.name == "SUSU-NOTICE.md":
                    raise OSError("disk full")
                return original(file, text, *args, **kwargs)

            with patch.object(Path, "write_text", failing_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    write_outputs(root, outputs, audit)
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")
            write_outputs(root, outputs, audit)
            self.assertEqual(json.loads(path.read_bytes()), next(iter(outputs.values())))


if __name__ == "__main__":
    unittest.main()
