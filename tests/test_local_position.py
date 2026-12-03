import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from bsm.local_position import PositionFile


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PositionFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_only_confirmed_frames_export_coordinates(self):
        path = self.root / "position.json"
        feed = PositionFile(path)
        self.assertEqual(load(path)["status"], "starting")
        fix = SimpleNamespace(region="xysg", x=120.25, y=4916.5)
        feed.observe(1234, fix, 270, confirmed=True)
        self.assertEqual(load(path), {
            "version": 1, "observedAtMs": 1234, "maxAgeMs": 1500,
            "valid": True, "status": "tracking", "region": "xysg",
            "x": 120.25, "y": 4916.5, "heading": 270.0,
        })
        feed.observe(1434, fix, 315, confirmed=False)
        lost = load(path)
        self.assertEqual(lost["observedAtMs"], 1434)
        self.assertFalse(lost["valid"])
        for key in ("region", "x", "y", "heading"):
            self.assertIsNone(lost[key])
        feed.observe(1634, fix, None, confirmed=True)
        self.assertTrue(load(path)["valid"])
        self.assertIsNone(load(path)["heading"])
        feed.close()
        feed.observe(1834, fix, 0, confirmed=True)
        self.assertEqual(load(path)["status"], "stopped")
        self.assertFalse(load(path)["valid"])
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_output_does_not_replace_an_existing_file(self):
        path = self.root / "user.json"
        path.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            PositionFile(path)
        self.assertEqual(path.read_text(encoding="utf-8"), "keep")
        with self.assertRaises(ValueError):
            PositionFile(Path("relative.json"))
