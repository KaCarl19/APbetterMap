from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import app
from bsm import mapdata
from bsm.imageio import imwrite_any


class MapImageIOTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory) / "蓝原 地图" / "maps"
        self.tile = self.root / "tiles" / "xysg" / "0_0.png"
        self.tile.parent.mkdir(parents=True)

    def test_unicode_map_roundtrip(self):
        expected = np.full((256, 256, 3), (23, 71, 113), np.uint8)
        imwrite_any(self.tile, expected)
        native = self.root / "native" / "village.webp"
        native.parent.mkdir()
        imwrite_any(native, expected)
        with patch.dict(mapdata.NATIVE, {"xll": (native.name, 256, 4096)}):
            for _ in range(2):
                self.assertEqual(mapdata.build_maps(self.root), ["xysg", "xll"])
                for region in ("xysg", "xll"):
                    data = mapdata.MapData(region, self.root / "cache")
                    np.testing.assert_array_equal(data.display[2][2048:2176, 2048:2176],
                                                  expected[::2, ::2])
                    np.testing.assert_array_equal(data.original_crop(4096, 4096, 4352, 4352), expected)

    def test_worker_explains_decode_and_cache_failures(self):
        for blocked_cache in (False, True):
            with self.subTest(blocked_cache=blocked_cache):
                if blocked_cache:
                    imwrite_any(self.tile, np.zeros((256, 256, 3), np.uint8))
                    (self.root / "cache").rmdir()
                    (self.root / "cache").touch()
                else:
                    self.tile.write_bytes(b"corrupt image")
                worker = app.LiveWorker(5, "xysg")
                def stop_waiting(_):
                    worker.stop.set()
                    return True
                worker.stop.wait = stop_waiting
                with (patch.object(app, "ROOT", self.root.parent),
                      patch.object(app, "missing_assets", return_value={"tiles": {}, "poi": {"missing": []}}),
                      patch.object(app, "build_maps",
                                   side_effect=lambda **kw: mapdata.build_maps(self.root, **kw)),
                      self.assertLogs(level="ERROR")):
                    worker.run()
                events = list(worker.drain())
                self.assertIn(("loading", worker.map_error), events)
                self.assertIn(("status", worker.map_error), events)
                self.assertIn("请完整解压到可写的普通文件夹", worker.map_error)
                self.assertIn("无法创建地图缓存目录" if blocked_cache else "瓦片均无法解码",
                              worker.map_error)
