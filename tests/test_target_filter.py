import unittest

from app import LiveWorker
from bsm.config import sanitize_settings
from bsm.poi import POIIndex, Point, target_ids


class TargetFilterTests(unittest.TestCase):
    def test_target_ids_and_existing_map_filter(self):
        a = Point("a", "目标", "可捕捉奇波", 100, 100)
        b = Point("b", "其他", "可捕捉奇波", 500, 100)
        c = Point("c", "目标", "宝箱", 900, 100)
        d = Point("d", "标记", "自定义标记", 1300, 100)
        index = POIIndex([a, b, c])
        ids = target_ids(index, frozenset({"目标"})) | {d.id}
        self.assertEqual(ids, {"a", "d"})
        points = index.visible((700, 100), .2, 800, 800, {}, set(), False,
                               extras=[d], selected=b, allowed_ids=ids)
        self.assertEqual({p.id for p in points}, {"a", "d"})
        self.assertEqual(target_ids(index, frozenset()), set())
        self.assertEqual(index.visible((700, 100), .2, 800, 800, {}, {"a"}, True,
                                       allowed_ids=ids), [])

    def test_filtered_targets_survive_density_and_custom_markers(self):
        a = Point("a", "目标", "可捕捉奇波", 100, 100)
        b = Point("b", "目标", "可捕捉奇波", 105, 105)
        c = Point("c", "标记", "自定义标记", 101, 101)
        index = POIIndex([a, b])
        for zoom in (.2, .5, 1.0):
            points = index.visible((100, 100), zoom, 300, 300, {}, set(), False,
                                   extras=[c], allowed_ids={"a", "b", "c"})
            self.assertEqual({p.id for p in points}, {"a", "b", "c"})
            self.assertEqual(points[0], c)

    def test_rate_and_persistence(self):
        self.assertEqual(sanitize_settings({})["hz"], 15)
        self.assertEqual(sanitize_settings({"hz": 50})["hz"], 50)
        self.assertEqual(sanitize_settings({"hz": 0})["hz"], 1)
        self.assertEqual(sanitize_settings({"hz": "nan"})["hz"], 15)
        self.assertIsNone(sanitize_settings({})["kibo_filter"])
        self.assertEqual(sanitize_settings({"kibo_filter": []})["kibo_filter"], [])
        self.assertEqual(sanitize_settings({"kibo_filter": ["B", "A", "A", 3]})["kibo_filter"], ["A", "B"])
        worker = LiveWorker(5, None)
        self.assertEqual(worker.set_hz(30), 30)
        self.assertAlmostEqual(worker.period, 1 / 30)


if __name__ == "__main__":
    unittest.main()
