import unittest
from unittest.mock import Mock, patch

import numpy as np

import app
from bsm.kibo_catch import CatchFrame
from bsm.locator import Fix
from bsm.mount import MountState


class WorkerTests(unittest.TestCase):
    def test_missing_region_does_not_block_local_tracking(self):
        summary = {"tiles": {"xysg": {"present": 10, "expected": 10, "marked": 0, "missing": 0},
                             "fls": {"present": 0, "expected": 10, "marked": 0, "missing": 10}},
                   "poi": {"present": 0, "expected": 1, "missing": ["native/village.webp"]}}
        worker = app.LiveWorker(5, None)
        worker.track = Mock()
        worker.publish_pois = Mock()
        with (patch.object(app, "missing_assets", return_value=summary),
              patch.object(app, "build_maps", return_value=["xysg"]),
              patch.object(app, "MapData") as data,
              patch.object(app, "Matcher") as matcher,
              patch.object(app, "Capture")):
            worker.run()
        events = list(worker.drain())
        relevant = [event for event in events if event[0] in ("maps", "assets_missing")]
        self.assertEqual(relevant, [("maps", {"xysg": data.return_value}), ("assets_missing", summary)])
        loading = [payload for kind, payload in events if kind == "loading"]
        self.assertTrue(loading and loading[0].startswith(("正在读取地图", "正在生成地图缓存")))
        self.assertIsNone(loading[-1])  # 加载结束时收起加载卡片
        matcher.assert_called_once_with({"xysg": data.return_value})
        worker.track.assert_called_once()

    def test_unavailable_game_polls_at_one_hz(self):
        worker = app.LiveWorker(15, None)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, True]
        capture = Mock(window_snapshot=(None, None, None))
        capture.grab.return_value = None, "未找到游戏"
        executor = Mock()
        with patch.object(app, "perf_counter", return_value=0):
            worker.track(capture, Mock(), executor)
        worker.stop.wait.assert_called_once_with(1)
        executor.submit.assert_not_called()

    def test_publish_pois_loads_local_regions(self):
        worker = app.LiveWorker(5, None)
        worker.publish_pois(("xysg", "fls"))
        events = list(worker.drain())
        pois = next(payload for event, payload in events if event == "pois")
        self.assertTrue(set(pois) <= {"xysg", "fls"})

    def test_catch_check_runs_when_non_none_frame_fails_localization_and_clears_on_fix(self):
        worker = app.LiveWorker(15, "xysg")
        worker.sweep_active.set()
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, True]

        capture = Mock()
        roi_frame = np.full((64, 64, 3), 120, dtype=np.uint8)
        full_frame = np.full((120, 200, 3), 180, dtype=np.uint8)
        capture.grab.side_effect = [(roi_frame, None), (roi_frame, None)]
        capture.grab_client.return_value = full_frame
        capture.window_snapshot = (101, (0, 0, 1280, 720), (20, 10, 160, 160))

        tracker = Mock()
        tracker.visible = False
        tracker.region = "xysg"
        tracker.step.side_effect = [
            (None, "小地图不可见", None),
            (Fix("xysg", 100.0, 200.0, 0.9, 1.0), "已定位", "track"),
        ]

        detected = CatchFrame(True, True, prefix="星彩", name="星彩蒜绒", shiny=True)
        with (patch.object(app, "Tracker", return_value=tracker),
              patch.object(app, "analyze_catch_frame", return_value=detected) as analyze_mock,
              patch.object(app, "estimate_heading", return_value=0.0),
              patch.object(app, "perf_counter", side_effect=[1.0, 1.01, 1.02, 1.8, 1.81, 1.82])):
            worker.track(capture, Mock(), Mock())

        self.assertEqual(capture.grab_client.call_count, 2)
        analyze_mock.assert_called_once_with(full_frame)
        raw_events = list(worker.drain())
        events = [evt for evt, _ in raw_events]
        self.assertIn("catch_frame", events)
        self.assertIn("catch_clear", events)
        self.assertLess(events.index("catch_frame"), events.index("catch_clear"))
        catch_payload = next(pl for evt, pl in raw_events if evt == "catch_frame")
        self.assertEqual(catch_payload[0], detected)
        self.assertEqual(catch_payload[1].shape, full_frame.shape)

    def test_mount_state_emits_when_located_and_resets_when_lost(self):
        worker = app.LiveWorker(15, "xysg")
        worker.sweep_active.set()
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, True]

        capture = Mock()
        roi_frame = np.full((64, 64, 3), 120, dtype=np.uint8)
        full_frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
        capture.grab.side_effect = [(roi_frame, None), (roi_frame, None)]
        capture.grab_client.return_value = full_frame
        capture.window_snapshot = (101, (0, 0, 1280, 720), (20, 10, 160, 160))

        tracker = Mock()
        tracker.visible = True
        tracker.region = "xysg"
        tracker.step.side_effect = [
            (Fix("xysg", 100.0, 200.0, 0.9, 1.0), "已定位", "track"),
            (None, "搜索中", None),
        ]

        with (patch.object(app, "Tracker", return_value=tracker),
              patch.object(app, "detect_mount_state", return_value=MountState(True, True)),
              patch.object(app, "analyze_catch_frame", return_value=CatchFrame(False)),
              patch.object(app, "estimate_heading", return_value=0.0),
              patch.object(app, "perf_counter", side_effect=[1.0, 1.01, 1.02, 1.4, 1.41, 1.42])):
            worker.track(capture, Mock(), Mock())

        mount_events = [payload for evt, payload in worker.drain() if evt == "mount_state"]
        self.assertEqual(mount_events, [MountState(True, True), MountState(False, False)])


if __name__ == "__main__":
    unittest.main()
