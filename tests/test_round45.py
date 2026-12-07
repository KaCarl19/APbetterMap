"""Manual walk/ride override and mount re-detection."""
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

from app import SweepSampler
from bsm.mount import MountState
from bsm.ui import MOVE_MODES, MapWindow


class MoveModeTests(unittest.TestCase):
    def window(self):
        window = MapWindow.__new__(MapWindow)
        window.move_mode, window.detected_mounted = "auto", False
        window.move_picker, window.move_info, window.status = MagicMock(), MagicMock(), MagicMock()
        window.worker = SimpleNamespace(mount_reset=Event())
        return window

    def test_manual_override_wins_over_detection(self):
        window = self.window()
        window.detected_mounted = False
        window.set_move_mode("mount")
        self.assertTrue(window.effective_mounted())
        window.detected_mounted = True
        window.set_move_mode("foot")
        self.assertFalse(window.effective_mounted())
        window.set_move_mode("auto")
        self.assertTrue(window.effective_mounted())
        self.assertEqual([key for key, _ in MOVE_MODES], ["auto", "foot", "mount"])

    def test_redetect_returns_to_auto_and_signals_worker(self):
        window = self.window()
        window.detected_mounted = True
        window.set_move_mode("foot")
        window.redetect_mount()
        self.assertEqual(window.move_mode, "auto")
        # 不再先假设成步行：显示「识别中」，等游戏回到前台再更新。
        self.assertTrue(window.mount_pending)
        self.assertTrue(window.worker.mount_reset.is_set())
        window.move_info.configure.assert_called_with(text="当前：识别中…（切回游戏后自动识别）")
        window.update_detected_mount(True)
        self.assertFalse(window.mount_pending)
        window.move_info.configure.assert_called_with(text="当前：骑乘（自动识别）")


class SamplerResetTests(unittest.TestCase):
    def test_reset_request_clears_debounced_mount_state(self):
        sampler = SweepSampler.__new__(SweepSampler)
        sampler.mount = MagicMock()
        sampler.reset_request = Event()
        sampler.reset_request.set()
        sampler.next_mount = 99
        sampler.context = None
        sampler.active = False
        sampler.capture = SimpleNamespace(character_keys=lambda: None)
        sampler.reset = MagicMock()
        sampler.sample(0, (1, None, None), None, 0)
        sampler.mount.reset.assert_called_once_with()
        self.assertFalse(sampler.reset_request.is_set())

    def test_unreadable_hud_keeps_previous_mount_state(self):
        import numpy as np
        from unittest.mock import patch
        from queue import SimpleQueue
        import app
        from bsm.mount import MountState
        capture = MagicMock()
        capture.cloud = False
        capture.grab_client.return_value = np.zeros((10, 10, 3), np.uint8)
        sampler = app.SweepSampler(capture, SimpleQueue())
        sampler.ocr = MagicMock(unavailable=True)  # 无 OCR 时走形状判断
        snapshot = (101, (0, 0, 1280, 720), (20, 10, 160, 160))
        fix = MagicMock()
        results = iter([MountState(True), None, None, MountState(False), MountState(False)])
        with patch.object(app, "detect_mount_state", side_effect=lambda *a: next(results)):
            seen = []
            for t in range(5):
                sampler.sample(t * 10, snapshot, fix, 1)
                seen.append(sampler.mount.state.mounted)
        self.assertEqual(seen, [True, True, True, True, False])



class FocusLossTests(unittest.TestCase):
    """切到地图软件（点页签、点重新识别）时游戏失去焦点：骑乘状态不能被清成步行，扫图关着也要识别。"""

    def sampler(self):
        import numpy as np
        from queue import SimpleQueue
        capture = MagicMock()
        capture.cloud = False
        capture.is_foreground = True
        capture.grab_client.return_value = np.zeros((10, 10, 3), np.uint8)
        sampler = SweepSampler(capture, SimpleQueue())
        sampler.ocr = MagicMock(unavailable=True)  # 无 OCR 时走形状判断
        return sampler

    def events(self, sampler):
        out = []
        while not sampler.events.empty():
            out.append(sampler.events.get_nowait())
        return out

    def test_detects_without_sweep_recording_and_survives_focus_loss(self):
        from unittest.mock import patch
        import app
        sampler = self.sampler()
        snapshot = (101, (0, 0, 1280, 720), (20, 10, 160, 160))
        fix = MagicMock()
        results = iter([MountState(True), None, None, None])
        with patch.object(app, "detect_mount_state", side_effect=lambda *a: next(results)):
            sampler.sample(0, snapshot, fix, 1, recording=False)  # 扫图关着
            self.assertIn(("mount_state", (1, True)), self.events(sampler))
            sampler.capture.is_foreground = False                  # 点了地图软件
            sampler.sample(1, snapshot, fix, 1, recording=False)
            sampler.reset(keep_mount=True)                         # 工作线程的失焦处理
            self.assertTrue(sampler.mount.state.mounted)
            sampler.capture.is_foreground = True                   # 回到游戏，按键暂时看不清
            sampler.sample(2, snapshot, fix, 1, recording=False)
        self.assertTrue(sampler.mount.state.mounted)
        self.assertEqual(self.events(sampler), [])  # 状态没变，不重复发

    def test_redetect_while_unfocused_waits_then_reports(self):
        from unittest.mock import patch
        import app
        sampler = self.sampler()
        sampler.reset_request = Event()
        snapshot = (101, (0, 0, 1280, 720), (20, 10, 160, 160))
        fix = MagicMock()
        results = iter([MountState(True), MountState(True)])
        with patch.object(app, "detect_mount_state", side_effect=lambda *a: next(results)):
            sampler.sample(0, snapshot, fix, 1, recording=False)
            self.events(sampler)
            sampler.capture.is_foreground = False
            sampler.reset_request.set()                            # 在地图软件里点「重新识别」
            sampler.sample(1, snapshot, fix, 1, recording=False)
            self.assertFalse(sampler.reset_request.is_set())
            sampler.capture.is_foreground = True
            sampler.sample(2, snapshot, fix, 1, recording=False)
        self.assertEqual(self.events(sampler), [("mount_state", (1, True))])


if __name__ == "__main__":
    unittest.main()
