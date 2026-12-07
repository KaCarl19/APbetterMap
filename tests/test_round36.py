import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import app
from bsm import special_kibo
from bsm.store import sanitize
from bsm.ui import MapWindow, SPECIAL_KIBO_MESSAGE, SPECIAL_KIBO_NOTICE_SECONDS


def synthetic_icon():
    hsv = np.zeros((38, 38, 3), dtype=np.uint8)
    cv2.circle(hsv, (18, 19), 14, (130, 220, 240), -1)
    cv2.rectangle(hsv, (10, 8), (22, 15), (20, 230, 250), -1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def minimap(template, scale=1):
    width, height = special_kibo.FRAME_SIZE
    frame = np.zeros((round(height * scale), round(width * scale), 3), dtype=np.uint8)
    frame[:, :, 1] = np.random.default_rng(36).integers(90, 150, size=frame.shape[:2])
    if template is not None:
        size = round(template.shape[0] * scale)
        icon = cv2.resize(template, (size, size), interpolation=cv2.INTER_AREA)
        frame[40:40 + size, 75:75 + size] = icon
    return frame


class Round36Tests(unittest.TestCase):
    def test_monitor_requires_two_recent_hits_and_full_quiet_period(self):
        monitor = special_kibo.SpecialKiboMonitor()
        self.assertFalse(monitor.update(True, 0))
        self.assertFalse(monitor.update(False, 1))
        self.assertFalse(monitor.update(True, 4))
        self.assertTrue(monitor.update(True, 7))
        for now in range(8, 130):
            self.assertFalse(monitor.update(True, now))
        self.assertFalse(monitor.update(True, 188))
        self.assertFalse(monitor.update(False, 248))
        self.assertFalse(monitor.update(True, 248))
        self.assertTrue(monitor.update(True, 249))

    def test_detection_at_reference_and_scaled_sizes(self):
        template = synthetic_icon()
        for scale in (1, .75):
            with self.subTest(scale=scale):
                self.assertTrue(special_kibo.detect(minimap(template, scale), template))

    def test_detection_rejects_plain_green_and_grey(self):
        template = synthetic_icon()
        plain = np.zeros_like(minimap(template))
        self.assertFalse(special_kibo.detect(plain, template))
        self.assertFalse(special_kibo.detect(minimap(None), template))
        grey = cv2.cvtColor(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        hit, score = special_kibo.detect_score(minimap(grey), template)
        self.assertGreaterEqual(score, special_kibo.MIN_SCORE)
        self.assertFalse(hit)

    def test_worker_setting_and_throttle(self):
        for enabled, visible in ((False, True), (True, True), (True, False)):
            with self.subTest(enabled=enabled, visible=visible):
                worker = app.LiveWorker(10, None)
                worker.special_kibo_enabled = enabled
                worker.stop = Mock()
                worker.stop.is_set.side_effect = [False, False, False, True]
                capture = Mock(window_snapshot=(1, None, None), client_key=None, circle=None,
                               circle_source="default", is_foreground=False)
                capture.grab.return_value = minimap(synthetic_icon()), None
                tracker = Mock(visible=visible, matchable=False, step=Mock(return_value=(None, "跟踪中", None)))
                with (patch.object(app, "perf_counter", side_effect=[0] * 3 + [.1] * 3 + [.25] * 3),
                      patch.object(app, "SweepSampler"),
                      patch.object(app, "Tracker", return_value=tracker),
                      patch.object(special_kibo, "load_template", return_value=synthetic_icon()) as load,
                      patch.object(special_kibo, "detect_score", wraps=special_kibo.detect_score) as detect):
                    worker.track(capture, Mock(levels={}), Mock())
                alerts = [event for event in worker.drain() if event[0] == "special_kibo"]
                self.assertEqual(alerts, [("special_kibo", .25)] if enabled and visible else [])
                self.assertEqual(detect.call_count, 2 if enabled and visible else 0)
                self.assertEqual(load.call_count, int(enabled and visible))

    def test_color_valid_icon_survives_stronger_grayscale_peak(self):
        template = synthetic_icon()
        frame = minimap(template)
        grey = cv2.cvtColor(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        frame[120:158, 150:188] = grey
        scores = np.zeros((253, 273), np.float32)
        scores[120, 150], scores[40, 75] = .99, .90
        with patch.object(cv2, "matchTemplate", return_value=scores):
            hit, score = special_kibo.detect_score(frame, template)
        self.assertTrue(hit)
        self.assertAlmostEqual(score, .90)

    def test_store_migrates_missing_settings_and_preserves_explicit_false(self):
        old = sanitize({"auto_done": False})
        self.assertTrue(old["special_kibo"])
        self.assertTrue(old["special_kibo_sound"])
        saved = sanitize({"special_kibo": False, "special_kibo_sound": False})
        self.assertFalse(saved["special_kibo"])
        self.assertFalse(saved["special_kibo_sound"])

    def test_desktop_notices_and_sound_toggle(self):
        window = Mock(special_kibo_until=0)
        window.store.data = sanitize({})
        sound = Mock()
        with patch.dict("sys.modules", winsound=sound), patch("bsm.ui.perf_counter", return_value=10):
            MapWindow.show_special_kibo(window, 10)
            window.tracking_notice.assert_called_once_with(SPECIAL_KIBO_MESSAGE)
            window.overlay.show_toast.assert_called_once_with(
                SPECIAL_KIBO_MESSAGE, 10 + SPECIAL_KIBO_NOTICE_SECONDS)
            window.play_alert_sound.assert_called_once_with()
            window.store.data["special_kibo_sound"] = False
            MapWindow.show_special_kibo(window, 10)
            self.assertEqual(window.tracking_notice.call_count, 2)
            self.assertEqual(window.play_alert_sound.call_count, 1)
