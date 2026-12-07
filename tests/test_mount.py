import unittest

import cv2
import numpy as np

from bsm.mount import MountMonitor, MountState, detect_mount_state, mount_crop


class FlightMountTests(unittest.TestCase):
    def test_vertical_flight_keycaps(self):
        for width, height in ((2560, 1440), (1920, 1080)):
            x, y = mount_crop(width, height)
            crop = np.zeros((height - y, width - x, 3), np.uint8)
            right = round(.30 * height)
            for i, fraction in enumerate((.061, .044, .020, .020, .020, .020)):
                top = round((.056 + i * .035) * height)
                crop[top:top + round(.020 * height), right - round(fraction * height):right] = 245
            self.assertEqual(detect_mount_state(crop, (width, height)), MountState(True))
            crop[round(.22 * height):] = 0
            self.assertIsNone(detect_mount_state(crop, (width, height)))


RIDE_KEYS = ((.250, "Space", .037), (.171, "Shift", .029), (.075, "E", .007))
FOOT_KEYS = ((.342, "Shift", .029), (.256, "Q", .010), (.165, "E", .007), (.074, "R", .008))


def _draw_keycap(img, dx_h, label, text_w):
    """深色胶囊 + 白字，文字宽度按真实界面比例缩放。"""
    h, w = img.shape[:2]
    cx, cy = w - dx_h * h, .9685 * h
    pill_w = max(text_w + .012, .024) * h
    cv2.rectangle(img, (round(cx - pill_w / 2), round(cy - .011 * h)), (round(cx + pill_w / 2), round(cy + .011 * h)),
                  (60, 55, 55), -1)
    thick = max(1, round(h / 900))
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, thick)
    scale = text_w * h / max(1, tw)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(img, label, (round(cx - tw / 2), round(cy + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (245, 245, 245), thick, cv2.LINE_AA)


def _canvas(w, h, keys, bg=(85, 115, 70)):
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    for dx, label, text_w in keys:
        cv2.circle(img, (round(w - dx * h), round(.918 * h)), round(.029 * h), (45, 40, 40), -1)
        _draw_keycap(img, dx, label, text_w)
    return img


class MountTests(unittest.TestCase):
    def test_riding_and_walking_hud_on_various_sizes_and_backgrounds(self):
        for w, h in ((1024, 640), (1280, 720), (1920, 1080), (2560, 1440), (3440, 1440)):
            for bg in ((85, 115, 70), (200, 170, 245), (120, 200, 230)):  # 草地 / 粉色花丛 / 沙地
                with self.subTest(size=(w, h), bg=bg):
                    riding, walking = _canvas(w, h, RIDE_KEYS, bg), _canvas(w, h, FOOT_KEYS, bg)
                    self.assertEqual(detect_mount_state(riding), MountState(True))
                    self.assertEqual(detect_mount_state(walking), MountState(False))
                    x, y = mount_crop(w, h)
                    self.assertEqual(detect_mount_state(riding[y:, x:], (w, h)), MountState(True))
                    self.assertEqual(detect_mount_state(walking[y:, x:], (w, h)), MountState(False))

    def test_unreadable_hud_returns_none(self):
        self.assertIsNone(detect_mount_state(None))
        self.assertIsNone(detect_mount_state(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(detect_mount_state(np.full((720, 1280, 3), 240, dtype=np.uint8)))
        self.assertIsNone(detect_mount_state(np.zeros((100, 150, 3), dtype=np.uint8)))
        # 只剩一个胶囊（被特效挡住一半）时不下结论。
        self.assertIsNone(detect_mount_state(_canvas(1920, 1080, RIDE_KEYS[:1])))
        # 世界地图标题这类横贯整行的文字：两个胶囊之间也有字，不能当成 Q / E。
        banner = _canvas(1280, 720, ())
        for dx in (.31, .27, .25, .21, .17):
            _draw_keycap(banner, dx, "W", .010)
        self.assertIsNone(detect_mount_state(banner))

    def test_mount_monitor_debounce_and_reset(self):
        mon = MountMonitor(drop_frames=2)
        self.assertEqual(mon.update(MountState(True)), MountState(True))
        # Single non-mount frame holds mounted=True.
        self.assertEqual(mon.update(MountState()), MountState(True))
        # Second consecutive non-mount frame drops mounted=False.
        self.assertEqual(mon.update(MountState()), MountState())

        mon.update(MountState(True))
        mon.reset()
        self.assertEqual(mon.state, MountState())


if __name__ == "__main__":
    unittest.main()
