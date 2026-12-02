import unittest

import cv2
import numpy as np

from bsm.mount import MountMonitor, MountState, detect_mount_state


def _draw_circle_slot(img, dx_h, cy_h, *, dark_bg=40, ring_v=None, icon=None):
    h, w = img.shape[:2]
    cx, cy = int(round(w - dx_h * h)), int(round(cy_h * h))
    r_disc = max(7, int(round(0.029 * h)))
    r_in = max(6, int(round(0.023 * h)))
    cv2.circle(img, (cx, cy), r_disc, (dark_bg, dark_bg, dark_bg), -1)
    if ring_v is not None:
        cv2.circle(img, (cx, cy), int(round(0.031 * h)), (ring_v, ring_v, ring_v), max(2, int(round(0.004 * h))))
    if icon == "wing":
        cv2.ellipse(img, (cx, cy), (int(r_in * 0.78), int(r_in * 0.35)), -20, 0, 360, (240, 240, 240), -1)
    elif icon == "digit":
        dw = max(2, int(round(r_in * 0.28)))
        cv2.rectangle(img, (cx - dw, cy - int(r_in * 0.48)), (cx + dw, cy + int(r_in * 0.48)), (220, 220, 220), -1)
    elif icon == "bright":
        cv2.circle(img, (cx, cy), int(r_in * 0.65), (235, 235, 235), -1)


def _draw_keycap(img, dx_h, label="Shift"):
    h, w = img.shape[:2]
    cx = int(round(w - dx_h * h))
    y = int(round(0.975 * h))
    scale = max(0.35, h / 1440.0 * 0.85)
    cv2.putText(img, label, (cx - int(0.022 * h), y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2)


def _make_mounted_canvas(w=1280, h=720, dash_ready=True):
    img = np.full((h, w, 3), (85, 115, 70), dtype=np.uint8)
    _draw_circle_slot(img, 0.068, 0.922, dark_bg=45, ring_v=None, icon="bright")
    _draw_circle_slot(img, 0.152, 0.925, dark_bg=38, ring_v=None, icon="wing" if dash_ready else "digit")
    _draw_circle_slot(img, 0.225, 0.925, dark_bg=45, ring_v=None, icon=None)
    _draw_keycap(img, 0.152, "Shift")
    _draw_keycap(img, 0.225, "Space")
    return img


def _make_unmounted_canvas(w=1280, h=720):
    img = np.full((h, w, 3), (95, 130, 80), dtype=np.uint8)
    _draw_circle_slot(img, 0.068, 0.922, dark_bg=110, ring_v=230, icon="bright")
    _draw_circle_slot(img, 0.152, 0.925, dark_bg=115, ring_v=210, icon="bright")
    _draw_circle_slot(img, 0.225, 0.925, dark_bg=120, ring_v=210, icon="bright")
    _draw_circle_slot(img, 0.308, 0.926, dark_bg=125, ring_v=None, icon="bright")
    _draw_keycap(img, 0.068, "R")
    _draw_keycap(img, 0.152, "E")
    _draw_keycap(img, 0.225, "Q")
    _draw_keycap(img, 0.308, "Shift")
    return img


class MountTests(unittest.TestCase):
    def test_detects_mounted_ready_cooldown_and_unmounted(self):
        for w, h in ((1024, 640), (1920, 1080), (2560, 1440)):
            self.assertEqual(detect_mount_state(_make_mounted_canvas(w, h, dash_ready=True)), MountState(True, True))
            self.assertEqual(detect_mount_state(_make_mounted_canvas(w, h, dash_ready=False)), MountState(True, False))
            self.assertEqual(detect_mount_state(_make_unmounted_canvas(w, h)), MountState(False, False))

        self.assertEqual(detect_mount_state(np.zeros((720, 1280, 3), dtype=np.uint8)), MountState(False, False))
        self.assertEqual(detect_mount_state(np.full((720, 1280, 3), 240, dtype=np.uint8)), MountState(False, False))

    def test_mount_monitor_debounce_and_reset(self):
        mon = MountMonitor(drop_frames=2)
        self.assertEqual(mon.update(MountState(True, True)), MountState(True, True))
        # Single non-mount frame holds mounted=True (clears dash_ready for safety).
        self.assertEqual(mon.update(MountState(False, False)), MountState(True, False))
        # Second consecutive non-mount frame drops mounted=False.
        self.assertEqual(mon.update(MountState(False, False)), MountState(False, False))

        mon.update(MountState(True, False))
        mon.reset()
        self.assertEqual(mon.state, MountState(False, False))


if __name__ == "__main__":
    unittest.main()
