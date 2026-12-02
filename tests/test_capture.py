import unittest
from unittest.mock import patch

import numpy as np

from bsm import capture


def _make_capture():
    with (patch("mss.mss") as mss_cls,
          patch.object(capture, "load", return_value={"calibration": {"1280x720": [195, 165, 140]}})):
        cap = capture.Capture()
    return cap, mss_cls.return_value


class CaptureTests(unittest.TestCase):
    def test_window_only_capture_succeeds_when_occluded_and_unfocused(self):
        cap, mss_inst = _make_capture()
        client_img = np.full((720, 1280, 3), 90, dtype=np.uint8)
        client_img[30:60, 50:80] = (10, 200, 40)

        with (patch.object(capture, "find_game", return_value=111),
              patch.object(capture, "window_client", return_value=(100, 50, 1280, 720)),
              patch.object(capture, "foreground", return_value=999),
              patch.object(capture, "window_from_point", return_value=999),
              patch.object(capture, "ancestor", return_value=999),
              patch.object(capture, "perf_counter", return_value=10.1),
              patch.object(cap, "_grab_window_client", return_value=client_img)):
            frame, state = cap.grab(10.0)
            self.assertIsNone(state)
            self.assertIsNotNone(frame)
            self.assertEqual(cap.window_snapshot[0], 111)
            self.assertEqual(cap.window_snapshot[1], (100, 50, 1280, 720))
            mss_inst.grab.assert_not_called()

            # grab_client reuses cached window-only frame without extra capture or foreground check
            with patch.object(cap, "_grab_window_client") as second_grab:
                full = cap.grab_client()
            second_grab.assert_not_called()
            self.assertIs(full, client_img)

            # report tracks invisible_since even when game is unfocused because PrintWindow is verified
            cap.report("小地图不可见", 11.0)
            self.assertEqual(cap.invisible_since, 11.0)
        cap.close()

    def test_black_printwindow_falls_back_to_mss_with_backoff(self):
        cap, _ = _make_capture()
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        real_crop = np.full((310, 310, 3), 140, dtype=np.uint8)

        with (patch.object(capture, "find_game", return_value=111),
              patch.object(capture, "window_client", return_value=(0, 0, 1280, 720)),
              patch.object(capture, "foreground", return_value=111),
              patch.object(capture, "window_from_point", return_value=111),
              patch.object(capture, "ancestor", return_value=111),
              patch.object(cap, "_grab_window_client", return_value=black) as pw_mock,
              patch.object(cap, "_grab", return_value=real_crop) as mss_mock):
            for t in (10.0, 10.2, 10.4):
                frame, state = cap.grab(t)
                self.assertIsNone(state)
                self.assertIsNotNone(frame)
            self.assertEqual(pw_mock.call_count, 3)
            self.assertGreater(cap._pw_disabled_until, 14.0)
            calls_before_backoff = mss_mock.call_count

            # During 5s backoff window, PrintWindow is skipped and mss serves frames directly
            frame, state = cap.grab(11.0)
            self.assertIsNone(state)
            self.assertEqual(pw_mock.call_count, 3)
            self.assertEqual(mss_mock.call_count, calls_before_backoff + 1)
        cap.close()

    def test_genuine_black_loading_screen_keeps_printwindow_verified(self):
        cap, _ = _make_capture()
        good_img = np.full((720, 1280, 3), 110, dtype=np.uint8)
        black_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        black_crop = np.zeros((310, 310, 3), dtype=np.uint8)

        with (patch.object(capture, "find_game", return_value=111),
              patch.object(capture, "window_client", return_value=(0, 0, 1280, 720)),
              patch.object(capture, "foreground", return_value=111),
              patch.object(capture, "window_from_point", return_value=111),
              patch.object(capture, "ancestor", return_value=111)):
            with patch.object(cap, "_grab_window_client", return_value=good_img):
                cap.grab(10.0)
            self.assertTrue(cap._pw_verified)

            with (patch.object(cap, "_grab_window_client", return_value=black_img),
                  patch.object(cap, "_grab", return_value=black_crop)):
                for t in (10.2, 10.4, 10.6, 10.8):
                    frame, state = cap.grab(t)
                    self.assertIsNone(state)
                    self.assertFalse(frame.any())
            self.assertTrue(cap._pw_verified)
            self.assertEqual(cap._pw_disabled_until, 0.0)
        cap.close()


if __name__ == "__main__":
    unittest.main()
