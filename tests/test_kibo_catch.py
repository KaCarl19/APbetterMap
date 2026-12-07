from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from bsm.kibo_catch import (
    CatchFrame,
    CatchMonitor,
    WinOcr,
    _enhance_dark_text,
    _enhance_white_text,
    analyze_catch_frame,
    detect_rainbow_talent,
)


def _make_catch_canvas(w=1280, h=720, rainbow=False, gold_only=False, bg=(170, 140, 150)):
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    # Bright pale bottom panel.
    img[int(h * 0.66):, :] = (232, 222, 228)
    # Centered green power pill.
    cv2.rectangle(
        img,
        (int(w * 0.43), int(h * 0.55)),
        (int(w * 0.57), int(h * 0.61)),
        (115, 190, 95),
        -1,
    )
    if rainbow or gold_only:
        cx = int(w / 2 + 0.24 * h)
        cy = int(0.28 * h)
        r = int(0.026 * h)
        cv2.circle(img, (cx, cy), r + 3, (255, 255, 255), -1)
        if rainbow:
            # Multi-hue 3-star rainbow arcs around the talent badge.
            colors = [
                (90, 110, 255),   # coral/red
                (100, 210, 255),  # orange/yellow
                (255, 210, 90),   # cyan/sky
                (245, 140, 165),  # blue/lavender
                (200, 120, 255),  # pink/magenta
            ]
            for idx, col in enumerate(colors):
                start_ang = idx * 72
                cv2.ellipse(img, (cx, cy), (r, r), 0, start_ang, start_ang + 70, col, 4)
        else:
            cv2.circle(img, (cx, cy), r, (100, 210, 245), 4)
    return img


class KiboCatchTests(unittest.TestCase):
    def test_recognition_disables_after_five_consecutive_failures(self):
        class Engine:
            max_image_dimension = 1000

            async def recognize_async(self, bitmap):
                return recognize(bitmap)

        recognize = Mock(side_effect=[RuntimeError("winrt")] * 4
                         + [SimpleNamespace(lines=[SimpleNamespace(text="星 彩")])]
                         + [RuntimeError("winrt")] * 5)
        ocr = WinOcr()
        ocr._engine = Engine()
        ocr._bitmap = Mock(create_copy_from_buffer=lambda *_: nullcontext(None)), None, None
        ocr._buffer = Mock()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        with self.assertLogs(level="WARNING") as logs:
            for _ in range(4):
                self.assertEqual(ocr.recognize(frame), "")
                self.assertFalse(ocr.unavailable)
            self.assertEqual(ocr.recognize(frame), "星彩")
            for _ in range(4):
                self.assertEqual(ocr.recognize(frame), "")
                self.assertFalse(ocr.unavailable)
            self.assertEqual(ocr.recognize(frame), "")
            self.assertTrue(ocr.unavailable)
            self.assertEqual(ocr.recognize(frame), "")
        self.assertEqual(recognize.call_count, 10)
        self.assertEqual(sum(bool(record.exc_info) for record in logs.records), 2)

    def test_rejects_dark_and_non_catch_screens(self):
        dark = np.full((720, 1280, 3), 30, dtype=np.uint8)
        self.assertFalse(analyze_catch_frame(dark, ocr_fn=lambda _: "异色小夜蝠").is_catch_screen)

        bright_without_keywords = np.full((720, 1280, 3), 230, dtype=np.uint8)
        self.assertFalse(analyze_catch_frame(bright_without_keywords, ocr_fn=lambda _: "").is_catch_screen)

        kibo_house_rainbow = _make_catch_canvas(rainbow=True)
        self.assertFalse(analyze_catch_frame(
            kibo_house_rainbow,
            ocr_fn=lambda crop: "放生 整理 总评" if crop.shape[1] > 600 else "60 星彩森彩灵蝶",
        ).is_catch_screen)
        self.assertFalse(analyze_catch_frame(
            kibo_house_rainbow,
            ocr_fn=lambda crop: "奇波小屋 放生" if crop.shape[1] > 600 else "",
        ).is_catch_screen)

    def test_precheck_skips_ocr_and_missing_winrt_logs_once(self):
        recognize = Mock()
        analyze_catch_frame(np.zeros((720, 1280, 3), dtype=np.uint8), recognize)
        recognize.assert_not_called()
        engine = WinOcr()
        with patch.dict("sys.modules", {"winrt.windows.media.ocr": None}), self.assertLogs(level="WARNING") as log:
            engine.initialize()
            engine.initialize()
        self.assertTrue(engine.unavailable)
        self.assertEqual(len(log.output), 1)
        self.assertIn("已停用自动抓捕识别", log.output[0])

    def test_detects_normal_variant_star_and_rainbow_talent(self):
        def fake_ocr(tl_text, bot_text="一键放生 选择小屋"):
            return lambda crop: bot_text if crop.shape[1] > 600 else tl_text

        normal_img = _make_catch_canvas(gold_only=True)
        res_norm = analyze_catch_frame(normal_img, ocr_fn=fake_ocr("60 小夜蝠"))
        self.assertTrue(res_norm.is_catch_screen)
        self.assertFalse(res_norm.is_special)

        variant_img = _make_catch_canvas(gold_only=True)
        res_var = analyze_catch_frame(variant_img, ocr_fn=fake_ocr("61 异色小夜蝠"))
        self.assertTrue(res_var.is_catch_screen)
        self.assertTrue(res_var.is_special)
        self.assertEqual(res_var.prefix, "异色")
        self.assertEqual(res_var.name, "异色小夜蝠")
        self.assertFalse(res_var.shiny)

        star_img = _make_catch_canvas(rainbow=True)
        res_star = analyze_catch_frame(star_img, ocr_fn=fake_ocr("61 星彩小夜蝠"))
        self.assertTrue(res_star.is_catch_screen)
        self.assertTrue(res_star.is_special)
        self.assertEqual(res_star.prefix, "星彩")
        self.assertTrue(res_star.shiny)

        rainbow_only = _make_catch_canvas(rainbow=True)
        self.assertTrue(detect_rainbow_talent(rainbow_only))
        self.assertFalse(detect_rainbow_talent(_make_catch_canvas(gold_only=True)))

    def test_catch_monitor_deduplicates_and_upgrades_shiny(self):
        monitor = CatchMonitor(cooldown_seconds=5.0)
        first = CatchFrame(True, True, prefix="异色", name="异色小夜蝠", shiny=False)
        action = monitor.evaluate(first, now=10.0)
        self.assertEqual(action[0], "new")
        monitor.bind_id("c1")

        # Same frame repeated -> no duplicate.
        self.assertIsNone(monitor.evaluate(first, now=10.8))

        # Rainbow talent finishes animating in -> upgrades c1 instead of adding c2.
        monitor.observe_absent()
        upgraded = CatchFrame(True, True, prefix="异色", name="异色小夜蝠", shiny=True)
        up_action = monitor.evaluate(upgraded, now=11.6)
        self.assertEqual(up_action, ("upgrade", "c1", upgraded))

        # Two absent frames reset session so a later catch records cleanly.
        self.assertIsNone(monitor.evaluate(CatchFrame(False), now=12.5))
        self.assertIsNone(monitor.evaluate(CatchFrame(False), now=13.3))
        second = CatchFrame(True, True, prefix="星彩", name="星彩咩咩", shiny=True)
        self.assertEqual(monitor.evaluate(second, now=16.0)[0], "new")

    def test_detects_rainbow_across_resolutions_on_purple_bg_and_enhances_text(self):
        for w, h in ((1280, 720), (1920, 1080), (2560, 1440)):
            purple_rainbow = _make_catch_canvas(w=w, h=h, rainbow=True, bg=(185, 130, 160))
            self.assertTrue(detect_rainbow_talent(purple_rainbow), msg=f"failed rainbow at {w}x{h}")
            purple_gold = _make_catch_canvas(w=w, h=h, gold_only=True, bg=(185, 130, 160))
            self.assertFalse(detect_rainbow_talent(purple_gold), msg=f"false positive gold at {w}x{h}")

        tl_crop = np.full((48, 320, 3), (130, 185, 150), dtype=np.uint8)
        cv2.putText(tl_crop, "51/60", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)
        enh_tl = _enhance_white_text(tl_crop)
        self.assertEqual(enh_tl.ndim, 3)
        self.assertGreater(enh_tl.shape[0], tl_crop.shape[0])
        self.assertLess(int(enh_tl.min()), 10)
        self.assertGreater(int(enh_tl.max()), 245)

        bot_crop = np.full((120, 600, 3), (232, 222, 228), dtype=np.uint8)
        cv2.putText(bot_crop, "CLOSE", (200, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 70, 70), 2)
        enh_bot = _enhance_dark_text(bot_crop)
        self.assertEqual(enh_bot.shape[:2], (240, 1200))


if __name__ == "__main__":
    unittest.main()
