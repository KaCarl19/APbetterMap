"""抓捕结算画面识别：WinRT 中文 OCR 识别左上角「异色 / 星彩」前缀 + OpenCV 识别右侧三星彩色天赋（闪光）。"""
import asyncio
from dataclasses import dataclass
import logging
import re
import sys
from threading import Lock

import cv2
import numpy as np

PREFIX_PATTERN = re.compile(r"(异色|星彩)([\u4e00-\u9fff]{1,10})?")
CATCH_KEYWORDS = ("放生", "小屋", "点击空白", "空白区域", "查看详情", "家园")


@dataclass(frozen=True)
class CatchFrame:
    is_catch_screen: bool
    is_special: bool = False
    prefix: str = ""
    name: str = ""
    shiny: bool = False


class WinOcr:
    """进程内 Windows WinRT 简体中文 OCR 封装（线程安全，失败时安全退回空字符串）。"""

    def __init__(self):
        self._lock = Lock()
        self._engine = None
        self._loop = None
        self._failed = False

    def _ensure_engine(self):
        if self._failed:
            return None
        if self._engine is not None:
            return self._engine
        if sys.platform != "win32":
            self._failed = True
            return None
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine

            engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
            if engine is None:
                engine = OcrEngine.try_create_from_user_profile_languages()
            if engine is None:
                self._failed = True
                logging.warning("Windows 中文 OCR 不可用，自动抓捕统计将仅依赖人工或图像特征")
                return None
            self._engine = engine
            self._loop = asyncio.new_event_loop()
            return engine
        except Exception:  # noqa: BLE001
            self._failed = True
            logging.warning("初始化 WinRT OCR 失败", exc_info=True)
            return None

    def recognize(self, bgr):
        if bgr is None or bgr.size == 0:
            return ""
        with self._lock:
            engine = self._ensure_engine()
            if engine is None:
                return ""
            try:
                from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
                from winrt.windows.security.cryptography import CryptographicBuffer

                h, w = bgr.shape[:2]
                if h < 120:
                    scale = 2 if h >= 60 else 3
                    bgr = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
                    h, w = bgr.shape[:2]
                bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
                buf = CryptographicBuffer.create_from_byte_array(bgra.tobytes())
                bmp = SoftwareBitmap.create_copy_from_buffer(
                    buf, BitmapPixelFormat.BGRA8, w, h, BitmapAlphaMode.PREMULTIPLIED
                )
                result = self._loop.run_until_complete(engine.recognize_async(bmp))
                return " ".join(line.text.replace(" ", "") for line in result.lines)
            except Exception:  # noqa: BLE001
                logging.debug("OCR 识别失败", exc_info=True)
                return ""


_DEFAULT_OCR = WinOcr()


def default_ocr(bgr):
    return _DEFAULT_OCR.recognize(bgr)


def _is_rainbow_circle(patch_bgr, cx, cy, radius):
    ph, pw = patch_bgr.shape[:2]
    yy, xx = np.ogrid[:ph, :pw]
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    area = int(circle.sum())
    if area < 40:
        return False

    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if float(v_ch[circle].mean()) < 165.0:
        return False

    sat = circle & (s_ch > 35) & (v_ch > 140)
    hues = h_ch[sat]
    if hues.size < max(40, area * 0.12):
        return False

    bins = np.bincount(hues // 15, minlength=12)
    active_bins = int((bins >= max(6, area * 0.008)).sum())
    warm_rp = int(((h_ch < 15) | (h_ch >= 150))[sat].sum())
    cool = int(((h_ch >= 75) & (h_ch < 140))[sat].sum())
    if active_bins < 4:
        return False
    min_side = max(16, area * 0.03)
    if warm_rp < min_side or cool < min_side:
        return False
    return min(warm_rp, cool) / max(warm_rp, cool) >= 0.25


def detect_rainbow_talent(frame_bgr):
    """检测抓捕画面右侧天赋区是否存在三星彩色天赋徽章（闪光）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    cx = w / 2.0
    rx1 = max(0, int(cx + 0.10 * h))
    rx2 = min(w, int(cx + 0.56 * h))
    ry1 = int(0.18 * h)
    ry2 = min(h, int(0.60 * h))
    if rx2 - rx1 < 24 or ry2 - ry1 < 24:
        return False

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    min_r = max(8, int(0.018 * h))
    max_r = max(min_r + 4, int(0.038 * h))
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1.5),
        cv2.HOUGH_GRADIENT,
        1.2,
        max(16, int(0.05 * h)),
        param1=60,
        param2=20,
        minRadius=min_r,
        maxRadius=max_r,
    )
    candidates = []
    if circles is not None:
        for cx_r, cy_r, r in circles[0]:
            candidates.append((int(round(cx_r)), int(round(cy_r)), max(min_r, int(round(r * 1.2)))))

    # 兜底：若 Hough 未检测到圆，则检查高饱和高亮连通块
    if not candidates:
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        blob = ((hsv_roi[:, :, 1] > 45) & (hsv_roi[:, :, 2] > 180)).astype(np.uint8) * 255
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(blob)
        fallback_r = max(10, int(0.025 * h))
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= max(20, int(0.0005 * h * h)):
                candidates.append((int(round(centroids[i][0])), int(round(centroids[i][1])), fallback_r))

    rh, rw = roi.shape[:2]
    for px, py, pr in candidates:
        x1, y1 = max(0, px - pr), max(0, py - pr)
        x2, y2 = min(rw, px + pr + 1), min(rh, py + pr + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        if _is_rainbow_circle(roi[y1:y2, x1:x2], px - x1, py - y1, pr):
            return True
    return False


def _has_bottom_white_panel(frame_bgr):
    h, w = frame_bgr.shape[:2]
    panel = frame_bgr[int(h * 0.68):int(h * 0.92), int(w * 0.20):int(w * 0.80)]
    if panel.size == 0:
        return False
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean()) >= 170.0 and float(hsv[:, :, 1].mean()) <= 65.0


def _has_green_power_pill(frame_bgr):
    h, w = frame_bgr.shape[:2]
    pill = frame_bgr[int(h * 0.54):int(h * 0.63), int(w * 0.42):int(w * 0.58)]
    if pill.size == 0:
        return False
    hsv = cv2.cvtColor(pill, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 90)
    return float(green.mean()) >= 0.06


def analyze_catch_frame(frame_bgr, ocr_fn=None):
    """分析游戏客户端画面：判断是否处于奇波抓捕结算画面，并提取异色/星彩前缀与三星彩色天赋（闪光）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return CatchFrame(False)
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200 or not _has_bottom_white_panel(frame_bgr):
        return CatchFrame(False)

    ocr = ocr_fn or default_ocr
    bot = frame_bgr[int(h * 0.76):int(h * 0.96), int(w * 0.20):int(w * 0.80)]
    bot_text = ocr(bot)
    has_bot_text = any(keyword in bot_text for keyword in CATCH_KEYWORDS)
    has_pill = _has_green_power_pill(frame_bgr)
    if not has_bot_text and not has_pill:
        return CatchFrame(False)

    tl = frame_bgr[int(h * 0.04):int(h * 0.20), 0:int(w * 0.38)]
    tl_text = ocr(tl)
    match = PREFIX_PATTERN.search(tl_text)
    prefix = match.group(1) if match else ""
    name = f"{prefix}{match.group(2) or ''}" if match else ""
    shiny = detect_rainbow_talent(frame_bgr)

    if not has_bot_text and not (prefix or shiny):
        return CatchFrame(False)

    return CatchFrame(
        is_catch_screen=True,
        is_special=bool(prefix or shiny),
        prefix=prefix,
        name=name,
        shiny=shiny,
    )


class CatchMonitor:
    """抓捕结算界面的防抖与去重状态机：同一结算画面只记 1 次，延迟显露的闪光仅升级当前记录。"""

    def __init__(self, cooldown_seconds=5.0):
        self.cooldown_seconds = cooldown_seconds
        self._active = False
        self._absent_count = 0
        self._recorded_special = False
        self._recorded_shiny = False
        self._recorded_prefix = ""
        self._recorded_name = ""
        self._current_id = None
        self._last_record_mono = -1e9

    def reset(self):
        self._active = False
        self._absent_count = 0
        self._recorded_special = False
        self._recorded_shiny = False
        self._recorded_prefix = ""
        self._recorded_name = ""
        self._current_id = None

    def bind_id(self, catch_id):
        self._current_id = catch_id

    def evaluate(self, frame, now):
        if not frame.is_catch_screen:
            self._absent_count += 1
            if self._absent_count >= 2:
                self.reset()
            return None

        self._absent_count = 0
        if not self._active:
            self._active = True
            self._recorded_special = False
            self._recorded_shiny = False
            self._recorded_prefix = ""
            self._recorded_name = ""
            self._current_id = None

        if not self._recorded_special:
            if frame.is_special and (now - self._last_record_mono >= self.cooldown_seconds):
                self._recorded_special = True
                self._recorded_shiny = frame.shiny
                self._recorded_prefix = frame.prefix
                self._recorded_name = frame.name
                self._last_record_mono = now
                return ("new", frame)
            return None

        improved = (
            (frame.shiny and not self._recorded_shiny)
            or (frame.prefix and frame.prefix != self._recorded_prefix)
            or (frame.name and not self._recorded_name)
        )
        if improved and self._current_id:
            if frame.shiny:
                self._recorded_shiny = True
            if frame.prefix:
                self._recorded_prefix = frame.prefix
            if frame.name:
                self._recorded_name = frame.name
            return ("upgrade", self._current_id, frame)
        return None
