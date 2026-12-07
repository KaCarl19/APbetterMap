"""Recognize the special-kibo icon in an existing minimap crop."""

from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

from .calibrate import FRAME_SIZE

DETECT_INTERVAL = 0.25
ALERT_WINDOW = 3
REARM = 60
MIN_TEMPLATE_SIZE = 16
MIN_SCORE = 0.50
MIN_PURPLE = 40
MIN_WARM = 8
PURPLE_LOWER, PURPLE_UPPER = (115, 71, 121), (150, 255, 255)
WARM_LOWER, WARM_UPPER = (5, 121, 151), (28, 255, 255)


def load_template():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    path = root / "assets" / "special_kibo_minimap.png"
    template = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if template is None:
        raise ValueError("无法读取特殊奇波模板")
    return template


def detect(frame_bgr, template):
    return detect_score(frame_bgr, template)[0]


def detect_score(frame_bgr, template, *, scaled_templates=None):
    frame_h, frame_w = frame_bgr.shape[:2]
    scale = frame_h / FRAME_SIZE[1]
    height, width = (round(size * scale) for size in template.shape[:2])
    if min(height, width) < MIN_TEMPLATE_SIZE or height > frame_h or width > frame_w:
        return False, 0.0
    size = width, height
    scaled = scaled_templates.get(size) if scaled_templates is not None else None
    if scaled is None:
        scaled = (template if size == template.shape[1::-1] else
                  cv2.resize(template, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR))
        if scaled_templates is not None:
            scaled_templates[size] = scaled
    scores = cv2.matchTemplate(frame_bgr, scaled, cv2.TM_CCOEFF_NORMED)
    _, best_score, _, _ = cv2.minMaxLoc(scores)
    for _ in range(4):
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < MIN_SCORE:
            break
        hsv = cv2.cvtColor(frame_bgr[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
        purple = cv2.countNonZero(cv2.inRange(hsv, PURPLE_LOWER, PURPLE_UPPER))
        warm = cv2.countNonZero(cv2.inRange(hsv, WARM_LOWER, WARM_UPPER))
        if purple >= MIN_PURPLE * scale**2 and warm >= MIN_WARM * scale**2:
            return True, score
        # Ignore adjacent offsets of the same rejected peak.
        dx, dy = width // 4, height // 4
        scores[max(0, y-dy):y+dy+1, max(0, x-dx):x+dx+1] = -1
    return False, best_score


class SpecialKiboMonitor:
    def __init__(self, window=ALERT_WINDOW, rearm=REARM):
        self.window, self.rearm = window, rearm
        self.reset()

    def reset(self):
        self.last_hit = None
        self.alerted = False

    def interrupt(self):
        # An invisible HUD breaks an unconfirmed pair of hits, but does not
        # restart the cooldown for an icon we already announced.
        if not self.alerted:
            self.last_hit = None

    def update(self, hit, now):
        if not hit:
            return False
        previous = self.last_hit
        self.last_hit = now
        if previous is None or now - previous >= self.rearm:
            self.alerted = False
            return False
        if not self.alerted and now - previous <= self.window:
            self.alerted = True
            return True
        return False
