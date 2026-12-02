"""扫图覆盖追踪：100 米半径覆盖掩膜、每日凌晨 4 点刷新、奇波/首领覆盖率统计。"""
from datetime import datetime, timedelta
import math

import cv2
import numpy as np

from .mapdata import SIZE
from .render import METERS_PER_PIXEL
from .store import BEIJING

SWEEP_RADIUS_METERS = 100.0
MIN_STEP_METERS = 5.0
TELEPORT_BREAK_METERS = 100.0
MASK_SCALE = 4
MASK_SIZE = SIZE // MASK_SCALE
MAX_POINTS_PER_REGION = 20000

KIBO_CATEGORIES = frozenset({"可捕捉奇波", "奇波候选出生位置"})
BOSS_CATEGORIES = frozenset({"地区首领"})
EGG_CATEGORIES = frozenset({"奇波蛋", "奇波蛋刷新候选"})
TARGET_CATEGORIES = KIBO_CATEGORIES | BOSS_CATEGORIES


def sweep_day_key(now=None):
    """按北京时间凌晨 04:00 切分每日扫图周期。"""
    dt = now if now is not None else datetime.now(BEIJING)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING)
    else:
        dt = dt.astimezone(BEIJING)
    return (dt - timedelta(hours=4)).strftime("%Y-%m-%d")


def radius_px(region):
    """返回指定区域 100 米对应的地图像素半径。"""
    return SWEEP_RADIUS_METERS / METERS_PER_PIXEL[region]


def _mask_point(x, y):
    mx = max(0, min(MASK_SIZE - 1, round(x / MASK_SCALE)))
    my = max(0, min(MASK_SIZE - 1, round(y / MASK_SCALE)))
    return mx, my


class SweepTracker:
    """记录当日走过路径并维护 100 米覆盖掩膜。"""

    def __init__(self, enabled=False, visible=True, day=None, strokes=None):
        self.enabled = bool(enabled)
        self.visible = bool(visible)
        self.day = day or sweep_day_key()
        self.strokes = {}
        if isinstance(strokes, dict):
            for region, reg_strokes in strokes.items():
                if not isinstance(region, str) or not isinstance(reg_strokes, list):
                    continue
                cleaned = [
                    [[float(pt[0]), float(pt[1])] for pt in stroke]
                    for stroke in reg_strokes if isinstance(stroke, list) and stroke
                ]
                if cleaned:
                    self.strokes[region] = cleaned
        self.masks = {}
        self.version = 0
        self._last_region = None
        self._continuous = False

    @classmethod
    def from_data(cls, raw, now=None):
        today = sweep_day_key(now)
        if not isinstance(raw, dict):
            return cls(day=today)
        enabled = bool(raw.get("enabled", False))
        visible = bool(raw.get("visible", True))
        day = raw.get("day") if isinstance(raw.get("day"), str) else ""
        if day != today:
            return cls(enabled=enabled, visible=visible, day=today, strokes={})
        return cls(enabled=enabled, visible=visible, day=today, strokes=raw.get("strokes"))

    def to_data(self):
        return {
            "enabled": self.enabled,
            "visible": self.visible,
            "day": self.day,
            "strokes": {
                region: [[list(pt) for pt in stroke] for stroke in reg_strokes if stroke]
                for region, reg_strokes in self.strokes.items() if reg_strokes
            },
        }

    def ensure_fresh_day(self, now=None):
        today = sweep_day_key(now)
        if today == self.day:
            return False
        self.day = today
        self.strokes.clear()
        self.masks.clear()
        self._continuous = False
        self.version += 1
        return True

    def set_enabled(self, value):
        value = bool(value)
        if value == self.enabled:
            return False
        self.enabled = value
        if value:
            self.visible = True
        self._continuous = False
        self.version += 1
        return True

    def set_visible(self, value):
        value = bool(value)
        if value == self.visible:
            return False
        self.visible = value
        self.version += 1
        return True

    def break_stroke(self):
        self._continuous = False

    def _mask_radius(self, region):
        return max(1, round(radius_px(region) / MASK_SCALE))

    def _rasterize(self, region):
        reg_strokes = self.strokes.get(region)
        if not reg_strokes or region not in METERS_PER_PIXEL:
            return None
        mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
        r = self._mask_radius(region)
        thickness = max(1, 2 * r)
        for stroke in reg_strokes:
            if not stroke:
                continue
            prev = _mask_point(*stroke[0])
            cv2.circle(mask, prev, r, 255, -1)
            for pt in stroke[1:]:
                curr = _mask_point(*pt)
                cv2.line(mask, prev, curr, 255, thickness)
                cv2.circle(mask, curr, r, 255, -1)
                prev = curr
        self.masks[region] = mask
        return mask

    def _ensure_mask(self, region):
        mask = self.masks.get(region)
        if mask is None:
            mask = self._rasterize(region)
            if mask is None:
                mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
                self.masks[region] = mask
        return mask

    def record(self, region, x, y, now=None):
        did_reset = self.ensure_fresh_day(now)
        if not self.enabled or region not in METERS_PER_PIXEL:
            return did_reset
        px = round(min(float(SIZE), max(0.0, float(x))), 1)
        py = round(min(float(SIZE), max(0.0, float(y))), 1)
        pt = [px, py]
        reg_strokes = self.strokes.setdefault(region, [])
        total = sum(len(stroke) for stroke in reg_strokes)
        if total >= MAX_POINTS_PER_REGION:
            return did_reset

        r = self._mask_radius(region)
        if (not self._continuous or self._last_region != region
                or not reg_strokes or not reg_strokes[-1]):
            mask = self._ensure_mask(region)
            reg_strokes.append([pt])
            cv2.circle(mask, _mask_point(px, py), r, 255, -1)
        else:
            prev = reg_strokes[-1][-1]
            dist_m = math.hypot(px - prev[0], py - prev[1]) * METERS_PER_PIXEL[region]
            if dist_m < MIN_STEP_METERS:
                return did_reset
            mask = self._ensure_mask(region)
            if dist_m > TELEPORT_BREAK_METERS:
                reg_strokes.append([pt])
                cv2.circle(mask, _mask_point(px, py), r, 255, -1)
            else:
                reg_strokes[-1].append(pt)
                p1 = _mask_point(*prev)
                p2 = _mask_point(px, py)
                cv2.line(mask, p1, p2, 255, max(1, 2 * r))
                cv2.circle(mask, p2, r, 255, -1)

        self._last_region = region
        self._continuous = True
        self.version += 1
        return True

    def clear(self, region=None):
        if region is None:
            had_data = bool(self.strokes or self.masks)
            self.strokes.clear()
            self.masks.clear()
        else:
            had_data = bool(self.strokes.pop(region, None)) or (self.masks.pop(region, None) is not None)
        self._continuous = False
        if had_data:
            self.version += 1
        return had_data

    def mask(self, region):
        mask = self.masks.get(region)
        if mask is not None:
            return mask
        return self._rasterize(region)

    def is_covered(self, region, x, y):
        mask = self.mask(region)
        if mask is None:
            return False
        mx, my = _mask_point(x, y)
        return bool(mask[my, mx])

    def stats(self, region, points, origin=None):
        mask = self.mask(region)
        kc = kt = bc = bt = ec = et = 0
        uncovered = []
        for p in points:
            cat = p.category
            in_kibo = cat in KIBO_CATEGORIES
            in_boss = cat in BOSS_CATEGORIES
            in_egg = cat in EGG_CATEGORIES
            if not (in_kibo or in_boss or in_egg):
                continue
            if mask is None:
                covered = False
            else:
                mx, my = _mask_point(p.x, p.y)
                covered = bool(mask[my, mx])
            if in_kibo:
                kt += 1
                if covered:
                    kc += 1
            elif in_boss:
                bt += 1
                if covered:
                    bc += 1
            elif in_egg:
                et += 1
                if covered:
                    ec += 1
            if (in_kibo or in_boss) and not covered:
                uncovered.append(p)
        if origin is not None:
            ox, oy = origin
            uncovered.sort(key=lambda p: (math.hypot(p.x - ox, p.y - oy), p.category != "地区首领", p.category, p.id))
        else:
            uncovered.sort(key=lambda p: (p.category != "地区首领", p.category, p.id))
        return {
            "kibo": (kc, kt),
            "boss": (bc, bt),
            "egg": (ec, et),
            "uncovered": uncovered,
        }
