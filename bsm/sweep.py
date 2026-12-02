"""扫图覆盖追踪：100 米半径覆盖掩膜、15 秒扫描间隔触发、每日凌晨 4 点刷新、奇波/首领与特殊奇波抓捕统计。"""
from datetime import datetime, timedelta
import math
from time import perf_counter
import uuid

import cv2
import numpy as np

from .mapdata import SIZE
from .render import METERS_PER_PIXEL
from .store import BEIJING

SWEEP_RADIUS_METERS = 100.0
MIN_STEP_METERS = 5.0
TELEPORT_BREAK_METERS = 100.0
SCAN_INTERVAL_SECONDS = 15.0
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


def _time_text(now=None):
    dt = now if now is not None else datetime.now(BEIJING)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING)
    else:
        dt = dt.astimezone(BEIJING)
    return dt.strftime("%H:%M:%S")


def radius_px(region):
    """返回指定区域 100 米对应的地图像素半径。"""
    return SWEEP_RADIUS_METERS / METERS_PER_PIXEL[region]


def _mask_point(x, y):
    mx = max(0, min(MASK_SIZE - 1, round(x / MASK_SCALE)))
    my = max(0, min(MASK_SIZE - 1, round(y / MASK_SCALE)))
    return mx, my


class SweepTracker:
    """记录当日扫图覆盖与抓捕记录，并维护 100 米覆盖掩膜。"""

    def __init__(self, enabled=False, visible=True, mode="scan", auto_switch=False,
                 switch_interval=2.8, switch_keys=None, day=None, strokes=None, catches=None):
        self.enabled = bool(enabled)
        self.visible = bool(visible)
        self.mode = mode if mode in ("scan", "continuous") else "scan"
        self.auto_switch = bool(auto_switch)
        self.switch_interval = round(min(15.0, max(1.0, float(switch_interval))), 1)
        keys = [k for k in (switch_keys or ("1", "2", "3")) if k in ("1", "2", "3", "4")]
        self.switch_keys = list(dict.fromkeys(keys)) or ["1", "2", "3"]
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
        self.catches = [dict(entry) for entry in catches] if isinstance(catches, list) else []
        self.masks = {}
        self.version = 0
        self._last_region = None
        self._continuous = False
        self._last_scan_mono = None

    @classmethod
    def from_data(cls, raw, now=None):
        today = sweep_day_key(now)
        if not isinstance(raw, dict):
            return cls(day=today)
        enabled = bool(raw.get("enabled", False))
        visible = bool(raw.get("visible", True))
        mode = raw.get("mode", "scan")
        auto_switch = bool(raw.get("auto_switch", False))
        switch_interval = raw.get("switch_interval", 2.8)
        switch_keys = raw.get("switch_keys", ["1", "2", "3"])
        day = raw.get("day") if isinstance(raw.get("day"), str) else ""
        if day != today:
            return cls(
                enabled=enabled, visible=visible, mode=mode,
                auto_switch=auto_switch, switch_interval=switch_interval,
                switch_keys=switch_keys, day=today, strokes={}, catches=[],
            )
        return cls(
            enabled=enabled, visible=visible, mode=mode,
            auto_switch=auto_switch, switch_interval=switch_interval,
            switch_keys=switch_keys, day=today,
            strokes=raw.get("strokes"), catches=raw.get("catches"),
        )

    def to_data(self):
        return {
            "enabled": self.enabled,
            "visible": self.visible,
            "mode": self.mode,
            "auto_switch": self.auto_switch,
            "switch_interval": self.switch_interval,
            "switch_keys": list(self.switch_keys),
            "day": self.day,
            "strokes": {
                region: [[list(pt) for pt in stroke] for stroke in reg_strokes if stroke]
                for region, reg_strokes in self.strokes.items() if reg_strokes
            },
            "catches": [dict(entry) for entry in self.catches],
        }

    def ensure_fresh_day(self, now=None):
        today = sweep_day_key(now)
        if today == self.day:
            return False
        self.day = today
        self.strokes.clear()
        self.masks.clear()
        self.catches.clear()
        self._continuous = False
        self._last_scan_mono = None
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
        self._last_scan_mono = None
        self.version += 1
        return True

    def set_visible(self, value):
        value = bool(value)
        if value == self.visible:
            return False
        self.visible = value
        self.version += 1
        return True

    def set_mode(self, mode):
        if mode not in ("scan", "continuous") or mode == self.mode:
            return False
        self.mode = mode
        self._continuous = False
        self._last_scan_mono = None
        self.version += 1
        return True

    def set_auto_switch(self, value):
        value = bool(value)
        if value == self.auto_switch:
            return False
        self.auto_switch = value
        self.version += 1
        return True

    def set_switch_interval(self, seconds):
        clamped = round(min(15.0, max(1.0, float(seconds))), 1)
        if clamped == self.switch_interval:
            return False
        self.switch_interval = clamped
        self.version += 1
        return True

    def set_switch_keys(self, keys):
        cleaned = list(dict.fromkeys(k for k in keys if k in ("1", "2", "3", "4"))) or ["1", "2", "3"]
        if cleaned == self.switch_keys:
            return False
        self.switch_keys = cleaned
        self.version += 1
        return True

    def break_stroke(self):
        self._continuous = False

    def scan_remaining(self, mono=None):
        if self._last_scan_mono is None:
            return None
        t = perf_counter() if mono is None else mono
        return max(0.0, SCAN_INTERVAL_SECONDS - (t - self._last_scan_mono))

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

    def stamp_scan(self, region, x, y, now=None, mono=None):
        """在指定位置标记一次 100 米半径扫描圆（用于按扫描触发模式或手动/自动切人触发）。"""
        did_reset = self.ensure_fresh_day(now)
        if not self.enabled or region not in METERS_PER_PIXEL:
            return did_reset
        t = perf_counter() if mono is None else mono
        px = round(min(float(SIZE), max(0.0, float(x))), 1)
        py = round(min(float(SIZE), max(0.0, float(y))), 1)
        pt = [px, py]
        reg_strokes = self.strokes.setdefault(region, [])
        total = sum(len(stroke) for stroke in reg_strokes)
        if total >= MAX_POINTS_PER_REGION:
            self._last_scan_mono = t
            self._last_region = region
            return did_reset

        if reg_strokes and len(reg_strokes[-1]) == 1:
            prev = reg_strokes[-1][0]
            if math.hypot(px - prev[0], py - prev[1]) * METERS_PER_PIXEL[region] < 2.0:
                self._last_scan_mono = t
                self._last_region = region
                self._continuous = False
                return did_reset

        mask = self._ensure_mask(region)
        reg_strokes.append([pt])
        cv2.circle(mask, _mask_point(px, py), self._mask_radius(region), 255, -1)
        self._last_scan_mono = t
        self._last_region = region
        self._continuous = False
        self.version += 1
        return True

    def record(self, region, x, y, now=None, mono=None, scan_triggered=False):
        t = perf_counter() if mono is None else mono
        if self.mode == "scan":
            did_reset = self.ensure_fresh_day(now)
            if not self.enabled or region not in METERS_PER_PIXEL:
                return did_reset
            due = (scan_triggered
                   or self._last_scan_mono is None
                   or self._last_region != region
                   or (t - self._last_scan_mono >= SCAN_INTERVAL_SECONDS))
            if due:
                return self.stamp_scan(region, x, y, now=now, mono=t) or did_reset
            return did_reset

        did_reset = self.ensure_fresh_day(now)
        if not self.enabled or region not in METERS_PER_PIXEL:
            return did_reset
        if scan_triggered:
            self._last_scan_mono = t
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
            self._last_scan_mono = t
        else:
            prev = reg_strokes[-1][-1]
            dist_m = math.hypot(px - prev[0], py - prev[1]) * METERS_PER_PIXEL[region]
            if dist_m < MIN_STEP_METERS:
                return did_reset
            mask = self._ensure_mask(region)
            if dist_m > TELEPORT_BREAK_METERS:
                reg_strokes.append([pt])
                cv2.circle(mask, _mask_point(px, py), r, 255, -1)
                self._last_scan_mono = t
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
        self._last_scan_mono = None
        if had_data:
            self.version += 1
        return had_data

    def add_catch(self, region, x, y, name="", prefix="", shiny=False, source="auto", now=None):
        self.ensure_fresh_day(now)
        entry = {
            "id": uuid.uuid4().hex[:12],
            "time": _time_text(now),
            "region": region,
            "x": round(min(float(SIZE), max(0.0, float(x))), 1),
            "y": round(min(float(SIZE), max(0.0, float(y))), 1),
            "name": str(name or "")[:40],
            "prefix": prefix if prefix in ("", "异色", "星彩") else "",
            "shiny": bool(shiny),
            "source": source if source in ("auto", "manual") else "auto",
        }
        self.catches.append(entry)
        self.version += 1
        return entry

    def update_catch(self, catch_id, *, name=None, prefix=None, shiny=None):
        for entry in self.catches:
            if entry["id"] != catch_id:
                continue
            changed = False
            if name and not entry["name"]:
                entry["name"] = str(name)[:40]
                changed = True
            if prefix in ("异色", "星彩") and entry["prefix"] != prefix:
                entry["prefix"] = prefix
                changed = True
            if shiny and not entry["shiny"]:
                entry["shiny"] = True
                changed = True
            if changed:
                self.version += 1
            return changed
        return False

    def undo_catch(self):
        if not self.catches:
            return None
        removed = self.catches.pop()
        self.version += 1
        return removed

    def clear_catches(self):
        if not self.catches:
            return False
        self.catches.clear()
        self.version += 1
        return True

    def catch_summary(self):
        return {
            "total": len(self.catches),
            "shiny": sum(1 for c in self.catches if c.get("shiny")),
            "star": sum(1 for c in self.catches if c.get("prefix") == "星彩"),
            "variant": sum(1 for c in self.catches if c.get("prefix") == "异色"),
        }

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
