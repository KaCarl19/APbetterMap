"""刷奇波覆盖追踪：100 米半径覆盖掩膜、15 秒扫描间隔触发、每日凌晨 4 点刷新、奇波/首领与特殊奇波抓捕统计。"""
from datetime import datetime, timedelta
import logging
import math
from pathlib import Path
import re
from time import perf_counter
import uuid

import cv2
import numpy as np

from .imageio import imwrite_any
from .mapdata import ROOT, SIZE
from .render import METERS_PER_PIXEL
from .store import BEIJING, _clean_sweep

SWEEP_RADIUS_METERS = 100.0
SWEEP_FOOT_RADIUS_METERS = 35.0
SCAN_INTERVAL_SECONDS = 15.0
MASK_SCALE = 4
MASK_SIZE = SIZE // MASK_SCALE
MAX_POINTS_PER_REGION = 20000

KIBO_CATEGORIES = frozenset({"可捕捉奇波", "奇波候选出生位置"})
BOSS_CATEGORIES = frozenset({"地区首领"})
EGG_CATEGORIES = frozenset({"奇波蛋", "奇波蛋刷新候选"})
TARGET_CATEGORIES = KIBO_CATEGORIES | BOSS_CATEGORIES


def sweep_day_key(now=None):
    """按北京时间凌晨 04:00 切分每日刷奇波周期。"""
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


def radius_px(region, radius_m=SWEEP_RADIUS_METERS):
    """返回指定区域对应半径（默认 100 米）的地图像素半径。"""
    return float(radius_m) / METERS_PER_PIXEL[region]


def _point_radius(pt):
    if len(pt) >= 3:
        return round(min(200.0, max(5.0, float(pt[2]))), 1)
    return SWEEP_RADIUS_METERS


def _clean_point(pt):
    x, y = float(pt[0]), float(pt[1])
    if len(pt) >= 3:
        r_m = round(min(200.0, max(5.0, float(pt[2]))), 1)
        if abs(r_m - SWEEP_RADIUS_METERS) >= 0.05:
            return [x, y, r_m]
    return [x, y]


def _mask_point(x, y):
    mx = max(0, min(MASK_SIZE - 1, round(x / MASK_SCALE)))
    my = max(0, min(MASK_SIZE - 1, round(y / MASK_SCALE)))
    return mx, my


def _safe_stem(label):
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(label or "")).strip("._")
    return cleaned[:24] or "special"


def save_catch_image(frame_bgr, day, catch_id, region, label="", root=None, existing_rel=""):
    """保存特殊奇波结算截图（JPEG，支持中文路径），返回相对软件根目录的路径。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return existing_rel or ""
    base = Path(root) if root is not None else ROOT
    catches_root = (base / "data" / "catches").resolve()
    target = catch_image_path(existing_rel, base)
    if target is None:
        safe_day = re.sub(r"[^0-9\-]+", "", str(day or "")) or sweep_day_key()
        safe_reg = re.sub(r"[^A-Za-z0-9_]+", "", str(region or "")) or "map"
        stamp = _time_text().replace(":", "")
        fname = f"{stamp}_{safe_reg}_{_safe_stem(label)}_{re.sub('[^A-Za-z0-9_-]', '', str(catch_id))[:40]}.jpg"
        target = catches_root / safe_day / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    imwrite_any(target, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    prune_catch_images(catches_root, target)
    return target.relative_to(base.resolve()).as_posix()


def prune_catch_images(catches_root, newest, limit=500):
    images = []
    for path in catches_root.glob("*/*.jpg"):
        try:
            images.append((path != newest, -path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, _, path in sorted(images)[limit:]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logging.warning("无法清理旧抓捕截图：%s", path)



def catch_image_path(rel_path, root=None):
    if not rel_path:
        return None
    base = Path(root) if root is not None else ROOT
    catches_root = (base / "data" / "catches").resolve()
    try:
        target = (base / rel_path).resolve()
    except (OSError, ValueError):
        return None
    return target if catches_root in target.parents and target.suffix == ".jpg" else None


def delete_catch_image(rel_path, root=None):
    target = catch_image_path(rel_path, root)
    if target is None:
        return False
    try:
        target.unlink(missing_ok=True)
        return True
    except OSError:
        return False


class SweepTracker:
    """记录当日刷奇波覆盖与抓捕记录，并维护 100 米覆盖掩膜。"""

    def __init__(self, enabled=False, visible=True,
                 day=None, strokes=None, catches=None, special_spots=None,
                 mount_radius=SWEEP_RADIUS_METERS, foot_radius=SWEEP_FOOT_RADIUS_METERS):
        self.enabled = bool(enabled)
        self.visible = bool(visible)
        self.mount_radius = mount_radius
        self.foot_radius = foot_radius
        self.day = day or sweep_day_key()
        self.strokes = {}
        if isinstance(strokes, dict):
            for region, reg_strokes in strokes.items():
                if not isinstance(region, str) or not isinstance(reg_strokes, list):
                    continue
                cleaned = [
                    [_clean_point(pt) for pt in stroke]
                    for stroke in reg_strokes if isinstance(stroke, list) and stroke
                ]
                if cleaned:
                    self.strokes[region] = cleaned
        self.catches = [dict(entry) for entry in catches] if isinstance(catches, list) else []
        self.special_spots = [dict(entry) for entry in special_spots] if isinstance(special_spots, list) else []
        self.masks = {}
        self.version = 0
        self._last_region = None
        self._last_scan_mono = None

    @classmethod
    def from_data(cls, raw, now=None):
        today = sweep_day_key(now)
        raw = _clean_sweep(raw)
        same_day = raw["day"] == today
        return cls(enabled=raw["enabled"], visible=raw["visible"], day=today,
                   strokes=raw["strokes"] if same_day else {},
                   catches=raw["catches"],
                   special_spots=raw["special_spots"] if same_day else [],
                   mount_radius=raw["mount_radius"],
                   foot_radius=raw["foot_radius"])

    def to_data(self):
        return {
            "enabled": self.enabled,
            "visible": self.visible,
            "day": self.day,
            "mount_radius": self.mount_radius,
            "foot_radius": self.foot_radius,
            "strokes": {
                region: [[list(pt) for pt in stroke] for stroke in reg_strokes if stroke]
                for region, reg_strokes in self.strokes.items() if reg_strokes
            },
            "catches": [dict(entry) for entry in self.catches],
            "special_spots": [dict(entry) for entry in self.special_spots],
        }

    def ensure_fresh_day(self, now=None):
        today = sweep_day_key(now)
        if today == self.day:
            return False
        self.day = today
        self.strokes.clear()
        self.masks.clear()
        self.special_spots.clear()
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

    def scan_remaining(self, mono=None):
        if self._last_scan_mono is None:
            return None
        t = perf_counter() if mono is None else mono
        return max(0.0, SCAN_INTERVAL_SECONDS - (t - self._last_scan_mono))

    def _mask_radius(self, region, radius_m=SWEEP_RADIUS_METERS):
        return max(1, round(radius_px(region, radius_m) / MASK_SCALE))

    def _rasterize(self, region):
        reg_strokes = self.strokes.get(region)
        if not reg_strokes or region not in METERS_PER_PIXEL:
            return None
        mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
        for stroke in reg_strokes:
            if not stroke:
                continue
            r = self._mask_radius(region, _point_radius(stroke[0]))
            prev = _mask_point(stroke[0][0], stroke[0][1])
            cv2.circle(mask, prev, r, 255, -1)
            for pt in stroke[1:]:
                pr = self._mask_radius(region, _point_radius(pt))
                curr = _mask_point(pt[0], pt[1])
                cv2.line(mask, prev, curr, 255, max(1, 2 * pr))
                cv2.circle(mask, curr, pr, 255, -1)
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

    def stamp_scan(self, region, x, y, now=None, mono=None, radius_m=SWEEP_RADIUS_METERS):
        """在指定位置标记一次扫描圆（骑乘 100 米 / 步行 35 米）。"""
        did_reset = self.ensure_fresh_day(now)
        if not self.enabled or region not in METERS_PER_PIXEL:
            return did_reset
        t = perf_counter() if mono is None else mono
        px = round(min(float(SIZE), max(0.0, float(x))), 1)
        py = round(min(float(SIZE), max(0.0, float(y))), 1)
        r_m = round(min(200.0, max(5.0, float(radius_m))), 1)
        pt = [px, py] if abs(r_m - SWEEP_RADIUS_METERS) < 0.05 else [px, py, r_m]
        reg_strokes = self.strokes.setdefault(region, [])
        total = sum(len(stroke) for stroke in reg_strokes)
        if total >= MAX_POINTS_PER_REGION:
            self._last_scan_mono = t
            self._last_region = region
            return did_reset

        if reg_strokes and len(reg_strokes[-1]) == 1:
            prev = reg_strokes[-1][0]
            if (math.hypot(px - prev[0], py - prev[1]) * METERS_PER_PIXEL[region] < 2.0
                    and r_m <= _point_radius(prev)):
                self._last_scan_mono = t
                self._last_region = region
                return did_reset

        mask = self._ensure_mask(region)
        reg_strokes.append([pt])
        cv2.circle(mask, _mask_point(px, py), self._mask_radius(region, r_m), 255, -1)
        self._last_scan_mono = t
        self._last_region = region
        self.version += 1
        return True

    def record(self, region, x, y, now=None, mono=None, scan_triggered=False, radius_m=SWEEP_RADIUS_METERS):
        t = perf_counter() if mono is None else mono
        did_reset = self.ensure_fresh_day(now)
        if not self.enabled or region not in METERS_PER_PIXEL:
            return did_reset
        due = (scan_triggered
               or self._last_scan_mono is None
               or self._last_region != region
               or (t - self._last_scan_mono >= SCAN_INTERVAL_SECONDS))
        if due:
            return self.stamp_scan(region, x, y, now=now, mono=t, radius_m=radius_m) or did_reset
        return did_reset

    def clear(self, region=None):
        if region is None:
            had_data = bool(self.strokes or self.masks)
            self.strokes.clear()
            self.masks.clear()
        else:
            had_data = bool(self.strokes.pop(region, None)) or (self.masks.pop(region, None) is not None)
        self._last_scan_mono = None
        if had_data:
            self.version += 1
        return had_data

    def add_catch(self, region, x, y, name="", prefix="", shiny=False, source="auto", image="", now=None, catch_id=None):
        self.ensure_fresh_day(now)
        entry = {
            "id": catch_id or uuid.uuid4().hex[:12],
            "day": self.day,
            "time": _time_text(now),
            "region": region,
            "x": round(min(float(SIZE), max(0.0, float(x))), 1),
            "y": round(min(float(SIZE), max(0.0, float(y))), 1),
            "name": str(name or "")[:40],
            "prefix": prefix if prefix in ("", "异色", "星彩") else "",
            "shiny": bool(shiny),
            "source": source if source in ("auto", "manual") else "auto",
            "image": str(image or "")[:200],
        }
        self.catches.append(entry)
        self.version += 1
        return entry

    def update_catch(self, catch_id, *, name=None, prefix=None, shiny=None, image=None):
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
            if image and entry.get("image") != str(image)[:200]:
                entry["image"] = str(image)[:200]
                changed = True
            if changed:
                self.version += 1
            return changed
        return False

    def today_catches(self):
        return [entry for entry in self.catches if entry.get("day", self.day) == self.day]

    def undo_catch(self):
        for i in range(len(self.catches) - 1, -1, -1):
            if self.catches[i].get("day", self.day) == self.day:
                self.version += 1
                return self.catches.pop(i)
        return None

    def catch_summary(self):
        catches = self.today_catches()
        return {
            "total": len(catches),
            "shiny": sum(1 for c in catches if c.get("shiny")),
            "star": sum(1 for c in catches if c.get("prefix") == "星彩"),
            "variant": sum(1 for c in catches if c.get("prefix") == "异色"),
        }

    def add_special_spot(self, region, x, y, *, estimated=True, now=None):
        self.ensure_fresh_day(now)
        entry = {
            "id": uuid.uuid4().hex[:12],
            "time": _time_text(now),
            "region": str(region),
            "x": round(min(float(SIZE), max(0.0, float(x))), 1),
            "y": round(min(float(SIZE), max(0.0, float(y))), 1),
            "estimated": bool(estimated),
        }
        self.special_spots.append(entry)
        if len(self.special_spots) > 200:
            del self.special_spots[:-200]
        self.version += 1
        return entry

    def update_special_spot(self, spot_id, *, x=None, y=None, estimated=None):
        for entry in self.special_spots:
            if entry.get("id") != spot_id:
                continue
            changed = False
            if x is not None:
                nx = round(min(float(SIZE), max(0.0, float(x))), 1)
                if nx != entry["x"]:
                    entry["x"] = nx
                    changed = True
            if y is not None:
                ny = round(min(float(SIZE), max(0.0, float(y))), 1)
                if ny != entry["y"]:
                    entry["y"] = ny
                    changed = True
            if estimated is not None and bool(estimated) != bool(entry.get("estimated", False)):
                entry["estimated"] = bool(estimated)
                changed = True
            if changed:
                self.version += 1
            return changed
        return False

    def remove_special_spot(self, spot_id):
        for idx, entry in enumerate(self.special_spots):
            if entry.get("id") == spot_id:
                removed = self.special_spots.pop(idx)
                self.version += 1
                return removed
        return None

    def clear_special_spots(self, region=None):
        if region is None:
            had = bool(self.special_spots)
            self.special_spots.clear()
        else:
            before = len(self.special_spots)
            self.special_spots = [s for s in self.special_spots if s.get("region") != region]
            had = len(self.special_spots) != before
        if had:
            self.version += 1
        return had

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
