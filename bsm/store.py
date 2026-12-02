"""本地用户数据：原子保存、自动备份、损坏恢复、字段校验，以及进度导出 / 导入。"""
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import uuid

from .mapdata import ROOT, SIZE
from .hotkey import parse_hotkey

BEIJING = timezone(timedelta(hours=8))
EXPORT_KIND = "APbetterMap-progress"
_DAY_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
_SWEEP_MAX_POINTS = 20000


def beijing_now():
    return datetime.now(BEIJING).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(BEIJING).strftime("%Y%m%d-%H%M%S")


def overlay_defaults():
    return {"enabled": False, "x": .025, "y": .32, "w": 0, "h": 0,
            "opacity": .85, "zoom": .5, "exclude_capture": False, "hotkey": "M", "done_hotkey": "D"}


def sweep_defaults():
    return {
        "enabled": False,
        "visible": True,
        "auto_switch": False,
        "switch_interval": 2.8,
        "switch_keys": ["1", "2", "3"],
        "auto_sprint": False,
        "day": "",
        "strokes": {},
        "catches": [],
    }


def defaults():
    return {"done": {}, "markers": {}, "filters": {},
            "collapsed": False, "hide_done": False, "theme": "dark",
            "lan": {"enabled": False, "port": 8765}, "overlay": overlay_defaults(),
            "main_topmost": False,
            # 每张地图分别记住缩放：{"main": {区域: 缩放}, "overlay": {区域: 缩放}}
            "zooms": {"main": {}, "overlay": {}},
            "sweep": sweep_defaults(),
            # 玩家自己在地图上画的线（跟跑路线）：{区域: [{"id", "color", "points": [[x, y], ...]}]}
            "drawings": {}}


def _number(value):
    return ((type(value) is float and math.isfinite(value))
            or (type(value) is int and value.bit_length() <= 1023))


def _clean_done(raw):
    if not isinstance(raw, dict):
        return {}
    return {region: sorted({str(i) for i in ids if isinstance(i, (str, int)) and not isinstance(i, bool)})
            for region, ids in raw.items() if isinstance(region, str) and isinstance(ids, list)}


def _clean_markers(raw):
    if not isinstance(raw, dict):
        return {}
    result = {}
    for region, entries in raw.items():
        if not isinstance(region, str) or not isinstance(entries, list):
            continue
        kept = []
        for entry in entries:
            if (isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
                    and isinstance(entry.get("name"), str) and _number(entry.get("x")) and _number(entry.get("y"))):
                kept.append({"id": entry["id"], "name": entry["name"][:60], "x": entry["x"], "y": entry["y"]})
            else:
                logging.warning("忽略区域 %s 的无效标记", region)
        result[region] = kept
    return result


def _clean_sweep(raw):
    result = sweep_defaults()
    if not isinstance(raw, dict):
        return result
    for key in ("enabled", "visible", "auto_switch", "auto_sprint"):
        if isinstance(raw.get(key), bool):
            result[key] = raw[key]
    interval = raw.get("switch_interval")
    if _number(interval):
        result["switch_interval"] = round(min(15.0, max(1.0, float(interval))), 1)
    keys = raw.get("switch_keys")
    if isinstance(keys, list):
        kept_keys = []
        for k in keys:
            if isinstance(k, str) and k in ("1", "2", "3", "4") and k not in kept_keys:
                kept_keys.append(k)
        if kept_keys:
            result["switch_keys"] = kept_keys
    day = raw.get("day")
    if isinstance(day, str) and (_DAY_PATTERN.fullmatch(day) or day == ""):
        result["day"] = day
    strokes = raw.get("strokes")
    if isinstance(strokes, dict):
        cleaned = {}
        for region, reg_strokes in strokes.items():
            if not isinstance(region, str) or not isinstance(reg_strokes, list):
                continue
            kept_strokes = []
            total = 0
            for stroke in reg_strokes:
                if not isinstance(stroke, list):
                    continue
                kept_pts = []
                for pt in stroke:
                    if total >= _SWEEP_MAX_POINTS:
                        break
                    if (isinstance(pt, (list, tuple)) and len(pt) in (2, 3)
                            and _number(pt[0]) and _number(pt[1])):
                        px = round(min(float(SIZE), max(0.0, float(pt[0]))), 1)
                        py = round(min(float(SIZE), max(0.0, float(pt[1]))), 1)
                        if len(pt) == 3 and _number(pt[2]):
                            r_m = round(min(200.0, max(5.0, float(pt[2]))), 1)
                            kept_pts.append([px, py] if abs(r_m - 100.0) < 0.05 else [px, py, r_m])
                        else:
                            kept_pts.append([px, py])
                        total += 1
                if kept_pts:
                    kept_strokes.append(kept_pts)
                if total >= _SWEEP_MAX_POINTS:
                    break
            if kept_strokes:
                cleaned[region] = kept_strokes
        result["strokes"] = cleaned
    catches = raw.get("catches")
    if isinstance(catches, list):
        kept_catches = []
        for entry in catches[:200]:
            if not isinstance(entry, dict):
                continue
            cid = entry.get("id")
            ctime = entry.get("time")
            region = entry.get("region")
            x, y = entry.get("x"), entry.get("y")
            name = entry.get("name", "")
            prefix = entry.get("prefix", "")
            shiny = entry.get("shiny", False)
            source = entry.get("source", "auto")
            raw_image = entry.get("image", "")
            image = ""
            if isinstance(raw_image, str) and raw_image:
                p = PurePosixPath(raw_image.replace("\\", "/"))
                if not p.is_absolute() and ".." not in p.parts:
                    image = p.as_posix()[:200]
            if (isinstance(cid, str) and cid and isinstance(ctime, str)
                    and isinstance(region, str) and _number(x) and _number(y)
                    and isinstance(name, str) and prefix in ("", "异色", "星彩")
                    and isinstance(shiny, bool) and source in ("auto", "manual")):
                kept_catches.append({
                    "id": cid[:32],
                    "time": ctime[:16],
                    "region": region,
                    "x": round(min(float(SIZE), max(0.0, float(x))), 1),
                    "y": round(min(float(SIZE), max(0.0, float(y))), 1),
                    "name": name[:40],
                    "prefix": prefix,
                    "shiny": shiny,
                    "source": source,
                    "image": image,
                })
        result["catches"] = kept_catches
    return result


DRAW_COLORS = ("#F2C46D", "#FF5A5F", "#38D9F5", "#7CFC8A", "#FFFFFF")
MAX_STROKES, MAX_POINTS = 300, 3000
ROUTE_LIMIT_NOTICE = f"本图路线已满 {MAX_STROKES} 条，请先删除一些"


def _clean_drawings(raw):
    if not isinstance(raw, dict):
        return {}
    result = {}
    for region, strokes in raw.items():
        if not isinstance(region, str) or not isinstance(strokes, list):
            continue
        kept = []
        for stroke in strokes:
            if (not isinstance(stroke, dict) or not isinstance(stroke.get("id"), str)
                    or not stroke["id"] or not isinstance(stroke.get("points"), list)):
                logging.warning("忽略区域 %s 的无效路线", region)
                continue
            points = [[float(min(8192, max(0, x))), float(min(8192, max(0, y)))]
                      for x, y in (pt for pt in stroke["points"][:MAX_POINTS]
                                   if isinstance(pt, (list, tuple)) and len(pt) == 2
                                   and _number(pt[0]) and _number(pt[1]))]
            if len(points) >= 2:
                color = stroke.get("color") if stroke.get("color") in DRAW_COLORS else DRAW_COLORS[0]
                kept.append({"id": stroke["id"][:40], "color": color, "points": points})
            else:
                logging.warning("忽略区域 %s 的无效路线", region)
        result[region] = kept
    return result


def sanitize(raw):
    """把任意 JSON 内容整理成合法的用户数据；不合法的单项丢掉，不影响其他项。"""
    data = defaults()
    if not isinstance(raw, dict):
        return data
    data["done"] = _clean_done(raw.get("done"))
    data["markers"] = _clean_markers(raw.get("markers"))
    filters = raw.get("filters")
    if isinstance(filters, dict):
        data["filters"] = {k: v for k, v in filters.items() if isinstance(k, str) and isinstance(v, bool)}
    for key in ("collapsed", "hide_done", "main_topmost"):
        if isinstance(raw.get(key), bool):
            data[key] = raw[key]
    if raw.get("theme") in ("dark", "light"):
        data["theme"] = raw["theme"]
    lan = raw.get("lan")
    if isinstance(lan, dict):
        if isinstance(lan.get("enabled"), bool):
            data["lan"]["enabled"] = lan["enabled"]
        port = lan.get("port")
        if isinstance(port, int) and not isinstance(port, bool) and 1024 <= port <= 65535:
            data["lan"]["port"] = port
    overlay = raw.get("overlay")
    if isinstance(overlay, dict):
        target = data["overlay"]
        for key in ("enabled", "exclude_capture"):
            if isinstance(overlay.get(key), bool):
                target[key] = overlay[key]
        for key, low, high in (("x", 0, 1), ("y", 0, 1), ("opacity", .3, 1), ("zoom", .08, 5)):
            value = overlay.get(key)
            if _number(value):
                target[key] = float(min(high, max(low, value)))
        for key in ("w", "h"):
            value = overlay.get(key)
            if type(value) is int and value > 0:
                target[key] = min(600, max(160, value))
        target["hotkey"] = parse_hotkey(overlay.get("hotkey")) or target["hotkey"]
        letter = parse_hotkey(overlay.get("done_hotkey")) or target["done_hotkey"]
        target["done_hotkey"] = letter if letter != target["hotkey"] else (
            "M" if target["hotkey"] == "D" else "D")
    data["drawings"] = _clean_drawings(raw.get("drawings"))
    zooms = raw.get("zooms")
    if isinstance(zooms, dict):
        for view in ("main", "overlay"):
            table = zooms.get(view)
            if isinstance(table, dict):
                data["zooms"][view] = {region: float(min(5, max(.08, value))) for region, value in table.items()
                                       if isinstance(region, str) and _number(value)}
    data["sweep"] = _clean_sweep(raw.get("sweep"))
    return data


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _read_profile(path):
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("存档格式不正确")
    return raw


class UserStore:
    def __init__(self, path=ROOT / "data" / "user.json"):
        self.path = Path(path)
        self.backup = self.path.with_name(self.path.name + ".bak")
        self.notice = ""  # 启动时若发生过恢复，这里给界面一句中文提示
        self.data = defaults()
        broken = None
        try:
            self.data = sanitize(_read_profile(self.path))
            return
        except FileNotFoundError:
            if not self.backup.is_file():
                return
        except (OSError, ValueError) as error:
            logging.warning("用户数据读取失败：%s", error)
            broken = self.path.with_name(f"{self.path.name}.broken-{_stamp()}")
            try:
                os.replace(self.path, broken)
            except OSError:
                broken = self.path
        detail = f"（坏文件：{broken.name}）" if broken else ""
        try:
            self.data = sanitize(_read_profile(self.backup))
        except (OSError, ValueError):
            self.notice = f"没有可用备份，已重新开始{detail}"
        else:
            self.notice = f"存档已从备份恢复{detail}"
            try:
                self._write_primary()
            except (OSError, ValueError):
                logging.exception("恢复的存档写入失败")
                self.notice += "，写回失败"
        logging.warning(self.notice)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 先把上一份完好的存档留作备份，再原子替换。
        if self.path.exists():
            try:
                _read_profile(self.path)
                shutil.copy2(self.path, self.backup)
            except (OSError, ValueError):
                pass
        self._write_primary()

    def _write_primary(self):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as output:
                temporary = Path(output.name)
                json.dump(self.data, output, ensure_ascii=False, indent=2)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def done(self, region):
        return set(self.data["done"].get(region, ()))

    def toggle(self, region, point_id):
        done = point_id not in self.done(region)
        self.set_done(region, point_id, done)
        self.save()
        return done

    def set_done(self, region, point_id, done):
        ids = self.done(region)
        if (point_id in ids) == done:
            return False
        if done:
            ids.add(point_id)
        else:
            ids.remove(point_id)
        self.data["done"][region] = sorted(ids)
        return True

    def markers(self, region):
        return self.data["markers"].setdefault(region, [])

    def add_marker(self, region, name, x, y):
        entry = {"id": uuid.uuid4().hex, "name": name, "x": x, "y": y}
        self.markers(region).append(entry)
        self.save()
        return entry

    # —— 进度导出 / 导入 ——
    def export_to(self, path):
        payload = {"kind": EXPORT_KIND, "version": 1, "exported": beijing_now(),
                   "done": self.data["done"], "markers": self.data["markers"],
                   "drawings": self.data["drawings"]}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return sum(map(len, self.data["done"].values())), sum(map(len, self.data["markers"].values()))

    def import_from(self, path):
        """合并导入：完成记录取并集，自定义标记按 id 去重（已有的保留）。导入前先另存一份当前存档。"""
        raw = _read_json(path)
        if not isinstance(raw, dict) or raw.get("kind") not in (EXPORT_KIND, None):
            raise ValueError("不是本软件导出的进度文件")
        incoming = sanitize(raw)
        if self.path.exists():
            shutil.copy2(self.path, self.path.with_name(f"{self.path.name}.before-import-{_stamp()}"))
        new_done = new_markers = 0
        self.import_routes_full = False
        for region, ids in incoming["done"].items():
            current = self.done(region)
            added = set(ids) - current
            if added:
                self.data["done"][region] = sorted(current | added)
                new_done += len(added)
        for region, entries in incoming["markers"].items():
            existing = {entry["id"] for entry in self.markers(region)}
            for entry in entries:
                if entry["id"] not in existing:
                    self.markers(region).append(entry)
                    existing.add(entry["id"])
                    new_markers += 1
        for region, strokes in incoming["drawings"].items():  # 画的线按 id 合并
            current = self.data["drawings"].setdefault(region, [])
            existing = {stroke["id"] for stroke in current}
            for stroke in strokes:
                if stroke["id"] in existing:
                    continue
                if len(current) >= MAX_STROKES:
                    self.import_routes_full = True
                    break
                current.append(stroke)
                existing.add(stroke["id"])
        self.save()
        return new_done, new_markers
