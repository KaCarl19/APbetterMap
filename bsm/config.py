"""设置和北京时间日志。"""
from datetime import datetime, timedelta, timezone
import json
import logging
import math
from logging.handlers import RotatingFileHandler
import os
import re
from threading import Lock
import time

from . import fsutil
from .mapdata import REGIONS, ROOT

DEFAULTS = {"geometry": "840x650-30+80", "zoom": 1.0, "hz": 5, "region": "auto", "last_region": "xysg"}
PATH = ROOT / "config.json"
_SAVE_LOCK = Lock()


def read_settings(path=None, *, strict=False):
    """读不到/坏文件返回 {}；strict=True 时文件存在却暂时读不了（被杀毒软件/OneDrive 锁住）会抛 OSError，
    让调用方别拿空设置覆盖掉原文件。"""
    try:
        raw = json.loads((PATH if path is None else path).read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, dict) else {}
    except FileNotFoundError:
        return {}
    except OSError:
        if strict:
            raise
        return {}
    except (ValueError, RecursionError):
        return {}


def valid_geometry(value):
    return isinstance(value, str) and bool(re.fullmatch(
        r"\d{1,8}x\d{1,8}[+-]-?\d{1,8}[+-]-?\d{1,8}", value.strip()))


def sanitize_settings(raw):
    settings = {**DEFAULTS, **raw}
    for key in ("last_region", "region"):
        value = settings[key]
        if not isinstance(value, str) or (value not in REGIONS and (key, value) != ("region", "auto")):
            settings[key] = DEFAULTS[key]
    if not isinstance(settings["geometry"], str):
        settings["geometry"] = DEFAULTS["geometry"]
    for key in ("zoom", "hz"):
        try:
            value = float(settings[key])
            settings[key] = value if math.isfinite(value) else DEFAULTS[key]
        except (ValueError, TypeError, OverflowError):
            settings[key] = DEFAULTS[key]
    if not isinstance(settings.get("calibration"), dict):
        settings["calibration"] = {}
    settings["manual_minimap"] = clean_manual_minimap(settings.get("manual_minimap"))
    return settings


SIZE_KEY = re.compile(r"(?:cloud:)?\d{2,5}x\d{2,5}")


def clean_manual_minimap(raw):
    """玩家手动框选的小地图：{"宽x高" 或 "cloud:宽x高": [中心x, 中心y, 半径]}（客户区像素）。
    cloud: 前缀是云游戏 / 手动选择的其他窗口，和同分辨率的电脑客户端分开保存。"""
    if not isinstance(raw, dict):
        return {}
    result = {}
    for size, circle in raw.items():
        if (isinstance(size, str) and SIZE_KEY.fullmatch(size) and isinstance(circle, list) and len(circle) == 3
                and all(type(v) in (int, float) and math.isfinite(v) for v in circle)):
            width, height = map(int, size.rsplit(":", 1)[-1].split("x"))
            x, y, r = circle
            if 8 <= r <= height / 2 and r <= x <= width - r and r <= y <= height - r:
                result[size] = [float(x), float(y), float(r)]
    return result


def load():
    return sanitize_settings(read_settings())


def _read_existing(retries=4, sleep=time.sleep):
    """读现有设置；文件在却被短暂锁住时退避重试，仍失败就抛 OSError——调用方放弃这次写入，
    绝不能拿空设置覆盖（会丢掉小地图校准等）。"""
    for attempt in range(retries):
        try:
            return read_settings(strict=True)
        except OSError:
            if attempt == retries - 1:
                raise
            sleep(.05 * 2**attempt)


def save(settings):
    with _SAVE_LOCK:
        existing = sanitize_settings(_read_existing())
        stored = existing["calibration"]
        calibration = {**settings.get("calibration", {}), **stored}
        # 手动小地图位置只由抓屏线程写；界面保存设置时一律以磁盘上的为准，删掉的不会被旧内存值写回。
        _write({**settings, "calibration": calibration, "manual_minimap": existing["manual_minimap"]})


def save_calibration(size, circle):
    with _SAVE_LOCK:
        settings = _read_existing()  # 读失败就放弃这次保存，不能用空设置覆盖
        if not isinstance(settings.get("calibration"), dict):
            settings["calibration"] = {}
        settings["calibration"][size] = list(circle)
        _write(settings)


def save_manual_minimap(size, circle):
    """保存（circle=None 时删除）某个分辨率的手动小地图位置。"""
    with _SAVE_LOCK:
        settings = _read_existing()
        manual = clean_manual_minimap(settings.get("manual_minimap"))
        if circle is None:
            manual.pop(size, None)
        else:
            manual[size] = [float(v) for v in circle]
        settings["manual_minimap"] = clean_manual_minimap(manual)
        calibration = settings.get("calibration")
        if isinstance(calibration, dict) and ":" not in size:
            calibration.pop(size, None)  # 自动校准缓存作废：取消手动后重新自动找
        _write(settings)
        return settings["manual_minimap"]


def save_values(**values):
    """只改几个设置项（例如 Mirror酱 CDK），其余保持磁盘上的原样；值为 None 时删除。"""
    with _SAVE_LOCK:
        settings = _read_existing()
        settings.update(values)
        _write({key: value for key, value in settings.items() if value is not None or key not in values})


def _write(settings):
    temporary = PATH.with_name(f"config.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        fsutil.replace(temporary, PATH)
    finally:
        fsutil.discard(temporary)


class BeijingFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created, timezone(timedelta(hours=8))).isoformat(
            sep=" ", timespec="milliseconds")


def setup_logging(console=False):
    directory = ROOT / "logs"
    directory.mkdir(exist_ok=True)
    handlers = [RotatingFileHandler(directory / "bsm.log", maxBytes=256_000, backupCount=2,
                                    encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(BeijingFormatter("%(asctime)s %(levelname)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=handlers)
