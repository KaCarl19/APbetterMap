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

DEFAULTS = {"geometry": "840x650-30+80", "zoom": 1.0, "hz": 15, "kibo_filter": None, "region": "auto", "last_region": "xysg"}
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


def normalize_hz(value):
    try:
        hz = float(value)
        if math.isfinite(hz):
            return min(60.0, max(1.0, hz))
    except (ValueError, TypeError, OverflowError):
        pass
    return DEFAULTS["hz"]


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
    settings["hz"] = normalize_hz(settings["hz"])
    names = settings.get("kibo_filter")
    settings["kibo_filter"] = sorted({name for name in names if isinstance(name, str) and name}) if isinstance(names, list) else None
    if not isinstance(settings.get("calibration"), dict):
        settings["calibration"] = {}
    return settings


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
        stored = sanitize_settings(_read_existing())["calibration"]
        calibration = {**settings.get("calibration", {}), **stored}
        _write({**settings, "calibration": calibration})


def save_calibration(size, circle):
    with _SAVE_LOCK:
        settings = _read_existing()  # 读失败就放弃这次保存，不能用空设置覆盖
        if not isinstance(settings.get("calibration"), dict):
            settings["calibration"] = {}
        settings["calibration"][size] = list(circle)
        _write(settings)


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
