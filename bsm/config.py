"""设置和北京时间日志。"""
from datetime import datetime, timedelta, timezone
import json
import logging
import math
from logging.handlers import RotatingFileHandler
import os
from threading import Lock

from .mapdata import REGIONS, ROOT

DEFAULTS = {"geometry": "840x650-30+80", "zoom": 1.0, "hz": 5, "region": "auto", "last_region": "xysg"}
PATH = ROOT / "config.json"
_SAVE_LOCK = Lock()


def load():
    try:
        settings = json.loads(PATH.read_text(encoding="utf-8-sig"))
        settings = {**DEFAULTS, **settings}
        if settings.get("last_region") not in REGIONS:
            settings["last_region"] = DEFAULTS["last_region"]
        if settings["region"] != "auto" and settings["region"] not in REGIONS:
            settings["region"] = DEFAULTS["region"]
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
        return settings
    except (OSError, ValueError, TypeError):
        return {**DEFAULTS, "calibration": {}}


def save(settings):
    with _SAVE_LOCK:
        calibration = {**settings.get("calibration", {}), **load()["calibration"]}
        _write({**settings, "calibration": calibration})


def save_calibration(size, circle):
    with _SAVE_LOCK:
        settings = load()
        settings["calibration"][size] = list(circle)
        _write(settings)


def _write(settings):
    temporary = PATH.with_name(f"config.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(PATH)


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
