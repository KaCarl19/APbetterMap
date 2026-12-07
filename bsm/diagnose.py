"""Export the worker's minimap crop and localization diagnostics."""
from collections import deque
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import gettempdir
from urllib.parse import unquote

import cv2
import numpy as np

from . import capture
from .locator import CENTER, RADIUS, base_mask, normalized, visibility_quadrants
from .mapdata import ROOT
from .version import VERSION


def masked_minimap(frame):
    frame = normalized(frame)
    y, x = np.ogrid[:frame.shape[0], :frame.shape[1]]
    circle = (x-CENTER[0])**2 + (y-CENTER[1])**2 <= RADIUS**2
    luma = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[circle]
    b, g, r = cv2.split(frame)
    glyphs = ((np.minimum(np.minimum(b, g), r) > 210) |
              ((r > 215) & (g > 160) & (b < 140))).astype(np.uint8)
    mask = base_mask().astype(bool)
    masked_glyphs = cv2.dilate(glyphs, np.ones((7, 7), np.uint8))[mask]
    stats = {"mean_luma": float(luma.mean()), "p5_luma": float(np.percentile(luma, 5)),
             "p95_luma": float(np.percentile(luma, 95)),
             "masked_glyph_fraction": float(masked_glyphs.mean())}
    return np.where(circle[..., None], frame, 0), stats


_PATH_START = r"(?<![\w:/\\])(?:[a-z]:[\\/]+|\\{2,}(?:[?.][\\/]+(?:[a-z]:[\\/]+)?)?|/+)"
_PATH_DIRECTORY = r"""[^"'<>|:/\\\r\n]+"""
_PATH_PART = r"""[^\s"'<>|,;()[\]{}:=/\\]+"""
_PATH_COMPONENT = rf"{_PATH_PART}(?:[ \t]+{_PATH_PART})*"
_LOG_LOCATION = re.compile(
    rf"""(?P<url>(?<![\w+.-])(?!file://)[a-z][a-z\d+.-]*://[^\s"'<>]+)"""
    rf"""|(?P<path>(?<=["'])(?:file://|{_PATH_START})[^"'\r\n]+"""
    rf"""|file://[^\s"'<>]*|{_PATH_START}(?:{_PATH_DIRECTORY}[\\/]+)*"""
    rf"""(?:{_PATH_COMPONENT}\.[\w-]+|{_PATH_PART})?)""",
    re.IGNORECASE,
)
_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_SENSITIVE_LOG = re.compile(
    r"title|标题|uid|token|\.exe\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"(?<![\w:])(?=[0-9a-f:.]*::|(?:[0-9a-f]{1,4}:){3})"
    r"[0-9a-f:.]+(?:%[\w.-]+)?|"
    r"(?:坐标|coordinates?|position)\s*[:=(]|"
    rf"\b[xy]\s*[:=]\s*{_NUMBER}|"
    rf"(?<![\w:.]){_NUMBER}(?:\s*[,，]\s*|\s+){_NUMBER}(?![\w:.])",
    re.IGNORECASE,
)


def _redact_location(match):
    if match["url"]:
        return "[网址已隐藏]"
    path = match["path"]
    if path.lower().startswith("file://"):
        path = unquote(re.split(r"[?#]", path[7:], maxsplit=1)[0])
        if not re.search(r"[\\/]", path):
            return "[路径已隐藏]"
    name = re.split(r"[\\/]+", path.rstrip("\\/"))[-1]
    return name if name and name not in {".", ".."} and not name.endswith(":") else "[路径已隐藏]"


def log_tail(path, home=None):
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            lines = deque(stream, maxlen=200)
    except OSError:
        return ""
    redacted = []
    for line in lines:
        line = _LOG_LOCATION.sub(_redact_location, line)
        content = re.sub(r"^\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?"
                         r"(?:[+-]\d\d:?\d\d|Z)?", "", line)
        if _SENSITIVE_LOG.search(content):
            line = "[已隐藏敏感日志]\n"
        redacted.append(line)
    return "".join(redacted)


def export(snapshot, *, directory=None, temp_directory=None, log_path=None, home=None):
    frame, _, visible, metadata = snapshot
    data = {key: metadata[key] for key in (
        "client_size", "window_dpi", "monitor", "dpi_awareness_result", "prior", "circle",
        "circle_source", "prior_distance", "region_choice", "searched_scope",
        "loaded_regions", "search_outcomes", "window_exe_stem", "capture_state",
        "capture_hint", "tracker_state", "capture_flags", "frame_shape", "frame_age_ms",
        "tracking", "recognition", "recent_transitions") if key in metadata}
    if metadata.get("window_type") == "云游戏窗口":
        data.update({key: metadata[key] for key in ("window_type", "viewport_rect", "window_class")
                     if key in metadata})
    data.update(schema_version=2, version=VERSION, frozen=bool(getattr(sys, "frozen", False)),
                runtime={"python": ".".join(map(str, sys.version_info[:3])),
                         "opencv": cv2.__version__, "numpy": np.__version__,
                         "architecture_bits": 64 if sys.maxsize > 2**32 else 32},
                windows_build=sys.getwindowsversion().build if sys.platform == "win32" else None,
                minimap_visible=bool(visible), quadrant_stats=None, image_stats=None)
    if metadata.get("game_not_found"):
        data["candidate_windows"] = [
            {"exe_stem": stem, "class": kind, "size": [width, height]}
            for _, stem, kind, _, width, height in capture.list_windows(engine_only=True)
        ]
    png = None
    if frame is not None:
        try:
            masked, data["image_stats"] = masked_minimap(frame)
            data["quadrant_stats"] = visibility_quadrants(frame)
            ok, encoded = cv2.imencode(".png", masked)
        except cv2.error as error:
            raise OSError("无法处理小地图截图") from error
        if not ok:
            raise OSError("无法编码小地图截图")
        png = encoded.tobytes()
    tail = log_tail(log_path or ROOT / "logs" / "bsm.log", home)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("diag-%Y%m%d-%H%M%S")
    for parent in (directory or ROOT / "data" / "diagnostics",
                   temp_directory or Path(gettempdir())):
        folder = parent / stamp
        created = False
        try:
            parent.mkdir(parents=True, exist_ok=True)
            suffix = 0
            while True:
                try:
                    folder.mkdir()
                    created = True
                    break
                except FileExistsError:
                    suffix += 1
                    folder = parent / f"{stamp}-{suffix}"
            if png is not None:
                (folder / "minimap.png").write_bytes(png)
            (folder / "diag.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
            (folder / "log.txt").write_text(tail, encoding="utf-8")
            return folder
        except OSError as error:
            if created:
                shutil.rmtree(folder, ignore_errors=True)
            failure = error
    raise failure
