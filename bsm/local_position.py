"""Optional, local snapshot of the current screenshot-based position."""
import json
import logging
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time_ns

from .fsutil import discard, replace

MAX_AGE_MS = 1500


def position_timestamp():
    return time_ns() // 1_000_000


def snapshot(observed_at_ms, fix=None, heading=None, status="unavailable"):
    valid = fix is not None and all(isfinite(value) for value in (fix.x, fix.y))
    return {
        "version": 1, "observedAtMs": observed_at_ms, "maxAgeMs": MAX_AGE_MS,
        "valid": valid, "status": "tracking" if valid else status,
        "region": fix.region if valid else None,
        "x": float(fix.x) if valid else None, "y": float(fix.y) if valid else None,
        "heading": float(heading % 360) if valid and heading is not None and isfinite(heading) else None,
    }


class PositionFile:
    def __init__(self, path):
        path = Path(path)
        if not path.is_absolute() or path.suffix.lower() != ".json":
            raise ValueError("请为本机定位选择绝对路径下的新 JSON 文件")
        directory = path.parent.resolve(strict=True)
        if str(directory).startswith("\\\\"):
            raise ValueError("本机定位需要本地目录")
        self.path = directory / path.name
        self.lock = Lock()
        self.closed = False
        self.warned = False
        # Never overwrite a pre-existing file when starting a session.
        with self.path.open("x", encoding="utf-8") as output:
            json.dump(snapshot(position_timestamp(), status="starting"), output, allow_nan=False)

    def observe(self, observed_at_ms, fix, heading, *, confirmed):
        with self.lock:
            if not self.closed:
                self._write(snapshot(observed_at_ms, fix if confirmed else None, heading))

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self._write(snapshot(position_timestamp(), status="stopped"))

    def _write(self, state):
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                    prefix=".ap-position-", delete=False) as output:
                temporary = output.name
                json.dump(state, output, allow_nan=False, separators=(",", ":"))
            # Do not block the live capture loop on a long retry.
            replace(temporary, self.path, retries=2)
        except OSError:
            if not self.warned:
                logging.exception("无法写入本机定位快照")
                self.warned = True
        else:
            self.warned = False
        finally:
            if temporary is not None:
                discard(temporary)
