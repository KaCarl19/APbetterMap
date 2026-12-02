"""OpenCV codecs with Python filesystem I/O for Windows Unicode paths."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


def imread_any(path, mode=cv2.IMREAD_COLOR):
    try:
        encoded = np.fromfile(path, np.uint8)
        return cv2.imdecode(encoded, mode) if encoded.size else None
    except (OSError, cv2.error):
        return None


def atomic_write(path, content):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def imwrite_any(path, image, params=()):
    path = Path(path)
    try:
        ok, encoded = cv2.imencode(path.suffix, image, params)
    except cv2.error as error:
        raise OSError(f"无法编码地图图像 {path}") from error
    if not ok:
        raise OSError(f"无法编码地图图像 {path}")
    atomic_write(path, encoded)
