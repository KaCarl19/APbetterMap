"""在地图上画线（玩家自己的跟跑路线）：纯函数部分，便于测试。"""
import math
import uuid

from .store import DRAW_COLORS, MAX_POINTS


def simplify(points, epsilon):
    """Douglas–Peucker 折线简化（地图坐标），保留首尾点。"""
    if len(points) < 3 or epsilon <= 0:
        return [list(p) for p in points]
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        (x1, y1), (x2, y2) = points[start], points[end]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        best, index = -1.0, None
        for i in range(start + 1, end):
            px, py = points[i]
            if length == 0:
                distance = math.hypot(px - x1, py - y1)
            else:
                distance = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / length
            if distance > best:
                best, index = distance, i
        if index is not None and best > epsilon:
            keep[index] = True
            stack += [(start, index), (index, end)]
    return [list(p) for p, k in zip(points, keep) if k]


def new_stroke(points, color, zoom):
    """把一笔原始坐标整理成可保存的线：按当前缩放简化（约 1.5 屏幕像素误差），太短的丢弃。"""
    if len(points) < 2:
        return None
    simplified = simplify(points, 1.5 / max(zoom, 1e-6))[:MAX_POINTS]
    if len(simplified) < 2:
        return None
    total = sum(math.dist(a, b) for a, b in zip(simplified, simplified[1:]))
    if total * zoom < 6:  # 屏幕上不到 6 像素，算误点
        return None
    return {"id": uuid.uuid4().hex, "color": color if color in DRAW_COLORS else DRAW_COLORS[0],
            "points": [[round(x, 1), round(y, 1)] for x, y in simplified]}


def stroke_length(stroke):
    points = stroke["points"]
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))
