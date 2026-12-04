"""根据小地图中心金色箭头的完整轮廓估计顺时针航向。"""
from functools import lru_cache
import math

import cv2
import numpy as np

from .locator import CENTER, normalized

SHAPE_SIZE = 40
SHAPE_AREA = 220
ANGLE_STEP = 2
MIN_OVERLAP = .72
MIN_DIRECTION_MARGIN = .06
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def normalized_shape(mask):
    moments = cv2.moments(mask, binaryImage=True)
    area = moments["m00"]
    if area < 1:
        return None
    scale = math.sqrt(SHAPE_AREA / area)
    center = (SHAPE_SIZE - 1) / 2
    transform = np.array([
        [scale, 0, center - scale * moments["m10"] / area],
        [0, scale, center - scale * moments["m01"] / area],
    ], dtype=np.float32)
    return cv2.warpAffine(mask, transform, (SHAPE_SIZE, SHAPE_SIZE),
                          flags=cv2.INTER_NEAREST)


@lru_cache(maxsize=1)
def arrow_templates():
    masks = []
    # Fit the actual kite-shaped arrow, including its short pointed tail.
    for angle in range(0, 360, ANGLE_STEP):
        radians = math.radians(angle)
        rotation = np.array([[math.cos(radians), -math.sin(radians)],
                             [math.sin(radians), math.cos(radians)]])
        for width in (.45, .55, .65, .75, .85):
            for tail in (.20, .27, .34, .41):
                vertices = np.array([[0, -1], [width / 2, -tail], [0, 0],
                                     [-width / 2, -tail]], dtype=np.float32)
                moments = cv2.moments(vertices)
                center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
                points = (vertices - center) @ rotation.T
                points *= math.sqrt(SHAPE_AREA / moments["m00"])
                points += (SHAPE_SIZE - 1) / 2
                mask = np.zeros((SHAPE_SIZE, SHAPE_SIZE), dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.rint(points * 16).astype(np.int32), 1, shift=4)
                masks.append(np.packbits(mask.ravel()))
    templates = np.stack(masks)
    areas = _POPCOUNT[templates].sum(axis=1)
    return templates, areas


def silhouette_heading(mask):
    shape = normalized_shape(mask)
    if shape is None:
        return None
    packed = np.packbits(shape.ravel() != 0)
    area = _POPCOUNT[packed].sum()
    templates, template_areas = arrow_templates()
    intersections = _POPCOUNT[np.bitwise_and(templates, packed)].sum(axis=1)
    overlap = intersections / (template_areas + area - intersections)
    scores = overlap.reshape(360 // ANGLE_STEP, -1).max(axis=1)
    best = int(scores.argmax())
    angles = np.arange(len(scores)) * ANGLE_STEP
    direction = best * ANGLE_STEP
    distances = np.abs((angles - direction + 180) % 360 - 180)
    alternative = scores[distances >= 60].max()
    if scores[best] < MIN_OVERLAP or scores[best] - alternative < MIN_DIRECTION_MARGIN:
        return None
    return float(direction)


def estimate_heading(frame):
    frame = normalized(frame)
    x, y = CENTER
    crop = frame[y-18:y+19, x-18:x+19]
    if crop.shape[:2] != (37, 37):
        return None
    # Include the pale fill and white border; the dark diamond is inside the contour.
    b, g, r = crop.astype(np.int16).transpose(2, 0, 1)
    bright = ((r >= 205) & (g >= 145) & (r >= b) & (r - g >= -12)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(bright)
    near = [i for i in np.unique(labels[15:22, 15:22])
            if i and 65 <= stats[i, cv2.CC_STAT_AREA] <= 340]
    if not near:
        return None
    component = min(near, key=lambda i: math.dist(centroids[i], (18, 18)))
    left, top, width, height, area = stats[component]
    if left == 0 or top == 0 or left + width >= 37 or top + height >= 37:
        return None
    points = cv2.findNonZero((labels == component).astype(np.uint8))
    hull = cv2.convexHull(points)
    mask = np.zeros((37, 37), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    if area / np.count_nonzero(mask) < .65:
        return None
    return silhouette_heading(mask)


def angle_delta(target, origin):
    return (target - origin + 180.0) % 360.0 - 180.0


class HeadingTracker:
    """保留短暂缺测前的航向，并确认幅度较大的角度变化。"""

    HOLD_SECONDS = 2.0
    JUMP_DEGREES = 75.0
    CONFIRM_DEGREES = 30.0
    SMOOTH_SECONDS = .065
    DEADBAND_DEGREES = 2.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.context = None
        self.angle = self.last_valid = self.pending = None

    def update(self, measured, now, context):
        if context is None:
            self.reset()
            return None
        if context != self.context:
            self.reset()
            self.context = context

        if self.last_valid is not None and now - self.last_valid > self.HOLD_SECONDS:
            self.angle = self.last_valid = self.pending = None

        if measured is None or not math.isfinite(measured):
            if self.pending is not None and now - self.pending[1] > self.HOLD_SECONDS:
                self.pending = None
            return self.angle

        measured %= 360.0
        if self.angle is None:
            self.angle, self.last_valid = measured, now
            return self.angle

        delta = angle_delta(measured, self.angle)
        if abs(delta) >= self.JUMP_DEGREES:
            if (self.pending is None or now - self.pending[1] > self.HOLD_SECONDS
                    or abs(angle_delta(measured, self.pending[0])) > self.CONFIRM_DEGREES):
                self.pending = measured, now
                return self.angle
            self.angle = measured
        elif abs(delta) > self.DEADBAND_DEGREES:
            dt = max(0.0, now - self.last_valid)
            alpha = -math.expm1(-dt / self.SMOOTH_SECONDS)
            self.angle = (self.angle + delta * alpha) % 360.0
        self.last_valid = now
        self.pending = None
        return self.angle
