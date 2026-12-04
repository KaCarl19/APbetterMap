"""根据小地图中心金色箭头估计顺时针航向。"""
import math

import cv2
import numpy as np

from .locator import CENTER, normalized


class HeadingSmoother:
    """抑制金色箭头单帧误检造成的朝向乱转。

    金色地形/任务标记偶尔会被当成中心箭头，PCA 主轴也可能瞬间翻转 180°。
    小角度变化做指数平滑；超过 max_step 的跳变必须连续 confirm 帧方向一致
    才接受，避免箭头在屏幕上胡乱旋转。
    """

    def __init__(self, gain=.35, max_step=65., confirm=2):
        self.gain = gain
        self.max_step = max_step
        self.confirm = confirm
        self.value = None
        self.pending = None
        self.pending_count = 0

    @staticmethod
    def _delta(a, b):
        return (a - b + 180.) % 360. - 180.

    def update(self, value):
        if value is None:
            return self.value
        value %= 360.
        if self.value is None:
            self.value = value
            return self.value
        delta = self._delta(value, self.value)
        if abs(delta) <= self.max_step:
            self.value = (self.value + self.gain * delta) % 360.
            self.pending = None
            self.pending_count = 0
            return self.value
        # 大幅跳变先挂起，连续多帧一致才当作真实转向。
        if self.pending is not None and abs(self._delta(value, self.pending)) <= 20.:
            self.pending_count += 1
        else:
            self.pending = value
            self.pending_count = 1
        if self.pending_count >= self.confirm:
            self.value = value
            self.pending = None
            self.pending_count = 0
        return self.value


def estimate_heading(frame):
    frame = normalized(frame)
    x, y = CENTER
    crop = frame[y-14:y+15, x-14:x+15]
    if crop.shape[:2] != (29, 29):
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (12, 100, 185), (42, 255, 255))
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(gold)
    near = [i for i in np.unique(labels[11:18, 11:18])
            if i and 24 <= stats[i, cv2.CC_STAT_AREA] <= 260]
    if not near:
        return None
    component = min(near, key=lambda i: math.dist(centroids[i], (14, 14)))
    rows, columns = np.where(labels == component)
    points = np.column_stack((columns, rows)).astype(np.float32)
    centered = points-points.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    if values[1] < 1.22*values[0]:
        return None
    axis = vectors[:, 1]
    projections = centered @ axis
    if abs(projections.max()+projections.min()) < .35:
        return None
    if projections.max() < -projections.min():
        axis = -axis
    return math.degrees(math.atan2(float(axis[0]), -float(axis[1]))) % 360
