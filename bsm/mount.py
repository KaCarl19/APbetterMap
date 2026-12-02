"""骑乘状态与坐骑冲刺冷却识别：基于游戏右下角技能栏与按键胶囊特征。"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MountState:
    mounted: bool = False
    dash_ready: bool = False


def _keycap_metrics(frame_bgr, dx_h):
    """测量右下角技能槽正下方按键胶囊（Space / Shift / E）的高对比文本跨度。"""
    h, w = frame_bgr.shape[:2]
    cx = int(round(w - dx_h * h))
    y1, y2 = int(round(0.954 * h)), min(h, int(round(0.985 * h)))
    x1, x2 = max(0, cx - int(round(0.032 * h))), min(w, cx + int(round(0.032 * h)))
    if y2 <= y1 or x2 <= x1:
        return 0.0, 0.0
    strip = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    bg = cv2.GaussianBlur(gray, (0, 0), max(2.0, h * 0.008))
    diff = cv2.subtract(gray, bg)
    mask = (diff > 26) & (hsv[:, :, 2] > 140) & (hsv[:, :, 1] < 95)
    cols = np.where(mask.any(axis=0))[0]
    span = (cols[-1] - cols[0] + 1) / h if cols.size >= 2 else 0.0
    return span, float(mask.any(axis=0).mean())


def _slot_metrics(frame_bgr, dx_h, cy_h=0.925):
    """提取右下角单个圆形技能槽的内盘亮度、外环高亮与亮像素横向分布特征。"""
    h, w = frame_bgr.shape[:2]
    cx, cy = int(round(w - dx_h * h)), int(round(cy_h * h))
    r_out = max(8, int(round(0.036 * h)))
    y1, y2 = max(0, cy - r_out), min(h, cy + r_out + 1)
    x1, x2 = max(0, cx - r_out), min(w, cx + r_out + 1)
    if y2 <= y1 or x2 <= x1:
        return {
            "med_v": 255.0, "p90_v": 0.0, "p95_v": 0.0, "w150": 0.0,
            "w_span": 0.0, "big_ring_hi": 0.0, "sm_ring_v": 255.0, "color_frac": 0.0,
        }
    patch = frame_bgr[y1:y2, x1:x2]
    ph, pw = patch.shape[:2]
    yy, xx = np.ogrid[:ph, :pw]
    dist = np.sqrt((xx - (cx - x1)) ** 2 + (yy - (cy - y1)) ** 2) / h
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]

    in_c = dist <= 0.022
    sm_ring = (dist >= 0.023) & (dist <= 0.030)
    big_ring = (dist >= 0.028) & (dist <= 0.036)

    med_v = float(np.median(v[in_c])) if in_c.any() else 255.0
    p90_v = float(np.percentile(v[in_c], 90)) if in_c.any() else 0.0
    p95_v = float(np.percentile(v[in_c], 95)) if in_c.any() else 0.0
    bright = in_c & (v > 150) & (s < 80)
    w150 = float(bright.sum()) / max(1, int(in_c.sum()))
    _, xs = np.where(bright)
    r_px = max(1.0, 0.025 * h)
    w_span = (xs.max() - xs.min() + 1) / (2 * r_px) if xs.size >= 2 else 0.0
    big_ring_hi = float((v[big_ring] > 180).mean()) if big_ring.any() else 0.0
    sm_ring_v = float(v[sm_ring].mean()) if sm_ring.any() else 255.0
    color_frac = float(((s > 75) & (v > 95))[in_c].mean()) if in_c.any() else 0.0
    return {
        "med_v": med_v,
        "p90_v": p90_v,
        "p95_v": p95_v,
        "w150": w150,
        "w_span": w_span,
        "big_ring_hi": big_ring_hi,
        "sm_ring_v": sm_ring_v,
        "color_frac": color_frac,
    }


def detect_mount_state(frame_bgr):
    """检测是否处于坐骑骑乘状态，以及右下角坐骑冲刺（Shift）是否已冷却完毕。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return MountState(False, False)
    h, w = frame_bgr.shape[:2]
    if h < 200 or w < 320:
        return MountState(False, False)

    s1 = _slot_metrics(frame_bgr, 0.068, 0.922)
    s2 = _slot_metrics(frame_bgr, 0.152, 0.925)
    s3 = _slot_metrics(frame_bgr, 0.225, 0.925)
    s4 = _slot_metrics(frame_bgr, 0.308, 0.926)
    k2_span, k2_cols = _keycap_metrics(frame_bgr, 0.152)
    k3_span, k3_cols = _keycap_metrics(frame_bgr, 0.225)
    k4_span, _ = _keycap_metrics(frame_bgr, 0.308)

    slot2_dark_disc = (
        s2["med_v"] <= 85.0
        and s2["big_ring_hi"] < 0.15
        and s2["sm_ring_v"] < 95.0
        and s2["color_frac"] < 0.25
    )
    slot2_has_icon = s2["p95_v"] >= 95.0
    slot2_shift_keycap = k2_span >= 0.018 and k2_cols >= 0.24
    no_foot_rings = (
        s1["big_ring_hi"] < 0.25
        and s1["sm_ring_v"] < 130.0
        and s3["big_ring_hi"] < 0.18
        and s3["sm_ring_v"] < 120.0
    )
    no_foot_shift = not (k4_span >= 0.018 and s4["w150"] >= 0.10)
    has_space_keycap = k3_span >= 0.022 and k3_cols >= 0.28

    mounted = bool(
        slot2_dark_disc
        and slot2_has_icon
        and slot2_shift_keycap
        and no_foot_rings
        and (no_foot_shift or has_space_keycap)
    )
    dash_ready = bool(
        mounted
        and s2["p90_v"] >= 140.0
        and s2["w150"] >= 0.10
        and s2["w_span"] >= 0.42
    )
    return MountState(mounted=mounted, dash_ready=dash_ready)


class MountMonitor:
    """骑乘状态去抖器：退出骑乘需连续数帧未命中才清零，防止单帧遮挡/特效闪烁误停。"""

    def __init__(self, drop_frames=2):
        self.drop_frames = max(1, int(drop_frames))
        self.state = MountState()
        self._absent = 0

    def reset(self):
        self.state = MountState()
        self._absent = 0

    def update(self, detected):
        if detected.mounted:
            self._absent = 0
            self.state = detected
            return self.state
        if self.state.mounted:
            self._absent += 1
            if self._absent < self.drop_frames:
                self.state = MountState(mounted=True, dash_ready=False)
                return self.state
        self._absent = 0
        self.state = MountState(mounted=False, dash_ready=False)
        return self.state
