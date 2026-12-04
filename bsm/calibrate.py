"""从游戏客户区左上角识别小地图圆环。"""
import cv2
import numpy as np

from .locator import CENTER, FRAME_SIZE, RADIUS, minimap_visible


def search_size(width, height):
    return min(int(.45 * width), height), height // 2


def prior_circle(width, height):
    base = min(height, width * 9/16)
    return .1338*base, .1144*base, .0855*base


# 云游戏（如 TapTap 云玩）串流的是手机版界面：小地图更靠右下、略大。
# 比例按游戏画面高度，实测 TapTap 云玩 2404x1352 画面圆环 (250, 212, 144)。
MOBILE_PRIOR = (.1849, .1568, .1065)


def mobile_prior_circle(width, height):
    base = min(height, width * 9/16)
    return tuple(ratio * base for ratio in MOBILE_PRIOR)


def prior_distance(circle, prior):
    return max(abs(value - expected) for value, expected in zip(circle, prior)) / prior[2]


def roi_bounds(cx, cy, radius):
    scale = radius / RADIUS
    x, y = CENTER
    width, height = FRAME_SIZE
    return tuple(map(round, (cx - x * scale, cy - y * scale,
                             cx + (width - x) * scale, cy + (height - y) * scale)))


def clipped_roi(bounds, width, height):
    x1, y1, x2, y2 = bounds
    left, top, right, bottom = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if left >= right or top >= bottom:
        return (0, 0, 0, 0), (0, y2-y1, 0, x2-x1)
    return (left, top, right, bottom), (top-y1, y2-bottom, left-x1, x2-right)


def pad_roi(frame, padding):
    if not frame.size and any(padding):
        top, bottom, left, right = padding
        return np.zeros((top+bottom, left+right, *frame.shape[2:]), dtype=frame.dtype)
    return cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT) if any(padding) else frame


def crop_roi(frame, bounds):
    (left, top, right, bottom), padding = clipped_roi(bounds, *frame.shape[1::-1])
    return pad_roi(frame[top:bottom, left:right], padding)


_ANGLES = np.arange(160, dtype=np.float32) * (2*np.pi/160)
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)
_CIRCLE_FIT = np.column_stack((_COS, _SIN, np.ones_like(_COS)))
# 参考截图中亮脊相对于定位器圆心的偏移，以及实测亮脊半径。
_REFERENCE_RIDGE_Y = -1
_REFERENCE_RIDGE_RADIUS = 122.5


def _ridge(gray, circles):
    x, y, r = np.asarray(circles, dtype=np.float32).T[:, :, None]
    samples = []
    for offset in (-4, -1, 0, 3):
        ring = r * (1 + offset/RADIUS)
        samples.append(cv2.remap(gray, x + ring*_COS, y + ring*_SIN, cv2.INTER_LINEAR))
    inside, inner, outer, outside = samples
    ridge = np.maximum(inner, outer) - .5*(inside + outside)
    coverage = (ridge.reshape(-1, 4, 40) > 3).mean(axis=2)
    # Cap bright details so a few strong arcs cannot dominate a continuous ring.
    score = np.clip(ridge, -8, 18).mean(axis=1)
    return score, (coverage >= .35).sum(axis=1)


def _register(gray, cx, cy, radius):
    scale = radius / RADIUS
    offsets = np.arange(-40, 41, dtype=np.float32)[:, None] * (.125 * scale)
    radii = radius + offsets
    profile = cv2.remap(gray, cx + radii*_COS, cy + radii*_SIN, cv2.INTER_LINEAR)
    ridge = profile[8:-8] - .5*(profile[:-16] + profile[16:])
    peaks = ridge.argmax(axis=0)
    valid = ridge.max(axis=0) > 4
    if valid.sum() < 80:
        return None
    basis = _CIRCLE_FIT[valid]
    radial_peaks = offsets[8:-8, 0][peaks[valid]]
    correction = np.linalg.lstsq(basis, radial_peaks, rcond=None)[0]
    if np.count_nonzero(np.abs(radial_peaks - basis @ correction) <= 1.5*scale) < 80:
        return None
    dx, dy, dr = correction
    scale = float(radius + dr) / _REFERENCE_RIDGE_RADIUS
    return float(cx + dx), float(cy + dy - _REFERENCE_RIDGE_Y * scale), RADIUS * scale


def plausible(cx, cy, radius, height):
    """小地图贴在左上角：外接框离左/上边都不远（实测 1440p 约 70/42 像素）。
    挡住窗口化切换中途、游戏世界里圆形物体等误检（实测曾误检到 (650,416)）。"""
    return (.035*height <= radius <= .16*height
            and cx - radius <= .2*height and cy - radius <= .2*height)


def detect_minimap(client_bgr, client_size=None):
    """返回客户区圆形坐标及分数，优先检查默认 HUD 布局。"""
    detection, _ = calibrate_minimap(client_bgr, client_size)
    return detection


def game_viewport(frame):
    """Return the stream rectangle as (left, top, width, height)."""
    height, width = frame.shape[:2]

    def edges(lines):
        stride = max(1, lines.shape[1] // 128)
        low, high = np.percentile(lines[:, ::stride], (15, 85), axis=1)
        content = np.max(high - low, axis=1) > 12
        # Require adjacent textured lines to ignore isolated compression artifacts.
        starts = np.flatnonzero(np.convolve(content.astype(int), np.ones(5), "valid") == 5)
        if not starts.size:
            return [], []
        gaps = np.flatnonzero(np.diff(starts) >= 12)
        leading = [starts[0], *starts[gaps + 1]]
        trailing = [starts[-1] + 5, *(starts[gaps] + 5)]
        return ([int(i) for i in leading if i < .3 * len(lines)],
                [int(i) for i in trailing if i > .7 * len(lines)])

    if width < 640 or height < 360:
        return None
    tops, bottoms = edges(frame)
    lefts, rights = edges(frame[height//3:height*2//3].swapaxes(0, 1))
    candidates = []
    for top in tops:
        for bottom in bottoms:
            h = bottom - top
            if h < 360:
                continue
            for left in lefts:
                for right in rights:
                    w = right - left
                    if w >= 640 and abs(w / h - 16 / 9) <= .09:
                        candidates.append((left, top, w, h))
    return min(candidates, key=lambda rect: (abs(rect[2] / rect[3] - 16 / 9),
                                            -rect[2] * rect[3]), default=None)


def calibrate_cloud_minimap(frame):
    viewport = game_viewport(frame)
    if viewport is not None:
        left, top, width, height = viewport
        view = frame[top:top+height, left:left+width]
        # 云游戏可能是手机版或电脑版界面：先只在两种固定位置找，都不像再用电脑版位置做霍夫搜索。
        for prior, hough in ((mobile_prior_circle(width, height), False),
                             (prior_circle(width, height), False), (None, True)):
            detection, source = calibrate_minimap(view, prior=prior, use_hough=hough)
            if detection is not None:
                x, y, radius, score = detection
                return (x + left, y + top, radius, score), source, viewport
    detection, source = calibrate_minimap(frame, wide_search=True)
    return detection, source, viewport


def calibrate_minimap(client_bgr, client_size=None, cached=None, *, prefer_hough=False,
                      wide_search=False, prior=None, use_hough=True):
    width, height = client_size or client_bgr.shape[1::-1]
    sw, sh = search_size(width, height)
    if wide_search:
        sw, sh = int(.55 * width), int(.60 * height)
    area = client_bgr[:sh, :sw]
    if min(area.shape[:2]) < 20:
        return None, None
    prior = prior or prior_circle(width, height)
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.float32)
    offsets = np.array([(x, y, r) for x in (-1, 0, 1) for y in (-1, 0, 1)
                        for r in (-1, 0, 1)], dtype=np.float32)
    nearby = np.asarray(prior, dtype=np.float32) + offsets * (.02 * prior[2])
    scores, _ = _ridge(gray, nearby)
    index = scores.argmax()
    refined = tuple(map(float, nearby[index]))
    detected = None
    if scores[index] >= 6:
        registered = _register(gray, *refined)
        for circle in (registered, refined, prior):
            if (circle and prior_distance(circle, prior) <= .05
                    and minimap_visible(crop_roi(area, roi_bounds(*circle)))):
                detected = (*circle, float(scores[index]))
                break
    if cached and minimap_visible(crop_roi(area, roi_bounds(*cached))):
        return (*cached, 0.), "cache"
    if detected is not None and not prefer_hough:
        return detected, "prior"
    if detected is None or prefer_hough:
        # 游戏更新/带鱼屏下 HUD 位置可能偏离默认先验数十像素，
        # 霍夫又容易被密集纹理拖垮；先在先验邻域内直接搜亮脊。
        wide = _detect_wide(area, gray, prior, height)
        if wide is not None:
            return wide, "prior-wide"
        # 先验完全失效时（分辨率/UI 缩放/HUD 大幅变化），在左上 HUD 区域做全域粗搜，
        # 找到大致圆环后再回满分辨率拟合；只作为兜底，不参与每帧跟踪。
        global_detection = _detect_global(area, gray, prior, height, width)
        if global_detection is not None:
            return global_detection, "global"
    if not use_hough:
        return (detected, "prior") if detected else (None, None)
    hough = (_detect_hough(area, gray, height, prior, wide_search=True) if wide_search
             else _detect_hough(area, gray, height, prior))
    return (hough, "hough") if hough else (detected, "prior" if detected else None)


def _detect_wide(area, gray, prior, height):
    """在先验附近按固定步长搜索圆环，容忍 HUD 位置偏移（实测 3440x1440 时 x 偏 40 像素）。"""
    cx, cy, radius = prior
    xs = np.arange(cx - .06*height, cx + .06*height + 1e-3, .008*height, dtype=np.float32)
    ys = np.arange(cy - .04*height, cy + .04*height + 1e-3, .008*height, dtype=np.float32)
    radii = np.array([radius * .975, radius, radius * 1.025], dtype=np.float32)
    circles = np.array([(x, y, r) for y in ys for x in xs for r in radii], dtype=np.float32)
    scores = np.empty(len(circles), dtype=np.float32)
    for start in range(0, len(circles), 4000):
        scores[start:start+4000] = _ridge(gray, circles[start:start+4000])[0]
    coarse = circles[int(scores.argmax())]
    offsets = np.array([(x, y, r) for x in (-6, -4, -2, 0, 2, 4, 6)
                        for y in (-6, -4, -2, 0, 2, 4, 6) for r in (-2, -1, 0, 1, 2)],
                       dtype=np.float32)
    nearby = coarse + offsets * (height / 1440.)
    scores, _ = _ridge(gray, nearby)
    for index in np.argsort(scores)[-8:][::-1]:
        cx, cy, radius = map(float, nearby[index])
        if not plausible(cx, cy, radius, height):
            continue
        registered = _register(gray, cx, cy, radius)
        if registered and plausible(*registered, height) and minimap_visible(
                crop_roi(area, roi_bounds(*registered))):
            return (*registered, float(scores[index]))
        # 未通过圆拟合的候选只在亮脊很强时接受，避免把密集纹理当成圆环。
        if scores[index] >= 10 and minimap_visible(crop_roi(area, roi_bounds(cx, cy, radius))):
            return cx, cy, radius, float(scores[index])
    return None


def _detect_global(area, gray, prior, height, width):
    """在左上 HUD 区域做全域粗搜，先验只用于限定半径和大致范围。

    分辨率、UI 缩放或 HUD 布局变化时，默认先验可能偏离很远；此时先在
    低密度网格上找亮脊圆环，再把少量高分候选回满分辨率做圆拟合与可见性
    验证。它只在先验邻域搜索失败后调用，不参与每帧跟踪。
    """
    sh, sw = area.shape[:2]
    cx, cy, radius = prior
    x0 = max(int(.03 * width), 0)
    x1 = min(sw, int(cx + .18 * width), int(.32 * width))
    y0 = max(int(.02 * height), 0)
    y1 = min(sh, int(cy + .14 * height), int(.30 * height))
    if x1 <= x0 or y1 <= y0:
        return None
    step = max(6, int(.006 * height))
    xs = np.arange(x0, x1, step, dtype=np.float32)
    ys = np.arange(y0, y1, step, dtype=np.float32)
    if not len(xs) or not len(ys):
        return None
    radii = np.array([radius * .82, radius * .91, radius,
                      radius * 1.09, radius * 1.18], dtype=np.float32)
    circles = np.array([(x, y, r) for y in ys for x in xs for r in radii], dtype=np.float32)
    scores = np.empty(len(circles), dtype=np.float32)
    for start in range(0, len(circles), 4000):
        scores[start:start + 4000] = _ridge(gray, circles[start:start + 4000])[0]
    local_offsets = np.array([(dx, dy, dr) for dx in (-step/2, 0, step/2)
                              for dy in (-step/2, 0, step/2)
                              for dr in (-.02*radius, 0, .02*radius)], dtype=np.float32)
    for index in np.argsort(scores)[-32:][::-1]:
        nearby = circles[index] + local_offsets
        local_scores = _ridge(gray, nearby)[0]
        best_score = float(local_scores.max())
        x, y, r = map(float, nearby[int(local_scores.argmax())])
        if not plausible(x, y, r, height):
            continue
        registered = _register(gray, x, y, r)
        if registered and plausible(*registered, height) and minimap_visible(
                crop_roi(area, roi_bounds(*registered))):
            return (*registered, best_score)
        # 未通过圆拟合的候选只在亮脊很强时接受，避免把密集纹理当成圆环。
        if best_score >= 10 and minimap_visible(crop_roi(area, roi_bounds(x, y, r))):
            return x, y, r, best_score
    return None


def _detect_hough(area, full_gray, height, prior, *, wide_search=False):
    sh, sw = area.shape[:2]
    scale = min(1., 680 / height)
    small = cv2.resize(area, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else area
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), .7)
    # 限制密集纹理产生的霍夫投票数，避免过场画面拖慢工作线程。
    for threshold in (90, 145, 230, 365, 580, 920):
        if cv2.countNonZero(cv2.Canny(blurred, threshold/2, threshold)) <= 8500:
            break
    else:
        return None
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT,
                               dp=1, minDist=12, param1=threshold, param2=26,
                               minRadius=max(1, int(.035*height*scale)),
                               maxRadius=round(.16*height*scale))
    if circles is None:
        return None
    candidates = circles[0][:48].copy()
    candidates[:, 2] += 1  # 霍夫投票来自圆环的边缘。
    score, _ = _ridge(gray.astype(np.float32), candidates)
    nearest = np.argsort(np.max(np.abs(candidates / scale - prior), axis=1))[:3]
    selected = np.unique(np.r_[np.arange(min(4, len(candidates))), np.argsort(score)[-3:], nearest])
    seeds = candidates[selected] / scale
    seeds[:, :2] += .5/scale - .5

    def plausible_position(x, y, r):
        if wide_search:
            return .035*height <= r <= .16*height and r <= x < sw-r and r <= y < sh-r
        return plausible(x, y, r, height)

    for step in (1.5/scale, .5/scale):
        offsets = np.array([(x, y, r) for x in range(-2, 3) for y in range(-2, 3)
                            for r in range(-2, 3)], dtype=np.float32) * step
        nearby = (seeds[:, None] + offsets).reshape(-1, 3)
        scores, quadrants = _ridge(full_gray, nearby)
        indices = scores.reshape(len(seeds), -1).argmax(axis=1) + np.arange(len(seeds))*len(offsets)
        seeds = nearby[indices]
    for index in sorted(indices, key=lambda i: (prior_distance(nearby[i], prior), -scores[i])):
        cx, cy, radius = map(float, nearby[index])
        if not (plausible_position(cx, cy, radius) and radius <= cx < sw-radius
                and radius <= cy < sh-radius and quadrants[index] >= 3 and scores[index] >= 6):
            continue
        registered = _register(full_gray, cx, cy, radius)
        if (registered and plausible_position(*registered)
                and minimap_visible(crop_roi(area, roi_bounds(*registered)))):
            return *registered, float(scores[index])
    return None
