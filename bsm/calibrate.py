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
    return next(iter(viewport_candidates(frame)), None)


def viewport_candidates(frame):
    """所有可能的游戏画面矩形，最像 16:9 且最大的在前。浏览器的标签栏、侧栏也有纹理，第一个不一定对。"""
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
        return []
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
    candidates.sort(key=lambda rect: (abs(rect[2] / rect[3] - 16 / 9), -rect[2] * rect[3]))
    # 工具栏的文字紧贴着游戏画面时，上边会偏高几个像素：左右和下边可信，按 16:9 反推上边再补一份。
    snapped = []
    for left, top, w, h in candidates:
        exact = round(w * 9 / 16)
        if exact >= 360 and 2 < h - exact:
            snapped.append((left, top + h - exact, w, exact))
    return candidates + snapped


VIEWPORT_TRIES = 12


def calibrate_cloud_minimap(frame):
    viewports = viewport_candidates(frame)[:VIEWPORT_TRIES]

    def attempt(viewport, prior, hough):
        left, top, width, height = viewport
        view = frame[top:top+height, left:left+width]
        detection, source = calibrate_minimap(view, prior=prior and prior(width, height), use_hough=hough)
        if detection is None:
            return None
        x, y, radius, score = detection
        return (x + left, y + top, radius, score), source, viewport

    # 云游戏可能是手机版或电脑版界面：先只在两种固定位置找，都不像再用电脑版位置做霍夫搜索。
    # 网页的标签栏、侧栏会让第一个矩形偏大，所以每个候选画面都试一遍固定位置。
    for viewport in viewports:
        for prior in (mobile_prior_circle, prior_circle):
            if found := attempt(viewport, prior, False):
                return found
    if viewports and (found := attempt(viewports[0], None, True)):
        return found
    detection, source = calibrate_minimap(frame, wide_search=True)
    # 所有候选画面都对不上小地图：矩形不可信，不拿它去算按钮、结算文字的位置。
    return detection, source, None if detection is not None else next(iter(viewports), None)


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
    if not use_hough:
        return (detected, "prior") if detected else (None, None)
    if detected is None and not wide_search:
        band = _detect_band(gray, area, height, prior)
        if band is not None:
            return band, "band"
    hough = (_detect_hough(area, gray, height, prior, wide_search=True) if wide_search
             else _detect_hough(area, gray, height, prior))
    return (hough, "hough") if hough else (detected, "prior" if detected else None)


def _ridge_batched(gray, circles, batch=8192):
    # cv2.remap 的输出行数须小于 SHRT_MAX，候选多时分批。
    parts = [_ridge(gray, circles[i:i+batch]) for i in range(0, len(circles), batch)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# 带鱼屏（21:9、32:9）下游戏把左上角 HUD 整体右移（实测 3440x1440 圆心右移约 40 像素，
# 高度和半径不变），超出默认位置的容差；宽搜索区域里植被纹理多，霍夫阈值被抬高后又找不到圆。
# 默认位置失败后先沿它所在的横带扫圆环。范围和步长都以默认半径为单位，与画面宽度无关。
BAND_X = (-.5, 1.65)
BAND_Y = (-.4, .4)
BAND_R = (.94, 1.0, 1.06)
BAND_STEP = .047      # 粗扫步长（1440p 约 5.8 像素），在模糊图上做，峰变宽后不会漏
BAND_SEEDS = 4


def _detect_band(gray, area, height, prior):
    sh, sw = gray.shape
    px, py, pr = prior
    step = BAND_STEP * pr
    xs = np.arange(px + BAND_X[0]*pr, px + BAND_X[1]*pr + step/2, step)
    ys = np.arange(py + BAND_Y[0]*pr, py + BAND_Y[1]*pr + step/2, step)
    grid = np.array(np.meshgrid(xs, ys, [pr*k for k in BAND_R], indexing="ij"),
                    dtype=np.float32).reshape(3, -1).T
    grid = grid[(grid[:, 0] >= grid[:, 2]) & (grid[:, 0] < sw - grid[:, 2])
                & (grid[:, 1] >= grid[:, 2]) & (grid[:, 1] < sh - grid[:, 2])]
    if not len(grid):
        return None
    blurred = cv2.GaussianBlur(gray, (0, 0), max(.8, .017*pr))
    scores, _ = _ridge_batched(blurred, grid)
    seeds = grid[np.argsort(scores)[-BAND_SEEDS:][::-1]]
    fine = np.arange(-3, 4, dtype=np.float32) * (step/4)
    radii = np.array([-2, -1, 0, 1, 2], dtype=np.float32) * (.015*pr)
    offsets = np.array(np.meshgrid(fine, fine, radii, indexing="ij")).reshape(3, -1).T
    nearby = (seeds[:, None] + offsets).reshape(-1, 3)
    scores, quadrants = _ridge_batched(gray, nearby)
    tried = []
    for index in np.argsort(scores)[::-1]:
        if scores[index] < 6 or quadrants[index] < 3 or len(tried) >= BAND_SEEDS:
            break
        candidate = nearby[index]
        if any(np.hypot(*(candidate[:2] - t[:2])) < step for t in tried):
            continue
        tried.append(candidate)
        registered = _register(gray, *map(float, candidate))
        if (registered and plausible(*registered, height)
                and minimap_visible(crop_roi(area, roi_bounds(*registered)))):
            return *registered, float(scores[index])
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
