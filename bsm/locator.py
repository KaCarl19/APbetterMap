"""小地图匹配与跟踪。"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import cv2
import numpy as np

CENTER = (153, 145)
RADIUS = 123
FRAME_SIZE = (310, 290)


def features(bgr, kind):
    if kind == "color":
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if kind == "gradient":
        return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                             cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return gray


def normalized(frame):
    return frame if frame.shape[1::-1] == FRAME_SIZE else cv2.resize(frame, FRAME_SIZE)


@lru_cache(maxsize=2)
def base_mask(radius=113):
    y, x = np.ogrid[:290, :310]
    r = (x - CENTER[0])**2 + (y - CENTER[1])**2
    mask = (r <= radius**2) & (r >= 39**2)
    mask &= ~((x < 61) & (y < 112))
    mask &= ~((x < 63) & (y > 216))
    return mask.astype(np.uint8)


@dataclass(frozen=True)
class Fix:
    region: str
    x: float
    y: float
    scale: float
    score: float
    margin: float = 0


class Matcher:
    def __init__(self, maps, kind="gray"):
        self.kind = kind
        self.levels = {
            region: {d: (features(bgr, kind), cov, x, y)
                     for d, (bgr, cov, x, y) in data.levels.items()}
            for region, data in maps.items()
        }

    @staticmethod
    def template(frame, scale, factor, kind, radius=113):
        # Resize around the exact minimap center.
        ratio = scale / factor
        half = round(114 * ratio)
        size = 2 * half + 1
        # Bright HUD glyphs and gold quest markers can otherwise dominate NCC.
        b, g, r = cv2.split(frame)
        glyphs = ((np.minimum(np.minimum(b, g), r) > 210) |
                  ((r > 215) & (g > 160) & (b < 140))).astype(np.uint8)
        clean = base_mask(radius) & (1 - cv2.dilate(glyphs, np.ones((7, 7), np.uint8)))
        if ratio < 1:
            frame = cv2.GaussianBlur(frame, (0, 0), max(.35, .45 / ratio))
        transform = np.float32([[ratio, 0, half - CENTER[0]*ratio],
                                [0, ratio, half - CENTER[1]*ratio]])
        warped = cv2.warpAffine(frame, transform, (size, size))
        mask = cv2.warpAffine(clean, transform, (size, size), flags=cv2.INTER_NEAREST)
        return features(warped, kind), mask, half

    def peaks(self, region, factor, scale, template, around=None, count=1, distinct=44):
        image, coverage, ox, oy = self.levels[region][factor]
        target, mask, half = template
        h, w = image.shape[:2]
        left = top = 0
        if around:
            x, y, radius = around
            x, y = x / factor - ox, y / factor - oy
            pad = math.ceil(radius / factor) + half
            left, top = max(0, int(x) - pad), max(0, int(y) - pad)
            w, h = min(w, int(x) + pad + 1), min(h, int(y) + pad + 1)
        source = image[top:h, left:w]
        if min(source.shape[:2]) < target.shape[0] or not mask.any():
            return []
        score = cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED, mask=mask)
        cov = coverage[top:h, left:w]
        if cov.min() < 255:
            valid = cv2.matchTemplate(cov, mask, cv2.TM_CCORR)
            score[valid < 255 * int(mask.sum()) * .97] = -np.inf
        if around:
            yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
            score[(xx+left+half-x)**2 + (yy+top+half-y)**2 > (radius/factor)**2] = -np.inf
        score[~np.isfinite(score) | (score > 1.001)] = -np.inf
        hits = []
        for _ in range(count):
            _, value, _, (x, y) = cv2.minMaxLoc(score)
            if not np.isfinite(value):
                break
            hits.append(Fix(region, (x+left+ox+half)*factor,
                            (y+top+oy+half)*factor, scale, value))
            cv2.circle(score, (x, y), max(1, round(distinct/factor)), -np.inf, -1)
        return hits

    @staticmethod
    def distinct(hits, count, radius=44):
        unique = []
        for hit in sorted(hits, key=lambda fix: fix.score, reverse=True):
            if all(hit.region != old.region or math.hypot(hit.x-old.x, hit.y-old.y) > radius
                   for old in unique):
                unique.append(hit)
                if len(unique) == count:
                    break
        return unique

    @staticmethod
    def best(hits):
        distinct = Matcher.distinct(hits, 2)
        if not distinct:
            return None
        first = distinct[0]
        other = distinct[1].score if len(distinct) > 1 else first.score
        return Fix(first.region, first.x, first.y, first.scale, first.score, first.score-other)

    def global_search(self, frame, scales, region=None, refine_scale=False):
        frame = normalized(frame)
        regions = [region] if region in self.levels else list(self.levels) if not region else []
        hits = []
        for scale in scales:
            template = self.template(frame, scale, 8, self.kind)
            for name in regions:
                hits.extend(self.peaks(name, 8, scale, template, count=3))
        refined = []
        for hit in self.distinct(hits, 6):
            ratios = (.94, 1, 1.06) if refine_scale else (1,)
            for ratio in ratios:
                scale = hit.scale * ratio
                tpl = self.template(frame, scale, 2, self.kind)
                refined.extend(self.peaks(hit.region, 2, scale, tpl, (hit.x, hit.y, 24)))
        return self.best(refined)

    def reacquire(self, frame, last, radius):
        template = self.template(normalized(frame), last.scale, 2, self.kind)
        hits = self.peaks(last.region, 2, last.scale, template,
                          (last.x, last.y, radius), count=2)
        return self.best(hits)

    def local(self, frame, last, radius):
        frame = normalized(frame)
        scale = last.scale
        tpl = self.template(frame, scale, 2, self.kind)
        hit = next(iter(self.peaks(last.region, 2, scale, tpl, (last.x, last.y, radius))), None)
        if hit and hit.score < TRACK_SCORE:
            # Rim haze can move independently of the terrain. Retry inside the ring
            # with a higher confidence requirement and a tight local search.
            interior = self.template(frame, scale, 2, self.kind, radius=95)
            retry = self.peaks(last.region, 2, scale, interior, (last.x, last.y, min(radius, 28)))
            if retry and retry[0].score >= .55:
                return retry[0]
        return hit



SCALES = (1.70, 1.74, 1.78)
GLOBAL_SCORE = .52
GLOBAL_MARGIN = .055
STRONG_SCORE = .62
STRONG_MARGIN = .1
TRACK_SCORE = .47
MAX_SPEED = 70  # z7 像素/秒
SEARCH_INTERVAL = 1.0
TRACK_HOLD = 1.0
GLOBAL_PAIR_AGE = 2 * SEARCH_INTERVAL


@lru_cache(maxsize=1)
def ring_coordinates():
    angle = np.linspace(0, 2*np.pi, 240, endpoint=False)
    return [(np.float32([CENTER[0]+r*np.cos(angle)]),
             np.float32([CENTER[1]+r*np.sin(angle)]))
            for r in (RADIUS-4, RADIUS-1, RADIUS, RADIUS+3)]


def minimap_visible(frame):
    gray = cv2.cvtColor(normalized(frame), cv2.COLOR_BGR2GRAY).astype(np.float32)
    outer_left, ridge_left, ridge_right, outer_right = (
        cv2.remap(gray, x, y, cv2.INTER_LINEAR) for x, y in ring_coordinates())
    ridge = np.maximum(ridge_left, ridge_right) - (outer_left+outer_right)*.5
    # A ring must span multiple quadrants, even when a HUD element interrupts it.
    quadrants = (ridge.reshape(4, -1) > 3).mean(axis=1)
    return np.count_nonzero(quadrants >= .35) >= 3


class Tracker:
    """The caller supplies sample time and may run global matching separately."""
    def __init__(self, matcher, region=None):
        self.matcher = matcher
        self.region = region
        self.last_fix = None
        self.visible = None
        self.lose()

    def lose(self):
        self.anchor = None
        self.candidate = None
        self.next_global = self.next_local = -math.inf
        self.global_interval = SEARCH_INTERVAL
        self.try_last_region = True
        self.lost_since = None

    @property
    def search_region(self):
        if self.region is None and self.try_last_region and self.last_fix:
            return self.last_fix.region
        return self.region

    def verify_search(self, vote, frame, now, captured, region):
        verified = None
        if vote and vote.score >= GLOBAL_SCORE and vote.margin >= GLOBAL_MARGIN:
            radius = 10 + MAX_SPEED * (now - captured)
            hit = self.matcher.local(frame, vote, radius)
            if (hit and hit.score >= TRACK_SCORE
                    and math.hypot(hit.x - vote.x, hit.y - vote.y) <= radius):
                verified = replace(hit, score=vote.score, margin=vote.margin)
        if self.finish_search(verified, now, region):
            self.anchor = hit, now
            self.last_fix = hit
            return hit
        return None

    def finish_search(self, vote, captured, region):
        verifying = (self.candidate is not None
                     and captured - self.candidate[1] <= GLOBAL_PAIR_AGE)
        fix = self.offer_global(vote, captured)
        if not self.anchor and (not self.candidate or verifying):
            if self.region is None and region is not None:
                self.try_last_region = False
            else:
                self.global_interval = min(4, 2 * self.global_interval)
                self.next_global = captured + self.global_interval
        return fix

    def offer_global(self, fix, captured):
        if self.anchor:
            return None
        previous = self.candidate
        self.candidate = None
        if not fix or fix.score < GLOBAL_SCORE or fix.margin < GLOBAL_MARGIN:
            return None
        strong = fix.score >= STRONG_SCORE and fix.margin >= STRONG_MARGIN
        consistent = False
        if previous:
            old, old_time = previous
            dt = captured - old_time
            consistent = (old.region == fix.region and 0 < dt <= GLOBAL_PAIR_AGE
                          and math.hypot(fix.x-old.x, fix.y-old.y) <= MAX_SPEED*dt+20)
        if strong or consistent:
            self.last_fix = fix
            self.anchor = fix, captured
            return fix
        self.candidate = fix, captured
        return None

    def search_due(self, now):
        if now >= self.next_global:
            self.next_global = now + SEARCH_INTERVAL
            return True
        return False

    def step(self, frame, now):
        visible = frame is not None and minimap_visible(frame)
        if visible != self.visible:
            if not visible or self.visible is not None:
                self.lose()
            self.visible = visible
        if not visible:
            return None, "小地图不可见", None
        if self.anchor:
            previous, captured = self.anchor
            dt = now - captured
            if dt <= 0:
                return None, "搜索中", None
            if dt <= 1.2:
                radius = 10 + MAX_SPEED*dt
                hit = self.matcher.local(frame, previous, radius)
                if (hit and hit.score >= TRACK_SCORE
                        and math.hypot(hit.x-previous.x, hit.y-previous.y) <= radius):
                    self.last_fix = hit
                    self.anchor = hit, now
                    return hit, "已定位", "tracking"
                if dt <= TRACK_HOLD:
                    return previous, "跟踪中(弱)", "tracking"
            self.lose()
            state, mode = "未定位", "tracking"
        else:
            state, mode = "搜索中", None
        if self.last_fix:
            if self.lost_since is None:
                self.lost_since = now
            elapsed = now - self.lost_since
            if elapsed <= 3 and now >= self.next_local:
                self.next_local = now + .5
                hit = self.matcher.reacquire(frame, self.last_fix, 90 + 40 * elapsed)
                # Require strong single-frame confidence outside the tracking radius.
                if hit and hit.score >= STRONG_SCORE and hit.margin >= STRONG_MARGIN:
                    self.last_fix = hit
                    self.anchor = hit, now
                    self.candidate = None
                    return hit, "已定位", "tracking"
        return None, state, mode

