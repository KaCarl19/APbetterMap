"""小地图特殊奇波标记多目标检测与跨帧追踪（边缘 100m 方向推算 + 内部精确校准）。"""
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image

from .locator import CENTER, FRAME_SIZE, normalized
from .mapdata import RESOURCES, ROOT, SIZE
from .render import METERS_PER_PIXEL

RIM_RADIUS_PX = 98.0
REFINE_INTERIOR_RADIUS_PX = 92.0
RIM_ESTIMATE_METERS = 100.0
SEARCH_RADIUS_PX = 132.0

TEMPLATE_HEIGHTS = (22, 26, 30, 34, 38)
SCORE_THRESHOLD = 0.56
BUNNY_RATIO_MIN = 0.50
STAR_RATIO_MIN = 0.35
NMS_MIN_DIST_PX = 18.0

CONFIRM_HITS = 2
MAX_MISS_SECONDS = 4.5
TRACK_MATCH_DIST_PX = 34.0
TRACK_RIM_ANGLE_RAD = math.radians(22.0)
WORLD_MATCH_METERS = 22.0
LIVE_REFINE_MOVE_METERS = 8.0
TELEPORT_RESET_METERS = 250.0

DEDUP_EXACT_METERS = 22.0
DEDUP_ROAM_METERS = 40.0
DEDUP_UPGRADE_METERS = 60.0
CAUGHT_SPOT_MATCH_METERS = 55.0
DEDUP_RIM_POS_METERS = 40.0
DEDUP_RAY_MIN_METERS = 45.0
DEDUP_RAY_MAX_METERS = 135.0
DEDUP_RAY_ANGLE_RAD = math.radians(16.0)
DEDUP_RAY_PERP_METERS = 28.0

_YY, _XX = np.ogrid[:FRAME_SIZE[1], :FRAME_SIZE[0]]
_SEARCH_MASK = ((_XX - CENTER[0]) ** 2 + (_YY - CENTER[1]) ** 2) <= SEARCH_RADIUS_PX ** 2


@dataclass(frozen=True)
class MinimapKiboHit:
    mx: float
    my: float
    dx: float
    dy: float
    radius: float
    angle: float
    score: float
    on_rim: bool


def _icon_template_path(override=None):
    if override is not None:
        p = Path(override)
        return p if p.is_file() else None
    for base in (RESOURCES, ROOT):
        cand = base / "assets" / "special_kibo.png"
        if cand.is_file():
            return cand
    return None


def _clamp_coord(x, y):
    return (
        round(min(float(SIZE), max(0.0, float(x))), 1),
        round(min(float(SIZE), max(0.0, float(y))), 1),
    )


def _angle_diff(a, b):
    diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return diff


class SpecialKiboDetector:
    """基于主体模板与双色特征的小地图特殊奇波单帧多目标检测器。"""

    def __init__(self, icon_path=None):
        self._icon_path = icon_path
        self._lock = Lock()
        self._templates = None
        self._failed = False

    def _ensure_templates(self):
        if self._templates is not None:
            return self._templates
        if self._failed:
            return None
        with self._lock:
            if self._templates is not None:
                return self._templates
            if self._failed:
                return None
            path = _icon_template_path(self._icon_path)
            if path is None:
                self._failed = True
                logging.warning("未找到特殊奇波模板图标 assets/special_kibo.png，小地图特殊奇波检测已降级跳过")
                return None
            try:
                with Image.open(path) as raw:
                    rgba = np.array(raw.convert("RGBA"))
            except (OSError, ValueError):
                self._failed = True
                logging.warning("读取特殊奇波模板图标失败：%s", path, exc_info=True)
                return None
            alpha = rgba[:, :, 3]
            ys, xs = np.where(alpha > 20)
            if not xs.size or not ys.size:
                self._failed = True
                return None
            tight = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            cut_bgr = cv2.cvtColor(tight[:, :, :3], cv2.COLOR_RGB2BGR)
            cut_a = tight[:, :, 3]
            th_full, tw_full = cut_bgr.shape[:2]

            # 向内微缩内核掩膜，忽略外圈白边宽度/背景混合差异，提升跨分辨率与边缘圆环叠加稳健性
            k_sz = max(3, int(round(min(th_full, tw_full) * 0.05)) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            core_a = cv2.erode((cut_a > 180).astype(np.uint8) * 255, kernel, iterations=1)
            if not np.any(core_a):
                core_a = (cut_a > 128).astype(np.uint8) * 255

            cut_hsv = cv2.cvtColor(cut_bgr, cv2.COLOR_BGR2HSV)
            bunny_full = (
                (core_a > 0)
                & (cut_hsv[:, :, 0] >= 105)
                & (cut_hsv[:, :, 0] <= 168)
                & (cut_hsv[:, :, 1] >= 40)
                & (cut_hsv[:, :, 2] >= 130)
            )
            star_full = (
                (core_a > 0)
                & (cut_hsv[:, :, 0] >= 8)
                & (cut_hsv[:, :, 0] <= 38)
                & (cut_hsv[:, :, 1] >= 80)
                & (cut_hsv[:, :, 2] >= 140)
            )
            star_full[:int(th_full * 0.65), :] = False

            templates = []
            for h_t in TEMPLATE_HEIGHTS:
                w_t = max(8, round(h_t * tw_full / th_full))
                t_bgr = cv2.resize(cut_bgr, (w_t, h_t), interpolation=cv2.INTER_AREA)
                t_msk = (cv2.resize(core_a, (w_t, h_t), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8) * 255
                t_bny = cv2.resize(bunny_full.astype(np.uint8) * 255, (w_t, h_t), interpolation=cv2.INTER_AREA) > 100
                t_str = cv2.resize(star_full.astype(np.uint8) * 255, (w_t, h_t), interpolation=cv2.INTER_AREA) > 100
                if np.any(t_msk) and np.any(t_bny) and np.any(t_str):
                    templates.append((h_t, w_t, t_bgr, t_msk, t_bny, t_str))
            if not templates:
                self._failed = True
                return None
            self._templates = tuple(templates)
            return self._templates

    def detect(self, frame_bgr):
        """在小地图帧中检测全部特殊奇波标记，返回按置信度排序的 MinimapKiboHit 列表。"""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return []
        templates = self._ensure_templates()
        if not templates:
            return []

        norm = normalized(frame_bgr)
        hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Stage 1：亮紫蓝主体快速初筛（R >= 100 过滤深蓝水体）
        pb = (
            _SEARCH_MASK
            & (h_ch >= 112) & (h_ch <= 168)
            & (s_ch >= 42) & (v_ch >= 135)
            & (norm[:, :, 2] >= 100)
        )
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(pb.astype(np.uint8))
        if n_labels <= 1:
            return []

        fw, fh = FRAME_SIZE
        raw_hits = []
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 18 or area > 2400:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])

            # 预检：候选区下方应存在暖黄/橙色星座底座像素
            sx1 = max(0, bx - 12)
            sy1 = max(0, by + 2)
            sx2 = min(fw, bx + bw + 12)
            sy2 = min(fh, by + bh + 22)
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            star_zone = hsv[sy1:sy2, sx1:sx2]
            star_cnt = int(
                (
                    (star_zone[:, :, 0] >= 6) & (star_zone[:, :, 0] <= 42)
                    & (star_zone[:, :, 1] >= 45) & (star_zone[:, :, 2] >= 115)
                ).sum()
            )
            if star_cnt < 6:
                continue

            # Stage 2：按外接框裁剪局部 ROI，多尺度掩膜匹配 + 迭代多峰提取（兼容贴近/轻度重叠多目标）
            x1 = max(0, bx - 22)
            y1 = max(0, by - 22)
            x2 = min(fw, bx + bw + 22)
            y2 = min(fh, by + bh + 26)
            roi = norm[y1:y2, x1:x2]
            roi_hsv = hsv[y1:y2, x1:x2]

            for h_t, w_t, t_bgr, t_msk, t_bny, t_str in templates:
                if roi.shape[0] < h_t or roi.shape[1] < w_t:
                    continue
                res = cv2.matchTemplate(roi, t_bgr, cv2.TM_CCOEFF_NORMED, mask=t_msk)
                res[~np.isfinite(res)] = -1.0
                for _ in range(4):
                    _, val, _, (lx, ly) = cv2.minMaxLoc(res)
                    if val < SCORE_THRESHOLD:
                        break
                    cv2.circle(res, (lx, ly), 16, -1.0, -1)
                    sub_hsv = roi_hsv[ly:ly + h_t, lx:lx + w_t]
                    bny_px = sub_hsv[t_bny]
                    str_px = sub_hsv[t_str]
                    bny_ratio = float(
                        (
                            (bny_px[:, 0] >= 105) & (bny_px[:, 0] <= 170)
                            & (bny_px[:, 1] >= 35) & (bny_px[:, 2] >= 130)
                        ).mean()
                    )
                    str_ratio = float(
                        (
                            (str_px[:, 0] >= 6) & (str_px[:, 0] <= 42)
                            & (str_px[:, 1] >= 45) & (str_px[:, 2] >= 115)
                        ).mean()
                    )
                    if bny_ratio < BUNNY_RATIO_MIN or str_ratio < STAR_RATIO_MIN:
                        continue
                    mx = float(x1 + lx + w_t * 0.5)
                    my = float(y1 + ly + h_t * 0.55)
                    dx = mx - CENTER[0]
                    dy = my - CENTER[1]
                    radius = math.hypot(dx, dy)
                    if radius > SEARCH_RADIUS_PX:
                        continue
                    raw_hits.append(
                        MinimapKiboHit(
                            mx=mx,
                            my=my,
                            dx=dx,
                            dy=dy,
                            radius=radius,
                            angle=math.atan2(dy, dx),
                            score=float(val),
                            on_rim=radius >= RIM_RADIUS_PX,
                        )
                    )

        # Stage 3：全局 NMS 合并同一目标的跨尺度响应，保留全部独立目标
        raw_hits.sort(key=lambda item: item.score, reverse=True)
        kept = []
        for hit in raw_hits:
            if all(math.hypot(hit.mx - other.mx, hit.my - other.my) >= NMS_MIN_DIST_PX for other in kept):
                kept.append(hit)
        return kept


_DEFAULT_DETECTOR = SpecialKiboDetector()


def detect_minimap_special_kibo(frame_bgr):
    """模块级默认检测入口，供工作线程调用。"""
    return _DEFAULT_DETECTOR.detect(frame_bgr)


def project_interior(fix, mx, my):
    """将小地图内部标记像素坐标换算为大地图精确坐标。"""
    scale = float(getattr(fix, "scale", 1.74) or 1.74)
    return _clamp_coord(fix.x + (mx - CENTER[0]) * scale, fix.y + (my - CENTER[1]) * scale)


def project_rim_100m(region, fx, fy, angle, distance_m=RIM_ESTIMATE_METERS):
    """将小地图边缘指引按方向推算指定米数（默认 100 米）的大地图坐标。"""
    mpp = METERS_PER_PIXEL.get(region)
    if not mpp or mpp <= 0:
        return _clamp_coord(fx, fy)
    dist_px = float(distance_m) / mpp
    return _clamp_coord(fx + math.cos(angle) * dist_px, fy + math.sin(angle) * dist_px)


@dataclass
class _ActiveTrack:
    track_id: int
    mx: float
    my: float
    radius: float
    angle: float
    on_rim: bool
    first_fix_x: float
    first_fix_y: float
    first_angle: float
    first_on_rim: bool
    hits: int
    last_seen: float
    world_x: float = 0.0
    world_y: float = 0.0
    world_valid: bool = False
    spot_id: str | None = None
    spot_estimated: bool = True
    dismissed: bool = False


class MinimapKiboTracker:
    """多目标帧间追踪器：连续确认、首次出现边缘 100m 推算、入内自动校准与排他空间去重。"""

    def __init__(self, confirm_hits=CONFIRM_HITS, max_miss_seconds=MAX_MISS_SECONDS):
        self.confirm_hits = max(1, int(confirm_hits))
        self.max_miss_seconds = float(max_miss_seconds)
        self._next_id = 1
        self._tracks = []
        self._caught_spot_ids = set()
        self._region = None
        self._last_fix = None
        self._last_update = -1e9

    def reset(self, *, keep_caught=False):
        self._tracks.clear()
        self._region = None
        self._last_fix = None
        if not keep_caught:
            self._caught_spot_ids.clear()

    def pause(self):
        """短时弱跟踪/遮挡时保留已绑定轨迹等待短时恢复，仅清理尚未确认的噪点轨迹。"""
        self._tracks = [tr for tr in self._tracks if tr.hits >= self.confirm_hits]
        self._last_fix = None

    def bind_spot(self, track_id, spot_id, estimated):
        for tr in self._tracks:
            if tr.track_id == track_id:
                tr.spot_id = spot_id
                tr.spot_estimated = bool(estimated)
                return True
        return False

    def mark_spot_removed(self, spot_id):
        """若用户手动删除某标点，当前仍在视野内的对应轨迹不再立即重复落点。"""
        self._caught_spot_ids.discard(spot_id)
        for tr in self._tracks:
            if tr.spot_id == spot_id:
                tr.spot_id = None
                tr.dismissed = True

    def mark_caught(self, region, x, y, existing_spots=()):
        """记录某处特殊奇波已被抓捕，避免之后附近出现新刷奇波被误合并到已抓标点。"""
        mpp = METERS_PER_PIXEL.get(region)
        if not mpp or mpp <= 0 or not existing_spots:
            return None
        best = None
        for spot in existing_spots:
            sid = spot.get("id")
            if not sid or spot.get("region") != region or sid in self._caught_spot_ids:
                continue
            dist_m = math.hypot(float(spot["x"]) - float(x), float(spot["y"]) - float(y)) * mpp
            if dist_m <= CAUGHT_SPOT_MATCH_METERS and (best is None or dist_m < best[0]):
                best = (dist_m, sid)
        if best is not None:
            self._caught_spot_ids.add(best[1])
            return best[1]
        return None

    def _retire_unbound_spot_owners(self, spot_id, keeper_track_id):
        for tr in self._tracks:
            if tr.track_id != keeper_track_id and tr.spot_id == spot_id:
                tr.spot_id = None
                tr.dismissed = True

    def _find_duplicate_spot(self, region, fx, fy, angle, est_x, est_y, estimated, existing_spots, excluded_ids):
        mpp = METERS_PER_PIXEL.get(region)
        if not mpp or mpp <= 0:
            return None
        ux, uy = math.cos(angle), math.sin(angle)
        best = None
        for spot in existing_spots:
            sid = spot.get("id")
            if not sid or sid in excluded_ids or spot.get("region") != region:
                continue
            sx, sy = float(spot["x"]), float(spot["y"])
            spot_est = bool(spot.get("estimated", False))
            dist_m = math.hypot(sx - est_x, sy - est_y) * mpp

            if not estimated:
                if spot_est:
                    limit = DEDUP_UPGRADE_METERS
                elif sid in self._caught_spot_ids:
                    limit = DEDUP_EXACT_METERS
                else:
                    limit = DEDUP_ROAM_METERS
                if dist_m <= limit:
                    tier = 0 if (not spot_est and dist_m <= DEDUP_EXACT_METERS) else (1 if not spot_est else 2)
                    score = (tier, dist_m)
                    if best is None or score < best[0]:
                        best = (score, spot)
                continue

            # 边缘 100m 推算：先检查推算点邻近，再检查已有标点是否落在当前视线射线上
            if dist_m <= DEDUP_RIM_POS_METERS:
                score = (0, dist_m)
                if best is None or score < best[0]:
                    best = (score, spot)
                continue

            vx, vy = sx - fx, sy - fy
            player_dist_m = math.hypot(vx, vy) * mpp
            if DEDUP_RAY_MIN_METERS <= player_dist_m <= DEDUP_RAY_MAX_METERS:
                along_m = (vx * ux + vy * uy) * mpp
                if along_m > 0:
                    perp_m = abs(vx * (-uy) + vy * ux) * mpp
                    ray_angle = abs(_angle_diff(math.atan2(vy, vx), angle))
                    if ray_angle <= DEDUP_RAY_ANGLE_RAD and perp_m <= DEDUP_RAY_PERP_METERS:
                        score = (1, perp_m)
                        if best is None or score < best[0]:
                            best = (score, spot)
        return best[1] if best is not None else None

    def update(self, fix, hits, now, existing_spots=()):
        """处理单帧全部检出结果，返回动作列表：
        - ('add', track_id, region, x, y, estimated)
        - ('refine', track_id, spot_id, x, y, estimated)
        """
        if fix is None or fix.region not in METERS_PER_PIXEL:
            self.reset(keep_caught=True)
            return []

        region = fix.region
        mpp = METERS_PER_PIXEL[region]
        if region != self._region or (now - self._last_update) > self.max_miss_seconds:
            self._tracks.clear()
        elif self._last_fix is not None:
            moved_m = math.hypot(fix.x - self._last_fix[0], fix.y - self._last_fix[1]) * mpp
            if moved_m > TELEPORT_RESET_METERS:
                self._tracks.clear()

        self._tracks = [tr for tr in self._tracks if (now - tr.last_seen) <= self.max_miss_seconds]
        self._region = region
        self._last_fix = (float(fix.x), float(fix.y))
        self._last_update = float(now)

        # 同步检查已绑定点是否被外部清空/删除
        spot_by_id = {s.get("id"): s for s in existing_spots if s.get("id")}
        for tr in self._tracks:
            if tr.spot_id is not None and tr.spot_id not in spot_by_id:
                tr.spot_id = None
                tr.dismissed = True
        self._caught_spot_ids.intersection_update(spot_by_id)

        if not hits:
            return []

        hit_world = [
            project_interior(fix, hit.mx, hit.my) if not hit.on_rim else None
            for hit in hits
        ]

        # 1-to-1 最小代价匹配：结合小地图像素邻近与内部世界坐标连续性，严禁同一帧多只奇波互串
        pairs = []
        for hi, hit in enumerate(hits):
            hw = hit_world[hi]
            for ti, tr in enumerate(self._tracks):
                dist = math.hypot(hit.mx - tr.mx, hit.my - tr.my)
                ang_diff = abs(_angle_diff(hit.angle, tr.angle))
                matched = False
                cost = dist
                if dist <= TRACK_MATCH_DIST_PX or (hit.on_rim and tr.on_rim and ang_diff <= TRACK_RIM_ANGLE_RAD):
                    matched = True
                    if hit.on_rim and tr.on_rim:
                        cost = dist + 10.0 * ang_diff
                elif hw is not None and tr.world_valid:
                    dt = max(0.0, float(now) - tr.last_seen)
                    max_world_jump_m = min(WORLD_MATCH_METERS, 8.0 + 10.0 * dt)
                    world_dist_m = math.hypot(hw[0] - tr.world_x, hw[1] - tr.world_y) * mpp
                    if world_dist_m <= max_world_jump_m:
                        matched = True
                        cost = TRACK_MATCH_DIST_PX + world_dist_m / mpp
                if matched:
                    pairs.append((cost, hi, ti))
        pairs.sort(key=lambda item: item[0])

        used_hits = set()
        used_tracks = set()
        actions = []

        for _, hi, ti in pairs:
            if hi in used_hits or ti in used_tracks:
                continue
            used_hits.add(hi)
            used_tracks.add(ti)
            hit = hits[hi]
            tr = self._tracks[ti]
            tr.mx = hit.mx
            tr.my = hit.my
            tr.radius = hit.radius
            tr.angle = hit.angle
            tr.on_rim = hit.on_rim
            if hit_world[hi] is not None:
                tr.world_x, tr.world_y = hit_world[hi]
                tr.world_valid = True
            else:
                tr.world_valid = False
            tr.hits += 1
            tr.last_seen = float(now)

            # 已落盘的标点：边缘点入内后校准；内部漫游奇波位移 >= 8m 时同步修正坐标
            if (tr.spot_id is not None and not tr.dismissed
                    and not hit.on_rim and hit.radius < REFINE_INTERIOR_RADIUS_PX):
                ex, ey = hit_world[hi]
                if tr.spot_estimated:
                    tr.spot_estimated = False
                    actions.append(("refine", tr.track_id, tr.spot_id, ex, ey, False))
                else:
                    cur_spot = spot_by_id.get(tr.spot_id)
                    if cur_spot is not None:
                        moved_spot_m = math.hypot(ex - float(cur_spot["x"]), ey - float(cur_spot["y"])) * mpp
                        if moved_spot_m >= LIVE_REFINE_MOVE_METERS:
                            actions.append(("refine", tr.track_id, tr.spot_id, ex, ey, False))

        # 未匹配到的新目标各自建立独立活跃轨迹
        seen_track_ids = {self._tracks[ti].track_id for ti in used_tracks}
        for hi, hit in enumerate(hits):
            if hi in used_hits:
                continue
            hw = hit_world[hi]
            tr = _ActiveTrack(
                track_id=self._next_id,
                mx=hit.mx,
                my=hit.my,
                radius=hit.radius,
                angle=hit.angle,
                on_rim=hit.on_rim,
                first_fix_x=float(fix.x),
                first_fix_y=float(fix.y),
                first_angle=hit.angle,
                first_on_rim=hit.on_rim,
                hits=1,
                last_seen=float(now),
                world_x=hw[0] if hw is not None else 0.0,
                world_y=hw[1] if hw is not None else 0.0,
                world_valid=hw is not None,
            )
            self._next_id += 1
            self._tracks.append(tr)
            seen_track_ids.add(tr.track_id)

        # 仅排除「本帧确实同时在场」的已绑定点，绝不让已丢失的旧轨迹锁死已有标点造成重复落点
        active_spot_ids = {
            self._tracks[ti].spot_id
            for ti in used_tracks
            if self._tracks[ti].spot_id is not None
        }
        for tr in self._tracks:
            if (tr.dismissed or tr.track_id not in seen_track_ids
                    or tr.spot_id is not None or tr.hits < self.confirm_hits):
                continue
            if not tr.on_rim:
                est_x, est_y = project_interior(fix, tr.mx, tr.my)
                estimated = False
                ref_fx, ref_fy, ref_ang = float(fix.x), float(fix.y), tr.angle
            else:
                est_x, est_y = project_rim_100m(region, tr.first_fix_x, tr.first_fix_y, tr.first_angle)
                estimated = True
                ref_fx, ref_fy, ref_ang = tr.first_fix_x, tr.first_fix_y, tr.first_angle

            dup = self._find_duplicate_spot(
                region, ref_fx, ref_fy, ref_ang, est_x, est_y, estimated, existing_spots, active_spot_ids
            )
            if dup is not None:
                tr.spot_id = dup["id"]
                tr.spot_estimated = bool(dup.get("estimated", False))
                active_spot_ids.add(tr.spot_id)
                self._retire_unbound_spot_owners(tr.spot_id, tr.track_id)
                if not estimated:
                    moved_m = math.hypot(float(dup["x"]) - est_x, float(dup["y"]) - est_y) * mpp
                    if tr.spot_estimated or moved_m >= LIVE_REFINE_MOVE_METERS:
                        tr.spot_estimated = False
                        actions.append(("refine", tr.track_id, tr.spot_id, est_x, est_y, False))
            else:
                actions.append(("add", tr.track_id, region, est_x, est_y, estimated))

        return actions
