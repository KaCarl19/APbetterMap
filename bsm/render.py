"""地图底图、点位图标和标尺的共用渲染逻辑。"""
from functools import lru_cache
import math

import cv2
import numpy as np
from .theme import PALETTES
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .mapdata import RESOURCES, ROOT, SIZE
from .poi import CATEGORIES, FALLBACK, ICONS
from .regions import forget_regions, regions_if_ready
from .theme import C

BACKGROUND = "#161D28"
SPECIAL_KIBO_BASE_SIZE = 26
# Fit world X/Z against map lng/(8192-lat), excluding spawners.
# RMS residuals: 1.06e-5 m for xysg and 1.23e-5 m for fls.
METERS_PER_PIXEL = {"xysg": 2100 / SIZE, "fls": 2500 / SIZE, "xll": 350 / 2048}


_EDGE_KERNEL = np.ones((3, 3), np.uint8)
REGION_LABEL_MIN_WIDTH = 120
REGION_LABEL_MAX_ZOOM = .25
REGION_LABEL_SIZE = 16
REGION_TILE_SIZE = 256
REGION_LINE_SHIFT = 4
REGION_LABEL_STROKE = 2
REGION_BORDER_STYLE = ((96, 94, 92), (199, 221, 229), 1, 2)
REGION_OUTER_STYLE = ((58, 55, 56), (208, 231, 245), 2, 3)
REGION_SHADE = {
    "dark": np.rint(np.arange(256) * .52).astype(np.uint8),
    "light": np.rint(np.arange(256) * .58).astype(np.uint8),
}


def _shade_source(source, geometry, factor, left, top, theme_name):
    outside = np.full(source.shape[:2], 255, np.uint8)
    for contour in geometry.outer:
        points = np.rint(contour / factor).astype(np.int32)
        cv2.fillPoly(outside, [points], 0, offset=(-left, -top))
    if not cv2.countNonZero(outside):
        return source
    shaded = source.copy()
    cv2.copyTo(cv2.LUT(source, REGION_SHADE[theme_name]), outside, shaded)
    return shaded


@lru_cache(maxsize=4)
def _shaded_display(data, geometry, factor, theme_name):
    return _shade_source(data.display[factor], geometry, factor, 0, 0, theme_name)


@lru_cache(maxsize=128)
def _shaded_tile(data, geometry, left, top, theme_name):
    size = REGION_TILE_SIZE
    source = data.original_crop(left, top, left + size, top + size)
    return _shade_source(source, geometry, 1, left, top, theme_name)


def _shaded_original_crop(data, geometry, left, top, right, bottom, theme_name):
    crop = np.empty((bottom - top, right - left, 3), np.uint8)
    size = REGION_TILE_SIZE
    for y in range(top // size * size, bottom, size):
        y1, y2 = max(top, y), min(bottom, y + size)
        for x in range(left // size * size, right, size):
            x1, x2 = max(left, x), min(right, x + size)
            tile = _shaded_tile(data, geometry, x, y, theme_name)
            crop[y1-top:y2-top, x1-left:x2-left] = tile[y1-y:y2-y, x1-x:x2-x]
    return crop


def clear_region_render_cache():
    forget_regions()
    _shaded_display.cache_clear()
    _shaded_tile.cache_clear()


def _draw_region_lines(image, geometry, layers, left, top, sx, sy):
    origin = (left, top)
    scale = np.array((sx, sy)) * (1 << REGION_LINE_SHIFT)
    borders = ([np.rint((line - origin) * scale).astype(np.int32)
                for line in geometry.borders] if layers[0] else [])
    outer = ([np.rint((polygon - origin) * scale).astype(np.int32)
              for polygon in geometry.outer] if layers[2] else [])
    for points, closed, (halo, stroke, thickness, halo_width) in (
            (borders, False, REGION_BORDER_STYLE), (outer, True, REGION_OUTER_STYLE)):
        if points:
            cv2.polylines(image, points, closed, halo, halo_width, cv2.LINE_AA, REGION_LINE_SHIFT)
            cv2.polylines(image, points, closed, stroke, thickness, cv2.LINE_AA, REGION_LINE_SHIFT)


@lru_cache(maxsize=32)
def _region_label(name):
    font = ui_font(REGION_LABEL_SIZE)
    left, top, right, bottom = font.getbbox(name, anchor="mm", stroke_width=REGION_LABEL_STROKE)
    label = Image.new("RGBA", (right-left, bottom-top))
    ImageDraw.Draw(label).text((-left, -top), name, font=font, anchor="mm", fill="#fff4da",
                               stroke_width=REGION_LABEL_STROKE, stroke_fill="#29242a")
    return label, left, top


def _draw_region_labels(image, geometry, zoom, left, top, sx, sy):
    if zoom > REGION_LABEL_MAX_ZOOM:
        return
    for region in geometry.regions:
        if region.width * zoom >= REGION_LABEL_MIN_WIDTH:
            x, y = region.anchor
            label, dx, dy = _region_label(region.name)
            screen_x, screen_y = round((x-left)*sx) + dx, round((y-top)*sy) + dy
            if -label.width < screen_x < image.width and -label.height < screen_y < image.height:
                image.paste(label, (screen_x, screen_y), label)


def composite_sweep_bgr(scaled_bgr, sweep_mask, map_left, map_top, map_right, map_bottom,
                        theme_name="dark", uncovered=()):
    """把刷奇波覆盖掩膜（以及全图缩放下未覆盖的奇波/首领提示点）合成为底图 BGR。"""
    out_h, out_w = scaled_bgr.shape[:2]
    span_x = map_right - map_left
    span_y = map_bottom - map_top
    if out_w <= 0 or out_h <= 0 or span_x <= 0 or span_y <= 0:
        return scaled_bgr

    if sweep_mask is not None and sweep_mask.size:
        mask_scale = SIZE / sweep_mask.shape[0]
        sx = span_x / (out_w * mask_scale)
        sy = span_y / (out_h * mask_scale)
        matrix = np.array([[sx, 0.0, map_left / mask_scale],
                           [0.0, sy, map_top / mask_scale]], dtype=np.float32)
        warped = cv2.warpAffine(sweep_mask, matrix, (out_w, out_h),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        binary = (warped > 127).astype(np.uint8)
        if np.any(binary):
            edge = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, _EDGE_KERNEL) > 0
            interior = (binary > 0) & ~edge
            color = PALETTES[theme_name]["SWEEP"].lstrip("#")
            fill_bgr = edge_bgr = np.array([int(color[i:i+2], 16) for i in (4, 2, 0)])
            fill_alpha, edge_alpha = 0.24, 0.72
            if np.any(interior):
                vals = scaled_bgr[interior].astype(np.float32)
                scaled_bgr[interior] = (vals * (1.0 - fill_alpha) + fill_bgr * fill_alpha).astype(np.uint8)
            if np.any(edge):
                vals = scaled_bgr[edge].astype(np.float32)
                scaled_bgr[edge] = (vals * (1.0 - edge_alpha) + edge_bgr * edge_alpha).astype(np.uint8)

    if uncovered:
        border = (255, 255, 255) if theme_name == "light" else (24, 29, 40)
        scale_x = out_w / span_x
        scale_y = out_h / span_y
        for p in uncovered:
            if not (map_left - 8 <= p.x <= map_right + 8 and map_top - 8 <= p.y <= map_bottom + 8):
                continue
            cx = round((p.x - map_left) * scale_x)
            cy = round((p.y - map_top) * scale_y)
            color = (48, 59, 255) if p.category == "地区首领" else (168, 92, 255)
            cv2.circle(scaled_bgr, (cx, cy), 4, border, -1, cv2.LINE_AA)
            cv2.circle(scaled_bgr, (cx, cy), 3, color, -1, cv2.LINE_AA)

    return scaled_bgr


def viewport_image(data, center, zoom, width, height, sweep_mask=None, theme_name="dark", uncovered=(),
                   *, region=None, region_layers=(False, False, False)):
    factor = 8 if zoom <= .125 else 2
    if zoom >= .75 and hasattr(data, "original_crop"):
        factor = 1
    z = zoom*factor
    limit = SIZE//factor
    left = center[0]/factor-width/(2*z)
    top = center[1]/factor-height/(2*z)
    x1, y1 = max(0, math.floor(left)), max(0, math.floor(top))
    x2, y2 = min(limit, math.ceil(left+width/z)), min(limit, math.ceil(top+height/z))
    if x2 <= x1 or y2 <= y1:
        return None
    geometry = (regions_if_ready() or {}).get(region) if any(region_layers) and region else None
    shade = geometry is not None and region_layers[2]
    if factor == 1:
        crop = (_shaded_original_crop(data, geometry, x1, y1, x2, y2, theme_name)
                if shade else data.original_crop(x1, y1, x2, y2))
    else:
        display = _shaded_display(data, geometry, factor, theme_name) if shade else data.display[factor]
        crop = display[y1:y2, x1:x2]
    size = max(1, round((x2-x1)*z)), max(1, round((y2-y1)*z))
    scaled = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    if sweep_mask is not None or uncovered:
        composite_sweep_bgr(scaled, sweep_mask, x1 * factor, y1 * factor, x2 * factor, y2 * factor,
                            theme_name, uncovered)
    if geometry:
        sx, sy = size[0] / ((x2-x1)*factor), size[1] / ((y2-y1)*factor)
        _draw_region_lines(scaled, geometry, region_layers, x1*factor, y1*factor, sx, sy)
    image = Image.fromarray(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB))
    if geometry and region_layers[1]:
        _draw_region_labels(image, geometry, zoom, x1*factor, y1*factor, sx, sy)
    return image, round((x1-left)*z), round((y1-top)*z)


def screen_point(x, y, center, zoom, width, height):
    return width/2+(x-center[0])*zoom, height/2+(y-center[1])*zoom


@lru_cache(maxsize=128)
def pin(category, done=False):
    icon, color, _ = CATEGORIES.get(category, FALLBACK)
    if done:
        icon, color = "check", "#525A67"
    disk = Image.new("RGBA", (42, 42))
    draw = ImageDraw.Draw(disk)
    draw.ellipse((1, 1, 40, 40), fill=color, outline="#F5F4EB", width=3)
    path = ICONS / f"{icon}.png"
    try:
        with Image.open(path) as source:
            glyph = source.convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        glyph = None
    if glyph is not None and (bounds := glyph.getbbox()):
        glyph = glyph.crop(bounds)
        glyph.thumbnail((22, 22), Image.Resampling.LANCZOS)  # 保持比例，避免蛋形等图标被拉满整个圆
        gw, gh = glyph.size
        left, top = 21 - gw // 2, 21 - gh // 2
        disk.paste("#FFFFFF", (left, top, left + gw, top + gh), glyph.getchannel("A"))
    elif icon == "boss":
        draw.polygon([(21, 7), (34, 21), (21, 35), (8, 21)], fill="#FFFFFF")
        draw.ellipse((18, 17, 24, 25), fill=color)
    else:
        draw.line((13, 21, 29, 21), fill="white", width=3)
        draw.line((21, 13, 21, 29), fill="white", width=3)
    return disk.resize((21, 21), Image.Resampling.LANCZOS)


def special_kibo_icon_path():
    """定位特殊奇波透明主体图标 assets/special_kibo.png。"""
    for base in (RESOURCES, ROOT):
        cand = base / "assets" / "special_kibo.png"
        if cand.is_file():
            return cand
    return None


@lru_cache(maxsize=16)
def special_kibo_pin(size=SPECIAL_KIBO_BASE_SIZE):
    """渲染特殊奇波抠图大标点（含柔和投影增强浅色底图对比度）。"""
    out_px = max(16, int(round(size)))
    work = max(64, out_px * 2)
    pad = max(2, round(work * 0.06))
    inner = work - 2 * pad
    path = special_kibo_icon_path()
    source = None
    if path is not None:
        try:
            with Image.open(path) as raw:
                source = raw.convert("RGBA")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            source = None
    if source is not None:
        fg = source.resize((inner, inner), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (work, work), (0, 0, 0, 0))
        shadow_alpha = fg.getchannel("A").point(lambda a: int(a * 0.45))
        shadow = Image.new("RGBA", (work, work), (0, 0, 0, 0))
        shadow.paste((15, 20, 30, 255), (pad, pad + max(1, work // 32)), shadow_alpha)
        shadow = shadow.filter(ImageFilter.GaussianBlur(max(1.2, work * 0.028)))
        canvas.alpha_composite(shadow)
        canvas.alpha_composite(fg, (pad, pad))
        return canvas.resize((out_px, out_px), Image.Resampling.LANCZOS)
    fallback = Image.new("RGBA", (work, work), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fallback)
    c = work / 2.0
    r_out = work * 0.42
    r_in = work * 0.18
    pts = []
    for i in range(8):
        ang = -math.pi / 2 + i * math.pi / 4
        rad = r_out if i % 2 == 0 else r_in
        pts.append((c + rad * math.cos(ang), c + rad * math.sin(ang)))
    draw.polygon(pts, fill="#A58BFF", outline="#FFFFFF", width=max(2, round(work * 0.04)))
    return fallback.resize((out_px, out_px), Image.Resampling.LANCZOS)


def scale_length(zoom):
    target = 100/zoom
    power = 10**math.floor(math.log10(target))
    if power > target:  # 浮点误差：如 1000.0000000000001 的 log10 恰好进位
        power /= 10
    return int(max((value for value in (1, 2, 5) if value*power <= target), default=1)*power)


@lru_cache(maxsize=32)
def scale_pill(region, zoom, theme=None):  # theme 只用于区分缓存
    ratio = METERS_PER_PIXEL.get(region, 1)
    length = scale_length(zoom/ratio)
    line = round(length*zoom/ratio)
    label = f"{length} " + ("米" if region in METERS_PER_PIXEL else "地图像素")
    font = ui_font(13)
    image = Image.new("RGBA", (max(line, math.ceil(font.getlength(label)))+20, 35))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, image.width-1, 34), radius=11, fill=C.SCALE_BG)
    draw.text((10, 4), label, font=font, fill=C.SCALE_TEXT)
    draw.line(((10, 23), (10, 27), (10+line, 27), (10+line, 23)), fill=C.SCALE_TEXT, width=2)
    return image


@lru_cache(maxsize=16)
def ui_font(size):
    try:
        return ImageFont.truetype("msyh.ttc", size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=1)
def _player_base():
    """玩家箭头底图（朝北），4 倍超采样后缩小，带柔和阴影与光圈。"""
    k, size = 4, 64
    big = size * k
    image = Image.new("RGBA", (big, big))
    halo = Image.new("RGBA", (big, big))
    ImageDraw.Draw(halo).ellipse((big*.16, big*.16, big*.84, big*.84), fill=(235, 197, 122, 70))
    image.alpha_composite(halo.filter(ImageFilter.GaussianBlur(6*k)))
    c = big / 2
    arrow = [(c, c-17*k), (c+11*k, c+12*k), (c, c+6*k), (c-11*k, c+12*k)]
    shadow = Image.new("RGBA", (big, big))
    ImageDraw.Draw(shadow).polygon([(x+1.5*k, y+2.5*k) for x, y in arrow], fill=(0, 0, 0, 150))
    image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(2*k)))
    draw = ImageDraw.Draw(image)
    draw.polygon(arrow, fill="#F2C46D", outline="#FFF6E0", width=int(2.2*k))
    draw.polygon([(c, c-17*k+5*k), (c, c+6*k-2*k), (c-11*k+5*k, c+12*k-5*k)], fill="#D9A447")
    return image.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=72)
def player_marker(heading_step):
    """heading_step = 朝向/5° 取整；None 表示没有朝向，画圆点。"""
    if heading_step is None:
        k, size = 4, 64
        big = size * k
        image = Image.new("RGBA", (big, big))
        halo = Image.new("RGBA", (big, big))
        ImageDraw.Draw(halo).ellipse((big*.2, big*.2, big*.8, big*.8), fill=(235, 197, 122, 80))
        image.alpha_composite(halo.filter(ImageFilter.GaussianBlur(5*k)))
        c = big / 2
        ImageDraw.Draw(image).ellipse((c-8*k, c-8*k, c+8*k, c+8*k), fill="#F2C46D",
                                      outline="#FFF6E0", width=int(2.5*k))
        return image.resize((size, size), Image.Resampling.LANCZOS)
    return _player_base().rotate(-heading_step*5, resample=Image.Resampling.BICUBIC)
