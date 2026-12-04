"""Inventory and opt-in downloads for third-party map assets."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from io import BytesIO
import logging
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from time import monotonic
from urllib.error import HTTPError
from urllib.request import urlopen
import zipfile
from xml.etree import ElementTree

from PIL import Image

from .mapdata import NATIVE, REGIONS, ROOT, TILE_REGIONS
from .poi import FILES, GAME_ICON_DIR, GAME_ICON_MAX_SIZE, decode_text, point_entries, valid_point
from .regions import FILENAME as REGION_FILENAME, decode_regions

TILE_BASE = "https://wiki-dev-patch-oss.oss-cn-hangzhou.aliyuncs.com/res/ap/map"
POI_BASE = "https://promilia.wiki/interactive-map"
ICONS = ("teleport-portal", "teleport-star", "teleport-simple", "kibo-puzzle", "challenge", "wumi",
         "astraxiom", "kibo", "viewpoint", "chest", "reading", "repair", "altar-part", "other-play",
         "egg", "sidequest", "task-point", "pending-task", "check")
CELLS = sorted(((x, y) for y in range(-16, 16) for x in range(-16, 16)),
               key=lambda cell: (cell[0] + .5)**2 + (cell[1] + .5)**2)
REQUEST_GAP = .25
_request_lock = Lock()
_last_request = -float("inf")


def _tiles(root, region):
    for x, y in CELLS:
        yield (root / "tiles" / region / f"{x}_{y}.png",
               f"{TILE_BASE}/{region}/1.0/G/7/tile-{x}_{y}.png")


def _pois(root):
    # 游戏图标仅随素材包提供，不计入缺失清单或原站下载任务。
    for name, *_ in NATIVE.values():
        yield root / "native" / name, f"{POI_BASE}/native/{name}"
    for name in FILES.values():
        yield root / "poi" / name, f"{POI_BASE}/data/cn-3217420/{name}"
    for name in (*(f"{icon}.png" for icon in ICONS), "boss.svg"):
        yield root / "poi" / "icons" / name, f"{POI_BASE}/assets/game-map-icons/pins/{name}"


def _marker(path):
    return path.with_suffix(path.suffix + ".404")


def _valid(path, data):
    try:
        if path.suffix == ".404":
            return not data
        if path.name == REGION_FILENAME:
            return bool(decode_regions(data.decode("utf-8")))
        if path.suffix == ".js":
            points = point_entries(decode_text(data.decode("utf-8")))
            return all(isinstance(p, dict) and (p.get("markerType") == "spawner"
                       or valid_point(p)) for p in points)
        if path.suffix == ".svg":
            return ElementTree.fromstring(data).tag == "{http://www.w3.org/2000/svg}svg"
        with Image.open(BytesIO(data)) as image:
            if path.suffix == ".webp":
                size = next((size for name, size, _ in NATIVE.values() if path.name == name), 0)
                correct = image.format == "WEBP" and image.size == (size, size)
            elif path.parent.name == GAME_ICON_DIR and path.parent.parent.name == "icons":
                correct = image.format == "PNG" and max(image.size) <= GAME_ICON_MAX_SIZE
            elif path.parent.name == "icons":
                correct = image.format == "PNG" and max(image.size) == 81
            else:
                correct = image.format == "PNG" and image.size == (256, 256)
            if correct:
                image.load()
            return correct
    except (OSError, ValueError, SyntaxError, EOFError, ElementTree.ParseError,
            Image.DecompressionBombError, OverflowError, RecursionError):
        return False


def _present(path):
    try:
        return _valid(path, path.read_bytes())
    except OSError:
        return False


def missing_assets(root=ROOT / "maps"):
    tiles = {}
    for region in TILE_REGIONS:
        paths = [path for path, _ in _tiles(root, region)]
        present = sum(_present(path) for path in paths)
        marked = sum(not path.is_file() and _present(_marker(path)) for path in paths)
        tiles[region] = {"present": present, "expected": len(paths), "marked": marked,
                         "missing": len(paths) - present - marked}
    paths = [path for path, _ in _pois(root)]
    missing = [(path.relative_to(root / "poi") if path.is_relative_to(root / "poi")
                else path.relative_to(root)).as_posix() for path in paths if not _present(path)]
    return {"tiles": tiles, "poi": {"present": len(paths) - len(missing),
                                     "expected": len(paths), "missing": missing}}


def _request_slot(stop_event):
    global _last_request
    with _request_lock:
        delay = max(0, _last_request + REQUEST_GAP - monotonic())
        if stop_event.wait(delay):
            return False
        _last_request = monotonic()
        return True


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part",
                                delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _fetch(path, url, tile, stop_event):
    for attempt in range(3):
        if not _request_slot(stop_event):
            return 0
        try:
            with urlopen(url, timeout=20 if tile else 30) as response:
                data = response.read()
            if not stop_event.is_set() and not _valid(path, data):
                raise OSError(f"下载的地图素材无效：{path.name}")
        except (OSError, HTTPException) as error:
            if tile and isinstance(error, HTTPError) and error.code == 404:
                error.close()
                if not stop_event.is_set():
                    _write(_marker(path), b"")
                    if path.is_file() and not _present(path):
                        path.unlink(missing_ok=True)
                return 0
            if isinstance(error, HTTPError):
                error.close()
            if stop_event.is_set():
                return 0
            if attempt == 2:
                raise
        else:
            if not stop_event.is_set():
                _write(path, data)
                return 1
            return 0
    return 0


def download_all(progress, stop_event, *, root=ROOT / "maps", regions=TILE_REGIONS,
                 include_poi=True, include_regions=None, tile_finished=None, tile_error=None,
                 report_failures=None):
    """Return new files. Report the failure count if requested, otherwise raise the first failure."""
    groups = {
        region: [(path, url) for path, url in _tiles(root, region)
                 if not _present(path) and (path.is_file() or not _present(_marker(path)))]
        for region in regions
    }
    pois = [(path, url) for path, url in _pois(root) if not _present(path)] if include_poi else []
    region_path = root / "poi" / REGION_FILENAME
    if include_regions is None:
        include_regions = include_poi and groups.keys() == set(TILE_REGIONS)
    region_needed = include_regions and not _present(region_path)
    total = sum(map(len, groups.values())) + len(pois) + int(region_needed)
    done = new_files = 0
    failed = []  # 个别底图下载失败不中断其余下载，最后统一报错（下次启动还会补）
    lock = Lock()
    progress(done, total, "正在准备下载")

    def report(label):
        nonlocal done
        with lock:
            if not stop_event.is_set():
                done += 1
                progress(done, total, label)

    for region, jobs in groups.items():
        if stop_event.is_set():
            break
        remaining = iter(jobs)

        def fetch_tiles():
            count = 0
            while not stop_event.is_set():
                with lock:
                    job = next(remaining, None)
                if job is None:
                    break
                path, url = job
                try:
                    count += _fetch(path, url, True, stop_event)
                except Exception as error:
                    if tile_error is None:
                        with lock:
                            failed.append(error)
                            if len(failed) == 1:
                                logging.warning("底图下载失败 %s %s", region, path.stem, exc_info=True)
                            if len(failed) >= 30:  # 大量失败：多半是网络断了，别再空跑
                                stop_event.set()
                    else:
                        tile_error(region, path.stem, error)
                report(f"底图 · {REGIONS.get(region, region)}")
            return count

        count = 0
        if jobs:
            with ThreadPoolExecutor(max_workers=4) as pool:
                workers = [pool.submit(fetch_tiles) for _ in range(min(4, len(jobs)))]
                count = sum(worker.result() for worker in workers)
        new_files += count
        if tile_finished:
            tile_finished(region, count)

    for path, url in pois:
        if stop_event.is_set():
            break
        try:
            new_files += _fetch(path, url, False, stop_event)
        except Exception as error:
            failed.append(error)
            if len(failed) == 1:
                logging.warning("点位素材下载失败 %s", path.name, exc_info=True)
        report("点位 · 星原档案室")
    if region_needed and not stop_event.is_set():
        try:
            new_files += _fetch(region_path, f"{POI_BASE}/js/{REGION_FILENAME}", False, stop_event)
        except Exception as error:
            failed.append(error)
            logging.warning("区域边界素材下载失败", exc_info=True)
        report("区域边界 · 星原档案室")
    if failed:
        if report_failures is None:
            raise failed[0]
        report_failures(len(failed))
    return new_files


# —— 从本项目 GitHub 发布页下载素材包（首选；原站逐张抓取只作备用）——
_BUNDLE_MEMBER = re.compile(
    r"maps/(?:tiles/(?:xysg|fls)/-?\d{1,2}_-?\d{1,2}\.png(?:\.404)?"
    r"|poi/(?:tc-\d{6}|region-exploration-data)\.js"
    r"|poi/icons/[a-z-]{2,32}\.(?:png|svg)|poi/icons/game/[a-z0-9_]{2,40}\.png"
    r"|native/tex_minimap_\d{6}\.webp)")
BUNDLE_LIMIT = 300_000_000  # 素材包大小上限（防止异常响应占满磁盘）


def download_bundle(progress, stop_event, *, root=ROOT / "maps", release=None, opener=urlopen):
    """下载 GitHub 发布页的 APbetterMap-assets-*.zip 并只解出缺失文件。

    返回新写入的文件数。取消时返回 0；找不到素材包或网络失败时抛出异常，由调用方改用原站备用。
    """
    from .update import assets_bundle, cached_latest_release, latest_release
    release = release or (cached_latest_release() if opener is urlopen else latest_release(opener=opener))
    bundle = assets_bundle(release)
    if bundle is None:
        raise LookupError("最新发布里没有素材包")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / ".assets-bundle.zip.part"
    total = bundle["size"] or 0
    received = 0
    progress(0, max(total, 1), "正在从 GitHub 下载素材包")
    try:
        with opener(bundle["url"], timeout=20) as reply, open(archive, "wb") as output:
            while not stop_event.is_set():
                chunk = reply.read(1 << 20)
                if not chunk:
                    break
                received += len(chunk)
                if received > BUNDLE_LIMIT:
                    raise ValueError("素材包大小异常")
                output.write(chunk)
                progress(min(received, total or received), max(total, received, 1),
                         f"GitHub 素材包 · {received / 1e6:.0f}/{(total or received) / 1e6:.0f} MB")
        if stop_event.is_set():
            return 0
        written = 0
        with zipfile.ZipFile(archive) as bundle_zip:
            members = [m for m in bundle_zip.infolist() if not m.is_dir()]
            for member in members:
                if stop_event.is_set():
                    return written
                name = member.filename.replace("\\", "/")
                if not _BUNDLE_MEMBER.fullmatch(name) or member.file_size > 20_000_000:
                    continue  # 白名单之外的条目（说明文件、异常路径）一律跳过
                target = root / name[len("maps/"):]
                if _present(target):
                    continue
                data = bundle_zip.read(member)
                if not _valid(target, data):
                    logging.warning("忽略无效的素材包文件：%s", name)
                    continue
                _write(target, data)
                written += 1
        return written
    finally:
        archive.unlink(missing_ok=True)
