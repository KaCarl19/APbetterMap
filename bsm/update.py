"""查询 GitHub 上的最新发布：用于“有新版本”提示，以及从发布页下载地图素材包。

只读 GitHub 公开 API，不上传任何本地信息；调用方负责放在后台线程里执行。
"""
import json
import logging
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .version import VERSION
from .mapdata import ROOT

REPO = "KaCarl19/APbetterMap"
LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
USER_AGENT = f"APbetterMap/{VERSION}"  # 如实标明是本软件发出的请求


def parse_version(tag):
    """'v1.2.10' -> (1, 2, 10)；无法识别时返回 None。"""
    match = re.fullmatch(r"v?(\d+)\.(\d+)(?:\.(\d+))?", str(tag).strip())
    if not match:
        return None
    return tuple(int(part or 0) for part in match.groups())


def is_newer(tag, current=VERSION):
    latest, now = parse_version(tag), parse_version(current)
    return bool(latest and now and latest > now)


def latest_release(timeout=8, opener=urlopen):
    """返回 {"tag", "page", "assets": [{"name", "url", "size"}]}；网络失败时抛出异常。"""
    request = Request(LATEST_API, headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT})
    with opener(request, timeout=timeout) as reply:
        payload = json.loads(reply.read(2_000_000).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("发布信息格式不正确")
    assets = []
    for a in payload.get("assets") or ():
        if not isinstance(a, dict):
            continue
        try:
            size = int(a.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        assets.append({"name": str(a.get("name", "")), "url": str(a.get("browser_download_url", "")), "size": size})
    page = str(payload.get("html_url") or "")
    # 只打开 GitHub 上的 https 链接（被劫持的网络/门户页返回别的地址时退回发布页）。
    if not page.startswith(f"https://github.com/{REPO}/"):
        page = RELEASES_PAGE
    return {"tag": str(payload.get("tag_name", "")), "page": page, "assets": assets}


RELEASE_CACHE = ROOT / "data" / "cache" / "github-release.json"
RELEASE_TTL = 24 * 3600
RETRY_DELAY = 3600
_release_lock = Lock()


class ReleaseCheckDeferred(OSError):
    """No cached release and the next network check is deferred."""


def _read_release_cache(path):
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(state, dict) and state.get("repo") == REPO:
            return state
    except (OSError, ValueError):
        pass
    return {"repo": REPO}


def _save_release_cache(path, state):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False,
                                mode="w", encoding="utf-8") as stream:
            temporary = Path(stream.name)
            json.dump(state, stream, ensure_ascii=False)
        temporary.replace(path)
    except OSError:
        logging.warning("无法保存 GitHub 发布信息缓存")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _timestamp(value):
    try:
        return max(0., float(value))
    except (TypeError, ValueError, OverflowError):
        return 0.


def cached_latest_release(timeout=8, *, opener=urlopen, cache_path=RELEASE_CACHE, clock=time):
    """Reuse release metadata and persist the next allowed request time."""
    path = Path(cache_path)
    with _release_lock:
        now = clock()
        state = _read_release_cache(path)
        release = state.get("release")
        if not (isinstance(release, dict) and isinstance(release.get("tag"), str)
                and isinstance(release.get("page"), str) and isinstance(release.get("assets"), list)):
            release = None
        if release is not None and 0 <= now - _timestamp(state.get("fetched_at")) < RELEASE_TTL:
            return release
        if now < _timestamp(state.get("retry_at")):
            if release is not None:
                return release
            raise ReleaseCheckDeferred("GitHub 版本查询暂缓，等待下一次允许请求的时间")
        try:
            info = latest_release(timeout=timeout, opener=opener)
        except (OSError, ValueError) as error:
            retry_at = now + RETRY_DELAY
            if isinstance(error, HTTPError):
                headers = error.headers or {}
                if error.code in (403, 429):
                    reset = _timestamp(headers.get("X-RateLimit-Reset"))
                    retry_after = _timestamp(headers.get("Retry-After"))
                    if reset > now:
                        retry_at = max(now + 60, reset + 60)
                    if retry_after:
                        retry_at = max(retry_at, now + retry_after)
                error.close()
            state["retry_at"] = retry_at
            _save_release_cache(path, state)
            logging.info("GitHub 发布信息暂不可用，使用本地缓存或延后查询: %s", error)
            if release is not None:
                return release
            raise ReleaseCheckDeferred("GitHub 版本查询暂缓") from error
        state = {"repo": REPO, "fetched_at": now, "retry_at": 0, "release": info}
        _save_release_cache(path, state)
        return info


def assets_bundle(release):
    """从发布信息里挑出地图素材包（APbetterMap-assets-*.zip）。"""
    for asset in release.get("assets", []):
        if re.fullmatch(r"APbetterMap-assets-v?[\d.]+\.zip", asset["name"]) and asset["url"].startswith("https://"):
            return asset
    return None
