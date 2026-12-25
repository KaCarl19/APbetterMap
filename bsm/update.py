"""查询最新发布：先问 Mirror酱，再问 GitHub；也用于从发布页下载地图素材包。

只读公开 API。除了玩家自己填的 Mirror酱 CDK，不发送任何本地信息；CDK 和下载地址都不写日志。
调用方负责放在后台线程里执行。
"""
import json
import logging
import re
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .version import VERSION

REPO = "KaCarl19/APbetterMap"
LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
USER_AGENT = f"APbetterMap/{VERSION}"  # 如实标明是本软件发出的请求
MIRROR_API = "https://mirrorchyan.com/api/resources/APbetterMap/latest"
MIRROR_PAGE = "https://mirrorchyan.com/zh/projects?rid=APbetterMap&source=APbetterMap_update"
# 和 .github/workflows/mirrorchyan_release.yml 的上传配置对应：安装版 win/x64，免安装版 arch 留空。
MIRROR_ARCH = {"setup": "x64", "zip": ""}
PACKAGES = {"setup": re.compile(r"APbetterMap-v[\d.]+-win64-setup\.exe"),
            "zip": re.compile(r"APbetterMap-v[\d.]+-win64-full\.zip")}
CDK_ERRORS = {
    7001: "CDK 已过期，请续费或更换",
    7002: "CDK 不正确，请检查后重新填写",
    7003: "这个 CDK 今天的下载次数用完了，请明天再试",
    7004: "这个 CDK 不能用于本软件",
    7005: "CDK 已被封禁，请联系 Mirror酱 售后",
}
SHA256 = re.compile(r"[0-9a-f]{64}")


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
        digest = str(a.get("digest") or "").lower().removeprefix("sha256:")
        assets.append({"name": str(a.get("name", "")), "url": str(a.get("browser_download_url", "")), "size": size,
                       "sha256": digest if SHA256.fullmatch(digest) else ""})
    page = str(payload.get("html_url") or "")
    # 只打开 GitHub 上的 https 链接（被劫持的网络/门户页返回别的地址时退回发布页）。
    if not page.startswith(f"https://github.com/{REPO}/"):
        page = RELEASES_PAGE
    return {"tag": str(payload.get("tag_name", "")), "page": page, "assets": assets,
            "notes": str(payload.get("body") or "")}


def assets_bundle(release):
    """从发布信息里挑出地图素材包（APbetterMap-assets-*.zip）。"""
    for asset in release.get("assets", []):
        if re.fullmatch(r"APbetterMap-assets-v?[\d.]+\.zip", asset["name"]) and asset["url"].startswith("https://"):
            return asset
    return None


def mirror_release(cdk="", kind="zip", timeout=8, opener=urlopen):
    """问 Mirror酱。返回 {"tag", "notes", "package": {"url", "size", "sha256"} 或 None, "problem": CDK 问题说明}。

    没填 CDK 也能拿到版本号，只是没有下载地址；网络或服务异常时抛出异常。
    """
    query = urlencode({"current_version": "", "cdk": cdk, "os": "win", "arch": MIRROR_ARCH[kind],
                       "channel": "stable", "user_agent": "APbetterMap"})
    request = Request(f"{MIRROR_API}?{query}", headers={"User-Agent": USER_AGENT})
    try:
        with opener(request, timeout=timeout) as reply:
            payload = json.loads(reply.read(2_000_000).decode("utf-8"))
    except HTTPError as error:  # CDK 有问题时是 403，正文仍是带 code 的 JSON
        with error:
            payload = json.loads(error.read(2_000_000).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Mirror酱返回的格式不正确")
    code, data = payload.get("code"), payload.get("data")
    data = data if isinstance(data, dict) else {}
    problem = CDK_ERRORS.get(code, "")
    if code != 0 and not problem:
        raise LookupError(f"Mirror酱返回错误 {code}")
    tag = str(data.get("version_name") or "")
    if parse_version(tag) is None and not problem:
        raise ValueError("Mirror酱返回的版本号不正确")
    url, digest = str(data.get("url") or ""), str(data.get("sha256") or "").lower()
    size = data.get("filesize")
    package = ({"url": url, "sha256": digest, "size": size if type(size) is int and size > 0 else 0}
               if code == 0 and url.startswith("https://") and SHA256.fullmatch(digest)
               and data.get("update_type") != "incremental" else None)
    return {"tag": tag, "notes": str(data.get("release_note") or ""), "package": package, "problem": problem}


def github_package(release, kind):
    """从 GitHub 发布里挑出对应的安装包 / 免安装包；没有校验值的不自动安装。"""
    for asset in release["assets"]:
        if (PACKAGES[kind].fullmatch(asset["name"]) and asset["url"].startswith(f"https://github.com/{REPO}/")
                and asset["sha256"]):
            return {key: asset[key] for key in ("url", "sha256", "size")}
    return None


def check(cdk="", kind=None, opener=urlopen):
    """查最新版本：{"tag", "page", "notes", "mirror": 包, "github": 包, "problem"}。两边都失败时抛出异常。

    GitHub 每次也问一下：Mirror酱同步可能晚几分钟，而且要准备备用下载。
    """
    mirror = github = failure = None
    try:
        mirror = mirror_release(cdk, kind or "zip", opener=opener)
    except Exception as error:  # noqa: BLE001 — 只记类型：异常文字里可能带着含 CDK 的地址
        logging.info("Mirror酱检查更新失败：%s", type(error).__name__)
        failure = error
    try:
        github = latest_release(opener=opener)
    except Exception as error:  # noqa: BLE001
        logging.info("GitHub 检查更新失败：%s", type(error).__name__)
        failure = error
    sources = [source for source in (mirror, github) if source and parse_version(source["tag"])]
    if not sources:
        raise ConnectionError("检查更新失败") from (None if cdk else failure)
    newest = max(sources, key=lambda source: parse_version(source["tag"]))
    version = parse_version(newest["tag"])

    def same(source):
        return source is not None and parse_version(source["tag"]) == version

    return {"tag": newest["tag"], "notes": newest["notes"],
            "page": github["page"] if same(github) else RELEASES_PAGE,
            "mirror": mirror["package"] if same(mirror) else None,
            "github": github_package(github, kind) if kind and same(github) else None,
            "problem": mirror["problem"] if mirror else ""}


def release_notes(markdown, tag):
    """发布说明里只留「vX 更新」那一节，去掉 Markdown 记号，给软件里的更新卡片用。"""
    version = re.escape(tag.lstrip("v"))
    match = re.search(rf"^\*\*v?{version} 更新\*\*\s*\n(.*?)(?=^\*\*|\Z)", markdown.replace("\r\n", "\n"),
                      re.MULTILINE | re.DOTALL)
    text = match[1] if match else markdown
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\*\*|`|\ufe0f|^#+ ", "", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)[-*] ", r"\1• ", text, flags=re.MULTILINE).strip()
    return text if len(text) <= 1500 else text[:1500].rstrip() + "…"
