"""Local map sharing. HTTP handlers only use published data and enqueue actions."""
from functools import lru_cache
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from ipaddress import IPv4Address, IPv4Network
import json
import logging
from pathlib import Path
from queue import SimpleQueue
import re
import secrets
import socket
from threading import BoundedSemaphore, Event, Lock, Thread
import time
from time import monotonic
from urllib.parse import parse_qs, urlsplit

import cv2
from PIL import Image, ImageColor

from . import fsutil
from .explore import COVERAGE_ALPHA, SIDE
from .mapdata import REGIONS, RESOURCES, ROOT, SIZE, read_tile
from .poi import CATEGORIES, FALLBACK, LANDMARKS, enabled
from .regions import REGION_FILE, load_regions, region_revision
from .render import pin, special_kibo_pin

LOCAL_NETWORKS = tuple(map(IPv4Network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16",
)))
TOKEN = re.compile(r"[A-Za-z0-9_-]{12}")
TILE = re.compile(r"/tiles/([a-z]+)/([0-5])/([0-9]{1,2})_([0-9]{1,2})\.jpg")
ICON = re.compile(r"/icons/([0-9]{1,3}|done)\.png")
ICON_NAMES = (*CATEGORIES, None)
ICON_KEYS = {name: str(i) for i, name in enumerate(ICON_NAMES)}
MAX_BODY = 4096
SSE_CLIENT_LIMIT = 12
SSE_PING_SECONDS = 10


@lru_cache(maxsize=len(REGIONS) * 2)
def region_payload(path, revision, region):
    geometry = load_regions(path, revision).get(region) if revision is not None else None
    if geometry is None:
        return json_bytes(dict(outer=[], borders=[], names=[]))

    def paths(lines):
        return [[[round(float(x)), round(float(y))] for x, y in line] for line in lines]

    return json_bytes(dict(outer=paths(geometry.outer), borders=paths(geometry.borders),
                           names=[dict(name=r.name, x=round(float(r.anchor[0])),
                                       y=round(float(r.anchor[1])), w=round(float(r.width)))
                                  for r in geometry.regions]))


def is_local_ipv4(value):
    try:
        address = IPv4Address(value)
    except ValueError:
        return False
    return any(address in network for network in LOCAL_NETWORKS)


def lan_addresses():
    addresses = set()
    try:
        addresses.update(info[4][0] for info in socket.getaddrinfo(
            socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # Select the default interface without sending packets.
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(ip for ip in addresses if is_local_ipv4(ip) and not ip.startswith("127."))


def load_token(path):
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        token = saved.get("token") if isinstance(saved, dict) else None
        if isinstance(token, str) and TOKEN.fullmatch(token):
            return token
    except (FileNotFoundError, ValueError, RecursionError):
        pass
    except OSError:
        # 文件在但读不了（被占用/没权限）：本次用临时令牌，不覆盖原文件，免得手机上的旧链接永久失效。
        logging.warning("读取手机同步令牌失败，本次使用临时令牌", exc_info=True)
        return secrets.token_urlsafe(9)
    token = secrets.token_urlsafe(9)
    temporary = path.with_name(f".lan-{secrets.token_hex(6)}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps({"token": token}), encoding="utf-8")
        fsutil.replace(temporary, path)
    except OSError:
        logging.warning("保存手机同步令牌失败，本次使用临时令牌", exc_info=True)
    finally:
        fsutil.discard(temporary)
    return token


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@lru_cache(maxsize=128)
def pin_png(key):
    if key == "done":
        image = pin(None, True)
    elif int(key) < len(ICON_NAMES):
        image = pin(ICON_NAMES[int(key)])
    else:
        return None
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@lru_cache(maxsize=1)
def special_kibo_png():
    image = special_kibo_pin(52)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def encode_tile(data, level, tx, ty):
    if level == 0:
        image = read_tile(data.tiles / f"{tx-16}_{ty-16}.png")
    else:
        factor = 8 if level >= 3 else 2
        side = (256 << level) // factor
        left, top = tx * side, ty * side
        if factor in data.levels:
            _, coverage, x, y = data.levels[factor]
            right, bottom = min(left + side - x, coverage.shape[1]), min(top + side - y, coverage.shape[0])
            if not cv2.countNonZero(coverage[max(0, top-y):max(0, bottom),
                                             max(0, left-x):max(0, right)]):
                return None
        image = data.display[factor][top:top+side, left:left+side]
        if image.size and side != 256:
            image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    if image is None or not image.size:
        return None
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes() if ok else None


class LocalHTTPServer(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self, address, owner):
        self.owner = owner
        self.stopped = owner.stopped
        self.slots = BoundedSemaphore(32)
        super().__init__(address, Handler)
        self.timeout = .2

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        logging.debug("手机同步请求失败", exc_info=True)


class LanServer:
    def __init__(self, maps_getter=lambda: {}, token_path=ROOT / "data" / "lan.json"):
        self.maps_getter = maps_getter
        self.token_path = Path(token_path)
        self._actions = SimpleQueue()
        self.lock = Lock()
        self.region_payload_lock = Lock()
        self.stopped = Event()
        self.http = self.thread = None
        self.clients = 0
        self._pending = 0
        self.state = {}
        self.points = {}
        self.version = 0
        self.sweep_data = {}
        self.sweep_version = 0
        self.coverage = {}
        self.coverage_session = secrets.token_hex(6)
        self._sweep_actions = SimpleQueue()
        self._sweep_pending = 0
        self.tile = lru_cache(maxsize=300)(encode_tile)
        self.tile_revision = secrets.token_hex(6)
        self.icon_revision = self.tile_revision

    def start(self, port=8765, host="0.0.0.0"):
        if self.http is not None:
            raise RuntimeError("手机同步已启动")
        page = RESOURCES / "bsm" / "web" / "index.html"
        if not page.is_file():
            page = ROOT / "bsm" / "web" / "index.html"
        self.page = page.read_bytes()
        self.token = load_token(self.token_path)
        self.stopped = Event()
        candidates = range(port, min(port + 10, 65535) + 1) if port else (0,)
        for candidate in candidates:
            try:
                self.http = LocalHTTPServer((host, candidate), self)
                break
            except OSError:
                if candidate == candidates[-1]:
                    raise
        self.port = self.http.server_port
        self.thread = Thread(target=self.serve, name="手机同步", daemon=True)
        self.thread.start()
        return self.port

    def serve(self):
        http = self.http
        try:
            failures = 0
            while not http.stopped.is_set():
                try:
                    http.handle_request()
                    failures = 0
                except OSError:
                    # 睡眠唤醒、换网卡时 select/accept 可能报错一次；连续出错才放弃。
                    failures += 1
                    if failures == 1:
                        logging.warning("手机同步收请求出错，继续运行", exc_info=True)
                    if failures >= 50:
                        raise
                    time.sleep(min(1, .05 * failures))
        finally:
            http.server_close()
            self.http = None

    def stop(self, wait=True):
        self.stopped.set()
        if wait and self.thread is not None:
            self.thread.join()

    def urls(self):
        http = self.http
        if http is None:
            return []
        host = http.server_address[0]
        addresses = lan_addresses() if host == "0.0.0.0" else [host]
        return [f"http://{ip}:{self.port}/?k={self.token}" for ip in addresses]

    def publish_state(self, state):
        snapshot = {**state, "trail": tuple(tuple(p) for p in state.get("trail", ()))}
        with self.lock:
            self.state = snapshot

    def refresh_tiles(self):
        self.tile.cache_clear()
        self.tile = lru_cache(maxsize=300)(encode_tile)
        self.tile_revision = secrets.token_hex(6)

    def publish_explore(self, region, version, cells, color):
        image = Image.new("RGBA", (SIDE, SIDE), (*ImageColor.getrgb(color), 0))
        if cells is not None:
            mask = cv2.GaussianBlur(cells, (0, 0), 1.0)
            image.putalpha(Image.fromarray(mask).point(lambda value: int(255 * COVERAGE_ALPHA)
                                                       if value >= 110 else 0))
        output = BytesIO()
        image.save(output, format="PNG")
        etag = f'"{self.coverage_session}-{region}-{version}-{color[1:]}"'
        with self.lock:
            self.coverage[region] = etag, output.getvalue()

    def refresh_icons(self):
        pin_png.cache_clear()
        special_kibo_png.cache_clear()
        self.icon_revision = secrets.token_hex(6)

    def publish_pois(self, region, points, filters, done, hide_done=False):
        visible = [p for p in points if enabled(p.category, filters)
                   and (not hide_done or p.id not in done)]
        visible.sort(key=lambda p: (CATEGORIES.get(p.category, FALLBACK)[0] not in LANDMARKS,
                                    p.category, p.id))
        records, categories, ids = [], {}, set()
        for p in visible[:3000]:
            group, color, _ = CATEGORIES.get(p.category, FALLBACK)
            categories[p.category] = {"icon": ICON_KEYS.get(p.category, ICON_KEYS[None]),
                                      "color": color, "group": group}
            records.append(dict(id=p.id, name=p.name, category=p.category, x=p.x, y=p.y,
                                done=p.id in done))
            if p.category != "自定义标记":
                ids.add(p.id)
        with self.lock:
            self.points[region] = (records, categories, ids)
            self.version += 1

    def enqueue_done(self, region, point_id, done, stopped):
        with self.lock:
            _, _, ids = self.points.get(region, ((), {}, ()))
            if point_id not in ids:
                return 404
            if self._pending >= 128 or stopped.is_set():
                return 503
            self._actions.put((region, point_id, done))
            self._pending += 1
            return 202

    def next_action(self):
        with self.lock:
            action = self._actions.get_nowait()
            self._pending -= 1
            return action

    def publish_sweep(self, region, payload):
        with self.lock:
            self.sweep_data[region] = payload
            self.sweep_version += 1

    def enqueue_sweep_action(self, region, action, stopped):
        if region not in REGIONS or action not in ("toggle", "visibility", "clear"):
            return 400
        with self.lock:
            if self._sweep_pending >= 128 or stopped.is_set():
                return 503
            self._sweep_actions.put((region, action))
            self._sweep_pending += 1
            return 202

    def next_sweep_action(self):
        with self.lock:
            action = self._sweep_actions.get_nowait()
            self._sweep_pending -= 1
            return action


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "APbetterMap"

    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def parse_request(self):
        if not super().parse_request():
            return False
        if not is_local_ipv4(self.client_address[0]):
            self.close_connection = True
            self.reply(403)
            return False
        return True

    def handle_expect_100(self):
        self.close_connection = True
        self.reply(417 if is_local_ipv4(self.client_address[0]) else 403)
        return False

    @property
    def lan(self):
        return self.server.owner

    def log_message(self, format, *args):
        # Never include the request target, which may contain the token.
        pass

    def log_request(self, code="-", size="-"):
        logging.debug("手机同步 %s %s", self.command, code)

    def reply(self, code, body=b"", mime="text/plain; charset=utf-8", cache="no-store", cookie=None,
              etag=None, events_full=False):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        if code not in (204, 304):
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if etag:
            self.send_header("ETag", etag)
        if events_full:
            self.send_header("X-Events-Full", "1")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if mime.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; img-src 'self' blob:; connect-src 'self'; "
                             "base-uri 'none'; frame-ancestors 'none'")
        if cookie:
            self.send_header("Set-Cookie", f"apk={cookie}; Path=/; HttpOnly; SameSite=Strict")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def authorize(self):
        if self.server.stopped.is_set():
            self.close_connection = True
            self.reply(503)
            return None
        try:
            target = urlsplit(self.path)
            if target.netloc or target.scheme:
                raise ValueError
            query = parse_qs(target.query, max_num_fields=16)
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get("apk")
        except (CookieError, ValueError):
            self.close_connection = True
            self.reply(400)
            return None
        token = self.lan.token
        supplied = query.get("k", [""])[0].encode("utf-8", errors="replace")
        query_ok = secrets.compare_digest(supplied, token.encode("ascii"))
        cookie_ok = cookie is not None and secrets.compare_digest(
            cookie.value.encode("utf-8"), token.encode("ascii"))
        if not (query_ok or cookie_ok):
            self.close_connection = True
            self.reply(403)
            return None
        return target.path, query, query_ok

    def do_GET(self):
        if self.headers.get("Content-Length", "0") != "0" or self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self.reply(400)
            return
        auth = self.authorize()
        if auth is None:
            return
        path, query, query_ok = auth
        if path == "/":
            self.reply(200, self.lan.page, "text/html; charset=utf-8",
                       cookie=self.lan.token if query_ok else None)
        elif path == "/api/state":
            with self.lan.lock:
                state = self.lan.state
                events_full = self.lan.clients >= SSE_CLIENT_LIMIT
            self.reply(200, json_bytes(state), "application/json", events_full=events_full)
        elif path == "/api/regions":
            region = query.get("region", [""])[0]
            if region not in REGIONS:
                self.reply(404)
                return
            with self.lan.region_payload_lock:
                try:
                    stat = REGION_FILE.stat()
                    revision = (stat.st_mtime_ns, stat.st_size, stat.st_ino, region_revision())
                except OSError:
                    revision = None
                body = region_payload(REGION_FILE, revision, region)
            self.reply(200, body, "application/json")
        elif path == "/api/pois":
            region = query.get("region", [""])[0]
            if region not in REGIONS:
                self.reply(404)
                return
            with self.lan.lock:
                points, categories, _ = self.lan.points.get(region, ((), {}, ()))
                version = self.lan.version
            self.reply(200, json_bytes(dict(version=version, points=points, categories=categories)),
                       "application/json")
        elif path == "/api/explore":
            with self.lan.lock:
                region = query.get("region", [self.lan.state.get("region")])[0]
                coverage = self.lan.coverage.get(region)
            if coverage is None:
                self.reply(404)
                return
            etag, png = coverage
            tags = self.headers.get("If-None-Match", "").split(",")
            unchanged = any(tag.strip().removeprefix("W/") in ("*", etag) for tag in tags)
            self.reply(304 if unchanged else 200, b"" if unchanged else png,
                       "image/png", "private, no-cache", etag=etag)
        elif path == "/api/sweep":
            region = query.get("region", [""])[0]
            if region not in REGIONS:
                self.reply(404)
                return
            with self.lan.lock:
                data = dict(self.lan.sweep_data.get(region, {
                    "enabled": False, "visible": True,
                    "day": "", "strokes": [], "stats": {"kibo": [0, 0], "boss": [0, 0], "egg": [0, 0]},
                    "catches": [], "catch_summary": {"total": 0, "shiny": 0, "star": 0, "variant": 0},
                    "special_spots": [],
                }))
                version = self.lan.sweep_version
            data["version"] = version
            self.reply(200, json_bytes(data), "application/json")
        elif path == "/events":
            self.events()
        elif match := TILE.fullmatch(path):
            region, level, tx, ty = match.groups()
            self.send_tile(region, int(level), int(tx), int(ty))
        elif path == "/icons/special-kibo.png":
            self.reply(200, special_kibo_png(), "image/png", "private, max-age=86400")
        elif match := ICON.fullmatch(path):
            png = pin_png(match[1])
            if png:
                self.reply(200, png, "image/png", "private, max-age=86400")
            else:
                self.reply(404)
        else:
            self.reply(404)

    def send_tile(self, region, level, tx, ty):
        data = self.lan.maps_getter().get(region) if region in REGIONS else None
        limit = SIZE // (256 << level)
        if data is None or tx >= limit or ty >= limit:
            self.reply(404)
            return
        jpeg = self.lan.tile(data, level, tx, ty)
        self.reply(200 if jpeg else 204, jpeg or b"", "image/jpeg", "private, max-age=86400")

    def do_POST(self):
        self.close_connection = True
        auth = self.authorize()
        if auth is None:
            return
        if auth[0] not in ("/api/done", "/api/sweep"):
            self.reply(404)
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") or len(lengths) != 1
                or not re.fullmatch(r"[0-9]+", lengths[0])):
            self.reply(400)
            return
        length = lengths[0].lstrip("0") or "0"
        if len(length) > 4 or int(length) > MAX_BODY:
            self.reply(413)
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415)
            return
        if auth[0] == "/api/sweep":
            try:
                payload = json.loads(self.rfile.read(int(length)))
                region, action = payload["region"], payload["action"]
            except (ValueError, TypeError, KeyError, RecursionError):
                self.reply(400)
                return
            if not isinstance(region, str) or not isinstance(action, str):
                self.reply(400)
                return
            self.reply(self.lan.enqueue_sweep_action(region, action, self.server.stopped))
            return
        try:
            payload = json.loads(self.rfile.read(int(length)))
            region, point_id, done = (payload[key] for key in ("region", "id", "done"))
        except (ValueError, TypeError, KeyError, RecursionError):
            self.reply(400)
            return
        if (not isinstance(region, str) or region not in REGIONS
                or not isinstance(point_id, str) or type(done) is not bool):
            self.reply(400)
            return
        self.reply(self.lan.enqueue_done(region, point_id, done, self.server.stopped))

    def events(self):
        with self.lan.lock:
            accepted = self.lan.clients < SSE_CLIENT_LIMIT
            if accepted:
                self.lan.clients += 1
        if not accepted:
            self.reply(503)
            return
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            state, version, sweep_version = None, -1, 0
            heartbeat = monotonic() + SSE_PING_SECONDS
            while not self.server.stopped.is_set():
                with self.lan.lock:
                    latest, revision = self.lan.state, self.lan.version
                    sweep_revision = self.lan.sweep_version
                if latest != state:
                    self.wfile.write(b"event: state\ndata: " + json_bytes(latest) + b"\n\n")
                    state = latest
                if revision != version:
                    self.wfile.write(f"event: pois\ndata: {revision}\n\n".encode("ascii"))
                    version = revision
                if sweep_revision != sweep_version:
                    self.wfile.write(f"event: sweep\ndata: {sweep_revision}\n\n".encode("ascii"))
                    sweep_version = sweep_revision
                if monotonic() >= heartbeat:
                    self.wfile.write(b"event: ping\ndata: 1\n\n")
                    heartbeat = monotonic() + SSE_PING_SECONDS
                self.server.stopped.wait(.2)
        except OSError:
            pass
        finally:
            with self.lan.lock:
                self.lan.clients -= 1
