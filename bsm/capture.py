"""游戏窗口定位与只读抓屏。"""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
import logging
import math
from pathlib import PureWindowsPath
import sys
from time import perf_counter

import numpy as np

from .calibrate import clipped_roi, detect_minimap, pad_roi, plausible, roi_bounds, search_size
from .config import load, save_calibration

REFERENCE_ROI = (40, 20, 350, 310)


def scaled_roi(left, top, width, height):
    if width <= 0 or height <= 0:
        return None
    scale = height / 1440
    x1, y1, x2, y2 = (round(v * scale) for v in REFERENCE_ROI)
    if x2 > width or y2 > height or x1 >= x2 or y1 >= y2:
        return None
    return {"left": left+x1, "top": top+y1, "width": x2-x1, "height": y2-y1}


if sys.platform == "win32":
    user = c.WinDLL("user32", use_last_error=True)
    gdi = c.WinDLL("gdi32", use_last_error=True)
    kernel = c.WinDLL("kernel32", use_last_error=True)
    enum_proc = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)

    def bind(library, name, result, *args):
        function = getattr(library, name)
        function.restype, function.argtypes = result, args
        return function

    enum_windows = bind(user, "EnumWindows", w.BOOL, enum_proc, w.LPARAM)
    window_pid = bind(user, "GetWindowThreadProcessId", w.DWORD, w.HWND, c.POINTER(w.DWORD))
    window_class = bind(user, "GetClassNameW", c.c_int, w.HWND, w.LPWSTR, c.c_int)
    window_title = bind(user, "GetWindowTextW", c.c_int, w.HWND, w.LPWSTR, c.c_int)
    visible = bind(user, "IsWindowVisible", w.BOOL, w.HWND)
    iconic = bind(user, "IsIconic", w.BOOL, w.HWND)
    client_rect = bind(user, "GetClientRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
    window_rect = bind(user, "GetWindowRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
    client_to_screen = bind(user, "ClientToScreen", w.BOOL, w.HWND, c.POINTER(w.POINT))
    window_from_point = bind(user, "WindowFromPoint", w.HWND, w.POINT)
    ancestor = bind(user, "GetAncestor", w.HWND, w.HWND, w.UINT)
    foreground = bind(user, "GetForegroundWindow", w.HWND)
    get_dc = bind(user, "GetDC", w.HDC, w.HWND)
    release_dc = bind(user, "ReleaseDC", c.c_int, w.HWND, w.HDC)
    print_window = bind(user, "PrintWindow", w.BOOL, w.HWND, w.HDC, w.UINT)
    create_compat_dc = bind(gdi, "CreateCompatibleDC", w.HDC, w.HDC)
    delete_dc = bind(gdi, "DeleteDC", w.BOOL, w.HDC)
    create_dib_section = bind(
        gdi, "CreateDIBSection", w.HBITMAP, w.HDC, c.c_void_p, w.UINT,
        c.POINTER(c.c_void_p), w.HANDLE, w.DWORD,
    )
    select_object = bind(gdi, "SelectObject", w.HGDIOBJ, w.HDC, w.HGDIOBJ)
    delete_object = bind(gdi, "DeleteObject", w.BOOL, w.HGDIOBJ)

    PW_CLIENTONLY = 0x1
    PW_RENDERFULLCONTENT = 0x2

    class BITMAPINFOHEADER(c.Structure):
        _fields_ = [
            ("biSize", w.DWORD),
            ("biWidth", w.LONG),
            ("biHeight", w.LONG),
            ("biPlanes", w.WORD),
            ("biBitCount", w.WORD),
            ("biCompression", w.DWORD),
            ("biSizeImage", w.DWORD),
            ("biXPelsPerMeter", w.LONG),
            ("biYPelsPerMeter", w.LONG),
            ("biClrUsed", w.DWORD),
            ("biClrImportant", w.DWORD),
        ]

    hook_proc = c.WINFUNCTYPE(w.LPARAM, c.c_int, w.WPARAM, w.LPARAM)
    set_hook = bind(user, "SetWindowsHookExW", w.HHOOK, c.c_int, hook_proc, w.HINSTANCE, w.DWORD)
    next_hook = bind(user, "CallNextHookEx", w.LPARAM, w.HHOOK, c.c_int, w.WPARAM, w.LPARAM)
    unhook = bind(user, "UnhookWindowsHookEx", w.BOOL, w.HHOOK)
    thread_id = bind(kernel, "GetCurrentThreadId", w.DWORD)
    show_window = bind(user, "ShowWindow", w.BOOL, w.HWND, c.c_int)
    set_foreground = bind(user, "SetForegroundWindow", w.BOOL, w.HWND)
    is_window = bind(user, "IsWindow", w.BOOL, w.HWND)
    _key_state = bind(user, "GetAsyncKeyState", c.c_short, c.c_int)

    def mouse_down():
        return any(_key_state(k) & 0x8000 for k in (1, 2, 0x12))  # 鼠标左右键或 Alt 按住 = 用户在主动切换
    open_process = bind(kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
    close_handle = bind(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    process_image = bind(kernel, "QueryFullProcessImageNameW", w.BOOL, w.HANDLE,
                         w.DWORD, w.LPWSTR, c.POINTER(w.DWORD))


def configure_process():
    if sys.platform != "win32":
        return
    c.WinDLL("shcore").SetProcessDpiAwareness(2)
    current = bind(kernel, "GetCurrentProcess", w.HANDLE)
    set_priority = bind(kernel, "SetPriorityClass", w.BOOL, w.HANDLE, w.DWORD)
    set_priority(current(), 0x4000)


@contextmanager
def suppress_startup_activation():
    @hook_proc
    def prevent_activation(code, wp, lp):
        if code == 5:  # HCBT_ACTIVATE
            return 1
        return next_hook(None, code, wp, lp)

    hook = set_hook(5, prevent_activation, None, thread_id())  # WH_CBT
    if not hook:
        raise c.WinError(c.get_last_error())
    try:
        yield
    finally:
        unhook(hook)


def game_title_fallback(title, class_name, width, height):
    return (title == "AzurPromilia" and class_name in {"UnrealWindow", "UnityWndClass"}
            and width >= 640 and height >= 360)


def find_game():
    selected = []
    fallback = []
    checked = {}
    path = c.create_unicode_buffer(32768)
    title = c.create_unicode_buffer(512)
    class_name = c.create_unicode_buffer(256)

    @enum_proc
    def visit(hwnd, _):
        if not visible(hwnd):
            return True
        pid = w.DWORD()
        window_pid(hwnd, c.byref(pid))
        if pid.value not in checked:
            handle = open_process(0x1000, False, pid.value)
            game = False
            if handle:
                try:
                    size = w.DWORD(len(path))
                    if process_image(handle, 0, path, c.byref(size)):
                        game = PureWindowsPath(path.value).name.casefold() == "azurpromilia.exe"
                finally:
                    close_handle(handle)
            checked[pid.value] = game
        rect = w.RECT()
        if not client_rect(hwnd, c.byref(rect)):
            return True
        area = rect.right * rect.bottom
        if checked[pid.value]:
            selected.append((area, hwnd))
        elif window_title(hwnd, title, len(title)) and title.value == "AzurPromilia":
            if (window_class(hwnd, class_name, len(class_name))
                    and game_title_fallback(title.value, class_name.value, rect.right, rect.bottom)):
                fallback.append((area, hwnd))
        return True

    enum_windows(visit, 0)
    return max(selected or fallback, default=(0, None))[1]


def window_client(hwnd):
    origin, rect = w.POINT(), w.RECT()
    if (not hwnd or not visible(hwnd) or iconic(hwnd)
            or not client_rect(hwnd, c.byref(rect))
            or not client_to_screen(hwnd, c.byref(origin))):
        return None
    if rect.right > 0 and rect.bottom > 0:
        return origin.x, origin.y, rect.right, rect.bottom


def capture_roi(left, top, width, height, circle):
    if circle is None:
        return scaled_roi(left, top, width, height), (0, 0, 0, 0)
    (x1, y1, x2, y2), padding = clipped_roi(roi_bounds(*circle), width, height)
    return dict(left=left+x1, top=top+y1, width=x2-x1, height=y2-y1), padding


class _WindowSurface:
    """复用 GDI DIB 缓冲区并通过 PrintWindow 仅截取目标窗口画面。"""

    def __init__(self):
        self._hdc = None
        self._hbmp = None
        self._old = None
        self._bits = None
        self._size = None

    def _ensure(self, hdc_win, width, height):
        if self._size == (width, height) and self._hdc and self._hbmp and self._bits:
            return True
        self.close()
        hdc_mem = create_compat_dc(hdc_win)
        if not hdc_mem:
            return False
        bmi = BITMAPINFOHEADER()
        bmi.biSize = c.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0
        bits = c.c_void_p()
        hbmp = create_dib_section(hdc_mem, c.byref(bmi), 0, c.byref(bits), None, 0)
        if not hbmp or not bits.value:
            if hbmp:
                delete_object(hbmp)
            delete_dc(hdc_mem)
            return False
        self._hdc = hdc_mem
        self._hbmp = hbmp
        self._old = select_object(hdc_mem, hbmp)
        self._bits = bits.value
        self._size = (width, height)
        return True

    def capture(self, hwnd, width, height, flags):
        if width <= 0 or height <= 0:
            return None
        hdc_win = get_dc(hwnd)
        if not hdc_win:
            return None
        try:
            if not self._ensure(hdc_win, width, height):
                return None
            c.memset(self._bits, 0, width * height * 4)
            if not print_window(hwnd, self._hdc, flags):
                return None
            return (
                np.ctypeslib.as_array((c.c_ubyte * (width * height * 4)).from_address(self._bits))
                .reshape(height, width, 4)[:, :, :3]
                .copy()
            )
        finally:
            release_dc(hwnd, hdc_win)

    def close(self):
        if self._hdc is not None:
            if self._old is not None:
                select_object(self._hdc, self._old)
            if self._hbmp is not None:
                delete_object(self._hbmp)
            delete_dc(self._hdc)
        self._hdc = None
        self._hbmp = None
        self._old = None
        self._bits = None
        self._size = None


class Capture:
    def __init__(self):
        import mss
        self.screen = mss.mss()
        self.hwnd = None
        self.next_find = 0
        self.next_calibration = 0
        self.invisible_since = None
        self.client_key = None
        self.circle = None
        self._window_snapshot = (None, None, None)
        self.calibration = load()["calibration"]
        self._surface = _WindowSurface() if sys.platform == "win32" else None
        self._pw_flag = 3
        self._pw_verified = False
        self._pw_fail_count = 0
        self._pw_disabled_until = 0.0
        self._pw_logged_fallback = False
        self._last_client = None

    def close(self):
        if self._surface is not None:
            self._surface.close()
        self.screen.close()

    @property
    def window_snapshot(self):
        return self._window_snapshot

    def report(self, state, now):
        if state != "小地图不可见" or not (self._pw_verified or foreground() == self.hwnd):
            self.invisible_since = None
        elif self.invisible_since is None:
            self.invisible_since = now

    def _grab(self, roi):
        return np.asarray(self.screen.grab(roi))[:, :, :3].copy()

    def _grab_window_client(self, hwnd, client):
        if self._surface is None:
            return None
        left, top, width, height = client

        def _try_flag(flag):
            if flag == (PW_CLIENTONLY | PW_RENDERFULLCONTENT):
                return self._surface.capture(hwnd, width, height, flag)
            wr = w.RECT()
            if not window_rect(hwnd, c.byref(wr)):
                return None
            ww, wh = wr.right - wr.left, wr.bottom - wr.top
            if ww <= 0 or wh <= 0:
                return None
            img = self._surface.capture(hwnd, ww, wh, PW_RENDERFULLCONTENT)
            if img is None:
                return None
            ox, oy = left - wr.left, top - wr.top
            if ox < 0 or oy < 0 or ox + width > img.shape[1] or oy + height > img.shape[0]:
                return None
            return img[oy:oy + height, ox:ox + width].copy()

        first = _try_flag(self._pw_flag)
        if first is not None and first.any():
            return first
        alt_flag = PW_RENDERFULLCONTENT if self._pw_flag == 3 else (PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        alt = _try_flag(alt_flag)
        if alt is not None and alt.any():
            self._pw_flag = alt_flag
            return alt
        return first if first is not None else alt

    def grab_client(self):
        """截取游戏客户区完整画面（优先复用窗口直截缓存，避免被遮挡）。"""
        if self._last_client is not None:
            ts, key, frame = self._last_client
            if key == self.client_key and perf_counter() - ts < 0.5:
                return frame
        if not self.hwnd:
            return None
        client = window_client(self.hwnd)
        if client is None:
            return None
        if self._surface is not None and perf_counter() >= self._pw_disabled_until:
            frame = self._grab_window_client(self.hwnd, client)
            if frame is not None and frame.any():
                return frame
        if foreground() != self.hwnd:
            return None
        left, top, width, height = client
        return self._grab(dict(left=left, top=top, width=width, height=height))

    def _calibrate_from_frame(self, frame, width, height, size):
        detection = detect_minimap(frame, (width, height))
        if detection is not None:
            self.circle = detection[:3]
            if self.calibration.get(size) != list(self.circle):
                self.calibration[size] = list(self.circle)
                try:
                    save_calibration(size, self.circle)
                except OSError:
                    logging.exception("保存小地图校准失败")
            logging.info("小地图校准: %s -> 中心(%.0f,%.0f) 半径%.0f", size, *self.circle)

    def _calibrate(self, left, top, width, height, size):
        sw, sh = search_size(width, height)
        if min(sw, sh) < 20:
            return
        frame = self._grab(dict(left=left, top=top, width=sw, height=sh))
        self._calibrate_from_frame(frame, width, height, size)

    def grab(self, now, calibrating=lambda: None):
        self._last_client = None
        if now >= self.next_find:
            self.hwnd = find_game()
            self.next_find = now + 1
        client = window_client(self.hwnd)
        if client is None:
            self.client_key = None
            self._pw_verified = False
            self._window_snapshot = (self.hwnd, None, None)
            return None, "未找到游戏"
        left, top, width, height = client
        key = self.hwnd, width, height
        size = f"{width}x{height}"
        if key != self.client_key:
            self.client_key = key
            self.invisible_since = None
            self._pw_flag = 3
            self._pw_verified = False
            self._pw_fail_count = 0
            self._pw_disabled_until = 0.0
            self._pw_logged_fallback = False
            cached = self.calibration.get(size)
            self.circle = None
            if (isinstance(cached, list) and len(cached) == 3
                    and all(type(value) in (int, float) and math.isfinite(value) for value in cached)):
                x, y, r = cached
                if plausible(x, y, r, height) and r <= x < width-r and r <= y < height-r:
                    self.circle = tuple(cached)
        stale = self.invisible_since is not None and now-self.invisible_since > 5

        if self._surface is not None and now >= self._pw_disabled_until:
            client_frame = self._grab_window_client(self.hwnd, client)
            if client_frame is not None and client_frame.any():
                self._pw_verified = True
                self._pw_fail_count = 0
                self._pw_logged_fallback = False
                self._last_client = (now, self.client_key, client_frame)
                if now >= self.next_calibration and (self.circle is None or stale):
                    self.next_calibration = now + 3
                    sw, sh = search_size(width, height)
                    if min(sw, sh) >= 20:
                        calibrating()
                        self._calibrate_from_frame(client_frame[:sh, :sw], width, height, size)
                roi, padding = capture_roi(*client, self.circle)
                screen_roi = tuple(roi[k] for k in ("left", "top", "width", "height")) if roi else None
                self._window_snapshot = (self.hwnd, client, screen_roi)
                if roi is None:
                    return None, "小地图不可见"
                rx, ry = roi["left"] - left, roi["top"] - top
                return pad_roi(client_frame[ry:ry + roi["height"], rx:rx + roi["width"]].copy(), padding), None

            if client_frame is not None and self._pw_verified:
                roi, padding = capture_roi(*client, self.circle)
                screen_roi = tuple(roi[k] for k in ("left", "top", "width", "height")) if roi else None
                self._window_snapshot = (self.hwnd, client, screen_roi)
                if roi is None:
                    return None, "小地图不可见"
                center = w.POINT(roi["left"] + roi["width"]//2, roi["top"] + roi["height"]//2)
                if ancestor(window_from_point(center), 2) == self.hwnd:
                    mss_crop = self._grab(roi)
                    if not mss_crop.any():
                        self._pw_fail_count = 0
                        return pad_roi(mss_crop, padding), None
                    self._pw_fail_count += 1
                    if self._pw_fail_count >= 3:
                        self._pw_verified = False
                        self._pw_disabled_until = now + 5.0
                        if not self._pw_logged_fallback:
                            logging.info("窗口直截暂不可用，回退桌面截屏")
                            self._pw_logged_fallback = True
                    return pad_roi(mss_crop, padding), None
                self._pw_fail_count += 1
                if self._pw_fail_count < 3:
                    rx, ry = roi["left"] - left, roi["top"] - top
                    return pad_roi(client_frame[ry:ry + roi["height"], rx:rx + roi["width"]].copy(), padding), None
                self._pw_verified = False
                self._pw_disabled_until = now + 5.0
                if not self._pw_logged_fallback:
                    logging.info("窗口直截暂不可用，回退桌面截屏")
                    self._pw_logged_fallback = True
            elif now >= self._pw_disabled_until:
                self._pw_fail_count += 1
                if self._pw_fail_count >= 3:
                    self._pw_disabled_until = now + 5.0
                    if not self._pw_logged_fallback:
                        logging.info("窗口直截暂不可用，回退桌面截屏")
                        self._pw_logged_fallback = True

        if now >= self.next_calibration and (self.circle is None or stale) and foreground() == self.hwnd:
            self.next_calibration = now + 3
            calibrating()
            self._calibrate(*client, size)
        roi, padding = capture_roi(*client, self.circle)
        screen_roi = tuple(roi[k] for k in ("left", "top", "width", "height")) if roi else None
        self._window_snapshot = (self.hwnd, client, screen_roi)
        if roi is None:
            return None, "小地图不可见"
        center = w.POINT(roi["left"] + roi["width"]//2, roi["top"] + roi["height"]//2)
        if ancestor(window_from_point(center), 2) != self.hwnd:
            return None, "小地图不可见"
        return pad_roi(self._grab(roi), padding), None
