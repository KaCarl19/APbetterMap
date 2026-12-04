"""WGC window capture for the localization worker."""
import ctypes as c
from ctypes import wintypes as w
import logging
from threading import Condition
from time import monotonic


def crop_bounds(shape, client, roi, window_bounds):
    """Map a desktop-relative client ROI to a captured window surface."""
    height, width = shape[:2]
    left, top, cw, ch = client
    rx = roi["left"] - left
    ry = roi["top"] - top
    rw, rh = roi["width"], roi["height"]
    if rx < 0 or ry < 0 or rw <= 0 or rh <= 0 or rx + rw > cw or ry + rh > ch:
        raise ValueError("截图区域超出客户区")
    if (width, height) == (cw, ch):
        ox = oy = 0
    else:
        candidates = {(left - x, top - y) for x, y, ww, wh in window_bounds
                      if (ww, wh) == (width, height)
                      and 0 <= left - x <= width - cw
                      and 0 <= top - y <= height - ch}
        if len(candidates) != 1:
            raise ValueError(f"WGC 窗口尺寸不匹配: {width}x{height}, 客户区 {cw}x{ch}")
        ox, oy = candidates.pop()
    return ox + rx, oy + ry, ox + rx + rw, oy + ry + rh


def get_window_bounds(hwnd):
    rect = w.RECT()
    dwm = c.WinDLL("dwmapi").DwmGetWindowAttribute
    dwm.argtypes = [w.HWND, w.DWORD, c.c_void_p, w.DWORD]
    dwm.restype = c.c_long
    bounds = []
    if dwm(hwnd, 9, c.byref(rect), c.sizeof(rect)) == 0:
        bounds.append((rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top))
    get_rect = c.WinDLL("user32", use_last_error=True).GetWindowRect
    get_rect.argtypes = [w.HWND, c.POINTER(w.RECT)]
    get_rect.restype = w.BOOL
    if get_rect(hwnd, c.byref(rect)):
        bounds.append((rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top))
    return bounds


class WindowCapture:
    def __init__(self, hwnd):
        from windows_capture import WindowsCapture
        self.hwnd = hwnd
        self._condition = Condition()
        self._request = None
        self._result = None
        self._closed = False
        self._control = None
        capture = WindowsCapture(window_hwnd=int(hwnd), cursor_capture=False,
                                 draw_border=None, minimum_update_interval=16)

        @capture.event
        def on_frame_arrived(frame, capture_control):
            with self._condition:
                request = self._request
                if self._closed or request is None:
                    return
                self._request = None
            client, roi, bounds = request
            try:
                x1, y1, x2, y2 = crop_bounds(frame.frame_buffer.shape, client, roi, bounds)
                result = frame.frame_buffer[y1:y2, x1:x2, :3].copy()
            except Exception as exc:
                result = exc
            with self._condition:
                if not self._closed and self._result is None:
                    self._result = (request, result)
                    self._condition.notify_all()

        @capture.event
        def on_closed():
            with self._condition:
                self._closed = True
                self._condition.notify_all()

        self._capture = capture
        self._control = capture.start_free_threaded()
        logging.info("WGC 已连接窗口 HWND=%s", hwnd)

    @property
    def closed(self):
        with self._condition:
            return self._closed or self._control.is_finished()

    def grab(self, client, roi):
        request = (client, dict(roi), get_window_bounds(self.hwnd))
        deadline = monotonic() + .5
        with self._condition:
            if self._closed:
                raise RuntimeError("WGC 窗口已关闭")
            self._result = None
            self._request = request
            while not self._closed:
                if self._result is not None:
                    completed, result = self._result
                    self._result = None
                    if completed is request:
                        if isinstance(result, Exception):
                            raise result
                        return result
                remaining = deadline - monotonic()
                if remaining <= 0:
                    self._request = None
                    raise TimeoutError("WGC 未收到新画面")
                self._condition.wait(remaining)
            raise RuntimeError("WGC 窗口已关闭")

    def close(self):
        with self._condition:
            self._closed = True
            self._request = None
            self._result = None
            self._condition.notify_all()
        control, self._control = self._control, None
        if control is not None:
            try:
                if not control.is_finished():
                    control.stop()
            except Exception:
                logging.exception("关闭 WGC 捕获失败")
