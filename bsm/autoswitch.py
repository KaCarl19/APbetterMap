"""扫图自动按 1/2/3 切换角色、骑乘自动冲刺与手动切人边沿检测（仅游戏前台且已定位时触发）。"""
import ctypes as c
from ctypes import wintypes as w
import sys
from threading import Lock, Thread
from time import perf_counter, sleep

from . import capture

KEY_SCANCODES = {"1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "shift": 0x2A}
KEY_VK = {"1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34}

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
ULONG_PTR = c.c_uint64 if c.sizeof(c.c_void_p) == 8 else c.c_uint32


class MOUSEINPUT(c.Structure):
    _fields_ = [
        ("dx", w.LONG),
        ("dy", w.LONG),
        ("mouseData", w.DWORD),
        ("dwFlags", w.DWORD),
        ("time", w.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(c.Structure):
    _fields_ = [
        ("wVk", w.WORD),
        ("wScan", w.WORD),
        ("dwFlags", w.DWORD),
        ("time", w.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(c.Structure):
    _fields_ = [
        ("uMsg", w.DWORD),
        ("wParamL", w.WORD),
        ("wParamH", w.WORD),
    ]


class _INPUT_UNION(c.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(c.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", w.DWORD),
        ("_u", _INPUT_UNION),
    ]


_SEND_LOCK = Lock()
if sys.platform == "win32":
    _send_input = capture.bind(capture.user, "SendInput", w.UINT, w.UINT, c.POINTER(INPUT), c.c_int)
    _advapi = c.WinDLL("advapi32", use_last_error=True)
    _open_process_token = capture.bind(_advapi, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, c.POINTER(w.HANDLE))
    _get_token_info = capture.bind(_advapi, "GetTokenInformation", w.BOOL, w.HANDLE, c.c_int, c.c_void_p,
                                   w.DWORD, c.POINTER(w.DWORD))
    _current_process = capture.bind(capture.kernel, "GetCurrentProcess", w.HANDLE)
else:
    _send_input = None


def _send_scancode_event(scan_code, flags):
    if _send_input is None:
        return False
    event = INPUT(type=INPUT_KEYBOARD)
    event.ki = KEYBDINPUT(wVk=0, wScan=scan_code, dwFlags=flags, time=0, dwExtraInfo=0)
    return _send_input(1, c.byref(event), c.sizeof(INPUT)) == 1


def send_key_scancode(key, async_up=True, on_error=None):
    """通过 Win32 SendInput 发送硬件扫描码按键。"""
    scan = KEY_SCANCODES.get(str(key))
    if scan is None or _send_input is None:
        return False
    if not async_up:
        with _SEND_LOCK:
            ok1 = _send_scancode_event(scan, KEYEVENTF_SCANCODE)
            sleep(0.035)
            ok2 = _send_scancode_event(scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)
            return ok1 and ok2

    def worker():
        with _SEND_LOCK:
            ok1 = _send_scancode_event(scan, KEYEVENTF_SCANCODE)
            sleep(0.035)
            ok2 = _send_scancode_event(scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)
        if not (ok1 and ok2) and on_error is not None:
            on_error()

    Thread(target=worker, daemon=True, name="自动切人按键").start()
    return True


def _process_elevated(handle):
    token = w.HANDLE()
    if not _open_process_token(handle, 0x0008, c.byref(token)):  # TOKEN_QUERY
        return None
    try:
        elevated = w.DWORD()
        needed = w.DWORD()
        if _get_token_info(token, 20, c.byref(elevated), c.sizeof(elevated), c.byref(needed)):  # TokenElevation
            return bool(elevated.value)
        return None
    finally:
        capture.close_handle(token)


def is_elevated_mismatch(game_hwnd):
    """检查游戏是否以管理员权限运行而本程序为普通权限（会导致 SendInput 被 UIPI 拦截）。"""
    if sys.platform != "win32" or not game_hwnd:
        return False
    try:
        self_elevated = _process_elevated(_current_process())
        if self_elevated:
            return False
        pid = w.DWORD()
        capture.window_pid(game_hwnd, c.byref(pid))
        if not pid.value:
            return False
        handle = capture.open_process(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            # 普通权限无法打开受保护/高权限进程句柄时通常就是权限不匹配
            return True
        try:
            game_elevated = _process_elevated(handle)
            return bool(game_elevated)
        finally:
            capture.close_handle(handle)
    except Exception:  # noqa: BLE001
        return False


def _key_down(vk):
    if sys.platform != "win32":
        return False
    return bool(capture._key_state(vk) & 0x8000)


class AutoSwitcher:
    """定时按 1/2/3 循环切换角色，同时监听玩家手动按 1/2/3 以同步扫描触发。"""

    def __init__(self, keys=None, interval=2.8, sender=None, key_reader=None):
        cleaned = [k for k in (keys or ("1", "2", "3")) if k in KEY_VK]
        self.keys = cleaned or ["1", "2", "3"]
        self.interval = round(min(15.0, max(1.0, float(interval))), 1)
        self.sender = sender or (lambda k: send_key_scancode(k, async_up=True, on_error=self._mark_error))
        self.key_reader = key_reader or _key_down
        self.index = 0
        self.next_press = 0.0
        self.paused_until = 0.0
        self._self_press_until = 0.0
        self._prev_manual = {k: False for k in KEY_VK}
        self.send_failed = False

    def _mark_error(self):
        self.send_failed = True

    def configure(self, keys=None, interval=None):
        if keys is not None:
            cleaned = [k for k in keys if k in KEY_VK]
            if cleaned:
                self.keys = cleaned
        if interval is not None:
            self.interval = round(min(15.0, max(1.0, float(interval))), 1)

    def pause_for(self, seconds, now=None):
        t = perf_counter() if now is None else now
        self.paused_until = max(self.paused_until, t + seconds)

    def modifiers_down(self):
        return any(self.key_reader(vk) for vk in (0x10, 0x11, 0x12))  # Shift, Ctrl, Alt

    def poll_manual_keys(self, game_foreground, now=None):
        t = perf_counter() if now is None else now
        pressed = False
        for key, vk in KEY_VK.items():
            down = bool(self.key_reader(vk))
            if down and not self._prev_manual[key] and game_foreground and t >= self._self_press_until:
                pressed = True
            self._prev_manual[key] = down
        if pressed:
            self.next_press = t + self.interval
        return pressed

    def step(self, now, *, active, game_foreground, located, mounted=True):
        """返回 (auto_pressed, manual_pressed)。"""
        manual_pressed = self.poll_manual_keys(game_foreground, now)
        if not active or not game_foreground or not located or not mounted or now < self.paused_until or self.modifiers_down():
            if not active or not game_foreground or not located or not mounted:
                self.next_press = 0.0
            return False, manual_pressed
        if self.next_press == 0.0:
            self.next_press = now + self.interval
            return False, manual_pressed
        if now + 1e-6 >= self.next_press:
            key = self.keys[self.index % len(self.keys)]
            self.index += 1
            self._self_press_until = now + 0.15
            self.next_press = now + self.interval
            ok = self.sender(key)
            if not ok:
                self.send_failed = True
            return bool(ok), manual_pressed
        return False, manual_pressed


class AutoSprint:
    """骑乘期间检测到坐骑冲刺冷却结束（Shift 就绪）时自动点按 Shift。"""

    def __init__(self, min_interval=1.2, sender=None, key_reader=None):
        self.min_interval = max(0.5, float(min_interval))
        self.sender = sender or (lambda: send_key_scancode("shift", async_up=True, on_error=self._mark_error))
        self.key_reader = key_reader or _key_down
        self.next_allowed = 0.0
        self.paused_until = 0.0
        self.send_failed = False

    def _mark_error(self):
        self.send_failed = True

    def pause_for(self, seconds, now=None):
        t = perf_counter() if now is None else now
        self.paused_until = max(self.paused_until, t + seconds)

    def modifiers_down(self):
        return any(self.key_reader(vk) for vk in (0x10, 0x11, 0x12))

    def step(self, now, *, active, game_foreground, located, mounted, dash_ready):
        if (
            not active
            or not game_foreground
            or not located
            or not mounted
            or not dash_ready
            or now < self.paused_until
            or now < self.next_allowed
            or self.modifiers_down()
        ):
            return False
        self.next_allowed = now + self.min_interval
        ok = self.sender()
        if not ok:
            self.send_failed = True
        return bool(ok)
