"""Windows thread-owned overlay hotkey."""
import ctypes as c
from ctypes import wintypes as w
from queue import SimpleQueue
from threading import Lock, Thread

from . import capture

WM_QUIT, WM_HOTKEY = 0x12, 0x312
MODIFIERS = 0x0002 | 0x0001 | 0x4000  # Ctrl, Alt, no repeat


def parse_hotkey(value):
    if isinstance(value, str):
        letter = value.strip()
        if len(letter) == 1 and letter.isascii() and letter.isalpha():
            return letter.upper()
    return None


class GlobalHotkey:
    def __init__(self):
        self.events = SimpleQueue()
        self.lock = Lock()
        self.thread = self.thread_id = None
        self.stopping = False

    def start(self, letter, extra=None):
        self.stop()
        self.stopping = False
        bindings = [(1, ord(letter), "toggle", "conflict")]
        if extra:
            for idx, (event_name, extra_letter) in enumerate(extra.items(), start=2):
                if extra_letter and extra_letter != letter:
                    bindings.append((idx, ord(extra_letter), event_name, f"{event_name}_conflict"))
        self.thread = Thread(target=self.run, args=(bindings,), daemon=True, name="悬浮窗快捷键")
        self.thread.start()

    def run(self, bindings):
        bind, user = capture.bind, capture.user
        peek = bind(user, "PeekMessageW", w.BOOL, c.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
        receive = bind(user, "GetMessageW", w.BOOL, c.POINTER(w.MSG), w.HWND, w.UINT, w.UINT)
        register = bind(user, "RegisterHotKey", w.BOOL, w.HWND, c.c_int, w.UINT, w.UINT)
        unregister = bind(user, "UnregisterHotKey", w.BOOL, w.HWND, c.c_int)
        msg = w.MSG()
        peek(c.byref(msg), None, 0, 0, 0)  # Create the message queue before publishing the ID.
        with self.lock:
            if self.stopping:
                return
            self.thread_id = capture.thread_id()
        registered = {}
        try:
            for hid, vk, event_name, conflict_name in bindings:
                if register(None, hid, MODIFIERS, vk):
                    registered[hid] = event_name
                else:
                    self.events.put(conflict_name)
            if not registered:
                return
            try:
                while receive(c.byref(msg), None, 0, 0) > 0:
                    if msg.message == WM_HOTKEY and msg.wParam in registered:
                        self.events.put(registered[msg.wParam])
            finally:
                for hid in registered:
                    unregister(None, hid)
        finally:
            with self.lock:
                self.thread_id = None

    def stop(self):
        if self.thread is None:
            return
        with self.lock:
            self.stopping = True
            if self.thread_id is not None:
                post = capture.bind(capture.user, "PostThreadMessageW", w.BOOL,
                                    w.DWORD, w.UINT, w.WPARAM, w.LPARAM)
                post(self.thread_id, WM_QUIT, 0, 0)
        self.thread.join()
        self.thread = None
        self.events = SimpleQueue()
