"""界面配色：深色 / 浅色两套调色板，运行时可切换。

各模块用 `C.PANEL` 这种方式取色（不要 `from .theme import PANEL`，那样切换后拿不到新颜色）。
切换时 `recolor()` 会把已创建的 Tk 控件和画布元素按“旧颜色 -> 新颜色”原地改色。
"""
import ctypes as c
from ctypes import wintypes as w
from types import SimpleNamespace
from tkinter import ttk

PALETTES = {
    "dark": {
        "PANEL": "#1B2331", "TEXT": "#E8ECF3", "MUTED": "#9AA8BC", "ACCENT": "#EBC57A",
        "FIELD": "#131A26", "BORDER": "#2C3849", "STATUS": "#151C28", "CANVAS": "#161D28",
        "HOVER": "#243246", "SELECTED": "#2F4560", "SEGMENT_ON": "#3A3226", "ACCENT_TEXT": "#F5D08A",
        "ON": "#367F70", "OFF": "#48566A", "KNOB": "#E8ECF3",
        "ON_FILL": "#28574F", "ON_HOVER": "#346E62", "ON_TEXT": "#E8ECF3",
        "PRIMARY_HOVER": "#F7D9A0", "PRIMARY_TEXT": "#1B1408",
        "DANGER": "#43242A", "DANGER_HOVER": "#5A2A2E", "DANGER_TEXT": "#F4B4AE",
        "THUMB": "#3B4859", "THUMB_ACTIVE": "#6A7C94", "HINT": "#6E7B8F", "OK_RING": "#2C5E4C",
        "SCALE_BG": (17, 25, 37, 220), "SCALE_TEXT": "#EBEEF5",
        "GROUPS": {"传送": "#80B9F1", "收集": "#EBC57A", "玩法": "#C1A7F8", "生物": "#F0A0C8",
                   "首领": "#F39B91", "任务": "#D5BB9C", "我的": "#8DD6C8"},
    },
    "light": {
        "PANEL": "#F3F5F9", "TEXT": "#1D2533", "MUTED": "#5B687C", "ACCENT": "#C08A2B",
        "FIELD": "#FFFFFF", "BORDER": "#D3DAE4", "STATUS": "#E9EDF3", "CANVAS": "#E4E9EF",
        "HOVER": "#EDF2F8", "SELECTED": "#D8E5F4", "SEGMENT_ON": "#F7E9CC", "ACCENT_TEXT": "#7A520E",
        "ON": "#3F9E86", "OFF": "#C4CDD9", "KNOB": "#FFFFFF",
        "ON_FILL": "#3F9E86", "ON_HOVER": "#4FAE95", "ON_TEXT": "#FFFFFF",
        "PRIMARY_HOVER": "#D29C3C", "PRIMARY_TEXT": "#FFFFFF",
        "DANGER": "#FBE4E4", "DANGER_HOVER": "#F6D0D0", "DANGER_TEXT": "#B4312C",
        "THUMB": "#C5CEDA", "THUMB_ACTIVE": "#93A1B5", "HINT": "#98A3B3", "OK_RING": "#BFE6D6",
        "SCALE_BG": (255, 255, 255, 228), "SCALE_TEXT": "#1D2533",
        "GROUPS": {"传送": "#2F6FB0", "收集": "#A57414", "玩法": "#6C4BC2", "生物": "#B23F78",
                   "首领": "#C0392B", "任务": "#8A6A45", "我的": "#23877A"},
    },
}

C = SimpleNamespace(name="dark", **PALETTES["dark"])


def set_palette(name):
    """切换当前调色板；返回 {旧颜色(小写): 新颜色}，供 recolor 用。"""
    name = name if name in PALETTES else "dark"
    old = PALETTES[C.name]
    new = PALETTES[name]
    mapping = {}
    for key, value in old.items():
        if isinstance(value, str) and isinstance(new[key], str):
            mapping.setdefault(value.lower(), new[key])
    for group, value in old["GROUPS"].items():
        mapping.setdefault(value.lower(), new["GROUPS"][group])
    C.__dict__.update(new)
    C.name = name
    return mapping


_OPTIONS = ("background", "foreground", "highlightbackground", "highlightcolor", "insertbackground",
            "selectbackground", "selectforeground", "activebackground", "activeforeground")


def recolor(widget, mapping):
    """递归把控件和画布元素的颜色按 mapping 替换；自绘控件调用 paint() 重画。"""
    for option in _OPTIONS:
        try:
            value = str(widget.cget(option)).lower()
        except Exception:  # noqa: BLE001 — 不是每个控件都有这些选项
            continue
        if value in mapping:
            widget.configure(**{option: mapping[value]})
    if widget.winfo_class() == "Canvas":
        for item in widget.find_all():
            for option in ("fill", "outline"):
                try:
                    value = str(widget.itemcget(item, option)).lower()
                except Exception:  # noqa: BLE001 — 图片元素没有 fill/outline
                    continue
                if value in mapping:
                    widget.itemconfigure(item, **{option: mapping[value]})
    paint = getattr(widget, "paint", None)
    if callable(paint):
        paint()
    for child in widget.winfo_children():
        recolor(child, mapping)


def dark_title(hwnd, enabled=True):
    set_attribute = c.windll.dwmapi.DwmSetWindowAttribute
    set_attribute.argtypes = (w.HWND, w.DWORD, c.c_void_p, w.DWORD)
    value = w.BOOL(bool(enabled))
    if set_attribute(hwnd, 20, c.byref(value), c.sizeof(value)):
        set_attribute(hwnd, 19, c.byref(value), c.sizeof(value))


def set_noactivate(hwnd, enabled):
    get_style = c.windll.user32.GetWindowLongW
    set_style = c.windll.user32.SetWindowLongW
    get_style.argtypes = (w.HWND, c.c_int)
    set_style.argtypes = (w.HWND, c.c_int, w.LONG)
    style = get_style(hwnd, -20)
    flag = 0x08000000
    set_style(hwnd, -20, style | flag if enabled else style & ~flag)
    return bool(style & flag)


def apply_theme(root):
    root.configure(background=C.PANEL)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=C.PANEL, foreground=C.TEXT, fieldbackground=C.FIELD,
                    bordercolor=C.BORDER, lightcolor=C.PANEL, darkcolor=C.PANEL,
                    insertcolor=C.TEXT, font=("Microsoft YaHei UI", 10))
    style.configure("TButton", padding=(9, 4))
    style.configure("Muted.TLabel", foreground=C.MUTED)
    style.configure("Card.TFrame", background=C.FIELD, bordercolor=C.BORDER, relief="solid", borderwidth=1)
    style.configure("Title.TLabel", foreground=C.TEXT, font=("Microsoft YaHei UI", 10, "bold"))
    style.configure("Status.TLabel", background=C.STATUS, foreground=C.MUTED, font=("Microsoft YaHei UI", 9))
    style.configure("Card.TLabel", background=C.FIELD)
    style.configure("TProgressbar", background=C.ACCENT, troughcolor=C.FIELD, bordercolor=C.BORDER,
                    lightcolor=C.ACCENT, darkcolor=C.ACCENT)
    style.map("TButton", background=[("active", C.HOVER)])
