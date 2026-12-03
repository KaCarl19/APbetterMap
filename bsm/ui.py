from collections import Counter, deque
from concurrent.futures import Future
from itertools import chain
import logging
import math
import os
from queue import Empty
from threading import Thread
from time import perf_counter, time
import tkinter as tk
from tkinter import messagebox, ttk
import webbrowser

from PIL import Image, ImageTk

from .automark import AUTO_RADIUS, CATEGORIES_BY_HINT, FIX_MAX_AGE
from .capture import (ancestor, foreground, is_window, list_candidate_windows, mouse_down,
                      set_foreground, show_window, suppress_startup_activation)
from .config import save
from .explore import (MAX_SCAN_METERS, MIN_SCAN_METERS, SAVE_DELAY, SCAN_METERS_STEP,
                      playable_mask, scan_radius, tint_image)
from .hotkey import GlobalHotkey, event_hotkey, hotkey_hint
from .locator import FOG_STATE
from .mapdata import clear_tiles, REGIONS, SIZE
from . import migrate
from .overlay import OverlayWindow, WARNING
from .poi import POIIndex, Point, enabled
from .regions import region_revision, regions_if_ready, set_ready_listener
from .render import (METERS_PER_PIXEL, clear_region_render_cache, pin, player_marker, scale_pill, screen_point,
                     viewport_image)
from .imageio import imread_any
from .sweep import SweepTracker, delete_catch_image, save_catch_image, catch_image_path
from .store import (DRAW_COLORS, MAX_STROKES, REGION_LAYER_KEYS, ROUTE_LIMIT_NOTICE, UserStore,
                    clamp_sweep_radius, overlay_defaults)
from .drawing import new_stroke
from .theme import C, apply_theme, dark_title, recolor, set_noactivate, set_palette
from . import widgets
from .widgets import (DarkList, Pill, Row, SearchField, Segmented, StatusChip, layer_groups, rounded,
                      rounded_coords)

CHOICES = {"auto": "自动", **REGIONS}
TRAIL_COLORS = ("#5B4A35", "#7D6440", "#A2814B", "#C9A15A", "#EBC57A")
TABS = (("layers", "图层"), ("search", "搜索"), ("nearby", "附近"), ("markers", "标记"), ("sweep", "刷奇波"))
CATCH_CATEGORY = "特殊奇波"
ASSETS_README = "https://github.com/KaCarl19/APbetterMap#素材来源与免责声明"
REGION_LAYER_LABELS = ("区域边界", "区域名称", "地图外缘")


def geometry_on_screen(geometry):
    """上次保存的窗口位置是否还在某块显示器上（副屏拔掉后窗口会开在看不见的地方）。"""
    import ctypes
    import re
    from ctypes import wintypes as w
    match = re.fullmatch(r"(\d+)x(\d+)([+-]-?\d+)([+-]-?\d+)", str(geometry).strip())
    if not match:
        return False
    width, height = int(match[1]), int(match[2])
    x, y = int(match[3].replace("+-", "-").lstrip("+")), int(match[4].replace("+-", "-").lstrip("+"))
    if match[3].startswith("-") and not match[3].startswith("+"):
        return True  # 从右边缘算起的位置（默认值），交给系统处理
    rect = w.RECT(x + 40, y + 10, x + min(width, 200), y + min(height, 60))  # 标题栏附近要能看到
    try:
        user = ctypes.windll.user32
        user.MonitorFromRect.restype = w.HMONITOR
        return bool(user.MonitorFromRect(ctypes.byref(rect), 0))  # MONITOR_DEFAULTTONULL
    except (AttributeError, OSError):
        return True


DONE_RADIUS_METERS = 20
DONE_UNDO_SECONDS = 10
DONE_FEEDBACK_MS = 2000
AUTO_DONE_LABEL = "自动标记完成（宝箱/解谜/星律等）"


def nearest_done_candidate(index, fix, region, filters, done, *, radius=DONE_RADIUS_METERS):
    meters = METERS_PER_PIXEL.get(region)
    if index is None or fix is None or fix.region != region or meters is None:
        return None
    nearby = index.nearby(fix.x, fix.y, {**filters, "自定义标记": False}, done, limit=1)
    if nearby:
        point, pixels, _ = nearby[0]
        distance = pixels * meters
        if distance <= radius:
            return point, distance
    return None


def nearest_auto_candidate(index, fix, region, filters, done, hint):
    if index is None or fix is None or fix.region != region:
        return None
    allowed = CATEGORIES_BY_HINT.get(hint, CATEGORIES_BY_HINT[None])
    visible = {p.category: p.category in allowed and enabled(p.category, filters) for p in index.points}
    return nearest_done_candidate(index, fix, region, visible, done, radius=AUTO_RADIUS)


class MapWindow:
    def __init__(self, root, settings, worker, lan_factory, hotkey, done_hotkey=None):
        self.root, self.settings, self.worker = root, settings, worker
        set_ready_listener(lambda: worker.events.put(("regions_ready", None)))
        self.store = UserStore()
        self.sweep = SweepTracker.from_data(self.store.data["sweep"])
        self.catch_root = self.store.path.parent.parent
        self.catch_viewer = None
        self.sweep_list_next = 0
        self.sweep_stats_cache = {}
        self.sweep_lan_key = None
        self.sync_sweep_worker()
        self.migration_search = self.migration_card = self.migration_notice_timer = None
        self.migration_manual = False
        self.explore_previous = None
        self.explore_published = {}
        self.explore_radii = {}
        self.explore_playable = {}
        self.explore_info_key = self.explore_draw_key = None
        self.explore_next_publish = 0
        self.explore_confirm = None
        self.hotkey = hotkey
        self.done_hotkey = done_hotkey if done_hotkey is not None else GlobalHotkey(binding_id=2)
        self.last_hotkey_mark = self.done_flash = self.done_feedback_timer = None
        self.auto_marked = set()
        self.auto_undone = {}
        self.auto_done_buttons = []
        self.overlay = OverlayWindow(root, self.store.data["overlay"], self.overlay_changed)
        self.overlay.lines = lambda region: self.store.data["drawings"].get(region, ())
        self.overlay.coverage = self.visible_coverage
        self.overlay.sweep = self.sweep_view
        self.overlay.catches = self.visible_catches
        self.overlay.region_layers = self.region_layers
        self.overlay_snapshot = (None, None, None)
        self.overlay_revision = 0
        self.sync_auto_done()
        self.draw_mode = None          # None / "pen" / "eraser"：画线模式
        self.pen_color = DRAW_COLORS[0]
        self.route_limit_until = 0
        self.stroke = None             # 正在画的一笔（地图坐标）
        self.stroke_items = []         # 正在画的一笔在画布上的临时线
        self.drawing_items = {}        # 线 id -> (阴影线, 彩色线)
        self.drawing_undo = []         # 画线撤销栈
        self.drawings_dirty = True
        self.pan_origin = None         # 画线模式下右键拖动平移
        self.maps = {}
        self.pois = {}
        self.choice = settings["region"] if settings["region"] in CHOICES else "auto"
        self.generation = 0
        self.region = self.choice if self.choice != "auto" else "xysg"
        self.fix = self.heading = self.selected = None
        self.trail = deque(maxlen=35)
        self.undo_stack = deque(maxlen=30)  # (区域, 点位 id, 改之前是否完成)
        self.update_events = __import__("queue").SimpleQueue()
        self.center = (SIZE/2, SIZE/2)
        self.drag_origin = self.preview_zoom = None
        self.follow = True
        self.zoom = min(5, max(.08, float(settings["zoom"])))
        # 启动时优先用当前区域自己记住的缩放（下面 store 建好后再读）
        self.map_cache = None
        self.pin_images = {}
        self.pin_items = {}
        self.marker_view = None
        self.draw_pending = False
        self.save_pending = None
        self.last_nearby = 0
        self.editing = None
        self.dirty_layers = True
        self.assets_busy = False
        self.lan_factory = lan_factory
        self.lan = self.lan_start = self.lan_stopping = None
        self.lan_dirty = True
        self.lan_state = None
        self.lan_published = 0
        self.manual_target_hwnd = None
        self.manual_target_label = None
        self.target_picker = None
        self.target_candidates = []

        set_palette(self.store.data.get("theme", "dark"))
        self.zoom = self.store.data["zooms"]["main"].get(self.region, self.zoom)
        overlay_zoom = self.store.data["zooms"]["overlay"].get(self.region)
        if overlay_zoom:
            self.overlay.settings["zoom"] = overlay_zoom
        widgets.set_scale(float(root.tk.call("tk", "scaling")) / (96 / 72))  # 高分屏按系统缩放放大
        apply_theme(root)
        root.title("蓝原更好的地图 · APbetterMap")
        geometry = settings["geometry"] if geometry_on_screen(settings["geometry"]) else "1100x760+80+80"
        try:
            root.geometry(geometry)
        except tk.TclError:
            root.geometry("840x650-30+80")
        root.minsize(330, 250)
        root.wm_attributes("-topmost", self.store.data["main_topmost"])
        top = ttk.Frame(root, padding=(8, 7, 8, 6))
        top.pack(fill="x")
        self.sidebar_button = Pill(top, self.toggle_sidebar, compact=True)
        self.region_picker = Segmented(top, CHOICES.items(), self.choose, self.choice)
        self.follow_button = Pill(top, self.toggle_follow)
        actions = ttk.Frame(top)
        Pill(actions, self.recenter, "⌖ 回到当前位置").pack(side="left", padx=(6, 6))
        for label, steps in (("−", -2), ("+", 2)):
            Pill(actions, lambda n=steps: self.adjust_zoom(n), label, compact=True).pack(side="left", padx=2)
        self.update_follow()
        appearance = ttk.Frame(top)
        for icon, kind, tip in (("💾", "save", "存档：导出 / 导入进度"), ("⌨", "keys", "快捷键设置")):
            button = Pill(appearance, lambda k=kind: self.toggle_quick_card(k), icon, compact=True)
            button.tip = tip
            button.pack(side="left", padx=(0, 4))
        self.lan_button = Pill(appearance, self.toggle_lan, "📱", compact=True)
        self.lan_button.tip = "手机查看（同一 Wi-Fi 下用手机浏览器打开）"
        self.lan_button.pack(side="left", padx=(0, 4))
        self.theme_button = Pill(appearance, self.toggle_theme, compact=True)
        self.theme_button.pack(side="left", padx=(0, 8))
        self.update_theme_button()
        overlay_actions = ttk.Frame(top)
        self.overlay_button = Pill(overlay_actions, self.open_overlay_card, "🗗 悬浮窗", compact=True)
        self.overlay_button.pack(side="left", padx=(0, 4))
        self.topmost_button = Pill(overlay_actions, self.toggle_topmost, "📌", compact=True)
        self.topmost_button.tip = "主窗口置顶"
        self.topmost_button.pack(side="left", padx=(0, 4))
        self.topmost_button.update_label("📌", self.store.data["main_topmost"])
        self.draw_button = Pill(overlay_actions, self.toggle_draw_mode, "✏ 画线", compact=True)
        self.draw_button.pack(side="left", padx=(0, 4))
        self.chip = StatusChip(top)
        fixed = (self.sidebar_button, self.region_picker, self.follow_button, actions, overlay_actions,
                 appearance, self.chip)
        toolbar_layout = None

        def arrange_toolbar(event):
            nonlocal toolbar_layout
            row = used = 0
            layout = []
            for widget in fixed:
                width = widget.winfo_reqwidth() + (16 if widget is self.region_picker else 0)
                if used and used+width > event.width-16:
                    row, used = row+1, 0
                layout.append(row)
                used += width
            if layout == toolbar_layout:
                return
            toolbar_layout = layout
            # Pack each row independently to avoid shared grid columns stretching wrapped rows.
            for widget in fixed:
                widget.pack_forget()
            for band in toolbar_rows:
                band.pack_forget()
            for i in range(row+1):
                toolbar_rows[i].pack(fill="x", pady=(5 if i else 0, 0))
            for widget, i in zip(fixed, layout):
                widget.pack(in_=toolbar_rows[i], side="right" if widget is self.chip else "left",
                            padx=8 if widget is self.region_picker else 0)
                # 行容器是后创建的，堆叠顺序在按钮之上，会把按钮整个盖住；把按钮提到最上层。
                # 注意：Canvas 的 .lift() 被改写成了画布元素的 tag_raise，这里必须用 Tk 原生的 raise。
                widget.tk.call("raise", widget._w, toolbar_rows[i]._w)

        toolbar_rows = [ttk.Frame(top) for _ in fixed]
        top.bind("<Configure>", arrange_toolbar)
        tk.Frame(root, height=1, bg=C.BORDER).pack(fill="x")

        self.status = tk.StringVar(value="正在检查地图缓存")
        self.status_notice_until = 0
        self.searching_since = self.last_searching_frame = None
        self.done_feedback = tk.StringVar()
        self.search_feedback = tk.StringVar()
        self.sampling_notices = []
        display = tk.StringVar(value=self.status.get())
        self.startup_hotkey_hint = tk.StringVar()
        self.migration_notice = tk.StringVar()
        self.startup_hotkey_pending = True

        def update_status(*_):
            message = (self.done_feedback.get() or self.migration_notice.get()
                       or self.startup_hotkey_hint.get() or self.status.get())
            display.set(" · ".join(filter(None, (self.search_feedback.get(),
                                                  *self.sampling_notices, message))))

        self.status.trace_add("write", update_status)
        self.done_feedback.trace_add("write", update_status)
        self.search_feedback.trace_add("write", update_status)
        self.startup_hotkey_hint.trace_add("write", update_status)
        self.migration_notice.trace_add("write", update_status)
        status_bar = tk.Frame(root, bg=C.STATUS)
        status_bar.pack(side="bottom", fill="x")
        tk.Frame(status_bar, height=1, bg=C.BORDER).pack(fill="x")
        self.diagnostic_buttons = tk.Frame(status_bar, bg=C.STATUS)
        Pill(self.diagnostic_buttons, self.save_diagnostic, "保存诊断", background=C.STATUS).pack(side="left")
        Pill(self.diagnostic_buttons, self.reset_minimap_calibration, "重置小地图校准",
             background=C.STATUS).pack(side="left")
        self.retry_tracking = Pill(status_bar, self.retry_worker, "重试定位", background=C.STATUS)
        self.status_label = ttk.Label(status_bar, textvariable=display, padding=(10, 4),
                                      style="Status.TLabel")
        self.status_label.pack(side="left")
        self.target_window_button = Pill(status_bar, self.open_target_window_picker, "选择窗口",
                                         compact=True, background=C.STATUS)
        self.target_window_button.pack(side="left", padx=(0, 6))
        self.sync_target_window_button()
        self.lan_status = tk.StringVar()
        ttk.Label(status_bar, textvariable=self.lan_status, style="Status.TLabel").pack(side="left")
        self.lan_link_button = Pill(status_bar, lambda: self.show_lan_links(self.lan_urls),
                                    "手机链接", compact=True, background=C.STATUS)
        ttk.Label(status_bar, text="点位来自游戏配置，可能有未开放的", padding=(10, 4),
                  style="Status.TLabel").pack(side="right")
        self.update_link = tk.Label(status_bar, bg=C.STATUS, fg=C.ACCENT, cursor="hand2",
                                    font=("Microsoft YaHei UI", 9, "underline"))
        self.update_page = None
        self.update_link.bind("<Button-1>", lambda _: self.update_page and webbrowser.open(self.update_page))
        self.assets_offer = Pill(status_bar, self.place_assets_card, "下载点位", compact=True,
                                 background=C.STATUS)

        body = self.body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.sidebar = ttk.Frame(body, width=round(290 * widgets.SCALE), padding=(8, 8, 8, 6))
        self.sidebar.pack_propagate(False)
        self.done_key_notice = tk.StringVar()
        self.overlay_key_notice = tk.StringVar()
        self.build_sidebar()
        self.canvas = tk.Canvas(body, background=C.CANVAS, highlightthickness=0)
        self.canvas.pack(side="right", fill="both", expand=True)
        self.build_assets_card()
        self.build_lan_card()
        self.build_overlay_card()
        self.sidebar_edge = tk.Frame(body, width=1, bg=C.BORDER)
        self.layout_sidebar()
        self.refresh_extras()

        c = self.canvas
        self.map_item = c.create_image(0, 0, anchor="nw")
        self.trail_items = []
        self.done_ring = c.create_oval(0, 0, 0, 0, width=3, state="hidden")
        self.ring = c.create_oval(0, 0, 0, 0, outline=C.ACCENT, width=2, state="hidden")
        self.player = c.create_image(0, 0, state="hidden")
        self.player_photos = {}
        self.scale_item = c.create_image(10, 0, anchor="sw", tags=("scale",))
        self.scale_key = None
        self.tooltip_box = rounded(c, 0, 0, 20, 20, 8, fill=C.FIELD, outline=C.BORDER, state="hidden")
        self.tooltip = c.create_text(0, 0, fill=C.TEXT, anchor="nw", state="hidden",
                                     font=("Microsoft YaHei UI", 10))
        self.menu = tk.Menu(c, tearoff=False, bg=C.FIELD, fg=C.TEXT, activebackground=C.SELECTED,
                            activeforeground=C.TEXT, relief="flat", borderwidth=1)
        self.menu.add_command(label="在此添加标记", command=self.add_here)
        c.bind("<Configure>", self.resize_canvas)
        c.bind("<MouseWheel>", self.wheel)
        c.bind("<ButtonPress-1>", self.press)
        c.bind("<ButtonRelease-1>", self.release)
        c.bind("<Double-Button-1>", self.double)
        c.bind("<B1-Motion>", self.drag)
        for key in ("Shift_L", "Shift_R"):
            c.bind(f"<KeyPress-{key}>", self.start_straight_segment)
            c.bind(f"<KeyRelease-{key}>", self.end_straight_segment)
        c.bind("<Button-3>", self.right_click)
        c.bind("<B3-Motion>", self.pan_drag)
        c.bind("<ButtonRelease-3>", lambda _: setattr(self, "pan_origin", None))
        c.bind("<Motion>", self.hover)
        c.bind("<Leave>", lambda _: self.hide_tooltip())
        root.bind("<Control-f>", self.focus_search)
        root.bind("<Control-z>", lambda event: None if isinstance(event.widget, (tk.Entry, ttk.Entry))
                  else self.undo_last())
        root.bind("<KeyPress-f>", self.follow_key)
        root.bind("<KeyPress-h>", self.hide_key)
        root.bind("<space>", self.done_space)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.callback_error
        root.bind("<Destroy>", self.cancel_timers, add="+")
        self.poll_timer = root.after(40, self.poll)
        if self.lan_settings().get("enabled"):
            self.start_lan(show_card=False)

    def build_sidebar(self):
        self.tab_bar = Segmented(self.sidebar, TABS, self.show_tab, "layers")
        self.tab_bar.pack(fill="x", pady=(0, 8))
        self.pages = ttk.Frame(self.sidebar)
        self.pages.pack(fill="both", expand=True)
        self.layers = ttk.Frame(self.pages)
        self.search_tab = ttk.Frame(self.pages)
        self.nearby_tab = ttk.Frame(self.pages)
        self.marker_tab = ttk.Frame(self.pages)
        self.tab_frames = {"layers": self.layers, "search": self.search_tab,
                           "nearby": self.nearby_tab, "markers": self.marker_tab}
        self.sweep_tab = ttk.Frame(self.pages)
        self.tab_frames["sweep"] = self.sweep_tab
        self.build_sweep_tab()
        self.current_tab = None

        self.hide_done = tk.BooleanVar(value=self.store.data["hide_done"])
        region_actions = ttk.Frame(self.layers)
        region_actions.pack(fill="x", pady=(0, 4))
        self.region_buttons = []
        for key, label in zip(REGION_LAYER_KEYS, REGION_LAYER_LABELS):
            button = Pill(region_actions, lambda key=key: self.toggle_region_layer(key), label, compact=True)
            button.pack(side="left", padx=(0, 4))
            self.region_buttons.append(button)
        self.sync_region_buttons()
        explore_actions = ttk.Frame(self.layers)
        explore_actions.pack(fill="x")
        self.explore_show = Pill(explore_actions, lambda: self.toggle_explore("show_explored"),
                                 "显示已扫区域", compact=True)
        self.explore_show.pack(side="left", padx=(0, 5))
        self.explore_pause = Pill(explore_actions, lambda: self.toggle_explore("explore_paused"),
                                  "暂停扫图", compact=True)
        self.explore_pause.pack(side="left")
        self.sync_explore_buttons()
        self.explore_info = ttk.Label(self.layers, style="Muted.TLabel", wraplength=250)
        self.explore_info.pack(anchor="w", pady=(4, 2))
        radius_row = ttk.Frame(self.layers)
        radius_row.pack(fill="x", pady=(0, 4))
        ttk.Label(radius_row, text="扫描半径", style="Muted.TLabel").pack(side="left")
        Pill(radius_row, lambda: self.change_scan_meters(-SCAN_METERS_STEP), "−",
             compact=True).pack(side="left", padx=(6, 0))
        self.scan_meters_label = ttk.Label(radius_row, width=6, anchor="center")
        self.scan_meters_label.pack(side="left")
        Pill(radius_row, lambda: self.change_scan_meters(SCAN_METERS_STEP), "+", compact=True).pack(side="left")
        self.scan_meters_label.configure(text=f"{self.store.data['scan_meters']} 米")
        self.explore_clear = Pill(self.layers, self.reset_explore, "清空本图扫图记录", compact=True)
        self.explore_clear.pack(anchor="w", pady=(0, 6))
        self.filters = DarkList(self.layers, self.click_filter, self.pin_image)

        self.query = tk.StringVar()
        self.search_box = SearchField(self.search_tab, self.query, "搜索点位名称或分类…")
        self.search_box.pack(fill="x", pady=(0, 8))
        self.search_entry = self.search_box.entry
        self.search_map_only = False
        self.search_allowed_ids = None
        self.search_map_filter = Pill(self.search_tab, self.toggle_search_map_filter,
                                      "地图上只显示搜索结果", compact=True)
        self.search_list = self.make_list(self.search_tab)
        self.query.trace_add("write", lambda *_: self.refresh_search())
        self.search_entry.bind("<Return>", lambda _: self.jump_first())
        self.nearby_label = ttk.Label(self.nearby_tab, style="Muted.TLabel")
        self.nearby_label.pack(anchor="w", pady=(0, 6))
        self.nearby_list = self.make_list(self.nearby_tab)
        self.add_marker_button = Pill(self.marker_tab, lambda: self.edit_marker(*self.center),
                                      "＋ 在视图中心添加标记", kind="primary")
        self.add_marker_button.pack(fill="x", pady=(0, 8))
        self.add_auto_done_button(self.marker_tab).pack(fill="x", pady=(0, 8))
        self.editor = ttk.Frame(self.marker_tab)
        self.marker_name = tk.StringVar()
        self.marker_field = SearchField(self.editor, self.marker_name, "标记名称")
        self.marker_field.icon.configure(text="✎")
        self.marker_field.pack(fill="x", pady=(0, 6))
        self.marker_entry = self.marker_field.entry
        self.marker_entry.bind("<Return>", lambda _: self.commit_marker())
        self.marker_entry.bind("<Escape>", lambda _: self.cancel_marker())
        editor_buttons = ttk.Frame(self.editor)
        editor_buttons.pack(fill="x")
        Pill(editor_buttons, self.commit_marker, "保存", kind="primary").pack(side="left")
        Pill(editor_buttons, self.cancel_marker, "取消").pack(side="left", padx=6)
        self.marker_list = self.make_list(self.marker_tab)
        ttk.Label(self.marker_tab, text="提示：在地图空白处右键也能添加", style="Muted.TLabel",
                  padding=(2, 6, 0, 0)).pack(anchor="w", side="bottom")

        card = tk.Frame(self.sidebar, bg=C.FIELD, highlightthickness=1, highlightbackground=C.BORDER)
        card.pack(fill="x", pady=(8, 0))
        head = tk.Frame(card, bg=C.FIELD)
        head.pack(fill="x", padx=10, pady=(9, 4))
        self.detail_icon = tk.Label(head, bg=C.FIELD)
        self.detail_title = tk.Label(head, text="未选中点位", bg=C.FIELD, fg=C.TEXT, anchor="w", justify="left",
                                     font=("Microsoft YaHei UI", 10, "bold"), wraplength=210)
        self.detail_title.pack(side="left", fill="x", expand=True)
        self.detail = tk.StringVar(value="点击地图上的点位查看详情；双击或右键可直接标记完成")
        self.detail_text = tk.Label(card, textvariable=self.detail, bg=C.FIELD, fg=C.MUTED, anchor="w",
                                    justify="left", font=("Microsoft YaHei UI", 9), wraplength=250)
        self.detail_text.pack(fill="x", padx=10, pady=(0, 6))
        self.detail_actions = tk.Frame(card, bg=C.FIELD)
        self.detail_actions.pack(fill="x", padx=8, pady=(0, 8))
        self.done_button = Pill(self.detail_actions, self.toggle_selected, "标记完成", kind="primary",
                                background=C.FIELD)
        self.center_button = Pill(self.detail_actions, lambda: self.jump(self.selected), "居中",
                                  background=C.FIELD)
        self.rename_button = Pill(self.detail_actions, self.rename_marker, "重命名", background=C.FIELD)
        self.delete_button = Pill(self.detail_actions, self.delete_marker, "删除", kind="danger",
                                  background=C.FIELD)
        self.undo_button = Pill(self.detail_actions, self.undo_last, "↶ 撤销", compact=True,
                                background=C.FIELD)
        self.show_tab("layers")

    def show_tab(self, key):
        if key == self.current_tab:
            return
        for frame in self.tab_frames.values():
            frame.pack_forget()
        self.tab_frames[key].pack(fill="both", expand=True)
        self.current_tab = key
        self.tab_bar.set(key)
        if key == "sweep":
            self.refresh_sweep_ui()

    def build_sweep_tab(self):
        tab = self.sweep_tab
        actions = ttk.Frame(tab)
        actions.pack(fill="x")
        self.sweep_record = Pill(actions, self.toggle_sweep, "记录", compact=True)
        self.sweep_record.pack(side="left")
        self.sweep_show = Pill(actions, self.toggle_sweep_visibility, "显示覆盖", compact=True)
        self.sweep_show.pack(side="left", padx=4)
        Pill(actions, self.confirm_clear_sweep, "清空今日", compact=True).pack(side="left")
        self.sweep_radii = {}
        for key, title in (("foot_radius", "步行半径"), ("mount_radius", "骑乘半径")):
            row = ttk.Frame(tab)
            row.pack(fill="x", pady=(2, 0))
            ttk.Label(row, text=title).pack(side="left")
            Pill(row, lambda k=key: self.change_sweep_radius(k, -5), "−", compact=True).pack(side="left", padx=(4, 0))
            label = self.sweep_radii[key] = ttk.Label(row, width=7, anchor="center")
            label.pack(side="left")
            Pill(row, lambda k=key: self.change_sweep_radius(k, 5), "+", compact=True).pack(side="left")
        self.sweep_info = ttk.Label(tab, style="Muted.TLabel", wraplength=250)
        self.sweep_info.pack(anchor="w", pady=4)
        catches = ttk.Frame(tab)
        catches.pack(fill="x", pady=(0, 4))
        Pill(catches, self.open_catch_viewer, "结算截图", compact=True).pack(side="left")
        Pill(catches, self.undo_catch, "撤销", compact=True).pack(side="left", padx=4)
        manual = ttk.Frame(tab)
        manual.pack(fill="x", pady=(0, 4))
        for label, prefix, shiny in (("＋异色", "异色", False), ("＋星彩", "星彩", False), ("＋闪光", "", True)):
            Pill(manual, lambda p=prefix, f=shiny: self.manual_catch(p, f), label,
                 compact=True).pack(side="left", padx=(0, 4))
        self.sweep_list = self.make_list(tab)

    def sync_sweep_worker(self):
        flag = getattr(self.worker, "sweep_active", None)
        if flag is not None:
            (flag.set if self.sweep.enabled else flag.clear)()

    def sweep_stats(self, region):
        index = self.pois.get(region)
        key = self.sweep.version, index
        cached = self.sweep_stats_cache.get(region)
        if cached is None or cached[0] != key:
            cached = key, self.sweep.stats(region, index.points if index else ())
            self.sweep_stats_cache[region] = cached
        return cached[1]

    def sweep_view(self, region):
        if not self.sweep.visible or not (self.sweep.enabled or self.sweep.strokes.get(region)):
            return None, None, ()
        return ((self.sweep.version, self.pois.get(region)), self.sweep.mask(region),
                self.sweep_stats(region)["uncovered"])

    def map_catches(self, region):
        return [entry for entry in self.sweep.today_catches() if entry["region"] == region]

    def visible_catches(self, region):
        if region == self.region and self.search_allowed_ids is not None:
            return ()
        return self.map_catches(region)

    def refresh_sweep_ui(self):
        stats = self.sweep_stats(self.region)
        self.sweep_record.update_label("记录中" if self.sweep.enabled else "记录", self.sweep.enabled)
        self.sweep_show.update_label("显示覆盖", self.sweep.visible)
        if hasattr(self, "overlay_sweep_button"):
            self.overlay_sweep_button.update_label("显示刷奇波覆盖", self.sweep.visible)
        for key, label in self.sweep_radii.items():
            label.configure(text=f"{getattr(self.sweep, key):g} 米")
        covered = sum(stats[key][0] for key in ("kibo", "boss"))
        total = sum(stats[key][1] for key in ("kibo", "boss"))
        summary = self.sweep.catch_summary()
        percentage = f"{covered / total:.0%}" if total else "—"
        self.sweep_info.configure(text=f"点位覆盖 {percentage} · {covered}/{total} · 04:00 重置（北京时间）\n"
                                      f"今日特殊奇波 {summary['total']} · 异色 {summary['variant']} · "
                                      f"星彩 {summary['star']} · 闪光 {summary['shiny']}")
        origin = (self.fix.x, self.fix.y) if self.fix else self.center
        distance = lambda p: math.hypot(p.x - origin[0], p.y - origin[1])
        points = sorted(stats["uncovered"], key=distance)
        self.set_list(self.sweep_list, points, [p.name for p in points],
                      [f"{distance(p) * METERS_PER_PIXEL[self.region]:.0f} 米" for p in points])

    def sweep_changed(self):
        self.store.data["sweep"] = self.sweep.to_data()
        self.sweep_lan_key = None
        self.schedule_save()
        self.dirty_layers = True
        self.overlay_revision += 1
        self.request_draw()
        self.sweep_list_next = 0

    def toggle_sweep(self):
        self.sweep.set_enabled(not self.sweep.enabled)
        if self.sweep.enabled:
            self.resume_optional("刷奇波识别")
        self.sync_sweep_worker()
        self.sweep_changed()
        self.refresh_sweep_ui()

    def toggle_sweep_visibility(self):
        self.sweep.set_visible(not self.sweep.visible)
        self.sweep_changed()
        self.refresh_sweep_ui()

    def change_sweep_radius(self, key, delta):
        current = getattr(self.sweep, key)
        setattr(self.sweep, key, clamp_sweep_radius(current + delta, current))
        self.sweep_changed()
        self.refresh_sweep_ui()

    def confirm_clear_sweep(self):
        if messagebox.askyesno("刷奇波", "清空今天的刷奇波覆盖？", parent=self.root):
            self.clear_sweep()

    def clear_sweep(self):
        if self.sweep.clear():
            self.sweep_changed()
            self.refresh_sweep_ui()

    def manual_catch(self, prefix, shiny):
        x, y = (self.fix.x, self.fix.y) if self.fix else self.center
        self.sweep.add_catch(self.region, x, y, prefix=prefix, shiny=shiny, source="manual")
        self.sweep_changed()
        self.refresh_catch_viewer()

    def undo_catch(self):
        entry = self.sweep.undo_catch()
        if entry:
            delete_catch_image(entry["image"], self.catch_root)
            self.sweep_changed()
            self.refresh_catch_viewer()

    def record_catch(self, generation, fix, catch_id, action, result, frame):
        if generation != self.generation or not self.sweep.enabled:
            return
        if action == "new":
            entry = self.sweep.add_catch(fix.region, fix.x, fix.y, result.name, result.prefix,
                                         result.shiny, catch_id=catch_id)
        else:
            entry = next((entry for entry in self.sweep.today_catches() if entry["id"] == catch_id), None)
            if entry is None:
                return
        try:
            image = save_catch_image(frame, entry["day"], catch_id, fix.region, result.name,
                                     self.catch_root, entry["image"])
        except OSError:
            logging.exception("抓捕截图保存失败")
            image = ""
        self.sweep.update_catch(catch_id, name=result.name, prefix=result.prefix,
                                shiny=result.shiny, image=image)
        self.sweep_changed()
        self.refresh_catch_viewer()

    def open_catch_viewer(self):
        if self.catch_viewer is not None:
            return
        card = self.catch_viewer = ttk.Frame(self.canvas, padding=10, relief="ridge")
        controls = ttk.Frame(card)
        controls.pack(fill="x")
        ttk.Label(controls, text="特殊奇波结算截图", style="Title.TLabel").pack(side="left")
        Pill(controls, self.close_catch_viewer, "关闭", compact=True).pack(side="right")
        Pill(controls, self.jump_to_catch, "跳到位置", compact=True).pack(side="right", padx=4)
        self.catch_choice = ttk.Combobox(card, state="readonly")
        self.catch_choice.pack(fill="x", pady=5)
        self.catch_choice.bind("<<ComboboxSelected>>", lambda _: self.show_catch_image())
        self.catch_preview_size = None
        card.bind("<Configure>", self.resize_catch_viewer)
        self.catch_preview = ttk.Label(card, anchor="center")
        self.catch_preview.pack(fill="both", expand=True)
        card.place(relx=.5, rely=.5, relwidth=.92, relheight=.90, anchor="center")
        self.refresh_catch_viewer()

    def resize_catch_viewer(self, event):
        size = event.width, event.height
        if size != self.catch_preview_size:
            self.catch_preview_size = size
            self.show_catch_image()

    def close_catch_viewer(self):
        self.catch_viewer.destroy()
        self.catch_viewer = self.catch_photo = None

    def refresh_catch_viewer(self):
        if self.catch_viewer is None:
            return
        index = self.catch_choice.current()
        selected = self.gallery_catches[index]["id"] if index >= 0 else None
        self.gallery_catches = sorted(self.sweep.catches,
                                      key=lambda c: (c["day"], c["time"] < "04:00", c["time"]),
                                      reverse=True)
        self.catch_choice.configure(values=[f"{c['day']} {c['time']}  "
                                            f"{c['name'] or c['prefix'] or '闪光'} · {REGIONS[c['region']]}"
                                            for c in self.gallery_catches])
        if self.gallery_catches:
            self.catch_choice.current(next((i for i, c in enumerate(self.gallery_catches)
                                            if c["id"] == selected), 0))
        else:
            self.catch_choice.set("")
        self.show_catch_image()

    def show_catch_image(self):
        index = self.catch_choice.current()
        self.catch_photo = None
        if index < 0:
            self.catch_preview.configure(image="", text="暂无抓捕记录")
            return
        path = catch_image_path(self.gallery_catches[index]["image"], self.catch_root)
        frame = imread_any(path) if path and path.is_file() else None
        if frame is None:
            self.catch_preview.configure(image="", text="无本地截图")
            return
        image = Image.fromarray(frame[:, :, ::-1])
        width, height = self.catch_preview_size or (self.canvas.winfo_width(), self.canvas.winfo_height())
        image.thumbnail((max(1, width - 25), max(1, height - 85)), Image.Resampling.LANCZOS)
        self.catch_photo = ImageTk.PhotoImage(image, master=self.root)
        self.catch_preview.configure(image=self.catch_photo, text="")

    def jump_to_catch(self):
        index = self.catch_choice.current()
        if index < 0:
            return
        entry = self.gallery_catches[index]
        self.close_catch_viewer()
        if entry["region"] != self.region:
            self.choose(entry["region"])
        self.jump(Point(entry["id"], entry["name"] or entry["prefix"] or "闪光", CATCH_CATEGORY,
                        entry["x"], entry["y"]))

    def pin_image(self, category, done=False):
        key = category, done
        if key not in self.pin_images:
            image = pin(*key)
            if widgets.SCALE > 1.05:  # 高分屏下图标同比放大
                size = round(image.width * widgets.SCALE)
                image = image.resize((size, size), resample=3)  # 3 = LANCZOS
            self.pin_images[key] = ImageTk.PhotoImage(image, master=self.root)
        return self.pin_images[key]

    def make_list(self, parent):
        listing = DarkList(parent, lambda i: self.jump(listing.points[i]), self.pin_image)
        return listing

    def set_list(self, listing, points, labels, suffixes=None):
        selected = next((i for i, point in enumerate(points) if point == self.selected), None)
        listing.points = points
        suffixes = suffixes if suffixes is not None else ("",)*len(points)
        done = self.done
        listing.set_rows((Row(label, point.category, suffix, done=point.id in done)
                          for point, label, suffix in zip(points, labels, suffixes)), selected)

    def layout_sidebar(self):
        collapsed = self.store.data["collapsed"]
        self.sidebar_button.update_label("▶ 侧栏" if collapsed else "◀ 侧栏")
        if collapsed:
            self.sidebar.pack_forget()
            self.sidebar_edge.pack_forget()
        else:
            self.sidebar.pack(side="left", fill="y", before=self.canvas)
            self.sidebar_edge.pack(side="left", fill="y", before=self.canvas)

    def toggle_sidebar(self):
        self.store.data["collapsed"] = not self.store.data["collapsed"]
        self.layout_sidebar()
        self.schedule_save()

    def rebuild_filters(self):
        index = self.pois.get(self.region)
        points = (index.points if index else ()) + tuple(self.extra_points())
        totals = Counter(p.category for p in points)
        done = self.done
        completed = Counter(p.category for p in points if p.id in done)
        filters = self.store.data["filters"]
        categories = totals.keys() | {"自定义标记"}
        self.filter_actions = [()]
        rows = [Row("隐藏已完成 (H)", toggle=self.hide_done.get())]
        for header, group in layer_groups(categories, totals, completed, lambda c: enabled(c, filters)):
            rows.append(header)
            self.filter_actions.append(tuple(row.category for row in group))
            for row in group:
                rows.append(row)
                self.filter_actions.append((row.category,))
        self.filters.set_rows(rows, self.filters.selected)

    def click_filter(self, index):
        categories = self.filter_actions[index]
        if not categories:
            self.hide_done.set(not self.hide_done.get())
            self.change_hide()
            return
        value = not self.filters.rows[index].toggle
        self.store.data["filters"].update(dict.fromkeys(categories, value))
        self.layers_changed()

    def change_hide(self):
        self.store.data["hide_done"] = self.hide_done.get()
        if self.hide_done.get() and self.selected and self.selected.id in self.done:
            self.select_point(None)
        self.layers_changed()

    def sync_explore_buttons(self):
        self.explore_show.update_label("显示已扫区域", self.store.data["show_explored"])
        paused = self.store.data["explore_paused"]
        self.explore_pause.update_label("继续扫图" if paused else "暂停扫图", paused)

    def region_layers(self):
        return tuple(self.store.data.get(key, True) for key in REGION_LAYER_KEYS)

    def sync_region_buttons(self):
        for button, label, enabled in zip(self.region_buttons, REGION_LAYER_LABELS, self.region_layers()):
            button.update_label(label, enabled)

    def toggle_region_layer(self, key):
        self.store.data[key] = not self.store.data[key]
        self.sync_region_buttons()
        self.schedule_save()
        self.request_draw()

    def toggle_explore(self, key):
        self.store.data[key] = not self.store.data[key]
        if key == "explore_paused":
            self.explore_previous = None
        self.sync_explore_buttons()
        self.schedule_save()
        self.request_draw()

    def visible_coverage(self, region):
        if self.store.data["show_explored"]:
            version, cells = self.explore_published.get(region, (None, None))
            if cells is not None:
                return version, cells
        return None, None

    def record_explore(self, fix, state):
        if (self.store.data["explore_paused"] or state != "已定位" or not fix
                or fix.region != self.region or self.choice not in ("auto", fix.region)):
            self.explore_previous = None
            return
        now = perf_counter()
        point = fix.x, fix.y
        radius = scan_radius(fix.region, self.store.data["scan_meters"])
        grid = self.store.explore_grid(fix.region)
        previous = self.explore_previous
        if previous and previous[0] == fix.region and now - previous[2] <= 2:
            grid.mark_segment(previous[1], point, radius)
        else:
            grid.mark(*point, radius)
        self.explore_previous = fix.region, point, now

    def publish_explore(self, region):
        grid = self.store.explore_grid(region)
        version, previous = self.explore_published.get(region, (None, None))
        if grid.version == version:
            return
        cells = grid.cells.copy() if grid.cells.any() else None
        self.explore_published[region] = grid.version, cells
        if (region == self.region and self.store.data["show_explored"]
                and (cells is not None or previous is not None)):
            self.request_draw()

    def refresh_explore(self, now):
        if self.explore_confirm and now > self.explore_confirm[1]:
            self.cancel_explore_reset()
        if now < self.explore_next_publish:
            return
        self.explore_next_publish = now + 1
        self.store.explore_grid(self.region)
        for region in self.store.explored:
            self.publish_explore(region)
        self.refresh_explore_info()
        self.save_explore(now)

    def refresh_explore_info(self):
        region = self.region
        grid = self.store.explore_grid(region)
        index = self.pois.get(region)
        radius_m = self.store.data["scan_meters"]
        key = region, grid.version, index, radius_m
        if self.explore_info_key == key:
            return
        self.explore_info_key = key
        fraction = None
        if index is not None:
            if region not in self.explore_playable:
                self.explore_playable[region] = playable_mask(index.points, scan_radius(region))
            fraction = grid.fraction(self.explore_playable[region])
        percent = "—" if fraction is None else f"{fraction:.0%}"
        self.explore_info.configure(text=f"已扫 {percent}（{REGIONS[region]}）")

    def change_scan_meters(self, delta):
        meters = min(MAX_SCAN_METERS, max(MIN_SCAN_METERS, self.store.data["scan_meters"] + delta))
        if meters == self.store.data["scan_meters"]:
            return
        self.store.data["scan_meters"] = meters
        self.scan_meters_label.configure(text=f"{meters} 米")
        self.explore_previous = None  # 新半径从下一次定位开始，不补画旧线段
        self.schedule_save()
        self.refresh_explore_info()

    def cancel_explore_reset(self):
        self.explore_confirm = None
        self.explore_clear.update_label("清空本图扫图记录")

    def reset_explore(self):
        now = perf_counter()
        if not self.explore_confirm or self.explore_confirm[0] != self.region or now > self.explore_confirm[1]:
            self.explore_confirm = self.region, now + 5
            self.explore_clear.update_label("再点一次确认")
            return
        self.cancel_explore_reset()
        self.explore_previous = None
        grid = self.store.explore_grid(self.region)
        grid.reset()
        self.publish_explore(self.region)
        self.refresh_explore_info()
        self.save_explore(now, self.region)

    def save_explore(self, now, force_region=None):
        for region, grid in self.store.explored.items():
            if grid.save_due is None or (force_region not in ("all", region) and now < grid.save_due):
                continue
            try:
                grid.save()
            except OSError:
                grid.save_due = now + SAVE_DELAY
                logging.exception("保存扫图记录失败：%s", region)
                self.status.set("保存扫图记录失败")

    def layers_changed(self):
        self.overlay_revision += 1
        self.lan_dirty = True
        self.schedule_save()
        self.rebuild_filters()
        self.dirty_layers = True
        self.refresh_nearby()
        self.request_draw()

    def export_progress(self):
        """导出完成记录和自定义标记（用户点按钮才弹出保存对话框）。"""
        from tkinter import filedialog
        from .store import beijing_now
        name = f"APbetterMap进度-{beijing_now()[:10]}.json"
        path = filedialog.asksaveasfilename(parent=self.root, title="导出进度", initialfile=name,
                                            defaultextension=".json", filetypes=[("进度文件", "*.json")])
        if not path:
            return
        try:
            done, markers = self.store.export_to(path)
            self.status.set(f"已导出进度：{done} 个完成记录、{markers} 个自定义标记")
        except OSError:
            logging.exception("导出进度失败")
            self.status.set("导出进度失败，请换个位置再试")

    def import_progress(self):
        """导入并合并进度：只会新增，不会删掉现有记录；导入前自动另存一份当前存档。"""
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.root, title="导入进度",
                                          filetypes=[("进度文件", "*.json")])
        if not path:
            return
        try:
            done, markers = self.store.import_from(path)
        except (OSError, ValueError) as error:
            logging.warning("导入进度失败：%s", error)
            self.status.set("导入失败：不是有效的进度文件")
            return
        self.refresh_import()
        if self.store.import_routes_full:
            self.show_route_limit()
        else:
            self.status.set(f"已导入进度：新增 {done} 个完成记录、{markers} 个自定义标记")

    def refresh_import(self):
        self.sweep = SweepTracker.from_data(self.store.data["sweep"])
        self.sweep_stats_cache.clear()
        self.sync_sweep_worker()
        self.sync_auto_done()
        self.sweep_changed()
        self.refresh_catch_viewer()
        self.drawings_dirty = True
        self.refresh_extras()
        self.layers_changed()
        for region in self.store.explored:
            self.publish_explore(region)
        self.refresh_explore_info()
        self.select_point(None)

    def report_migration(self, message):
        if self.migration_notice_timer is not None:
            self.root.after_cancel(self.migration_notice_timer)
        self.migration_notice.set(message)
        self.migration_notice_timer = self.root.after(6000, self.clear_migration_notice)

    def clear_migration_notice(self):
        self.migration_notice_timer = None
        self.migration_notice.set("")

    def search_migration(self, manual=False):
        if not manual and not migrate.should_discover(self.store, self.settings):
            return
        self.migration_manual = self.migration_manual or manual
        if self.migration_search is not None:
            return
        self.close_migration_card()
        future = self.migration_search = Future()

        def search():
            try:
                future.set_result(migrate.find_previous(self.store.path.parent.parent))
            except Exception as error:
                future.set_exception(error)

        Thread(target=search, daemon=True, name="查找旧版本进度").start()

    def poll_migration(self):
        future = self.migration_search
        if future is None or not future.done():
            return
        self.migration_search = None
        manual, self.migration_manual = self.migration_manual, False
        try:
            candidate = future.result()
        except Exception:
            logging.exception("查找旧版本进度失败")
            if manual:
                self.report_migration("查找旧版本进度失败")
            return
        if candidate and (manual or migrate.should_discover(self.store, self.settings)):
            self.show_migration_card(candidate, manual)
        elif manual:
            self.report_migration("没有找到旧版本的进度")

    def show_migration_card(self, candidate, manual):
        self.close_migration_card()
        card = self.migration_card = tk.Frame(self.canvas, bg=C.PANEL, highlightthickness=1,
                                              highlightbackground=C.BORDER, padx=18, pady=14)
        self.migration_card_manual = manual
        tk.Label(card, text="发现旧版本的进度", bg=C.PANEL, fg=C.TEXT,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        details = (f"{candidate.folder}\n{candidate.done} 个完成记录 · {candidate.markers} 个自定义标记"
                   f" · {candidate.routes} 条路线 · 扫图 {candidate.explored} 张地图 · {candidate.catches} 条抓捕")
        tk.Label(card, text=details, bg=C.PANEL, fg=C.MUTED, justify="left",
                 font=("Microsoft YaHei UI", 10), wraplength=360).pack(anchor="w", pady=(6, 0))
        actions = tk.Frame(card, bg=C.PANEL)
        actions.pack(anchor="w", pady=(8, 0))
        Pill(actions, lambda: self.import_previous(candidate), "导入", kind="primary",
             background=C.PANEL).pack(side="left")
        Pill(actions, self.dismiss_migration, "不用了", background=C.PANEL).pack(side="left", padx=6)
        card.place(relx=.5, y=12, anchor="n")
        card.lift()

    def close_migration_card(self):
        if self.migration_card is not None:
            self.migration_card.destroy()
            self.migration_card = None

    def dismiss_migration(self):
        try:
            migrate.finish(self.settings)
        except OSError:
            logging.exception("保存旧版本进度导入选择失败")
            self.report_migration("保存导入选择失败，请重试")
        else:
            self.close_migration_card()

    def import_previous(self, candidate):
        adopt = not self.store.has_progress()
        keys = {key: self.overlay.settings[key] for key in ("hotkey", "done_hotkey")}
        geometry = self.settings["geometry"]
        try:
            payload, old_settings = migrate.load_previous(candidate)
            done, markers = self.store.import_data(payload, adopt_settings=adopt)
        except (OSError, ValueError):
            logging.exception("导入旧版本进度失败")
            self.report_migration("导入旧版本进度失败")
            return
        self.close_migration_card()
        try:
            migrate.finish(self.settings, old_settings if adopt else None)
        except OSError:
            logging.exception("保存旧版本设置失败")
            message = "已导入旧版本进度，但保存导入设置失败"
        else:
            message = f"已导入旧版本进度：新增 {done} 个完成记录、{markers} 个自定义标记"
        if adopt:
            self.apply_migrated_settings(keys, geometry)
        self.refresh_import()
        if self.store.import_routes_full:
            self.show_route_limit()
            message += " · " + ROUTE_LIMIT_NOTICE
        self.report_migration(message)

    def apply_migrated_settings(self, keys, geometry):
        data = self.store.data
        self.hide_done.set(data["hide_done"])
        self.sync_explore_buttons()
        self.sync_region_buttons()
        self.scan_meters_label.configure(text=f"{data['scan_meters']} 米")
        self.layout_sidebar()
        if C.name != data["theme"]:
            self.toggle_theme()
        self.root.wm_attributes("-topmost", data["main_topmost"])
        self.topmost_button.update_label("📌", data["main_topmost"])
        target = self.settings["geometry"]
        if target != geometry and geometry_on_screen(target):
            try:
                self.root.geometry(target)
            except tk.TclError:
                logging.warning("旧版本窗口尺寸无效：%s", target)
        choice = self.settings["region"]
        if choice not in REGIONS:
            choice = "auto"
        region = self.settings["last_region"] if choice == "auto" else choice
        if region not in REGIONS:
            region = self.region if self.region in REGIONS else next(iter(REGIONS))
        self.set_region(region, remember_zoom=False)
        self.region_picker.set(choice)
        self.choose(choice)
        self.zoom = data["zooms"]["main"].get(region, min(5, max(.08, self.settings["zoom"])))
        self.overlay.settings["zoom"] = data["zooms"]["overlay"].get(region, self.overlay.settings["zoom"])
        self.cancel_hotkey_capture()
        changed = {key: self.overlay.settings[key] for key in keys
                   if self.overlay.settings[key] != keys[key]}
        for key in changed:
            buttons, _, binding = self.hotkey_control(key)
            binding.stop()
            for button in buttons:
                button.update_label(changed[key])
        for key, combo in changed.items():
            self.apply_hotkey_combo(key, combo)
        self.explore_previous = None
        self.overlay_changed()

    def schedule_save(self):
        if self.save_pending is None:
            self.save_pending = self.root.after(1200, self.flush_store)

    def flush_store(self):
        self.save_pending = None
        try:
            self.store.save()
        except OSError:
            logging.exception("保存用户数据失败")
            self.status.set("保存用户数据失败")

    @property
    def done(self):
        return self.store.done(self.region)

    def extra_points(self, region=None):
        return [Point(entry["id"], entry["name"], "自定义标记", entry["x"], entry["y"])
                for entry in self.store.data["markers"].get(region or self.region, ())]

    def refresh_extras(self, refresh_search=True):
        self.overlay_revision += 1
        self.lan_dirty = True
        extras = self.extra_points()
        markers = [p for p in extras if p.category == "自定义标记"]
        self.set_list(self.marker_list, markers, (p.name for p in markers))
        if refresh_search:
            self.rebuild_filters()
            self.refresh_search()

    def refresh_search(self):
        query = self.query.get().strip()
        index = self.pois.get(self.region)
        if query:
            extra = (p for p in self.extra_points() if query.casefold() in p.name.casefold()
                     or query.casefold() in p.category.casefold())
            results = list(extra)
            if index:
                results.extend(index.search(query))
        else:
            results = []
        self.set_list(self.search_list, results, (p.name for p in results), (p.category for p in results))
        if query:
            self.search_map_filter.pack(anchor="w", pady=(0, 6), after=self.search_box)
        else:
            self.search_map_filter.pack_forget()
            self.search_map_only = False
        self.search_map_filter.update_label("地图上只显示搜索结果", self.search_map_only)
        self.search_feedback.set(f"已筛选：{query} · {len(results)} 个" if self.search_map_only else "")
        allowed = {p.id for p in results} if self.search_map_only else None
        if allowed != self.search_allowed_ids:
            self.search_allowed_ids = allowed
            self.dirty_layers = True
            self.overlay_revision += 1
            self.request_draw()

    def toggle_search_map_filter(self):
        self.search_map_only = not self.search_map_only
        self.refresh_search()

    def refresh_nearby(self):
        if self.current_tab != "nearby":
            return
        now = perf_counter()
        if now-self.last_nearby < .5 or not self.nearby_tab.winfo_viewable():
            return
        self.last_nearby = now
        index = self.pois.get(self.region)
        located = self.fix is not None
        origin = (self.fix.x, self.fix.y) if located else self.center
        filters, done = self.store.data["filters"], self.done
        inputs = self.region, index, located, filters, done
        previous = getattr(self, "nearby_view", None)
        if previous and inputs == previous[0] and math.dist(origin, previous[1]) <= 8:
            return
        self.nearby_view = (self.region, index, located, filters.copy(), done), origin
        self.nearby_label.configure(text="离你最近的未完成点位" if located else "未定位 · 以视图中心计算")
        hits = index.nearby(*origin, filters, done) if index else []
        self.set_list(self.nearby_list, [p for p, _, _ in hits],
                      (p.name for p, _, _ in hits),
                      (f"{distance * METERS_PER_PIXEL[self.region]:.0f} 米 · {angle}"
                       if self.region in METERS_PER_PIXEL else f"{distance:.0f} 像素 · {angle}"
                       for _, distance, angle in hits))

    def ensure_sidebar(self):
        if self.store.data["collapsed"]:
            self.toggle_sidebar()

    def focus_search(self, _):
        self.ensure_sidebar()
        self.show_tab("search")
        self.search_entry.focus_set()
        return "break"

    def jump_first(self):
        if self.search_list.points:
            self.jump(self.search_list.points[0])

    def jump(self, point):
        self.center = self.clamped(point.x, point.y)
        self.follow = False
        self.update_follow()
        if self.fix is None:
            self.preview_zoom = max(.4, self.view_zoom())
        else:
            self.zoom = max(.4, self.zoom)
        self.select_point(point)

    def select_point(self, point):
        self.selected = point
        self.detail_icon.pack_forget()
        for button in (self.done_button, self.center_button, self.rename_button, self.delete_button):
            button.pack_forget()
        if point is None:
            self.detail_title.configure(text="未选中点位")
            self.detail.set("点击地图上的点位查看详情；双击或右键可直接标记完成")
        else:
            is_done = point.id in self.done
            self.detail_icon.configure(image=self.pin_image(point.category, is_done))
            self.detail_icon.pack(side="left", anchor="n", padx=(0, 8), before=self.detail_title)
            self.detail_title.configure(text=point.name)
            lines = [point.category + ("  ·  已完成" if is_done else "")]
            if self.fix is not None and self.fix.region == self.region:
                meters = METERS_PER_PIXEL.get(self.region)
                distance = math.hypot(point.x-self.fix.x, point.y-self.fix.y)
                lines.append(f"距离 {distance*meters:.0f} 米" if meters else f"距离 {distance:.0f}")
            lines.append(f"坐标 {point.x:.0f}, {point.y:.0f}")
            if point.category not in ("自定义标记", CATCH_CATEGORY):
                lines.append("空格：取消完成" if is_done else "空格：标记完成")
            self.detail.set("\n".join(lines))
            if point.category == "自定义标记":
                self.rename_button.pack(side="left")
                self.delete_button.pack(side="left", padx=6)
            elif point.category != CATCH_CATEGORY:
                self.done_button.kind = "normal" if is_done else "primary"
                self.done_button.update_label("取消完成" if is_done else "✓ 标记完成")
                self.done_button.pack(side="left")
            self.center_button.pack(side="left", padx=6 if point.category != "自定义标记" else 0)
        for listing in (self.search_list, self.nearby_list, self.marker_list):
            selected = next((i for i, candidate in enumerate(listing.points) if candidate == point), None)
            listing.set_rows((Row(row.label, row.category, row.suffix, done=candidate.id in self.done)
                              for row, candidate in zip(listing.rows, listing.points)), selected)
        self.dirty_layers = True
        self.request_draw()

    def toggle_selected(self):
        point = self.selected
        if point and point.category not in ("自定义标记", CATCH_CATEGORY):
            self.toggle_completion(point)

    def toggle_completion(self, point):
        is_done = point.id not in self.done
        self.store.set_done(self.region, point.id, is_done)
        if not is_done:
            self.remember_auto_undo(self.region, point.id)
        self.undo_stack.append((self.region, point.id, not is_done))
        self.schedule_save()
        self.refresh_completion(is_done and self.selected == point)

    def done_space(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, Pill, DarkList)):
            return None
        if self.selected and self.selected.category not in ("自定义标记", CATCH_CATEGORY):
            self.toggle_selected()
            return "break"
        return None

    def mark_nearby_done(self, now):
        if self.fix is None or self.fix.region != self.region:
            self.show_done_feedback("还没定位到角色", now)
            return
        candidate = nearest_done_candidate(self.pois.get(self.region), self.fix, self.region,
                                           self.store.data["filters"], self.done)
        if candidate:
            point, distance = candidate
            self.toggle_completion(point)
            self.last_hotkey_mark = now, self.undo_stack[-1], point
            self.show_done_feedback(f"✓ 已完成：{point.name}（{distance:.0f} 米）", now, point)
            return
        if self.undo_hotkey_mark(now):
            return
        self.show_done_feedback(f"附近 {DONE_RADIUS_METERS} 米内没有未完成的点", now)

    def mark_auto_done(self, generation, fix, hint, sampled):
        now = perf_counter()
        if (not self.store.data["auto_done"] or generation != self.generation
                or now - sampled > FIX_MAX_AGE):
            return
        excluded = self.done | self.auto_undone.get(self.region, set())
        candidate = nearest_auto_candidate(self.pois.get(self.region), fix, self.region,
                                           self.store.data["filters"], excluded, hint)
        if candidate is None:
            logging.debug("自动标记：附近没有匹配的未完成点（%s）", hint)
            return
        point, distance = candidate
        self.toggle_completion(point)
        self.auto_marked.add((self.region, point.id))
        self.last_hotkey_mark = now, self.undo_stack[-1], point
        self.show_done_feedback(f"✓ 自动标记：{point.name}（{distance:.0f} 米）", now, point)

    def remember_auto_undo(self, region, point_id):
        if (region, point_id) in getattr(self, "auto_marked", ()):
            self.auto_undone.setdefault(region, set()).add(point_id)

    def undo_hotkey_mark(self, now):
        if self.last_hotkey_mark is None:
            return False
        marked_at, entry, point = self.last_hotkey_mark
        if now - marked_at > DONE_UNDO_SECONDS or entry[0] != self.region or point.id not in self.done:
            return False
        for index in range(len(self.undo_stack) - 1, -1, -1):
            change = self.undo_stack[index]
            if change is entry:
                del self.undo_stack[index]
                self.last_hotkey_mark = None
                self.store.set_done(self.region, point.id, False)
                self.remember_auto_undo(self.region, point.id)
                self.schedule_save()
                self.refresh_completion(False)
                self.show_done_feedback(f"已取消完成：{point.name}", now, point)
                return True
            if change[:2] == entry[:2]:
                break
        return False

    def show_done_feedback(self, message, now, point=None):
        if self.done_feedback_timer is not None:
            self.root.after_cancel(self.done_feedback_timer)
        self.done_feedback.set(message)
        self.overlay.show_toast(message, now + DONE_FEEDBACK_MS / 1000)
        self.done_flash = (self.region, point) if point else None
        self.request_draw()
        self.done_feedback_timer = self.root.after(DONE_FEEDBACK_MS, self.clear_done_feedback)

    def clear_done_feedback(self):
        self.done_feedback_timer = None
        self.done_feedback.set("")
        self.done_flash = None
        self.request_draw()

    def undo_last(self):
        """撤销最近一次“标记完成 / 取消完成”（电脑或手机上的操作都算）；画线模式下撤销画线。"""
        if self.draw_mode:
            return self.undo_drawing()
        if not self.undo_stack:
            self.status.set("没有可以撤销的操作")
            return "break"
        region, point_id, was_done = self.undo_stack[-1]
        previous = point_id in self.store.done(region)
        self.store.set_done(region, point_id, was_done)
        try:
            self.store.save()
        except OSError as error:
            self.store.set_done(region, point_id, previous)
            self.tracking_notice(f"保存失败：{error}")
            return "break"
        self.undo_stack.pop()
        if not was_done:
            self.remember_auto_undo(region, point_id)
        index = self.pois.get(region)
        name = next((p.name for p in index.points if p.id == point_id), "点位") if index else "点位"
        self.refresh_completion(False)
        self.status.set(f"已撤销：{name} → {'已完成' if was_done else '未完成'}")
        return "break"

    def update_undo_button(self):
        if self.undo_stack:
            if not self.undo_button.winfo_manager():
                self.undo_button.pack(side="right")
        else:
            self.undo_button.pack_forget()

    def refresh_completion(self, hide_selected):
        self.overlay_revision += 1
        self.lan_dirty = True
        self.update_undo_button()
        self.select_point(None if hide_selected and self.hide_done.get() else self.selected)
        self.rebuild_filters()
        self.refresh_nearby()

    def add_here(self):
        self.edit_marker(*self.context_coords)

    def edit_marker(self, x, y, point=None):
        self.ensure_sidebar()
        self.show_tab("markers")
        self.editing = self.region, x, y, point
        self.editor.pack(fill="x", pady=(0, 8), after=self.add_marker_button)
        self.marker_name.set(point.name if point else "新标记")
        self.marker_entry.focus_set()
        self.marker_entry.selection_range(0, "end")

    def cancel_marker(self):
        self.editing = None
        self.editor.pack_forget()

    def commit_marker(self):
        name = self.marker_name.get().strip()
        if not self.editing or not name:
            return
        region, x, y, point = self.editing
        entries = self.store.markers(region)
        previous = [entry.copy() for entry in entries]
        try:
            if point:
                entry = next(entry for entry in entries if entry["id"] == point.id)
                entry["name"] = name
                self.store.save()
            else:
                entry = self.store.add_marker(region, name, x, y)
        except OSError as error:
            entries[:] = previous
            self.tracking_notice(f"保存失败：{error}")
            return
        self.cancel_marker()
        self.refresh_extras()
        self.select_point(Point(entry["id"], name, "自定义标记", x, y))

    def rename_marker(self):
        if self.selected:
            self.edit_marker(self.selected.x, self.selected.y, self.selected)

    def delete_marker(self):
        if not self.selected:
            return
        entries = self.store.markers(self.region)
        previous = entries[:]
        entries[:] = [entry for entry in entries if entry["id"] != self.selected.id]
        try:
            self.store.save()
        except OSError as error:
            entries[:] = previous
            self.tracking_notice(f"保存失败：{error}")
            return
        if self.editing:
            self.cancel_marker()
        self.refresh_extras()
        self.select_point(None)

    def show(self, previous=None):
        previous = previous or foreground()
        if self.store.notice:  # 存档损坏并已恢复：在详情卡里常驻提示，直到选中点位
            self.detail_title.configure(text="⚠ 存档已恢复" if "已从备份恢复" in self.store.notice
                                        else "⚠ 存档已重置")
            self.detail.set(self.store.notice)
        with suppress_startup_activation():
            self.root.update_idletasks()
            child = self.root.winfo_id()
            hwnd = ancestor(child, 2)
            before_map = hwnd and hwnd != child
            if before_map:
                previous_style = set_noactivate(hwnd, True)
                dark_title(hwnd, C.name == "dark")
            self.root.deiconify()
            self.root.update_idletasks()
            hwnd = ancestor(child, 2)
            if not before_map:
                previous_style = set_noactivate(hwnd, True)
                dark_title(hwnd, C.name == "dark")
            show_window(hwnd, 4)  # SW_SHOWNOACTIVATE
        restored = []

        def restore_style():
            if not restored:
                restored.append(True)
                set_noactivate(hwnd, previous_style)

        self.startup_style_timer = self.root.after(1000, restore_style)
        # 兜底：启动后 3 秒内如果系统仍把前台给了本窗口（用户没点它），把前台还给原窗口（通常是游戏）。
        # 用户一旦在本窗口点鼠标或按键，就说明是主动来用地图，立刻停止兜底并让窗口正常获得焦点。
        deadline = perf_counter() + 3
        touched = []

        def on_user_input(_):
            if not touched:
                touched.append(True)
                restore_style()
                set_foreground(hwnd)

        for sequence in ("<ButtonPress>", "<KeyPress>"):
            self.root.bind_all(sequence, on_user_input, add="+")

        def guard():
            if touched:
                return
            if (previous and previous != hwnd and foreground() in (hwnd, None, 0)
                    and not mouse_down() and is_window(previous)):
                set_foreground(previous)
                logging.info("启动时把前台还给原窗口")
            if perf_counter() < deadline:
                self.startup_guard_timer = self.root.after(30, guard)
        guard()
        self.update_timer = self.root.after(8000, self.start_update_check)

    def start_update_check(self):
        def check():
            from .update import is_newer, latest_release
            try:
                release = latest_release()
            except Exception:  # noqa: BLE001 — 没网或 GitHub 不可用时静默跳过
                logging.info("检查新版本失败", exc_info=True)
                return
            if is_newer(release["tag"]):
                self.update_events.put(release)

        Thread(target=check, daemon=True, name="检查新版本").start()

    def poll_update(self):
        try:
            release = self.update_events.get_nowait()
        except Exception:  # noqa: BLE001 — 队列为空
            return
        self.update_page = release["page"]
        self.update_link.configure(text=f"🆕 有新版本 {release['tag']}，点此下载")
        self.update_link.pack(side="right", padx=(0, 6))

    def show_loading(self, text):
        """地图中央的加载卡片：首次打开生成缓存时让人知道软件在干什么。"""
        card = getattr(self, "loading_card", None)
        if text is None:
            if card is not None:
                card.place_forget()
            return
        if card is None:
            card = self.loading_card = tk.Frame(self.canvas, bg=C.PANEL, highlightthickness=1,
                                                highlightbackground=C.BORDER, padx=18, pady=14)
            self.loading_title = tk.Label(card, bg=C.PANEL, fg=C.TEXT,
                                          font=("Microsoft YaHei UI", 13, "bold"))
            self.loading_title.pack(anchor="w")
            self.loading_text = tk.Label(card, bg=C.PANEL, fg=C.MUTED, justify="left",
                                         font=("Microsoft YaHei UI", 10), wraplength=360)
            self.loading_text.pack(anchor="w", pady=(6, 0))
            self.loading_retry = Pill(card, self.worker.map_retry.set, "重试", background=C.PANEL)
        failed = text.startswith("地图文件读取失败")
        self.loading_title.configure(text="地图加载失败" if failed else "正在准备地图…")
        if failed:
            self.loading_retry.pack(anchor="w", pady=(6, 0))
        else:
            self.loading_retry.pack_forget()
        self.loading_text.configure(text=text)
        # 地图已经有一张能显示了，就把卡片挪到角落，不挡地图
        if self.maps or self.assets_card.winfo_manager():
            card.place(relx=1, rely=1, x=-12, y=-12, anchor="se")
        else:
            card.place(relx=.5, rely=.5, anchor="center")
        card.lift()

    def callback_error(self, error_type, error, traceback):
        logging.error("界面错误", exc_info=(error_type, error, traceback))
        self.status.set("界面错误，请查看日志")

    def choose(self, value):
        self.choice = value
        self.searching_since = self.last_searching_frame = None
        self.diagnostic_buttons.pack_forget()
        self.generation += 1
        self.worker.selection.put((self.generation, None if self.choice == "auto" else self.choice))
        self.trail.clear()
        self.explore_previous = None
        self.fix = self.heading = self.preview_zoom = None
        if self.follow:
            self.center = (SIZE/2, SIZE/2)
        if self.choice != "auto":
            self.set_region(self.choice)
        self.status.set(f"{REGIONS.get(self.region, '地图')}  ·  搜索中")
        self.chip.update_state("搜索中", "wait")
        self.refresh_nearby()
        self.request_draw()

    def set_region(self, region, *, remember_zoom=True):
        if region in REGIONS and self.region != region:
            if remember_zoom:
                self.swap_region_zoom(self.region, region)
            self.preview_zoom = None
            self.region = region
            self.explore_previous = None
            self.cancel_explore_reset()
            self.refresh_explore_info()
            self.center = (SIZE/2, SIZE/2)
            self.trail.clear()
            self.cancel_marker()
            self.select_point(None)
            self.refresh_extras()

    # 夏露露村是建筑密集的小村子，同样缩放下显得太小；第一次进入时默认放大一些。
    REGION_ZOOM_FACTOR = {"xll": 2.0}

    def swap_region_zoom(self, old, new):
        """每张地图分别记住主窗口和悬浮窗的缩放；没调过的区域用按区域调整后的默认值。"""
        zooms = self.store.data["zooms"]
        kind = self.REGION_ZOOM_FACTOR.get

        def pick(table, current):
            if new in table:
                return table[new]
            # 第一次进入：优先沿用同类地图（野外对野外）最近一次的缩放，否则按比例从当前缩放推算
            same = [z for region, z in table.items() if kind(region, 1.0) == kind(new, 1.0)]
            if same:
                return same[-1]
            return min(5, max(.08, current * kind(new, 1.0) / kind(old, 1.0)))

        if old in REGIONS:
            zooms["main"].pop(old, None)
            zooms["main"][old] = self.zoom  # 重新插入，保证“最近一次”排在最后
        self.zoom = pick(zooms["main"], self.zoom)
        overlay = self.overlay.settings
        if old in REGIONS:
            zooms["overlay"].pop(old, None)
            zooms["overlay"][old] = overlay["zoom"]
        overlay["zoom"] = pick(zooms["overlay"], overlay["zoom"])
        self.schedule_save()
        self.overlay_changed()

    def recenter(self):
        self.follow = True
        if self.fix:
            self.center = self.fix.x, self.fix.y
        else:
            self.preview_zoom = None
            self.center = (SIZE/2, SIZE/2)
        self.update_follow()
        self.request_draw()

    def update_theme_button(self):
        self.theme_button.update_label("☀" if C.name == "dark" else "☾")
        self.theme_button.tip = "切换到浅色" if C.name == "dark" else "切换到深色"

    def toggle_theme(self):
        """深色 / 浅色切换：调色板换掉后，把已有控件原地改色，不重建界面。"""
        mapping = set_palette("light" if C.name == "dark" else "dark")
        apply_theme(self.root)
        recolor(self.root, mapping)
        self.menu.configure(bg=C.FIELD, fg=C.TEXT, activebackground=C.SELECTED, activeforeground=C.TEXT)
        try:
            dark_title(ancestor(self.root.winfo_id(), 2), C.name == "dark")
        except Exception:  # noqa: BLE001 — 标题栏改色失败不影响使用
            logging.exception("标题栏改色失败")
        self.update_theme_button()
        self.store.data["theme"] = C.name
        self.schedule_save()
        self.scale_key = None
        self.map_cache = None
        self.marker_view = None  # 让比例尺等覆盖层按新主题重画
        self.request_draw()

    def toggle_follow(self):
        if self.follow:
            self.follow = False
            self.update_follow()
        else:
            self.recenter()

    def update_follow(self):
        self.follow_button.update_label("◉ 跟随中" if self.follow else "○ 跟随", self.follow)

    def follow_key(self, event):
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)) and not event.state & 4:
            self.toggle_follow()

    def hide_key(self, event):
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)) and not event.state & 4:
            self.hide_done.set(not self.hide_done.get())
            self.change_hide()

    def view_zoom(self):
        if self.preview_zoom is not None:
            return self.preview_zoom
        if self.fix is None:
            return max(1, min(self.canvas.winfo_width(), self.canvas.winfo_height()))/SIZE
        return self.zoom

    @staticmethod
    def clamped(x, y):
        return min(SIZE, max(0, x)), min(SIZE, max(0, y))

    def wheel(self, event):
        self.adjust_zoom(event.delta/120, (event.x, event.y))

    def adjust_zoom(self, steps, anchor=None):
        old = self.view_zoom()
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        minimum = min(.08, width/SIZE, height/SIZE)
        zoom = min(5, max(minimum, old * 1.16**steps))
        if self.fix is None:
            self.preview_zoom = zoom
        else:
            self.zoom = zoom
        self.follow = False
        self.update_follow()
        ax, ay = anchor if anchor is not None else (width/2, height/2)
        x, y = ax-width/2, ay-height/2
        scale = 1/old - 1/zoom
        self.center = self.clamped(self.center[0]+x*scale, self.center[1]+y*scale)
        self.hide_tooltip()
        self.request_draw()

    def press(self, event):
        self.canvas.focus_set()
        self.hide_tooltip()
        if self.draw_mode == "pen":
            if len(self.drawings()) >= MAX_STROKES:
                self.show_route_limit()
                return
            self.stroke = [list(self.map_coords(event))]
            self.straight_anchor = 0 if getattr(event, "state", 0) & 1 else None
            self.stroke_corners = set()
            return
        if self.draw_mode == "eraser":
            self.erase_at(event)
            return
        self.drag_origin = (event.x, event.y, *self.center, self.view_zoom())
        self.dragged = False

    def drag(self, event):
        if self.draw_mode == "pen" and self.stroke is not None:
            self.extend_stroke(event)
            return
        if self.draw_mode == "eraser":
            self.erase_at(event)
            return
        if self.drag_origin is None:
            return
        x, y, start_x, start_y, zoom = self.drag_origin
        if not self.dragged and math.hypot(event.x-x, event.y-y) < 4:
            return
        self.dragged = True
        self.follow = False
        self.update_follow()
        self.center = self.clamped(start_x-(event.x-x)/zoom, start_y-(event.y-y)/zoom)
        self.hide_tooltip()
        self.request_draw()

    def release(self, event):
        if self.draw_mode:
            if self.draw_mode == "pen" and self.stroke is not None:
                if self.straight_anchor is not None or getattr(event, "state", 0) & 1:
                    self.extend_stroke(event)
                self.finish_stroke()
            return
        if self.drag_origin is not None and not self.dragged:
            point = self.hit(event)
            if point:
                self.ensure_sidebar()
            self.select_point(point)
        self.drag_origin = None

    def hit(self, event):
        items = self.canvas.find_overlapping(event.x, event.y, event.x, event.y)
        return next((self.pin_items[item] for item in reversed(items) if item in self.pin_items), None)

    def double(self, event):
        self.drag_origin = None
        if self.draw_mode:
            return
        point = self.hit(event)
        if point:
            self.select_point(point)
            self.toggle_selected()

    def right_click(self, event):
        self.hide_tooltip()
        if self.draw_mode:  # 画线模式：右键拖动 = 平移地图
            self.pan_origin = (event.x, event.y, *self.center, self.view_zoom())
            return
        point = self.hit(event)
        if point:
            self.select_point(point)
            self.toggle_selected()
        else:
            width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
            zoom = self.view_zoom()
            self.context_coords = self.clamped(self.center[0]+(event.x-width/2)/zoom,
                                               self.center[1]+(event.y-height/2)/zoom)
            try:
                self.menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.menu.grab_release()

    def hover(self, event):
        point = self.hit(event)
        if not point:
            self.hide_tooltip()
            return
        c = self.canvas
        c.itemconfigure(self.tooltip, text=point.name, state="normal")
        c.coords(self.tooltip, event.x+14, event.y-26)
        bounds = c.bbox(self.tooltip)
        c.move(self.tooltip, min(0, c.winfo_width()-bounds[2]-6), max(0, 6-bounds[1]))
        x1, y1, x2, y2 = c.bbox(self.tooltip)
        c.coords(self.tooltip_box, *rounded_coords(x1-7, y1-4, x2+7, y2+4, 7))
        c.itemconfigure(self.tooltip_box, state="normal")
        c.tag_raise(self.tooltip_box)
        c.tag_raise(self.tooltip)

    def hide_tooltip(self):
        self.canvas.itemconfigure(self.tooltip, state="hidden")
        self.canvas.itemconfigure(self.tooltip_box, state="hidden")

    def build_assets_card(self):
        card = self.assets_card = tk.Frame(self.canvas, bg=C.PANEL, highlightbackground=C.BORDER,
                                           highlightthickness=1, padx=14, pady=10)
        self.assets_title = tk.Label(card, bg=C.PANEL, fg=C.TEXT, font=("Microsoft YaHei UI", 13, "bold"))
        self.assets_title.pack(anchor="w")
        self.assets_copy = tk.Label(card, bg=C.PANEL, fg=C.MUTED, justify="left", anchor="w",
                                    font=("Microsoft YaHei UI", 9))
        self.assets_copy.pack(fill="x", pady=(4, 8))
        self.assets_bar = ttk.Progressbar(card, mode="determinate")
        self.assets_note = tk.Label(card, bg=C.PANEL, fg=C.TEXT, anchor="w",
                                    font=("Microsoft YaHei UI", 9))
        self.assets_actions = tk.Frame(card, bg=C.PANEL)
        self.assets_actions.pack(fill="x")
        self.assets_download = Pill(self.assets_actions, self.start_assets, "下载素材", kind="primary")
        self.assets_download.pack(side="left")
        self.assets_readme = Pill(self.assets_actions, lambda: webbrowser.open(ASSETS_README),
                                  "打开说明")
        self.assets_readme.pack(side="left", padx=5)
        self.assets_cancel = Pill(self.assets_actions, self.cancel_assets, "取消")
        self.assets_later = Pill(self.assets_actions, card.place_forget, "稍后")
        card.bind("<Configure>", lambda event: self.assets_copy.configure(
            wraplength=max(1, event.width - 30)))

    def resize_canvas(self, _):
        if self.assets_card.winfo_manager():
            self.place_assets_card()
        if self.lan_card.winfo_manager():
            self.place_lan_card()
        self.request_draw()

    def build_lan_card(self):
        card = self.lan_card = tk.Frame(self.canvas, bg=C.PANEL, highlightbackground=C.BORDER,
                                        highlightthickness=1, padx=14, pady=10)
        self.lan_title = tk.Label(card, bg=C.PANEL, fg=C.TEXT, font=("Microsoft YaHei UI", 13, "bold"))
        self.lan_title.pack(anchor="w")
        self.lan_links = tk.Frame(card, bg=C.PANEL)
        self.lan_links.pack(fill="x", pady=6)
        note = tk.Label(card, text="仅限同一局域网；首次开启时 Windows 防火墙可能询问，请选择“专用网络”",
                        bg=C.PANEL, fg=C.MUTED, justify="left")
        note.pack(anchor="w", pady=(0, 8))
        card.bind("<Configure>", lambda event: note.configure(wraplength=max(1, event.width - 30)))
        Pill(card, self.close_lan_card, "关闭", background=C.PANEL).pack(anchor="w")

    def place_lan_card(self):
        width = self.canvas.winfo_width()
        self.lan_card.place(relx=.5, rely=.5, anchor="center", width=min(460, max(230, width-16)))
        self.lan_card.lift()

    def close_lan_card(self):
        self.lan_card.place_forget()

    def build_overlay_card(self):
        card = self.overlay_card = tk.Frame(self.canvas, bg=C.PANEL, highlightbackground=C.BORDER,
                                            highlightthickness=1, padx=14, pady=10)
        cfg = self.overlay.settings
        self.overlay_enabled = tk.BooleanVar(value=cfg["enabled"])
        self.overlay_excluded = tk.BooleanVar(value=cfg["exclude_capture"])
        self.done_key_notice = getattr(self, "done_key_notice", None) or tk.StringVar()
        self.hotkey_capture = self.hotkey_capture_button = None
        self.overlay_opacity = tk.StringVar()
        self.overlay_zoom_text = tk.StringVar()
        self.overlay_key_notice = getattr(self, "overlay_key_notice", None) or tk.StringVar()
        self.overlay_notice = tk.StringVar()
        self.overlay_banner = ttk.Label(self.root, textvariable=self.overlay_notice, style="Status.TLabel",
                                        wraplength=310, justify="left")

        def label(parent, text=None, variable=None, muted=False, bold=False):
            return tk.Label(parent, text=text, textvariable=variable, bg=C.PANEL,
                            fg=C.MUTED if muted else C.TEXT, anchor="w", justify="left",
                            font=("Microsoft YaHei UI", 13 if bold else 9, "bold" if bold else "normal"))

        def row():
            frame = tk.Frame(card, bg=C.PANEL)
            frame.pack(fill="x", pady=3)
            return frame

        label(card, "悬浮小地图", bold=True).pack(anchor="w")
        intro = label(card, "设置卡片开着时悬浮窗会一直显示，方便边看边调；关闭卡片后只在游戏在前台时显示。",
                      muted=True)
        intro.pack(anchor="w", pady=(2, 6))
        line = row()
        self.overlay_toggle = Pill(line, lambda: self.set_overlay_enabled(not self.overlay.settings["enabled"]),
                                   "显示悬浮窗", background=C.PANEL)
        self.overlay_toggle.pack(side="left")
        self.overlay_edit = Pill(line, self.toggle_overlay_edit, "调整位置", kind="primary", background=C.PANEL)
        self.overlay_edit.pack(side="left", padx=6)
        Pill(line, self.reset_overlay, "恢复默认位置", background=C.PANEL).pack(side="left")
        tip = label(card, "调整位置：直接拖动悬浮窗，拖右下角改大小，滚轮调透明度；调好点「锁定」。", muted=True)
        tip.pack(anchor="w", pady=(0, 4))
        card.bind("<Configure>", lambda event: [w.configure(wraplength=max(1, event.width - 30))
                                                for w in (intro, tip)])
        line = row()
        label(line, variable=self.overlay_zoom_text).pack(side="left")
        for text, multiplier in (("−", 1/1.25), ("+", 1.25)):
            Pill(line, lambda n=multiplier: self.zoom_overlay(n), text, compact=True,
                 background=C.PANEL).pack(side="left", padx=(6, 0))
        label(line, variable=self.overlay_opacity).pack(side="left", padx=(18, 0))
        for text, delta in (("−", -.05), ("+", .05)):
            Pill(line, lambda n=delta: self.change_overlay_opacity(n), text, compact=True,
                 background=C.PANEL).pack(side="left", padx=(6, 0))
        line = row()
        self.overlay_exclude_button = Pill(line, self.toggle_overlay_exclusion, "对截屏隐身",
                                           background=C.PANEL)
        self.overlay_exclude_button.pack(side="left")
        label(line, "  开启后录屏 / 直播也看不到悬浮窗", muted=True).pack(side="left")
        self.overlay_sweep_button = Pill(row(), self.toggle_sweep_visibility, "显示刷奇波覆盖",
                                         background=C.PANEL)
        self.overlay_sweep_button.pack(side="left")
        self.overlay_sweep_button.update_label("显示刷奇波覆盖", self.sweep.visible)
        self.hotkey_footer_button = Pill(row(), self.toggle_hotkey_footer, background=C.PANEL)
        self.hotkey_footer_button.pack(side="left")
        for title, key, notice in (
            ("开关快捷键", "hotkey", self.overlay_key_notice),
            ("标记完成快捷键", "done_hotkey", self.done_key_notice),
        ):
            line = row()
            label(line, title).pack(side="left")
            self.add_hotkey_button(line, key, background=C.PANEL).pack(side="left", padx=6)
            label(card, variable=notice, muted=True).pack(anchor="w")
        Pill(card, self.close_overlay_card, "关闭", background=C.PANEL).pack(anchor="w", pady=(6, 0))
        self.sync_overlay_controls()

    def toggle_quick_card(self, kind):
        """顶栏「💾 存档」「⌨ 快捷键」：地图右上角的小卡片，再点一次收起。"""
        cards = self.__dict__.setdefault("quick_cards", {})
        current = getattr(self, "quick_card_open", None)
        if current is not None:
            self.close_quick_card()
            if current == kind:
                return
        if self.overlay.preview:
            self.close_overlay_card()
        self.close_target_window_picker()
        if kind not in cards:
            cards[kind] = self.build_quick_card(kind)
        cards[kind].place(relx=1, x=-12, y=12, anchor="ne")
        cards[kind].lift()
        self.quick_card_open = kind

    def close_quick_card(self):
        current = getattr(self, "quick_card_open", None)
        if current is not None:
            self.cancel_hotkey_capture()
            self.quick_cards[current].place_forget()
            self.quick_card_open = None

    def build_quick_card(self, kind):
        card = tk.Frame(self.canvas, bg=C.PANEL, highlightthickness=1,
                        highlightbackground=C.BORDER, padx=14, pady=12)

        def text(parent, value=None, variable=None, muted=False, bold=False):
            return tk.Label(parent, text=value, textvariable=variable, bg=C.PANEL,
                            fg=C.MUTED if muted else C.TEXT, justify="left", wraplength=320,
                            font=("Microsoft YaHei UI", 11 if bold else 9 if muted else 10,
                                  "bold" if bold else "normal"))

        def done(action):
            def run():
                self.toggle_quick_card(kind)
                action()
            return run

        if kind == "save":
            text(card, "存档", bold=True).pack(anchor="w")
            text(card, "导入只会新增记录，不会删掉现有进度", muted=True).pack(anchor="w", pady=(2, 8))
            for label, action in (("⇩ 导出进度", self.export_progress),
                                  ("⇧ 导入进度文件", self.import_progress),
                                  ("从旧版本导入", lambda: self.search_migration(manual=True))):
                Pill(card, done(action), label, background=C.PANEL).pack(fill="x", pady=2)
        else:
            text(card, "快捷键", bold=True).pack(anchor="w")
            text(card, "点按钮后按下新组合（须含 Ctrl 或 Alt），Esc 取消", muted=True).pack(
                anchor="w", pady=(2, 8))
            for title, key, notice in (("悬浮窗开关", "hotkey", self.overlay_key_notice),
                                       ("标记完成（20 米内最近的点）", "done_hotkey", self.done_key_notice)):
                line = tk.Frame(card, bg=C.PANEL)
                line.pack(fill="x", pady=2)
                text(line, title).pack(side="left")
                self.add_hotkey_button(line, key, background=C.PANEL).pack(side="right")
                text(card, variable=notice, muted=True).pack(anchor="w")
            text(card, "主窗口里选中点位后按空格也能标记完成", muted=True).pack(anchor="w", pady=(6, 0))
            self.add_auto_done_button(card, C.PANEL).pack(anchor="w", pady=(6, 0))
        Pill(card, lambda: self.toggle_quick_card(kind), "关闭", compact=True,
             background=C.PANEL).pack(anchor="e", pady=(8, 0))
        return card

    def sync_target_window_button(self):
        if self.manual_target_hwnd is None:
            self.target_window_button.update_label("选择窗口", False)
            self.target_window_button.tip = "当前：自动识别游戏窗口（网页云玩 / 串流时可点击手动指定）"
        else:
            self.target_window_button.update_label("已选窗口", True)
            target = self.manual_target_label or f"HWND {self.manual_target_hwnd}"
            self.target_window_button.tip = f"手动目标：{target}（点击切换或恢复自动）"

    def build_target_window_picker(self):
        card = self.target_picker = tk.Frame(self.canvas, bg=C.PANEL, highlightbackground=C.BORDER,
                                             highlightthickness=1, padx=14, pady=12)
        self.target_picker_status = tk.StringVar()
        self.target_picker_notice = tk.StringVar()
        tk.Label(card, text="选择目标窗口（云玩 / 串流适配）", bg=C.PANEL, fg=C.TEXT, anchor="w",
                 font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        intro = tk.Label(
            card,
            text="默认自动识别本地游戏窗口；使用浏览器云玩或串流时，请先打开游戏画面再从下方选择对应窗口。"
                 "手动选窗的小地图校准仅本次有效，不会覆盖本地校准。",
            bg=C.PANEL, fg=C.MUTED, anchor="w", justify="left", wraplength=480,
            font=("Microsoft YaHei UI", 9))
        intro.pack(anchor="w", pady=(3, 6))
        status_label = tk.Label(card, textvariable=self.target_picker_status, bg=C.PANEL, fg=C.ACCENT_TEXT,
                                anchor="w", justify="left", wraplength=480, font=("Microsoft YaHei UI", 9))
        status_label.pack(anchor="w", pady=(0, 4))
        list_box = tk.Frame(card, bg=C.FIELD, height=round(220 * widgets.SCALE),
                            highlightbackground=C.BORDER, highlightthickness=1)
        list_box.pack(fill="x", pady=(2, 6))
        list_box.pack_propagate(False)
        self.target_list = DarkList(list_box, self._select_target_candidate, self.pin_image)
        self.target_list.canvas.bind("<Double-Button-1>", lambda _: self.confirm_target_window())
        self.target_list.canvas.bind("<Return>", lambda _: (self.confirm_target_window(), "break")[1])
        notice_label = tk.Label(card, textvariable=self.target_picker_notice, bg=C.PANEL, fg=C.MUTED,
                                anchor="w", justify="left", wraplength=480, font=("Microsoft YaHei UI", 9))
        notice_label.pack(anchor="w", pady=(0, 8))
        card.bind("<Configure>", lambda event: [w.configure(wraplength=max(1, event.width - 30))
                                                for w in (intro, status_label, notice_label)])
        actions = tk.Frame(card, bg=C.PANEL)
        actions.pack(fill="x")
        Pill(actions, self.refresh_target_windows, "刷新列表", compact=True,
             background=C.PANEL).pack(side="left")
        Pill(actions, self.reset_target_window, "恢复自动", compact=True,
             background=C.PANEL).pack(side="left", padx=(6, 0))
        Pill(actions, self.close_target_window_picker, "关闭", compact=True,
             background=C.PANEL).pack(side="right")
        Pill(actions, self.confirm_target_window, "绑定所选窗口", kind="primary", compact=True,
             background=C.PANEL).pack(side="right", padx=(0, 6))
        return card

    def open_target_window_picker(self):
        if self.target_picker is not None and self.target_picker.winfo_manager():
            self.close_target_window_picker()
            return
        self.close_quick_card()
        if self.overlay.preview:
            self.close_overlay_card()
        if self.target_picker is None:
            self.build_target_window_picker()
        self.refresh_target_windows()
        width = min(540, max(320, self.canvas.winfo_width() - 24))
        self.target_picker.place(relx=.5, rely=.5, anchor="center", width=width)
        self.target_picker.lift()

    def close_target_window_picker(self):
        if self.target_picker is not None:
            self.target_picker.place_forget()

    def refresh_target_windows(self):
        if self.manual_target_hwnd is None:
            self.target_picker_status.set("当前模式：自动识别游戏窗口")
        else:
            target = self.manual_target_label or f"HWND {self.manual_target_hwnd}"
            self.target_picker_status.set(f"当前模式：手动绑定 · {target}")
        self.target_candidates = list_candidate_windows()
        rows = [Row(f"[{exe}] {title}" if exe else title, "", f"{width}×{height}")
                for _, title, exe, width, height in self.target_candidates]
        selected = next((i for i, item in enumerate(self.target_candidates)
                         if item[0] == self.manual_target_hwnd), 0 if rows else None)
        self.target_list.set_rows(rows, selected)
        if not rows:
            self.target_picker_notice.set("未检测到可选窗口（请先取消最小化，并确保窗口尺寸不小于 640×360）")
        else:
            self.target_picker_notice.set(f"共检测到 {len(rows)} 个可选窗口；选中后点「绑定所选窗口」或双击即可生效")

    def _select_target_candidate(self, index):
        if 0 <= index < len(self.target_candidates):
            self.target_list.selected = index

    def confirm_target_window(self):
        index = self.target_list.selected if self.target_picker is not None else None
        if index is None or not (0 <= index < len(self.target_candidates)):
            if self.target_picker is not None:
                self.target_picker_notice.set("请先在列表中选中一个窗口")
            return
        hwnd, title, exe, _, _ = self.target_candidates[index]
        label = f"[{exe}] {title}" if exe else title
        self.select_target_window(hwnd, label)
        self.close_target_window_picker()

    def select_target_window(self, hwnd, label=None):
        self.manual_target_hwnd = int(hwnd) if hwnd else None
        self.manual_target_label = label if self.manual_target_hwnd is not None else None
        if hasattr(self.worker, "set_target_window"):
            self.worker.set_target_window(self.manual_target_hwnd)
        self.searching_since = self.last_searching_frame = None
        self.diagnostic_buttons.pack_forget()
        self.trail.clear()
        self.explore_previous = None
        self.fix = self.heading = None
        self.sync_target_window_button()
        logging.info("已切换为手动目标窗口" if self.manual_target_hwnd is not None else "已恢复自动识别游戏窗口")
        if self.manual_target_hwnd is None:
            self.tracking_notice("已恢复自动识别游戏窗口")
        else:
            target = self.manual_target_label or f"HWND {self.manual_target_hwnd}"
            self.tracking_notice(f"已绑定目标窗口：{target}（仅本次生效）")
        self.request_draw()

    def reset_target_window(self):
        self.select_target_window(None)
        self.close_target_window_picker()

    def open_overlay_card(self):
        """只打开设置卡片（不再顺手切换开关）；卡片开着时悬浮窗作为预览一直显示。"""
        self.close_quick_card()
        self.close_target_window_picker()
        if not self.overlay.settings["enabled"]:
            self.set_overlay_enabled(True)
        self.overlay.preview = True
        self.overlay_card.place(relx=.5, rely=.5, anchor="center", width=min(470, max(300, self.canvas.winfo_width()-16)))
        self.overlay_card.lift()
        self.overlay_changed()

    def close_overlay_card(self):
        self.cancel_hotkey_capture()
        self.overlay.preview = False
        self.overlay_card.place_forget()
        self.overlay_changed()

    def sync_overlay_controls(self):
        cfg = self.overlay.settings
        enabled = cfg["enabled"]
        self.overlay_enabled.set(enabled)
        self.overlay_button.update_label("🗗 悬浮窗", enabled)
        self.overlay_toggle.update_label("● 已显示" if enabled else "○ 已隐藏", enabled)
        self.overlay_edit.update_label("锁定" if self.overlay.editing else "调整位置")
        self.overlay_exclude_button.update_label(("● " if cfg["exclude_capture"] else "○ ") + "对截屏隐身",
                                                 cfg["exclude_capture"])
        footer = cfg["hotkey_footer"]
        self.hotkey_footer_button.update_label(("● " if footer else "○ ") + "悬浮窗显示快捷键提示", footer)
        self.overlay_opacity.set(f"透明度 {cfg['opacity']:.0%}")
        self.overlay_zoom_text.set(f"缩放 {cfg['zoom']:.2f}")

    def overlay_changed(self):
        self.schedule_save()
        cfg = self.overlay.settings
        state = (cfg["enabled"], self.overlay.editing, cfg["opacity"], cfg["zoom"],
                 cfg["exclude_capture"], cfg["hotkey_footer"])
        if state != getattr(self, "overlay_controls_state", None):
            self.overlay_controls_state = state
            self.sync_overlay_controls()

    def set_overlay_enabled(self, enabled):
        self.overlay.settings["enabled"] = enabled
        if not enabled and self.overlay.editing:
            self.overlay.set_editing(False, perf_counter())
        self.overlay_changed()

    def toggle_overlay_edit(self):
        if not self.overlay.editing:
            self.set_overlay_enabled(True)
        self.overlay.set_editing(not self.overlay.editing, perf_counter())

    def zoom_overlay(self, multiplier):
        cfg = self.overlay.settings
        cfg["zoom"] = min(5, max(.08, cfg["zoom"]*multiplier))
        self.overlay_changed()

    def change_overlay_opacity(self, delta):
        cfg = self.overlay.settings
        cfg["opacity"] = round(min(1, max(.3, cfg["opacity"]+delta)), 2)
        if self.overlay.editing:
            self.overlay.last_input = perf_counter()
        self.overlay_changed()

    def toggle_overlay_exclusion(self):
        cfg = self.overlay.settings
        cfg["exclude_capture"] = not cfg["exclude_capture"]
        self.overlay_excluded.set(cfg["exclude_capture"])
        self.overlay_changed()

    def reset_overlay(self):
        defaults = overlay_defaults()
        self.overlay.settings.update({key: defaults[key] for key in ("x", "y", "w", "h")})
        self.overlay.drag = None
        self.overlay_changed()

    def toggle_hotkey_footer(self):
        cfg = self.overlay.settings
        cfg["hotkey_footer"] = not cfg["hotkey_footer"]
        self.overlay_changed()

    def hotkey_control(self, key):
        """快捷键按钮可出现在多处（悬浮窗卡片、标记页），共用一条提示。"""
        controls = self.__dict__.setdefault("hotkey_controls", {})
        if key not in controls:
            notice, binding = ((self.overlay_key_notice, self.hotkey) if key == "hotkey"
                               else (self.done_key_notice, self.done_hotkey))
            controls[key] = [], notice, binding
        return controls[key]

    def add_hotkey_button(self, parent, key, background=None):
        tag = "HotkeyCapture"
        if not getattr(self, "hotkey_tag_bound", False):
            self.root.bind_class(tag, "<KeyPress>", self.capture_hotkey_event)
            self.hotkey_tag_bound = True
        kwargs = {"background": background} if background else {}
        button = Pill(parent, lambda: self.begin_hotkey_capture(key, button),
                      self.overlay.settings[key], compact=True, **kwargs)
        button.bindtags((tag, *button.bindtags()))
        button.bind("<FocusOut>", lambda _: self.cancel_hotkey_capture(key)
                    if self.hotkey_capture_button is button else None, add="+")
        self.hotkey_control(key)[0].append(button)
        return button

    def begin_hotkey_capture(self, key, button=None):
        self.cancel_hotkey_capture()
        self.hotkey_capture = key
        buttons, notice, _ = self.hotkey_control(key)
        notice.set("请按下新的快捷键…")
        self.hotkey_capture_button = button or buttons[0]
        self.hotkey_capture_button.focus_set()

    def cancel_hotkey_capture(self, key=None):
        active = self.hotkey_capture
        if active and (key is None or active == key):
            self.hotkey_capture = None
            self.hotkey_capture_button = None
            self.hotkey_control(active)[1].set("")

    def capture_hotkey_event(self, event):
        if self.hotkey_capture is None:
            return
        if event.keysym == "Escape":
            self.cancel_hotkey_capture()
        elif event.keysym not in ("Control_L", "Control_R", "Alt_L", "Alt_R", "Shift_L", "Shift_R"):
            self.apply_hotkey_combo(self.hotkey_capture, event_hotkey(event.keycode, event.state))
        return "break"

    def apply_hotkey_combo(self, key, combo):
        cfg = self.overlay.settings
        buttons, notice, binding = self.hotkey_control(key)
        if combo is None:
            notice.set("请使用 Ctrl 或 Alt 搭配字母、数字或 F1–F12")
            return
        self.hotkey_capture = None
        self.hotkey_capture_button = None
        other = "done_hotkey" if key == "hotkey" else "hotkey"
        if combo == cfg[other] or not binding.start(combo):
            notice.set("快捷键被占用")
            return
        cfg[key] = combo
        for button in buttons:
            button.update_label(combo)
        notice.set("")
        self.overlay_changed()

    def toggle_topmost(self):
        enabled = not self.store.data["main_topmost"]
        self.root.wm_attributes("-topmost", enabled)
        self.store.data["main_topmost"] = enabled
        self.topmost_button.update_label("📌", enabled)
        self.schedule_save()

    def add_auto_done_button(self, parent, background=None):
        button = Pill(parent, self.toggle_auto_done, compact=True, background=background)
        self.auto_done_buttons.append(button)
        button.update_label(AUTO_DONE_LABEL, self.store.data["auto_done"])
        return button

    def toggle_auto_done(self):
        self.store.data["auto_done"] = not self.store.data["auto_done"]
        if self.store.data["auto_done"]:
            self.resume_optional("自动标记")
        self.sync_auto_done()
        self.schedule_save()

    def sync_auto_done(self):
        active = self.store.data["auto_done"]
        for button in self.auto_done_buttons:
            button.update_label(AUTO_DONE_LABEL, active)
        self.publish_auto_done_options()

    def publish_auto_done_options(self):
        overlay = self.overlay
        occludes = overlay.shown and (not overlay.settings["exclude_capture"] or overlay.affinity_error)
        self.worker.auto_done_options = self.store.data["auto_done"], overlay.rect if occludes else None

    def poll_overlay(self, now):
        while True:
            try:
                self.hotkey.events.get_nowait()
            except Empty:
                break
            if self.hotkey_capture:
                self.apply_hotkey_combo(self.hotkey_capture, self.overlay.settings["hotkey"])
            elif self.overlay.editing:
                self.overlay.set_editing(False, now)
            else:
                self.set_overlay_enabled(not self.overlay.settings["enabled"])
        while True:
            try:
                self.done_hotkey.events.get_nowait()
            except Empty:
                break
            if self.hotkey_capture:
                self.apply_hotkey_combo(self.hotkey_capture, self.overlay.settings["done_hotkey"])
            else:
                self.mark_nearby_done(now)
        self.overlay.update(now, self.overlay_snapshot, self.fix, self.heading, self.maps,
                            self.visible_pins, self.overlay_revision)
        self.publish_auto_done_options()
        if self.startup_hotkey_pending:
            self.startup_hotkey_pending = False
            if not self.overlay.shown:
                self.startup_hotkey_hint.set(hotkey_hint(self.overlay.settings))
                self.hotkey_hint_timer = self.root.after(5000, lambda: self.startup_hotkey_hint.set(""))
        notices = []
        if self.overlay.overlap:
            notices.append(WARNING)
        if self.overlay.affinity_error and self.overlay.settings["exclude_capture"]:
            notices.append("无法开启对截屏隐身")
        if self.overlay.failed:
            notices.append("无法创建悬浮窗")
        if "快捷键被占用" in (self.overlay_key_notice.get(), self.done_key_notice.get()):
            notices.append("快捷键被占用")
        notice = " · ".join(notices)
        if notice != self.overlay_notice.get():
            self.overlay_notice.set(notice)
            if notice:
                self.overlay_banner.pack(side="bottom", fill="x", before=self.body)
            else:
                self.overlay_banner.pack_forget()

    def lan_settings(self):
        value = self.store.data.get("lan")
        return value if isinstance(value, dict) else {}

    def toggle_lan(self):
        if self.lan_start is not None:
            return
        if self.lan:
            self.stop_lan()
        else:
            self.start_lan(show_card=True)

    def stop_lan(self):
        self.lan.stop(wait=False)
        self.drain_lan_actions(128)
        self.lan_stopping, self.lan = self.lan, None
        self.lan_status.set("")
        self.close_lan_card()
        self.lan_link_button.pack_forget()
        self.lan_button.update_label("📱")
        self.store.data["lan"]["enabled"] = False
        self.schedule_save()

    def start_lan(self, show_card):
        port = self.lan_settings().get("port", 8765)
        if type(port) is not int or not 1 <= port <= 65535:
            port = 8765
        future = self.lan_start = Future()
        stopping, self.lan_stopping = self.lan_stopping, None
        self.lan_show_card = show_card
        self.lan_button.update_label("正在开启")

        def start():
            server = None
            try:
                if stopping:
                    stopping.stop()
                server = self.lan_factory(lambda: self.maps)
                server.start(port)
                urls = server.urls()
            except Exception as error:
                if server:
                    server.stop(wait=False)
                future.set_exception(error)
            else:
                future.set_result((server, urls))

        Thread(target=start, name="开启手机同步", daemon=True).start()

    def copy_lan_url(self, url):
        self.root.clipboard_clear()
        self.root.clipboard_append(url)
        self.lan_title.configure(text="手机同步已开启 · 链接已复制")

    def show_lan_links(self, urls, title="手机同步已开启"):
        self.lan_title.configure(text=title)
        for child in self.lan_links.winfo_children():
            child.destroy()
        for url in urls:
            row = tk.Frame(self.lan_links, bg=C.PANEL)
            row.pack(fill="x", pady=2)
            variable = tk.StringVar(value=url)
            entry = ttk.Entry(row, textvariable=variable, state="readonly")
            entry.variable = variable
            entry.pack(side="left", fill="x", expand=True)
            Pill(row, lambda link=url: self.copy_lan_url(link), "复制链接",
                 background=C.PANEL).pack(side="left", padx=(6, 0))
        if not urls and self.lan:
            tk.Label(self.lan_links, text="未找到局域网地址", bg=C.PANEL, fg=C.MUTED).pack(anchor="w")
        if urls:
            self.draw_qr(urls[0])
        self.place_lan_card()

    def draw_qr(self, url):
        """把链接画成二维码（白底黑块，无论深浅主题都便于扫码）。"""
        from .qr import encode
        try:
            matrix = encode(url)
        except ValueError:
            return
        cell, quiet = 4, 4
        size = (len(matrix) + quiet * 2) * cell
        row = tk.Frame(self.lan_links, bg=C.PANEL)
        row.pack(fill="x", pady=(6, 0))
        canvas = tk.Canvas(row, width=size, height=size, bg="white", highlightthickness=0)
        canvas.pack(side="left")
        for r, line in enumerate(matrix):
            for c, dark in enumerate(line):
                if dark:
                    x, y = (c + quiet) * cell, (r + quiet) * cell
                    canvas.create_rectangle(x, y, x + cell, y + cell, fill="#000000", width=0)
        tk.Label(row, text="用手机相机或微信\n扫一扫打开", bg=C.PANEL, fg=C.MUTED,
                 justify="left").pack(side="left", padx=12)

    def sync_lan_sweep(self):
        for _ in range(32):
            try:
                _, action = self.lan.next_sweep_action()
            except Empty:
                break
            if action == "toggle":
                self.toggle_sweep()
            elif action == "visibility":
                self.toggle_sweep_visibility()
            elif action == "clear":
                self.clear_sweep()
        key = self.lan, self.sweep.version, C.name, tuple(self.pois.items())
        if key == self.sweep_lan_key:
            return
        self.sweep_lan_key = key
        strokes = self.sweep.to_data()["strokes"]
        for region in REGIONS:
            stats = self.sweep_stats(region)
            self.lan.publish_sweep(region, dict(
                enabled=self.sweep.enabled, visible=self.sweep.visible, color=C.SWEEP,
                day=self.sweep.day, strokes=strokes.get(region, []),
                stats={key: stats[key] for key in ("kibo", "boss")},
                uncovered=[(p.x, p.y, p.category == "地区首领") for p in stats["uncovered"]],
                catches=[{k: c[k] for k in ("x", "y", "name", "prefix", "shiny", "time")}
                         for c in self.map_catches(region)], catch_summary=self.sweep.catch_summary()))

    def poll_lan(self, now):
        if self.lan_start is not None and self.lan_start.done():
            future, self.lan_start = self.lan_start, None
            try:
                self.lan, self.lan_urls = future.result()
            except Exception:
                logging.exception("开启手机同步失败")
                self.lan_button.update_label("📱")
                self.lan_status.set("· 手机同步启动失败")
                if self.lan_show_card:
                    self.show_lan_links((), "手机同步启动失败")
            else:
                self.lan_button.update_label("📱", True)
                self.lan_link_button.pack(side="left", padx=(4, 0))
                self.store.data["lan"] = {"enabled": True, "port": self.lan.port}
                self.schedule_save()
                self.lan_dirty = True
                self.lan_state = None
                self.lan_published = 0
                self.lan_status.set("")
                if self.lan_show_card:
                    self.show_lan_links(self.lan_urls)
        if self.lan is None:
            return

        self.drain_lan_actions(32)
        self.sync_lan_sweep()
        if self.lan_dirty:
            for region in REGIONS:
                index = self.pois.get(region)
                markers = (Point(m["id"], m["name"], "自定义标记", m["x"], m["y"])
                           for m in self.store.markers(region))
                points = chain(index.points if index else (), markers)
                self.lan.publish_pois(region, points, self.store.data["filters"],
                                      self.store.done(region), self.hide_done.get())
            self.lan_dirty = False
        if now - self.lan_published >= .2:
            fix = self.fix
            version, cells = self.explore_published.get(self.region, (None, None))
            coverage_key = self.region, version, C.EXPLORED, self.lan.coverage_session
            if self.lan_state is None or self.lan_state["coverage_key"] != coverage_key:
                self.lan.publish_explore(self.region, version, cells, C.EXPLORED)
            state = dict(region=self.region, region_name=REGIONS.get(self.region, "地图"),
                         x=float(fix.x) if fix else None, y=float(fix.y) if fix else None,
                         heading=float(self.heading) if self.heading is not None else None,
                         score=float(fix.score) if fix else None, state=self.chip.text,
                         fix=fix is not None, trail=[(float(x), float(y)) for x, y in self.trail],
                         m_per_px=METERS_PER_PIXEL[self.region], map_ready=self.region in self.maps,
                         tiles=self.lan.tile_revision, icons=self.lan.icon_revision,
                         coverage_key=coverage_key, show_explored=self.store.data["show_explored"],
                         region_layers=self.region_layers(), region_revision=region_revision())
            if state != self.lan_state:
                self.lan_state = state
                self.lan.publish_state({**state, "t": time()})
            self.lan_published = now
        with self.lan.lock:
            clients = self.lan.clients
        suffix = f"· 手机已连接 {clients}" if clients else ""
        if suffix != self.lan_status.get():
            self.lan_status.set(suffix)

    def drain_lan_actions(self, limit):
        changed = False
        for _ in range(limit):
            try:
                region, point_id, done = self.lan.next_action()
            except Empty:
                break
            if self.store.set_done(region, point_id, done):
                self.undo_stack.append((region, point_id, not done))
                if not done:
                    self.remember_auto_undo(region, point_id)
                changed = True
        if changed:
            self.schedule_save()
            self.refresh_completion(self.selected is not None and self.selected.id in self.done)

    def place_assets_card(self):
        width = self.canvas.winfo_width()
        self.assets_card.place(relx=.5, rely=.5, anchor="center", width=min(400, max(230, width-16)))
        self.assets_card.lift()
        loading = getattr(self, "loading_card", None)
        if loading and loading.winfo_manager():
            loading.place_configure(relx=1, rely=1, x=-12, y=-12, anchor="se")

    def show_assets(self, summary):
        tiles = any(tile["missing"] for tile in summary["tiles"].values())
        poi = bool(summary["poi"]["missing"])
        self.assets_title.configure(text="需要下载地图素材" if tiles else "可下载地图点位")
        sources = []
        if tiles:
            sources.append("底图：B站 Wiki 社区地图，约 60 MB")
        if poi:
            sources.append("点位：星原档案室，约 2 MB")
        self.assets_copy.configure(text="；".join(sources) + "。素材版权归原作者，仅供个人使用，"
                                        "详见 README 免责声明。" + ("" if tiles else "可先使用底图。"))
        if not tiles:
            self.assets_later.pack(side="left")
            self.assets_offer.pack(side="left")
        self.place_assets_card()

    def offer_region_assets(self):
        if self.maps and not self.assets_busy and not self.assets_offer.winfo_manager() and regions_if_ready() == {}:
            self.assets_title.configure(text="可下载区域边界")
            self.assets_copy.configure(text="区域边界：星原档案室，约 300 KB。可先使用底图。")
            self.assets_later.pack(side="left")
            self.assets_offer.update_label("下载区域边界")
            self.assets_offer.pack(side="left")

    def start_assets(self):
        if self.assets_busy or not self.worker.start_asset_download():
            return
        self.assets_busy = True
        self.assets_download.pack_forget()
        self.assets_later.pack_forget()
        self.assets_cancel.update_label("取消")
        self.assets_cancel.pack(side="left")
        self.assets_bar.configure(value=0, maximum=1)
        self.assets_bar.pack(fill="x", before=self.assets_actions)
        self.assets_note.configure(text="正在准备下载")
        self.assets_note.pack(fill="x", pady=(3, 6), before=self.assets_actions)

    def cancel_assets(self):
        self.worker.cancel_asset_download()
        self.assets_cancel.update_label("正在取消")
        self.assets_note.configure(text="正在取消下载")

    def asset_progress(self, done, total, label):
        self.assets_bar.configure(value=done, maximum=max(total, 1))
        if self.assets_cancel.label == "正在取消":
            return
        if done == total:
            self.assets_cancel.pack_forget()
        self.assets_note.configure(text=f"已下载 {done}/{total} · {label}" if done < total
                                   else f"已下载 {done}/{total} · 正在加载地图素材")

    def asset_error(self, message):
        if not self.assets_busy:
            return
        self.assets_busy = False
        self.assets_bar.pack_forget()
        self.assets_cancel.pack_forget()
        self.assets_note.configure(text=message)
        self.assets_download.update_label("重试")
        self.assets_download.pack(side="left", before=self.assets_readme)
        if self.assets_offer.winfo_manager():
            self.assets_later.pack(side="left")

    def tracking_notice(self, message):
        self.status_notice_until = perf_counter() + 12
        self.status.set(message)

    def retry_worker(self):
        if self.worker.retry():
            self.retry_tracking.pack_forget()
        else:
            self.tracking_notice("定位尚未退出，请稍后重试")

    def reset_minimap_calibration(self):
        self.worker.calibration_reset.set()

    def resume_optional(self, feature):
        self.worker.resume_sampling.put(feature)
        self.sampling_notices[:] = [notice for notice in self.sampling_notices
                                    if not notice.startswith(feature)]
        self.status.set(self.status.get())

    def save_diagnostic(self):
        try:
            from .diagnose import export
            snapshot = self.worker.diagnostic_snapshot
            if snapshot is None:
                self.tracking_notice("暂无定位诊断")
                return
            folder = export(snapshot)
        except Exception:
            logging.exception("保存诊断失败")
            self.tracking_notice("保存诊断失败，请查看日志")
            return
        screenshot = "只含小地图截图，不含 UID" if snapshot[0] is not None else "无小地图截图"
        self.tracking_notice(f"已保存诊断到 {folder}（{screenshot}），可以发给作者")
        try:
            os.startfile(folder)
        except Exception:
            logging.exception("打开诊断目录失败")

    def expire_search_hint(self, now):
        if self.last_searching_frame is not None and now - self.last_searching_frame >= 60:
            self.searching_since = self.last_searching_frame = None
            self.diagnostic_buttons.pack_forget()

    def search_hint(self, fix, state, now):
        self.expire_search_hint(now)
        if state == FOG_STATE:
            self.searching_since = self.last_searching_frame = None
            self.diagnostic_buttons.pack_forget()
            return "当前位置在小地图上还没探索，探索后才能定位"
        snapshot = getattr(self.worker, "diagnostic_snapshot", None)
        foreground = snapshot is not None and snapshot[1]
        waiting = state == "搜索中" or (state == "小地图不可见" and foreground)
        if fix or state in ("未找到游戏", "已选窗口已关闭", "目标窗口不可见"):
            self.searching_since = self.last_searching_frame = None
        elif waiting:
            if self.searching_since is None:
                self.searching_since = now
            self.last_searching_frame = now
        elif (self.searching_since is not None
              and self.last_searching_frame - self.searching_since < 15
              and now - self.last_searching_frame > .65):
            self.searching_since = None
        stuck = (self.searching_since is not None
                 and self.last_searching_frame - self.searching_since >= 15)
        if not stuck:
            self.diagnostic_buttons.pack_forget()
            return None
        if not self.diagnostic_buttons.winfo_manager():
            self.diagnostic_buttons.pack(side="right", padx=4, before=self.status_label)
        if self.choice != "auto":
            hint = "请切回「自动」"
        elif snapshot is None or not snapshot[2] or snapshot[3].get("circle") is None:
            hint = "请露出小地图"
        else:
            hint = "请关闭 HDR/滤镜并恢复缩放"
        return f"{hint}；仍不行请点「保存诊断」发给作者"

    def poll(self):
        try:
            for event, payload in self.worker.drain():
                if event == "roi":
                    self.overlay_snapshot = payload
                elif event == "assets_missing":
                    self.show_assets(payload)
                    if self.maps:
                        # Local maps remain usable while the download is offered.
                        self.assets_later.pack(side="left")
                        tiles_missing = any(tile["missing"] for tile in payload["tiles"].values())
                        self.assets_offer.update_label("下载地图素材" if tiles_missing else "下载点位")
                        self.assets_offer.pack(side="left")
                elif event == "assets_progress":
                    self.asset_progress(*payload)
                elif event == "assets_error":
                    self.asset_error(payload)
                elif event == "assets_ready":
                    clear_tiles()
                    clear_region_render_cache()
                    self.map_cache = self.explore_draw_key = None
                    self.overlay_revision += 1
                    if payload:
                        self.asset_error(payload)
                        self.tracking_notice(payload)
                    else:
                        self.assets_busy = False
                        self.assets_card.place_forget()
                        self.assets_offer.pack_forget()
                        self.assets_bar.pack_forget()
                        self.assets_note.pack_forget()
                        self.assets_cancel.pack_forget()
                        self.assets_download.update_label("下载素材")
                        self.assets_download.pack(side="left", before=self.assets_readme)
                    pin.cache_clear()
                    if self.lan:
                        self.lan.refresh_tiles()
                        self.lan.refresh_icons()
                    self.pin_images.clear()
                    self.dirty_layers = True
                    self.request_draw()
                    self.offer_region_assets()
                elif event == "regions_ready":
                    self.map_cache = None
                    self.overlay_revision += 1
                    self.dirty_layers = True
                    self.request_draw()
                    self.offer_region_assets()
                elif event == "maps":
                    clear_tiles()
                    self.maps = payload
                    self.offer_region_assets()
                    if self.lan:
                        self.lan.refresh_tiles()
                    self.marker_view = None
                    self.map_cache = None
                    if self.choice == "auto" and self.region not in self.maps and self.maps:
                        self.set_region(next(iter(self.maps)))
                    self.request_draw()
                elif event == "pois":
                    self.pois = payload
                    self.explore_playable.clear()
                    self.explore_info_key = None
                    self.refresh_extras()
                    self.dirty_layers = True
                    self.request_draw()
                elif event == "status":
                    if payload != "正在校准小地图" or perf_counter() >= self.status_notice_until:
                        self.status.set(payload)
                elif event == "worker_failed":
                    self.status.set(payload)
                    self.retry_tracking.pack(side="right", padx=4)
                elif event == "tracking_notice":
                    self.tracking_notice(payload)
                elif event == "region_unavailable":
                    generation, region = payload
                    if generation == self.generation and self.choice == region:
                        self.region_picker.set("auto")
                        self.choose("auto")
                        if self.region not in self.maps and self.maps:
                            self.set_region(next(iter(self.maps)))
                        self.tracking_notice(f"「{REGIONS.get(region, region)}」地图未加载，已切回「自动」")
                elif event == "sampling_paused":
                    self.sampling_notices.append(payload)
                    self.status.set(self.status.get())
                elif event == "loading":
                    self.show_loading(payload)
                elif event == "sweep_fix":
                    generation, fix, mounted, pressed, sampled = payload
                    radius = self.sweep.mount_radius if mounted else self.sweep.foot_radius
                    if generation == self.generation and self.sweep.record(
                            fix.region, fix.x, fix.y, mono=sampled, scan_triggered=pressed, radius_m=radius):
                        self.sweep_changed()
                elif event == "sweep_catch":
                    self.record_catch(*payload)
                elif event == "auto_done":
                    self.mark_auto_done(*payload)
                elif event == "frame":
                    generation, fix, state, elapsed, fps, heading = payload
                    if generation != self.generation:
                        continue
                    old_position = (self.fix.region, self.fix.x, self.fix.y) if self.fix else None
                    new_position = (fix.region, fix.x, fix.y) if fix else None
                    if old_position != new_position or self.heading != heading:
                        self.request_draw()
                    if fix:
                        previous = self.fix
                        self.set_region(fix.region)
                        if previous is None and self.follow:
                            self.center = (fix.x, fix.y)
                        if previous is None and self.preview_zoom and not self.follow:
                            self.zoom = self.preview_zoom
                            self.preview_zoom = None
                        if state == "已定位" and (not self.trail or self.trail[-1] != (fix.x, fix.y)):
                            self.trail.append((fix.x, fix.y))
                            self.request_draw()
                    elif self.fix:
                        self.preview_zoom = self.zoom
                        self.trail.clear()
                    self.fix, self.heading = fix, heading
                    self.record_explore(fix, state)
                    if fix and self.follow:
                        self.preview_zoom = None
                    level = "ok" if state == "已定位" else (
                        "wait" if state == FOG_STATE or state.startswith(("跟踪中", "搜索中")) else "off")
                    self.chip.update_state(state, level)
                    score = f"匹配 {fix.score:.2f}  ·  " if fix else ""
                    now = perf_counter()
                    hint = self.search_hint(fix, state, now)
                    if now >= max(self.route_limit_until, self.status_notice_until):
                        self.status.set(hint or f"{REGIONS.get(self.region, '地图')}  ·  {score}{fps:.1f} 帧/秒")
            now = perf_counter()
            self.expire_search_hint(now)
            self.refresh_explore(now)
            if self.sweep.ensure_fresh_day():
                self.sweep_changed()
            if self.current_tab == "sweep" and now >= self.sweep_list_next:
                self.sweep_list_next = now + 1
                self.refresh_sweep_ui()
            self.poll_overlay(now)
            self.poll_lan(now)
            self.poll_update()
            self.poll_migration()
            if (self.migration_card is not None and not self.migration_card_manual
                    and self.store.has_progress()):
                self.close_migration_card()
            if self.current_tab == "nearby":
                self.refresh_nearby()
            if self.fix and self.follow:
                dx, dy = self.fix.x-self.center[0], self.fix.y-self.center[1]
                if dx or dy:
                    if math.hypot(dx, dy)*self.view_zoom() < .8:
                        self.center = self.fix.x, self.fix.y
                    else:
                        self.center = self.center[0]+dx*.33, self.center[1]+dy*.33
                    self.request_draw()
            if getattr(self, "draw_deferred", False) and self.root.state() != "iconic":
                self.request_draw()
        finally:
            self.poll_timer = self.root.after(40, self.poll)

    def request_draw(self):
        if getattr(self, "draw_deferred", False) and self.root.state() == "iconic":
            return
        if not self.draw_pending:
            self.draw_pending = True
            self.draw_timer = self.root.after_idle(self.draw)

    def draw_map(self, data, width, height, zoom):
        c = self.canvas
        if not data:
            c.itemconfigure(self.map_item, image="")
            self.map_cache = None
            return
        margin = 72
        version, cells = self.visible_coverage(self.region)
        sweep_version, mask, uncovered = self.sweep_view(self.region)
        layers = self.region_layers()
        key = data, width, height, zoom, self.region, version, sweep_version, C.name, layers
        cached = self.map_cache
        if cached and cached[0] == key:
            dx = (cached[1][0]-self.center[0])*zoom
            dy = (cached[1][1]-self.center[1])*zoom
            if max(abs(dx), abs(dy)) <= margin-2:
                c.coords(self.map_item, cached[2]+round(dx), cached[3]+round(dy))
                return
        visible = viewport_image(data, self.center, zoom, width+margin*2, height+margin*2,
                                 mask, C.name, uncovered if zoom <= .2 else (),
                                 region=self.region, region_layers=layers)
        if visible:
            image, x, y = visible
            tint_image(image, cells, self.center, zoom, width+margin*2, height+margin*2, (x, y), C.EXPLORED)
            self.map_photo = ImageTk.PhotoImage(image, master=self.root)
            c.itemconfigure(self.map_item, image=self.map_photo)
            c.coords(self.map_item, x-margin, y-margin)
            self.map_cache = key, self.center, x-margin, y-margin
        else:
            c.itemconfigure(self.map_item, image="")
            self.map_cache = None

    def draw(self):
        self.draw_pending = False
        # Keep the invalidation pending until the window can paint again.
        self.draw_deferred = self.root.state() == "iconic"
        if self.draw_deferred:
            return
        c = self.canvas
        width, height = c.winfo_width(), c.winfo_height()
        if min(width, height) <= 1:
            return
        zoom = self.view_zoom()
        view = self.region, self.center, zoom, width, height
        changed_view = view != self.marker_view
        coverage_key = (self.visible_coverage(self.region)[0], self.sweep_view(self.region)[0], C.name,
                        self.region_layers())
        if changed_view or coverage_key != self.explore_draw_key:
            self.draw_map(self.maps.get(self.region), width, height, zoom)
            self.explore_draw_key = coverage_key

        def screen(x, y):
            return screen_point(x, y, self.center, zoom, width, height)

        if changed_view or self.dirty_layers:
            self.draw_pins(screen, width, height, zoom)
            c.delete("catch-marker")
            for entry in self.visible_catches(self.region):
                x, y = screen(entry["x"], entry["y"])
                c.create_polygon(x, y-7, x+7, y, x, y+7, x-7, y,
                                 fill=C.SWEEP, outline=C.CANVAS, tags="catch-marker")
            self.marker_view = view
            self.dirty_layers = False
            scale_key = self.region, zoom, C.name
            if self.scale_key != scale_key:
                self.scale_photo = ImageTk.PhotoImage(scale_pill(*scale_key), master=self.root)
                c.itemconfigure(self.scale_item, image=self.scale_photo)
                self.scale_key = scale_key
            c.coords(self.scale_item, 10, height-9)
            c.tag_raise("scale")
            c.tag_raise(self.tooltip_box)
            c.tag_raise(self.tooltip)

        if changed_view or self.drawings_dirty:
            self.draw_drawings(screen)
        self.draw_trail(screen)
        if self.done_flash and self.done_flash[0] == self.region:
            _, point = self.done_flash
            x, y = screen(point.x, point.y)
            c.coords(self.done_ring, x-18, y-18, x+18, y+18)
            c.itemconfigure(self.done_ring, outline=C.ACCENT, state="normal")
            c.tag_raise(self.done_ring)
        else:
            c.itemconfigure(self.done_ring, state="hidden")
        if self.fix and self.fix.region == self.region:
            x, y = screen(self.fix.x, self.fix.y)
            step = None if self.heading is None else round(self.heading/5) % 72
            if step not in self.player_photos:
                self.player_photos[step] = ImageTk.PhotoImage(player_marker(step), master=self.root)
            c.itemconfigure(self.player, image=self.player_photos[step], state="normal")
            c.coords(self.player, x, y)
            c.tag_raise(self.player)
            c.tag_raise("scale")
            c.tag_raise(self.tooltip_box)
            c.tag_raise(self.tooltip)
        else:
            c.itemconfigure(self.player, state="hidden")

    # —— 画线（玩家自己的跟跑路线）——
    def map_coords(self, event):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.view_zoom()
        return self.clamped(self.center[0]+(event.x-width/2)/zoom, self.center[1]+(event.y-height/2)/zoom)

    def drawings(self, region=None):
        return self.store.data["drawings"].setdefault(region or self.region, [])

    def toggle_draw_mode(self):
        if self.draw_mode:
            self.set_draw_mode(None)
        else:
            self.set_draw_mode("pen")

    def set_draw_mode(self, mode):
        self.draw_mode = mode
        self.stroke = self.straight_anchor = None
        self.stroke_corners = set()
        self.clear_stroke_preview()
        self.draw_button.update_label("✏ 画线中" if mode else "✏ 画线", bool(mode))
        if mode:
            self.hide_tooltip()
            self.build_draw_palette()
            self.draw_palette.place(x=10, y=10)
            self.draw_palette.lift()
            self.canvas.configure(cursor="pencil" if mode == "pen" else "X_cursor")
            self.status.set("画线模式：按住左键拖动画线，右键拖动平移，滚轮缩放；Ctrl+Z 撤销")
        else:
            if getattr(self, "draw_palette", None) is not None:
                self.draw_palette.place_forget()
            self.canvas.configure(cursor="")
        self.paint_palette()

    def build_draw_palette(self):
        if getattr(self, "draw_palette", None) is not None:
            return
        bar = self.draw_palette = tk.Frame(self.canvas, bg=C.PANEL, highlightthickness=1,
                                          highlightbackground=C.BORDER, padx=8, pady=6)
        ttk.Label(bar, text="按住 Shift 画直线", style="Muted.TLabel",
                  background=C.PANEL).pack(anchor="w", pady=(0, 3))
        self.swatches = []
        for color in DRAW_COLORS:
            swatch = tk.Canvas(bar, width=26, height=26, bg=C.PANEL, highlightthickness=0, cursor="hand2")
            swatch.pack(side="left", padx=2)
            swatch.bind("<Button-1>", lambda _, value=color: self.pick_color(value))
            self.swatches.append((swatch, color))
        self.eraser_button = Pill(bar, lambda: self.set_draw_mode("pen" if self.draw_mode == "eraser" else "eraser"),
                                  "橡皮擦", compact=True, background=C.PANEL)
        self.eraser_button.pack(side="left", padx=(8, 4))
        Pill(bar, self.undo_drawing, "↶ 撤销", compact=True, background=C.PANEL).pack(side="left", padx=4)
        Pill(bar, self.clear_drawings, "清空本图", compact=True, kind="danger", background=C.PANEL).pack(side="left", padx=4)
        Pill(bar, lambda: self.set_draw_mode(None), "完成", compact=True, kind="primary",
             background=C.PANEL).pack(side="left", padx=(4, 0))

    def paint_palette(self):
        for swatch, color in getattr(self, "swatches", ()):
            swatch.delete("all")
            selected = color == self.pen_color and self.draw_mode == "pen"
            if selected:
                swatch.create_oval(1, 1, 25, 25, outline=C.TEXT, width=2)
            swatch.create_oval(5, 5, 21, 21, fill=color, outline="#10151F", tags=("fixed-color",))
        if getattr(self, "eraser_button", None) is not None:
            self.eraser_button.update_label("橡皮擦", self.draw_mode == "eraser")

    def pick_color(self, color):
        self.pen_color = color
        self.set_draw_mode("pen")

    def pan_drag(self, event):
        if not self.pan_origin:
            return
        x, y, start_x, start_y, zoom = self.pan_origin
        self.follow = False
        self.update_follow()
        self.center = self.clamped(start_x-(event.x-x)/zoom, start_y-(event.y-y)/zoom)
        self.request_draw()

    def start_straight_segment(self, _):
        if self.stroke is not None and self.straight_anchor is None:
            self.straight_anchor = len(self.stroke) - 1

    def end_straight_segment(self, _=None):
        if self.stroke is not None and self.straight_anchor is not None:
            self.stroke_corners.update((self.straight_anchor, len(self.stroke) - 1))
            self.straight_anchor = None

    def extend_stroke(self, event):
        if not self.stroke:
            return
        point = list(self.map_coords(event))
        if getattr(event, "state", 0) & 1:
            self.start_straight_segment(event)
            self.stroke[self.straight_anchor + 1:] = [point]
        else:
            self.end_straight_segment()
            if math.dist(point, self.stroke[-1]) * self.view_zoom() < 2:
                return
            self.stroke.append(point)
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.view_zoom()
        coords = [v for p in self.stroke for v in screen_point(*p, self.center, zoom, width, height)]
        c = self.canvas
        if not self.stroke_items:
            self.stroke_items = [c.create_line(*coords, fill="#10151F", width=7, capstyle="round",
                                               joinstyle="round"),
                                 c.create_line(*coords, fill=self.pen_color, width=4, capstyle="round",
                                               tags=("fixed-color",),
                                               joinstyle="round")]
        else:
            for item in self.stroke_items:
                c.coords(item, *coords)

    def clear_stroke_preview(self):
        for item in self.stroke_items:
            self.canvas.delete(item)
        self.stroke_items = []

    def show_route_limit(self):
        self.route_limit_until = perf_counter() + 3
        self.status.set(ROUTE_LIMIT_NOTICE)

    def finish_stroke(self):
        self.end_straight_segment()
        points, self.stroke = self.stroke, None
        self.clear_stroke_preview()
        if len(self.drawings()) >= MAX_STROKES:
            self.show_route_limit()
            return
        stroke = new_stroke(points, self.pen_color, self.view_zoom(), self.stroke_corners)
        if stroke:
            self.drawings().append(stroke)
            self.drawing_undo.append(("add", self.region, stroke))
            self.drawings_changed()

    def erase_at(self, event):
        items = self.canvas.find_overlapping(event.x-4, event.y-4, event.x+4, event.y+4)
        hit = {item for item in items}
        for stroke_id, (shadow, line) in list(self.drawing_items.items()):
            if shadow in hit or line in hit:
                strokes = self.drawings()
                index = next((i for i, s in enumerate(strokes) if s["id"] == stroke_id), None)
                if index is not None:
                    self.drawing_undo.append(("delete", self.region, strokes[index], index))
                    del strokes[index]
                    self.drawings_changed()
                return

    def clear_drawings(self):
        strokes = self.drawings()
        if not strokes:
            return
        self.drawing_undo.append(("clear", self.region, list(strokes)))
        strokes.clear()
        self.drawings_changed()
        self.status.set("已清空本图的线；Ctrl+Z 可撤销")

    def undo_drawing(self):
        if not self.drawing_undo:
            self.status.set("没有可以撤销的画线操作")
            return "break"
        action = self.drawing_undo.pop()
        kind, region = action[0], action[1]
        strokes = self.drawings(region)
        if kind == "add":
            strokes[:] = [s for s in strokes if s["id"] != action[2]["id"]]
        elif kind == "delete":
            strokes.insert(min(action[3], len(strokes)), action[2])
        elif kind == "clear":
            strokes[:] = action[2] + strokes
        self.drawings_changed()
        return "break"

    def drawings_changed(self):
        self.drawings_dirty = True
        self.overlay_revision += 1
        self.schedule_save()
        self.request_draw()

    def draw_drawings(self, screen):
        """把本区域的线画到画布上：深色描边 + 彩色主线 + 末端箭头，位于底图之上、点位之下。"""
        c = self.canvas
        strokes = {s["id"]: s for s in self.drawings() if len(s.get("points", ())) >= 2}
        for stroke_id in list(self.drawing_items):
            if stroke_id not in strokes:
                for item in self.drawing_items.pop(stroke_id):
                    c.delete(item)
        for stroke_id, stroke in strokes.items():
            coords = [v for p in stroke["points"] for v in screen(*p)]
            if stroke_id not in self.drawing_items:
                shadow = c.create_line(*coords, fill="#10151F", width=7, capstyle="round", joinstyle="round",
                                       arrow="last", arrowshape=(14, 16, 7), tags=("drawing",))
                line = c.create_line(*coords, fill=stroke["color"], width=4, capstyle="round",
                                     joinstyle="round", arrow="last", arrowshape=(12, 14, 5),
                                     tags=("drawing", "fixed-color"))
                self.drawing_items[stroke_id] = (shadow, line)
            else:
                for item in self.drawing_items[stroke_id]:
                    c.coords(item, *coords)
        for shadow, line in self.drawing_items.values():
            c.tag_raise(shadow, self.map_item)
            c.tag_raise(line, shadow)
        self.drawings_dirty = False

    def draw_trail(self, screen):
        """轨迹分段画，越旧越暗，像渐隐。"""
        c = self.canvas
        points = [screen(*p) for p in self.trail]
        segments = max(0, len(points)-1)
        while len(self.trail_items) < segments:
            item = c.create_line(0, 0, 0, 0, width=3, capstyle="round", joinstyle="round")
            c.tag_lower(item, self.ring)
            self.trail_items.append(item)
        for i, item in enumerate(self.trail_items):
            if i < segments:
                shade = TRAIL_COLORS[min(len(TRAIL_COLORS)-1, (i+1)*len(TRAIL_COLORS)//max(1, segments))]
                c.coords(item, *points[i], *points[i+1])
                c.itemconfigure(item, fill=shade, state="normal")
            else:
                c.itemconfigure(item, state="hidden")

    def visible_pins(self, region, center, zoom, width, height, selected=None):
        index = self.pois.get(region)
        extras = self.extra_points(region)
        done = self.store.done(region)
        filters = self.store.data["filters"]
        allowed = self.search_allowed_ids if region == self.region else None
        if index is None and allowed is not None:
            index = POIIndex(())
        if index:
            points = index.visible(center, zoom, width, height, filters, done,
                                   self.hide_done.get(), extras, selected, allowed)
        else:
            points = [p for p in extras if enabled(p.category, filters) or p == selected]
        return points, done

    def draw_pins(self, screen, width, height, zoom):
        c = self.canvas
        points, done = self.visible_pins(self.region, self.center, zoom, width, height, self.selected)
        existing = {p.id: item for item, p in self.pin_items.items()}
        self.pin_items = {}
        for p in points:
            photo = self.pin_image(p.category, p.id in done)
            item = existing.pop(p.id, None)
            x, y = screen(p.x, p.y)
            if item is None:
                item = c.create_image(x, y, image=photo, tags=("pin",))
                c.tag_lower(item, self.ring)
            else:
                c.coords(item, x, y)
                if c.itemcget(item, "image") != str(photo):
                    c.itemconfigure(item, image=photo)
            self.pin_items[item] = p
        for item in existing.values():
            c.delete(item)
        if self.selected in points:
            x, y = screen(self.selected.x, self.selected.y)
            c.coords(self.ring, x-13, y-13, x+13, y+13)
            c.itemconfigure(self.ring, state="normal")
        else:
            c.itemconfigure(self.ring, state="hidden")

    def cancel_timers(self, event):
        if event.widget is not self.root:
            return
        for name in ("poll_timer", "draw_timer", "save_pending", "migration_notice_timer",
                     "done_feedback_timer", "hotkey_hint_timer", "startup_style_timer",
                     "startup_guard_timer", "update_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                self.root.after_cancel(timer)
                setattr(self, name, None)

    def close(self):
        if self.lan:
            self.lan.stop(wait=False)
            self.drain_lan_actions(128)
        if self.lan_start is not None:
            def stop_after_start(future):
                if not future.cancelled() and future.exception() is None:
                    future.result()[0].stop(wait=False)
            self.lan_start.add_done_callback(stop_after_start)
        # 记下当前区域的缩放（主窗口 + 悬浮窗），下次进入该区域时沿用
        if self.region in REGIONS:
            self.store.data["zooms"]["main"][self.region] = self.zoom
            self.store.data["zooms"]["overlay"][self.region] = self.overlay.settings["zoom"]
        if self.save_pending is not None:
            self.root.after_cancel(self.save_pending)
        try:
            self.flush_store()
        except OSError:
            logging.exception("关闭时保存进度失败")
        try:
            self.save_explore(perf_counter(), "all")
        except OSError:
            logging.exception("关闭时保存探索记录失败")
        try:
            save({**self.settings, "geometry": self.root.geometry(),
                  "zoom": round(self.zoom, 4), "region": self.choice, "last_region": self.region})
        except OSError:
            logging.exception("保存设置失败")
        self.worker.stop.set()
        self.worker.cancel_asset_download()
        self.root.destroy()
