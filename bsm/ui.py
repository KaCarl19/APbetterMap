from collections import Counter, deque
from concurrent.futures import Future
from itertools import chain
import logging
import math
import os
from pathlib import Path
from queue import Empty
from threading import Thread
from time import perf_counter, time
import tkinter as tk
from tkinter import messagebox, ttk
import webbrowser

import cv2
from PIL import Image, ImageTk

from .autoswitch import AutoSprint, AutoSwitcher, is_elevated_mismatch
from .capture import (ancestor, foreground, is_window, mouse_down, set_foreground, show_window,
                      suppress_startup_activation)
from .config import save
from .hotkey import GlobalHotkey, parse_hotkey
from .imageio import imread_any
from .kibo_catch import CatchMonitor
from .mapdata import clear_tiles, REGIONS, ROOT, SIZE
from .mount import MountState
from .overlay import OverlayWindow, WARNING
from .poi import Point, direction, enabled
from .render import (METERS_PER_PIXEL, pin, player_marker, scale_pill, screen_point,
                     viewport_image)
from .store import DRAW_COLORS, MAX_STROKES, ROUTE_LIMIT_NOTICE, UserStore, overlay_defaults
from .drawing import new_stroke
from .sweep import (SWEEP_FOOT_RADIUS_METERS, SWEEP_RADIUS_METERS, SweepTracker,
                    delete_catch_image, save_catch_image)
from .theme import C, apply_theme, dark_title, recolor, set_noactivate, set_palette
from . import widgets
from .widgets import (DarkList, Pill, Row, SearchField, Segmented, StatusChip, layer_groups, rounded,
                      rounded_coords)

CHOICES = {"auto": "自动", **REGIONS}
TRAIL_COLORS = ("#5B4A35", "#7D6440", "#A2814B", "#C9A15A", "#EBC57A")
TABS = (("layers", "图层"), ("search", "搜索"), ("nearby", "附近"), ("markers", "标记"), ("sweep", "扫图"))
ASSETS_README = "https://github.com/KaCarl19/APbetterMap#素材来源与免责声明"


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


def nearest_done_candidate(index, fix, region, filters, done):
    meters = METERS_PER_PIXEL.get(region)
    if index is None or fix is None or fix.region != region or meters is None:
        return None
    nearby = index.nearby(fix.x, fix.y, {**filters, "自定义标记": False}, done, limit=1)
    if nearby:
        point, pixels, _ = nearby[0]
        distance = pixels * meters
        if distance <= DONE_RADIUS_METERS:
            return point, distance
    return None


class MapWindow:
    def __init__(self, root, settings, worker, lan_factory, hotkey, done_hotkey=None, sweep_hotkey=None):
        self.root, self.settings, self.worker = root, settings, worker
        self.store = UserStore()
        self.sweep_draw_key = None
        self.hotkey = hotkey
        self.done_hotkey = done_hotkey if done_hotkey is not None else GlobalHotkey(binding_id=2)
        self.sweep_hotkey = sweep_hotkey
        self.last_hotkey_mark = self.done_flash = self.done_feedback_timer = None
        self.overlay = OverlayWindow(root, self.store.data["overlay"], self.overlay_changed)
        self.overlay.lines = lambda region: self.store.data["drawings"].get(region, ())
        self.overlay_snapshot = (None, None, None)
        self.overlay_revision = 0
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
        self.lan_sweep_dirty = True
        self.lan_state = None
        self.lan_published = 0
        self.sweep = SweepTracker.from_data(self.store.data.get("sweep"))
        if self.sweep.to_data() != self.store.data.get("sweep"):
            self.store.data["sweep"] = self.sweep.to_data()
            self.schedule_save()
        self.sweep_day_checked = perf_counter()
        self.sweep_stats_key = None
        self.sweep_stats = None
        self.last_sweep_list = 0
        self.sweep_list_view = None
        self.autoswitch = AutoSwitcher(self.sweep.switch_keys, self.sweep.switch_interval)
        self.autosprint = AutoSprint()
        self.mount_state = MountState()
        self.catch_monitor = CatchMonitor()
        self.last_located_fix = None
        self.catch_items = []
        self.catch_gallery = None
        self._gallery_photo = None
        self._gallery_items = []
        self.elevated_warn_checked = 0.0
        self.elevated_mismatch = False
        self._sync_worker_sweep_flag()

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
        self.sweep_button = Pill(actions, self.toggle_sweep, "◎ 扫图", compact=True)
        self.sweep_button.pack(side="left", padx=(6, 0))
        self.update_sweep_button()
        self.update_follow()
        appearance = ttk.Frame(top)
        self.lan_button = Pill(appearance, self.toggle_lan, "📱 手机", compact=True)
        self.lan_button.pack(side="left", padx=(0, 4))
        self.theme_button = Pill(appearance, self.toggle_theme, compact=True)
        self.theme_button.pack(side="left", padx=(0, 8))
        self.update_theme_button()
        overlay_actions = ttk.Frame(top)
        self.overlay_button = Pill(overlay_actions, self.open_overlay_card, "🗗 悬浮窗", compact=True)
        self.overlay_button.pack(side="left", padx=(0, 4))
        self.topmost_button = Pill(overlay_actions, self.toggle_topmost, "📌 置顶", compact=True)
        self.topmost_button.pack(side="left", padx=(0, 4))
        self.topmost_button.update_label("📌 置顶", self.store.data["main_topmost"])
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
        self.done_feedback = tk.StringVar()
        display = tk.StringVar(value=self.status.get())

        def update_status(*_):
            display.set(self.done_feedback.get() or self.status.get())

        self.status.trace_add("write", update_status)
        self.done_feedback.trace_add("write", update_status)
        status_bar = tk.Frame(root, bg=C.STATUS)
        status_bar.pack(side="bottom", fill="x")
        tk.Frame(status_bar, height=1, bg=C.BORDER).pack(fill="x")
        ttk.Label(status_bar, textvariable=display, padding=(10, 4), style="Status.TLabel").pack(
            side="left")
        self.lan_status = tk.StringVar()
        ttk.Label(status_bar, textvariable=self.lan_status, style="Status.TLabel").pack(side="left")
        self.lan_link_button = Pill(status_bar, lambda: self.show_lan_links(self.lan_urls),
                                    "手机链接", compact=True, background=C.STATUS)
        self.sweep_status = tk.StringVar()
        ttk.Label(status_bar, textvariable=self.sweep_status, style="Status.TLabel").pack(side="left")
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
        root.bind("<KeyPress-s>", self.sweep_key)
        root.bind("<KeyPress-S>", self.sweep_key)
        root.bind("<space>", self.done_space)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.callback_error
        root.after(40, self.poll)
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
        self.sweep_tab = ttk.Frame(self.pages)
        self.tab_frames = {"layers": self.layers, "search": self.search_tab,
                           "nearby": self.nearby_tab, "markers": self.marker_tab,
                           "sweep": self.sweep_tab}
        self.current_tab = None

        self.hide_done = tk.BooleanVar(value=self.store.data["hide_done"])
        self.filters = DarkList(self.layers, self.click_filter, self.pin_image)

        self.query = tk.StringVar()
        self.search_box = SearchField(self.search_tab, self.query, "搜索点位名称或分类…")
        self.search_box.pack(fill="x", pady=(0, 8))
        self.search_entry = self.search_box.entry
        self.search_list = self.make_list(self.search_tab)
        self.query.trace_add("write", lambda *_: self.refresh_search())
        self.search_entry.bind("<Return>", lambda _: self.jump_first())
        self.nearby_label = ttk.Label(self.nearby_tab, style="Muted.TLabel")
        self.nearby_label.pack(anchor="w", pady=(0, 6))
        self.nearby_list = self.make_list(self.nearby_tab)
        self.add_marker_button = Pill(self.marker_tab, lambda: self.edit_marker(*self.center),
                                      "＋ 在视图中心添加标记", kind="primary")
        self.add_marker_button.pack(fill="x", pady=(0, 8))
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
        progress_row = ttk.Frame(self.marker_tab)
        progress_row.pack(fill="x", side="bottom", pady=(8, 0))
        Pill(progress_row, self.export_progress, "⇩ 导出进度").pack(side="left")
        Pill(progress_row, self.import_progress, "⇧ 导入进度").pack(side="left", padx=6)

        sweep_actions = ttk.Frame(self.sweep_tab)
        sweep_actions.pack(fill="x", pady=(0, 2))
        self.sweep_toggle_btn = Pill(sweep_actions, self.toggle_sweep, "开启扫图", kind="primary")
        self.sweep_toggle_btn.pack(side="left")
        self.sweep_vis_btn = Pill(sweep_actions, self.toggle_sweep_visibility, "● 覆盖显示", compact=True)
        self.sweep_vis_btn.pack(side="left", padx=4)
        self.sweep_clear_btn = Pill(sweep_actions, self.confirm_clear_sweep_region, "清空本图", kind="danger", compact=True)
        self.sweep_clear_btn.pack(side="right")

        ttk.Label(self.sweep_tab, text="每日 04:00 自动刷新", style="Muted.TLabel",
                  font=("Microsoft YaHei UI", 8)).pack(anchor="e", pady=(0, 4))

        sweep_mode_row = ttk.Frame(self.sweep_tab)
        sweep_mode_row.pack(fill="x", pady=(0, 5))
        ttk.Label(sweep_mode_row, text="15秒扫描 · 按1/2/3触发", style="Muted.TLabel").pack(side="left")
        self.sweep_cd_text = tk.StringVar(value="就绪")
        ttk.Label(sweep_mode_row, textvariable=self.sweep_cd_text, style="Muted.TLabel").pack(side="right")

        sweep_switch_row = ttk.Frame(self.sweep_tab)
        sweep_switch_row.pack(fill="x", pady=(0, 2))
        self.auto_switch_btn = Pill(sweep_switch_row, self.toggle_auto_switch, "○ 自动切人", compact=True)
        self.auto_switch_btn.pack(side="left")
        Pill(sweep_switch_row, lambda: self.adjust_switch_interval(-0.5), "−", compact=True).pack(
            side="left", padx=(6, 2))
        self.switch_interval_text = tk.StringVar()
        ttk.Label(sweep_switch_row, textvariable=self.switch_interval_text, style="Muted.TLabel").pack(
            side="left", padx=2)
        Pill(sweep_switch_row, lambda: self.adjust_switch_interval(0.5), "+", compact=True).pack(
            side="left", padx=(2, 0))
        sweep_sprint_row = ttk.Frame(self.sweep_tab)
        sweep_sprint_row.pack(fill="x", pady=(2, 2))
        self.auto_sprint_btn = Pill(sweep_sprint_row, self.toggle_auto_sprint, "○ 自动冲刺", compact=True)
        self.auto_sprint_btn.pack(side="left")
        self.mount_state_text = tk.StringVar(value="未开启")
        ttk.Label(sweep_sprint_row, textvariable=self.mount_state_text, style="Muted.TLabel").pack(side="right")
        self.sweep_switch_hint = tk.StringVar(value="仅骑乘且游戏前台已定位触发 · Ctrl+Alt+S 急停")
        ttk.Label(self.sweep_tab, textvariable=self.sweep_switch_hint, style="Muted.TLabel",
                  font=("Microsoft YaHei UI", 8)).pack(anchor="w", pady=(0, 5))

        catch_card = tk.Frame(self.sweep_tab, bg=C.FIELD, highlightthickness=1, highlightbackground=C.BORDER)
        catch_card.pack(fill="x", pady=(0, 6))
        self.catch_summary_var = tk.StringVar()
        tk.Label(catch_card, textvariable=self.catch_summary_var, bg=C.FIELD, fg=C.TEXT, anchor="w",
                 justify="left", font=("Microsoft YaHei UI", 9)).pack(fill="x", padx=8, pady=(6, 4))
        catch_btns = tk.Frame(catch_card, bg=C.FIELD)
        catch_btns.pack(fill="x", padx=6, pady=(0, 4))
        Pill(catch_btns, lambda: self.manual_add_catch(prefix="异色", shiny=False), "+ 异色",
             compact=True, background=C.FIELD).pack(side="left", padx=(0, 3))
        Pill(catch_btns, lambda: self.manual_add_catch(prefix="星彩", shiny=False), "+ 星彩",
             compact=True, background=C.FIELD).pack(side="left", padx=(0, 3))
        Pill(catch_btns, lambda: self.manual_add_catch(prefix="", shiny=True), "+ 闪光",
             compact=True, background=C.FIELD).pack(side="left", padx=(0, 3))
        Pill(catch_btns, self.undo_last_catch, "撤销", compact=True, background=C.FIELD).pack(side="right")
        catch_view_row = tk.Frame(catch_card, bg=C.FIELD)
        catch_view_row.pack(fill="x", padx=6, pady=(0, 6))
        self.catch_gallery_btn = Pill(catch_view_row, self.open_catch_gallery, "📷 查看截图",
                                      compact=True, background=C.FIELD)
        self.catch_gallery_btn.pack(side="left")
        Pill(catch_view_row, self.open_catch_folder, "截图目录",
             compact=True, background=C.FIELD).pack(side="right")

        sweep_card = tk.Frame(self.sweep_tab, bg=C.FIELD, highlightthickness=1, highlightbackground=C.BORDER)
        sweep_card.pack(fill="x", pady=(0, 6))
        self.sweep_summary = tk.StringVar()
        tk.Label(sweep_card, textvariable=self.sweep_summary, bg=C.FIELD, fg=C.TEXT, anchor="w",
                 justify="left", font=("Microsoft YaHei UI", 9)).pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(sweep_card, text="骑乘100米 / 步行35米 · 按1/2/3或每15秒标记",
                 bg=C.FIELD, fg=C.MUTED, anchor="w", justify="left",
                 font=("Microsoft YaHei UI", 8)).pack(fill="x", padx=8, pady=(0, 6))

        ttk.Label(self.sweep_tab, text="未覆盖奇波与首领（点击跳转）", style="Muted.TLabel").pack(
            anchor="w", pady=(0, 4))
        self.sweep_list = self.make_list(self.sweep_tab)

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
        self.refresh_sweep_ui()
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
            self.refresh_sweep_list(force=True)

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
        self.refresh_extras()
        self.layers_changed()
        self.select_point(None)
        if self.store.import_routes_full:
            self.show_route_limit()
        else:
            self.status.set(f"已导入进度：新增 {done} 个完成记录、{markers} 个自定义标记")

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
            if point.category != "自定义标记":
                lines.append("空格：取消完成" if is_done else "空格：标记完成")
            self.detail.set("\n".join(lines))
            if point.category == "自定义标记":
                self.rename_button.pack(side="left")
                self.delete_button.pack(side="left", padx=6)
            else:
                self.done_button.kind = "normal" if is_done else "primary"
                self.done_button.update_label("取消完成" if is_done else "✓ 标记完成")
                self.done_button.pack(side="left")
            self.center_button.pack(side="left", padx=6 if point.category != "自定义标记" else 0)
        for listing in (self.search_list, self.nearby_list, self.marker_list, self.sweep_list):
            selected = next((i for i, candidate in enumerate(listing.points) if candidate == point), None)
            listing.set_rows((Row(row.label, row.category, row.suffix, done=candidate.id in self.done)
                              for row, candidate in zip(listing.rows, listing.points)), selected)
        self.dirty_layers = True
        self.request_draw()

    def toggle_selected(self):
        point = self.selected
        if point and point.category != "自定义标记":
            self.toggle_completion(point)

    def toggle_completion(self, point):
        is_done = point.id not in self.done
        self.store.set_done(self.region, point.id, is_done)
        self.undo_stack.append((self.region, point.id, not is_done))
        self.schedule_save()
        self.refresh_completion(is_done and self.selected == point)

    def done_space(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, Pill, DarkList)):
            return None
        if self.selected and self.selected.category != "自定义标记":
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
        region, point_id, was_done = self.undo_stack.pop()
        self.store.set_done(region, point_id, was_done)
        self.store.save()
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
        if point:
            entry = next(entry for entry in self.store.markers(region) if entry["id"] == point.id)
            entry["name"] = name
            self.store.save()
        else:
            entry = self.store.add_marker(region, name, x, y)
        self.cancel_marker()
        self.refresh_extras()
        self.select_point(Point(entry["id"], name, "自定义标记", x, y))

    def rename_marker(self):
        if self.selected:
            self.edit_marker(self.selected.x, self.selected.y, self.selected)

    def delete_marker(self):
        if not self.selected:
            return
        if self.editing:
            self.cancel_marker()
        entries = self.store.markers(self.region)
        entries[:] = [entry for entry in entries if entry["id"] != self.selected.id]
        self.store.save()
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

        self.root.after(1000, restore_style)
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
                self.root.after(30, guard)
        guard()
        self.root.after(8000, self.start_update_check)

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
        self.generation += 1
        self.worker.selection.put((self.generation, None if self.choice == "auto" else self.choice))
        self.trail.clear()
        self.fix = self.heading = self.preview_zoom = None
        if self.follow:
            self.center = (SIZE/2, SIZE/2)
        if self.choice != "auto":
            self.set_region(self.choice)
        self.status.set(f"{REGIONS[self.region]}  ·  搜索中")
        self.chip.update_state("搜索中", "wait")
        self.refresh_nearby()
        self.request_draw()

    def set_region(self, region):
        if self.region != region:
            self.swap_region_zoom(self.region, region)
            self.region = region
            self.center = (SIZE/2, SIZE/2)
            self.trail.clear()
            self.sweep.break_stroke()
            self.sweep_stats_key = None
            self.cancel_marker()
            self.select_point(None)
            self.refresh_extras()
            self.refresh_sweep_ui(force_list=True)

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

        zooms["main"].pop(old, None)
        zooms["main"][old] = self.zoom  # 重新插入，保证“最近一次”排在最后
        self.zoom = pick(zooms["main"], self.zoom)
        if self.preview_zoom is not None:
            self.preview_zoom = self.zoom
        overlay = self.overlay.settings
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
        self.theme_button.update_label("☀ 浅色" if C.name == "dark" else "☾ 深色")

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

    def sweep_key(self, event):
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)) and not event.state & 4:
            self.toggle_sweep()

    def get_sweep_stats(self, region=None):
        target = region or self.region
        index = self.pois.get(target)
        points = index.points if index else ()
        if target == self.region:
            key = (target, index, self.sweep.version)
            if self.sweep_stats_key == key and self.sweep_stats is not None:
                return self.sweep_stats
            st = self.sweep.stats(target, points)
            self.sweep_stats_key = key
            self.sweep_stats = st
            return st
        return self.sweep.stats(target, points)

    def update_sweep_button(self):
        self.sweep_button.update_label("◎ 扫图中" if self.sweep.enabled else "◎ 扫图", self.sweep.enabled)

    def _sync_worker_sweep_flag(self):
        flag = getattr(self.worker, "sweep_active", None)
        if flag is not None:
            if self.sweep.enabled:
                flag.set()
            else:
                flag.clear()

    def refresh_sweep_ui(self, force_list=False):
        self.update_sweep_button()
        self.sweep_toggle_btn.kind = "normal" if self.sweep.enabled else "primary"
        self.sweep_toggle_btn.update_label("暂停扫图" if self.sweep.enabled else "开启扫图", self.sweep.enabled)
        self.sweep_vis_btn.update_label("● 覆盖显示" if self.sweep.visible else "○ 覆盖隐藏", self.sweep.visible)
        self.auto_switch_btn.update_label(
            "● 自动切人" if self.sweep.auto_switch else "○ 自动切人", self.sweep.auto_switch
        )
        self.switch_interval_text.set(f"{self.sweep.switch_interval:.1f}s")
        self.auto_sprint_btn.update_label(
            "● 自动冲刺" if self.sweep.auto_sprint else "○ 自动冲刺", self.sweep.auto_sprint
        )
        self.update_sweep_cd_label()
        self.update_mount_label()
        if self.elevated_mismatch or self.autoswitch.send_failed or self.autosprint.send_failed:
            self.sweep_switch_hint.set("⚠ 游戏以管理员运行，请用管理员权限启动本软件以开启自动按键")
        else:
            self.sweep_switch_hint.set("仅骑乘且游戏前台已定位触发 · Ctrl+Alt+S 急停")

        cs = self.sweep.catch_summary()
        self.catch_summary_var.set(
            f"今日特殊奇波：{cs['total']} 只（星彩 {cs['star']} · 异色 {cs['variant']} · 闪光 {cs['shiny']}）"
        )
        if hasattr(self, "catch_gallery_btn"):
            img_count = sum(1 for c in self.sweep.catches if c.get("image"))
            self.catch_gallery_btn.update_label(
                f"📷 查看截图({img_count})" if img_count else "📷 查看截图"
            )

        st = self.get_sweep_stats()
        kc, kt = st["kibo"]
        bc, bt = st["boss"]
        ec, et = st["egg"]
        pct = lambda c, t: f"{c * 100 / t:.0f}%" if t else "0%"
        self.sweep_summary.set(
            f"{REGIONS[self.region]}（{self.sweep.day}）\n"
            f"奇波覆盖：{kc} / {kt} ({pct(kc, kt)})\n"
            f"地区首领：{bc} / {bt} ({pct(bc, bt)})\n"
            f"奇波蛋：{ec} / {et}"
        )
        if self.sweep.enabled or self.sweep.strokes.get(self.region) or cs["total"] > 0:
            parts = [f"· 扫图 奇波 {kc}/{kt} · 首领 {bc}/{bt}"]
            if cs["total"] > 0:
                shiny_note = f"(闪{cs['shiny']})" if cs["shiny"] > 0 else ""
                parts.append(f"特殊 {cs['total']}{shiny_note}")
            if self.sweep.enabled and self.sweep.auto_switch:
                parts.append("自动切人")
            if self.sweep.enabled and self.sweep.auto_sprint:
                parts.append("自动冲刺")
            self.sweep_status.set(" · ".join(parts))
        else:
            self.sweep_status.set("")
        self.refresh_sweep_list(force=force_list)

    def update_mount_label(self):
        if not hasattr(self, "mount_state_text"):
            return
        if not self.sweep.enabled:
            text = "未开启"
        elif self.mount_state.mounted and self.mount_state.dash_ready:
            text = "骑乘·冲刺就绪"
        elif self.mount_state.mounted:
            text = "骑乘·冷却中"
        else:
            text = "未骑乘"
        if text != self.mount_state_text.get():
            self.mount_state_text.set(text)

    def update_sweep_cd_label(self, now=None):
        if not hasattr(self, "sweep_cd_text"):
            return
        if not self.sweep.enabled:
            text = "未开启"
        else:
            rem = self.sweep.scan_remaining(now)
            text = "就绪" if rem is None or rem <= 0.05 else f"扫描冷却 {rem:.1f}s"
        if text != self.sweep_cd_text.get():
            self.sweep_cd_text.set(text)

    def refresh_sweep_list(self, force=False):
        if self.current_tab != "sweep":
            return
        now = perf_counter()
        if not force and (now - self.last_sweep_list < .5 or not self.sweep_tab.winfo_viewable()):
            return
        self.last_sweep_list = now
        located = self.fix is not None and self.fix.region == self.region
        origin = (self.fix.x, self.fix.y) if located else self.center
        inputs = (self.region, self.pois.get(self.region), self.sweep.version, located)
        previous = self.sweep_list_view
        if not force and previous and inputs == previous[0] and math.dist(origin, previous[1]) <= 8:
            return
        self.sweep_list_view = (inputs, origin)
        st = self.get_sweep_stats()
        ox, oy = origin
        points = sorted(st["uncovered"], key=lambda p: (math.hypot(p.x - ox, p.y - oy),
                                                        p.category != "地区首领", p.category, p.id))
        ratio = METERS_PER_PIXEL.get(self.region)
        suffixes = []
        for p in points:
            dx, dy = p.x - ox, p.y - oy
            dist = math.hypot(dx, dy)
            dist_text = f"{dist * ratio:.0f} 米" if ratio else f"{dist:.0f}"
            suffixes.append(f"{dist_text} · {direction(dx, dy)}")
        self.set_list(self.sweep_list, points, (p.name for p in points), suffixes)

    def current_sweep_radius(self):
        return SWEEP_RADIUS_METERS if self.mount_state.mounted else SWEEP_FOOT_RADIUS_METERS

    def toggle_sweep(self):
        self.sweep.set_enabled(not self.sweep.enabled)
        if not self.sweep.enabled:
            self.mount_state = MountState()
        self._sync_worker_sweep_flag()
        if self.sweep.enabled and self.fix and self.fix.region == self.region and self.chip.text == "已定位":
            self.sweep.record(self.fix.region, self.fix.x, self.fix.y, radius_m=self.current_sweep_radius())
        self.on_sweep_changed(force_list=True)

    def toggle_sweep_visibility(self):
        self.sweep.set_visible(not self.sweep.visible)
        self.on_sweep_changed(force_list=False)

    def toggle_auto_switch(self):
        self.sweep.set_auto_switch(not self.sweep.auto_switch)
        self.autoswitch.send_failed = False
        self.elevated_mismatch = False
        self.on_sweep_changed(force_list=False)

    def toggle_auto_sprint(self):
        self.sweep.set_auto_sprint(not self.sweep.auto_sprint)
        self.autosprint.send_failed = False
        self.elevated_mismatch = False
        self.on_sweep_changed(force_list=False)

    def adjust_switch_interval(self, delta):
        if self.sweep.set_switch_interval(self.sweep.switch_interval + delta):
            self.autoswitch.configure(interval=self.sweep.switch_interval)
            self.on_sweep_changed(force_list=False)

    def manual_add_catch(self, *, prefix="", shiny=False):
        reg, cx, cy = self.last_located_fix or (self.region, self.center[0], self.center[1])
        self.sweep.add_catch(reg, cx, cy, name=prefix or "闪光奇波", prefix=prefix, shiny=shiny, source="manual")
        self.on_sweep_changed(force_list=False)

    def undo_last_catch(self):
        removed = self.sweep.undo_catch()
        if removed is not None:
            if removed.get("image"):
                delete_catch_image(removed["image"])
            self.on_sweep_changed(force_list=False)
            if self.catch_gallery is not None and self.catch_gallery.winfo_exists():
                self.refresh_catch_gallery()
            self.status.set("已撤销最近一条特殊奇波记录")

    def confirm_clear_sweep_region(self):
        if not self.sweep.strokes.get(self.region):
            self.clear_sweep_region()
            return
        ok = messagebox.askyesno(
            "确认清空",
            f"确定要清空「{REGIONS[self.region]}」今日已记录的扫图覆盖吗？",
            parent=self.root,
        )
        if ok:
            self.clear_sweep_region()

    def clear_sweep_region(self, region=None):
        target = region or self.region
        if self.sweep.clear(target):
            self.on_sweep_changed(force_list=True)
        else:
            self.sweep.break_stroke()
            self.refresh_sweep_ui(force_list=True)

    def _collect_catch_gallery_items(self):
        items = []
        seen_paths = set()
        for entry in reversed(self.sweep.catches):
            rel = entry.get("image", "")
            abs_path = (ROOT / rel).resolve() if rel else None
            if abs_path is not None:
                seen_paths.add(abs_path)
            tag = entry.get("name") or entry.get("prefix") or "闪光奇波"
            if entry.get("shiny") and "闪" not in tag:
                tag = f"{tag} · 闪光"
            reg_name = REGIONS.get(entry.get("region", ""), entry.get("region", ""))
            pic_flag = " [图]" if (abs_path is not None and abs_path.is_file()) else " [无图]"
            items.append({
                "title": f"{entry.get('time', '')} {tag}{pic_flag}".strip(),
                "detail": f"{self.sweep.day} {entry.get('time', '')} · {reg_name} · {tag}",
                "path": abs_path if (abs_path is not None and abs_path.is_file()) else None,
                "region": entry.get("region"),
                "x": entry.get("x"),
                "y": entry.get("y"),
            })
        catches_dir = ROOT / "data" / "catches"
        if catches_dir.is_dir():
            files = sorted(
                (p for p in catches_dir.rglob("*.jpg") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for path in files:
                resolved = path.resolve()
                if resolved in seen_paths:
                    continue
                items.append({
                    "title": f"{path.parent.name} {path.stem}",
                    "detail": f"{path.parent.name} · {path.name}",
                    "path": resolved,
                    "region": None,
                    "x": None,
                    "y": None,
                })
        return items

    def open_catch_folder(self):
        catches_dir = ROOT / "data" / "catches"
        try:
            catches_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "startfile"):
                os.startfile(str(catches_dir))
        except OSError:
            self.status.set(f"截图目录：{catches_dir}")

    def open_catch_gallery(self):
        if self.catch_gallery is not None and self.catch_gallery.winfo_exists():
            self.refresh_catch_gallery()
            self.catch_gallery.deiconify()
            self.catch_gallery.lift()
            return
        win = tk.Toplevel(self.root)
        win.title("特殊奇波截图记录")
        win.geometry("920x580")
        win.minsize(640, 420)
        win.configure(bg=C.PANEL)
        self.catch_gallery = win

        body = tk.Frame(win, bg=C.PANEL)
        body.pack(fill="both", expand=True, padx=10, pady=10)

        left = tk.Frame(body, bg=C.FIELD, width=250, highlightthickness=1, highlightbackground=C.BORDER)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)
        tk.Label(left, text="捕捉记录（含历史截图）", bg=C.FIELD, fg=C.TEXT, anchor="w",
                 font=("Microsoft YaHei UI", 9, "bold")).pack(fill="x", padx=8, pady=(8, 4))
        self.gallery_list = tk.Listbox(
            left, bg=C.FIELD, fg=C.TEXT, selectbackground=C.SELECTED, selectforeground=C.TEXT,
            borderwidth=0, highlightthickness=0, activestyle="none", font=("Microsoft YaHei UI", 9),
        )
        self.gallery_list.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.gallery_list.bind("<<ListboxSelect>>", lambda _: self._show_gallery_selection())

        right = tk.Frame(body, bg=C.FIELD, highlightthickness=1, highlightbackground=C.BORDER)
        right.pack(side="right", fill="both", expand=True)
        self.gallery_info = tk.StringVar(value="暂无截图记录")
        tk.Label(right, textvariable=self.gallery_info, bg=C.FIELD, fg=C.TEXT, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(fill="x", padx=10, pady=(8, 4))
        self.gallery_preview = tk.Label(right, bg=C.CANVAS, fg=C.MUTED, text="暂无截图",
                                        font=("Microsoft YaHei UI", 10))
        self.gallery_preview.pack(fill="both", expand=True, padx=10, pady=4)
        self.gallery_preview.bind("<Configure>", lambda _: self._show_gallery_selection())

        btn_bar = tk.Frame(right, bg=C.FIELD)
        btn_bar.pack(fill="x", padx=10, pady=(4, 8))
        Pill(btn_bar, self._jump_to_gallery_catch, "定位到地图", compact=True, background=C.FIELD).pack(
            side="left", padx=(0, 6))
        Pill(btn_bar, self._open_selected_catch_file, "打开原图", compact=True, background=C.FIELD).pack(
            side="left", padx=(0, 6))
        Pill(btn_bar, self.open_catch_folder, "打开文件夹", compact=True, background=C.FIELD).pack(side="left")

        win.protocol("WM_DELETE_WINDOW", lambda: win.destroy())
        self.refresh_catch_gallery()

    def refresh_catch_gallery(self):
        if self.catch_gallery is None or not self.catch_gallery.winfo_exists():
            return
        self._gallery_items = self._collect_catch_gallery_items()
        self.gallery_list.delete(0, tk.END)
        for item in self._gallery_items:
            self.gallery_list.insert(tk.END, item["title"])
        if self._gallery_items:
            self.gallery_list.selection_clear(0, tk.END)
            self.gallery_list.selection_set(0)
            self.gallery_list.activate(0)
        self._show_gallery_selection()

    def _selected_gallery_item(self):
        if self.catch_gallery is None or not self.catch_gallery.winfo_exists():
            return None
        sel = self.gallery_list.curselection()
        if not sel:
            return None
        idx = sel[0]
        return self._gallery_items[idx] if 0 <= idx < len(self._gallery_items) else None

    def _show_gallery_selection(self):
        item = self._selected_gallery_item()
        if item is None:
            self._gallery_photo = None
            self.gallery_info.set("暂无特殊奇波截图记录")
            self.gallery_preview.configure(image="", text="触发特殊奇波抓捕结算后会自动保存截图到这里")
            return
        self.gallery_info.set(item["detail"])
        path = item["path"]
        if path is None or not path.is_file():
            self._gallery_photo = None
            self.gallery_preview.configure(image="", text="该记录未关联截图文件（手动添加或文件已移除）")
            return
        bgr = imread_any(path)
        if bgr is None or bgr.size == 0:
            self._gallery_photo = None
            self.gallery_preview.configure(image="", text=f"无法读取截图：{path.name}")
            return
        pw = max(320, self.gallery_preview.winfo_width() - 8)
        ph = max(200, self.gallery_preview.winfo_height() - 8)
        ih, iw = bgr.shape[:2]
        scale = min(pw / iw, ph / ih, 1.0)
        dw, dh = max(1, round(iw * scale)), max(1, round(ih * scale))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if dw != iw or dh != ih:
            img = img.resize((dw, dh), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self._gallery_photo = photo
        self.gallery_preview.configure(image=photo, text="")

    def _jump_to_gallery_catch(self):
        item = self._selected_gallery_item()
        if not item or not item.get("region") or item.get("x") is None or item.get("y") is None:
            return
        self.follow = False
        self.update_follow()
        self.set_region(item["region"])
        self.center = (float(item["x"]), float(item["y"]))
        self.request_draw()

    def _open_selected_catch_file(self):
        item = self._selected_gallery_item()
        if item and item["path"] is not None and item["path"].is_file() and hasattr(os, "startfile"):
            try:
                os.startfile(str(item["path"]))
            except OSError:
                pass

    def on_sweep_changed(self, force_list=False):
        self._sync_worker_sweep_flag()
        self.autoswitch.configure(keys=self.sweep.switch_keys, interval=self.sweep.switch_interval)
        self.store.data["sweep"] = self.sweep.to_data()
        self.schedule_save()
        self.sweep_stats_key = None
        self.lan_sweep_dirty = True
        self.refresh_sweep_ui(force_list=force_list)
        self.request_draw()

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
        if self.draw_mode == "pen":
            if len(self.drawings()) >= MAX_STROKES:
                self.show_route_limit()
                return
            self.stroke = [list(self.map_coords(event))]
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
        self.overlay_letter = tk.StringVar(value=cfg["hotkey"])
        self.done_letter = tk.StringVar(value=cfg["done_hotkey"])
        self.done_key_notice = tk.StringVar()
        self.overlay_opacity = tk.StringVar()
        self.overlay_zoom_text = tk.StringVar()
        self.overlay_key_notice = tk.StringVar()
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
        for title, variable, apply, notice in (
            ("开关快捷键", self.overlay_letter, self.apply_overlay_key, self.overlay_key_notice),
            ("标记完成快捷键", self.done_letter, self.apply_done_key, self.done_key_notice),
        ):
            line = row()
            label(line, f"{title}  Ctrl + Alt +").pack(side="left")
            entry = tk.Entry(line, width=3, textvariable=variable, bg=C.FIELD, fg=C.TEXT,
                             insertbackground=C.TEXT, relief="flat", justify="center",
                             font=("Microsoft YaHei UI", 10))
            entry.pack(side="left", padx=6, ipady=3)
            entry.bind("<Return>", apply)
            Pill(line, apply, "应用", compact=True, background=C.PANEL).pack(side="left")
            label(card, variable=notice, muted=True).pack(anchor="w")
        Pill(card, self.close_overlay_card, "关闭", background=C.PANEL).pack(anchor="w", pady=(6, 0))
        self.sync_overlay_controls()

    def open_overlay_card(self):
        """只打开设置卡片（不再顺手切换开关）；卡片开着时悬浮窗作为预览一直显示。"""
        if not self.overlay.settings["enabled"]:
            self.set_overlay_enabled(True)
        self.overlay.preview = True
        self.overlay_card.place(relx=.5, rely=.5, anchor="center", width=min(470, max(300, self.canvas.winfo_width()-16)))
        self.overlay_card.lift()
        self.overlay_changed()

    def close_overlay_card(self):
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
        self.overlay_opacity.set(f"透明度 {cfg['opacity']:.0%}")
        self.overlay_zoom_text.set(f"缩放 {cfg['zoom']:.2f}")

    def overlay_changed(self):
        self.schedule_save()
        cfg = self.overlay.settings
        state = cfg["enabled"], self.overlay.editing, cfg["opacity"], cfg["zoom"], cfg["exclude_capture"]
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

    def apply_overlay_key(self, _=None):
        MapWindow.apply_hotkey_letter(self, "hotkey", "done_hotkey",
                                      self.overlay_letter, self.overlay_key_notice, self.hotkey)

    def apply_done_key(self, _=None):
        MapWindow.apply_hotkey_letter(self, "done_hotkey", "hotkey",
                                      self.done_letter, self.done_key_notice, self.done_hotkey)

    def apply_hotkey_letter(self, key, other, variable, notice, binding):
        cfg = self.overlay.settings
        letter = parse_hotkey(variable.get())
        if letter is None:
            notice.set("请输入一个英文字母")
            return
        if letter == cfg.get(other) or not binding.start(letter):
            variable.set(cfg[key])
            notice.set("快捷键被占用")
            return
        variable.set(letter)
        cfg[key] = letter
        notice.set("")
        self.overlay_changed()

    def toggle_topmost(self):
        enabled = not self.store.data["main_topmost"]
        self.root.wm_attributes("-topmost", enabled)
        self.store.data["main_topmost"] = enabled
        self.topmost_button.update_label("📌 置顶", enabled)
        self.schedule_save()

    def poll_overlay(self, now):
        while self.hotkey is not None:
            try:
                self.hotkey.events.get_nowait()
            except Empty:
                break
            if self.overlay.editing:
                self.overlay.set_editing(False, now)
            else:
                self.set_overlay_enabled(not self.overlay.settings["enabled"])
        while self.done_hotkey is not None:
            try:
                self.done_hotkey.events.get_nowait()
            except Empty:
                break
            self.mark_nearby_done(now)
        while self.sweep_hotkey is not None:
            try:
                self.sweep_hotkey.events.get_nowait()
            except Empty:
                break
            if self.sweep.auto_switch or self.sweep.auto_sprint:
                self.sweep.set_auto_switch(False)
                self.sweep.set_auto_sprint(False)
                self.on_sweep_changed(force_list=False)
                self.status.set("已暂停自动切人与自动冲刺")
            else:
                self.toggle_auto_switch()
                self.status.set("已开启自动切人")
        fix_region = self.overlay.last_fix[0] if self.overlay.last_fix else self.region
        sweep_mask = self.sweep.mask(fix_region) if self.sweep.visible else None
        self.overlay.update(now, self.overlay_snapshot, self.fix, self.heading, self.maps,
                            self.visible_pins, (self.overlay_revision, self.sweep.visible, self.sweep.version),
                            sweep_mask=sweep_mask)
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
        self.lan_button.update_label("📱 手机")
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
        canvas = tk.Canvas(row, width=size, height=size, bg="#FFFFFF", highlightthickness=0)
        canvas.pack(side="left")
        for r, line in enumerate(matrix):
            for c, dark in enumerate(line):
                if dark:
                    x, y = (c + quiet) * cell, (r + quiet) * cell
                    canvas.create_rectangle(x, y, x + cell, y + cell, fill="#000000", width=0)
        tk.Label(row, text="用手机相机或微信\n扫一扫打开", bg=C.PANEL, fg=C.MUTED,
                 justify="left").pack(side="left", padx=12)

    def poll_lan(self, now):
        if self.lan_start is not None and self.lan_start.done():
            future, self.lan_start = self.lan_start, None
            try:
                self.lan, self.lan_urls = future.result()
            except Exception:
                logging.exception("开启手机同步失败")
                self.lan_button.update_label("📱 手机")
                self.lan_status.set("· 手机同步启动失败")
                if self.lan_show_card:
                    self.show_lan_links((), "手机同步启动失败")
            else:
                self.lan_button.update_label("📱 手机", True)
                self.lan_link_button.pack(side="left", padx=(4, 0))
                self.store.data["lan"] = {"enabled": True, "port": self.lan.port}
                self.schedule_save()
                self.lan_dirty = True
                self.lan_sweep_dirty = True
                self.lan_state = None
                self.lan_published = 0
                self.lan_status.set("")
                if self.lan_show_card:
                    self.show_lan_links(self.lan_urls)
        if self.lan is None:
            return

        self.drain_lan_actions(32)
        if self.lan_dirty:
            for region in REGIONS:
                index = self.pois.get(region)
                markers = (Point(m["id"], m["name"], "自定义标记", m["x"], m["y"])
                           for m in self.store.markers(region))
                points = chain(index.points if index else (), markers)
                self.lan.publish_pois(region, points, self.store.data["filters"],
                                      self.store.done(region), self.hide_done.get())
            self.lan_dirty = False
        if self.lan_sweep_dirty:
            for region in REGIONS:
                st = self.get_sweep_stats(region)
                self.lan.publish_sweep(region, {
                    "enabled": self.sweep.enabled,
                    "visible": self.sweep.visible,
                    "auto_switch": self.sweep.auto_switch,
                    "switch_interval": self.sweep.switch_interval,
                    "auto_sprint": self.sweep.auto_sprint,
                    "radius_m": SWEEP_RADIUS_METERS,
                    "day": self.sweep.day,
                    "strokes": self.sweep.strokes.get(region, []),
                    "stats": {"kibo": list(st["kibo"]), "boss": list(st["boss"]), "egg": list(st["egg"])},
                    "catches": [c for c in self.sweep.catches if c.get("region") == region],
                    "catch_summary": self.sweep.catch_summary(),
                })
            self.lan_sweep_dirty = False
        if now - self.lan_published >= .2:
            fix = self.fix
            state = dict(region=self.region, region_name=REGIONS[self.region],
                         x=float(fix.x) if fix else None, y=float(fix.y) if fix else None,
                         heading=float(self.heading) if self.heading is not None else None,
                         score=float(fix.score) if fix else None, state=self.chip.text,
                         fix=fix is not None, trail=[(float(x), float(y)) for x, y in self.trail],
                         m_per_px=METERS_PER_PIXEL[self.region], map_ready=self.region in self.maps,
                         tiles=self.lan.tile_revision, icons=self.lan.icon_revision)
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
                changed = True
        if changed:
            self.schedule_save()
            self.refresh_completion(self.selected is not None and self.selected.id in self.done)
        for _ in range(limit):
            try:
                region, action = self.lan.next_sweep_action()
            except Empty:
                break
            if action == "toggle":
                self.toggle_sweep()
            elif action == "visibility":
                self.toggle_sweep_visibility()
            elif action == "clear":
                self.clear_sweep_region(region)
            elif action == "auto_switch":
                self.toggle_auto_switch()
            elif action == "auto_sprint":
                self.toggle_auto_sprint()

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
                    self.overlay_revision += 1
                    self.assets_busy = False
                    self.assets_card.place_forget()
                    self.assets_offer.pack_forget()
                    self.assets_bar.pack_forget()
                    self.assets_note.pack_forget()
                    self.assets_cancel.pack_forget()
                    self.assets_download.pack(side="left", before=self.assets_readme)
                    pin.cache_clear()
                    if self.lan:
                        self.lan.refresh_tiles()
                        self.lan.refresh_icons()
                    self.pin_images.clear()
                    self.dirty_layers = True
                    self.request_draw()
                elif event == "maps":
                    clear_tiles()
                    self.maps = payload
                    if self.lan:
                        self.lan.refresh_tiles()
                    self.marker_view = None
                    self.map_cache = None
                    if self.choice == "auto" and self.region not in self.maps and self.maps:
                        self.set_region(next(iter(self.maps)))
                    self.request_draw()
                elif event == "pois":
                    self.pois = payload
                    self.refresh_extras()
                    self.sweep_stats_key = None
                    self.lan_sweep_dirty = True
                    self.refresh_sweep_ui(force_list=True)
                    self.dirty_layers = True
                    self.request_draw()
                elif event == "status":
                    self.status.set(payload)
                elif event == "catch_frame":
                    cf_payload, catch_bgr = payload if isinstance(payload, tuple) else (payload, None)
                    now_event = perf_counter()
                    self.autoswitch.pause_for(2.5, now_event)
                    action = self.catch_monitor.evaluate(cf_payload, now_event)
                    if action:
                        if action[0] == "new":
                            cf = action[1]
                            reg, cx, cy = self.last_located_fix or (self.region, self.center[0], self.center[1])
                            entry = self.sweep.add_catch(
                                reg, cx, cy, name=cf.name, prefix=cf.prefix, shiny=cf.shiny, source="auto"
                            )
                            self.catch_monitor.bind_id(entry["id"])
                            label = cf.name or cf.prefix or "闪光奇波"
                            if catch_bgr is not None:
                                try:
                                    rel = save_catch_image(catch_bgr, self.sweep.day, entry["id"], reg, label)
                                    if rel:
                                        self.sweep.update_catch(entry["id"], image=rel)
                                except OSError:
                                    logging.warning("保存特殊奇波截图失败", exc_info=True)
                            self.on_sweep_changed()
                            if self.catch_gallery is not None and self.catch_gallery.winfo_exists():
                                self.refresh_catch_gallery()
                            if cf.shiny and "闪" not in label:
                                label = f"{label}（闪光）"
                            logging.info("已自动记录特殊奇波：%s (%s %.0f,%.0f)", label, reg, cx, cy)
                            self.status.set(f"已自动记录特殊奇波：{label}")
                        elif action[0] == "upgrade":
                            cid, cf = action[1], action[2]
                            existing = next((c for c in self.sweep.catches if c.get("id") == cid), None)
                            rel = existing.get("image", "") if existing else ""
                            if catch_bgr is not None and existing is not None:
                                try:
                                    label = cf.name or cf.prefix or existing.get("name") or "闪光奇波"
                                    rel = save_catch_image(
                                        catch_bgr, self.sweep.day, cid, existing.get("region", self.region),
                                        label, existing_rel=rel,
                                    )
                                except OSError:
                                    logging.warning("更新特殊奇波截图失败", exc_info=True)
                            if self.sweep.update_catch(cid, name=cf.name, prefix=cf.prefix, shiny=cf.shiny, image=rel or None):
                                logging.info("已更新特殊奇波记录：%s (shiny=%s)", cf.name or cf.prefix, cf.shiny)
                                self.on_sweep_changed()
                                if self.catch_gallery is not None and self.catch_gallery.winfo_exists():
                                    self.refresh_catch_gallery()
                elif event == "catch_clear":
                    self.catch_monitor.reset()
                elif event == "mount_state":
                    prev_mounted = self.mount_state.mounted
                    self.mount_state = payload
                    self.update_mount_label()
                    if (payload.mounted and not prev_mounted and self.sweep.enabled
                            and self.fix is not None and self.chip.text == "已定位"):
                        if self.sweep.record(self.fix.region, self.fix.x, self.fix.y,
                                             scan_triggered=True, radius_m=SWEEP_RADIUS_METERS):
                            self.on_sweep_changed()
                elif event == "loading":
                    self.show_loading(payload)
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
                        if state == "已定位":
                            self.last_located_fix = (fix.region, fix.x, fix.y)
                            self.catch_monitor.reset()
                            if not self.trail or self.trail[-1] != (fix.x, fix.y):
                                self.trail.append((fix.x, fix.y))
                                self.request_draw()
                            if self.sweep.record(fix.region, fix.x, fix.y, radius_m=self.current_sweep_radius()):
                                self.on_sweep_changed()
                        else:
                            self.sweep.break_stroke()
                    elif self.fix:
                        self.preview_zoom = self.zoom
                        self.trail.clear()
                        self.sweep.break_stroke()
                    self.fix, self.heading = fix, heading
                    if fix and self.follow:
                        self.preview_zoom = None
                    level = "ok" if state == "已定位" else (
                        "wait" if state.startswith(("跟踪中", "搜索中")) else "off")
                    self.chip.update_state(state, level)
                    score = f"匹配 {fix.score:.2f}  ·  " if fix else ""
                    # 手动指定区域却长时间找不到：多半是人在别的区域，提醒切回「自动」。
                    if fix or state != "搜索中" or self.choice == "auto":
                        self.searching_since = None
                    elif getattr(self, "searching_since", None) is None:
                        self.searching_since = perf_counter()
                    now = perf_counter()
                    if now < self.route_limit_until:
                        continue
                    if self.searching_since and now - self.searching_since > 15:
                        self.status.set(f"已手动选择「{REGIONS[self.choice]}」但一直找不到位置，"
                                        "如果你在别的区域，请切回「自动」")
                    else:
                        self.status.set(f"{REGIONS[self.region]}  ·  {score}{fps:.1f} 帧/秒")
            now = perf_counter()
            self.poll_sweep(now)
            self.poll_overlay(now)
            self.poll_lan(now)
            self.poll_update()
            if self.current_tab == "nearby":
                self.refresh_nearby()
            elif self.current_tab == "sweep":
                self.refresh_sweep_list()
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
            self.root.after(40, self.poll)

    def poll_sweep(self, now):
        if now - self.sweep_day_checked >= 2.0:
            self.sweep_day_checked = now
            if self.sweep.ensure_fresh_day():
                self.on_sweep_changed(force_list=True)
        game_hwnd = self.overlay_snapshot[0]
        game_fg = bool(game_hwnd and foreground() == game_hwnd)
        located_now = bool(self.fix is not None and self.chip.text == "已定位")
        auto_pressed, manual_pressed = self.autoswitch.step(
            now, active=(self.sweep.enabled and self.sweep.auto_switch),
            game_foreground=game_fg, located=located_now,
            mounted=self.mount_state.mounted,
        )
        if auto_pressed:
            self.autosprint.pause_for(0.25, now)
        sprint_pressed = self.autosprint.step(
            now, active=(self.sweep.enabled and self.sweep.auto_sprint),
            game_foreground=game_fg, located=located_now,
            mounted=self.mount_state.mounted, dash_ready=self.mount_state.dash_ready,
        )
        if sprint_pressed:
            self.autoswitch.pause_for(0.25, now)
        if located_now and (auto_pressed or manual_pressed):
            if self.sweep.record(self.fix.region, self.fix.x, self.fix.y, mono=now,
                                 scan_triggered=True, radius_m=self.current_sweep_radius()):
                self.on_sweep_changed()
        if (self.sweep.enabled and (self.sweep.auto_switch or self.sweep.auto_sprint)
                and game_fg and now - self.elevated_warn_checked >= 5.0):
            self.elevated_warn_checked = now
            mismatch = is_elevated_mismatch(game_hwnd)
            if mismatch != self.elevated_mismatch:
                self.elevated_mismatch = mismatch
                self.refresh_sweep_ui()
        if self.current_tab == "sweep":
            self.update_sweep_cd_label(now)

    def request_draw(self):
        if getattr(self, "draw_deferred", False) and self.root.state() == "iconic":
            return
        if not self.draw_pending:
            self.draw_pending = True
            self.root.after_idle(self.draw)

    def draw_map(self, data, width, height, zoom):
        c = self.canvas
        if not data:
            c.itemconfigure(self.map_item, image="")
            self.map_cache = None
            return
        margin = 72
        mask = self.sweep.mask(self.region) if self.sweep.visible else None
        show_uncovered = self.sweep.visible and (self.sweep.enabled or mask is not None) and zoom < .25
        uncovered = tuple(self.get_sweep_stats()["uncovered"]) if show_uncovered else ()
        key = (data, width, height, zoom, self.region,
               self.sweep.visible, self.sweep.version, C.name, show_uncovered)
        cached = self.map_cache
        if cached and cached[0] == key:
            dx = (cached[1][0]-self.center[0])*zoom
            dy = (cached[1][1]-self.center[1])*zoom
            if max(abs(dx), abs(dy)) <= margin-2:
                c.coords(self.map_item, cached[2]+round(dx), cached[3]+round(dy))
                return
        visible = viewport_image(data, self.center, zoom, width+margin*2, height+margin*2,
                                 sweep_mask=mask, theme_name=C.name, uncovered=uncovered)
        if visible:
            image, x, y = visible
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
        sweep_draw_key = (self.sweep.visible, self.sweep.version, C.name)
        if changed_view or sweep_draw_key != self.sweep_draw_key:
            self.draw_map(self.maps.get(self.region), width, height, zoom)
            self.sweep_draw_key = sweep_draw_key

        def screen(x, y):
            return screen_point(x, y, self.center, zoom, width, height)

        if changed_view or self.dirty_layers:
            self.draw_pins(screen, width, height, zoom)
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
        self.draw_catches(screen)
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
        self.stroke = None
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
            swatch.create_oval(5, 5, 21, 21, fill=color, outline="#10151F")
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

    def extend_stroke(self, event):
        point = self.map_coords(event)
        last = self.stroke[-1]
        if math.dist(point, last) * self.view_zoom() < 2:
            return
        self.stroke.append(list(point))
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.view_zoom()
        coords = [v for p in self.stroke for v in screen_point(*p, self.center, zoom, width, height)]
        c = self.canvas
        if not self.stroke_items:
            self.stroke_items = [c.create_line(*coords, fill="#10151F", width=7, capstyle="round",
                                               joinstyle="round"),
                                 c.create_line(*coords, fill=self.pen_color, width=4, capstyle="round",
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
        points, self.stroke = self.stroke, None
        self.clear_stroke_preview()
        if len(self.drawings()) >= MAX_STROKES:
            self.show_route_limit()
            return
        stroke = new_stroke(points, self.pen_color, self.view_zoom())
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
        strokes = {s["id"]: s for s in self.drawings()}
        for stroke_id in list(self.drawing_items):
            if stroke_id not in strokes:
                for item in self.drawing_items.pop(stroke_id):
                    c.delete(item)
        for stroke_id, stroke in strokes.items():
            coords = [v for p in stroke["points"] for v in screen(*p)]
            if stroke_id not in self.drawing_items:
                shadow = c.create_line(*coords, fill="#10151F", width=7, capstyle="round", joinstyle="round",
                                       smooth=True, arrow="last", arrowshape=(14, 16, 7), tags=("drawing",))
                line = c.create_line(*coords, fill=stroke["color"], width=4, capstyle="round",
                                     joinstyle="round", smooth=True, arrow="last", arrowshape=(12, 14, 5),
                                     tags=("drawing",))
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

    def draw_catches(self, screen):
        """在地图上以菱形标记今日已抓捕的特殊奇波位置。"""
        c = self.canvas
        entries = [entry for entry in self.sweep.catches
                   if self.sweep.visible and entry.get("region") == self.region]
        while len(self.catch_items) < len(entries):
            item = c.create_polygon(0, 0, 0, 0, 0, 0, 0, 0, width=2, state="hidden")
            c.tag_lower(item, self.ring)
            self.catch_items.append(item)
        for i, item in enumerate(self.catch_items):
            if i < len(entries):
                entry = entries[i]
                x, y = screen(entry["x"], entry["y"])
                r = 6
                c.coords(item, x, y - r, x + r, y, x, y + r, x - r, y)
                fill = "#FFD56B" if entry.get("shiny") else "#5BE3C2"
                outline = "#FFF7D6" if C.name == "dark" else "#1D2533"
                c.itemconfigure(item, fill=fill, outline=outline, state="normal")
            else:
                c.itemconfigure(item, state="hidden")

    def visible_pins(self, region, center, zoom, width, height, selected=None):
        index = self.pois.get(region)
        extras = self.extra_points(region)
        done = self.store.done(region)
        filters = self.store.data["filters"]
        if index:
            points = index.visible(center, zoom, width, height, filters, done,
                                   self.hide_done.get(), extras, selected)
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

    def close(self):
        if self.lan:
            self.lan.stop(wait=False)
            self.drain_lan_actions(128)
        if self.lan_start is not None:
            def stop_after_start(future):
                if future.exception() is None:
                    future.result()[0].stop(wait=False)
            self.lan_start.add_done_callback(stop_after_start)
        # 记下当前区域的缩放（主窗口 + 悬浮窗），下次进入该区域时沿用
        self.store.data["zooms"]["main"][self.region] = self.zoom
        self.store.data["zooms"]["overlay"][self.region] = self.overlay.settings["zoom"]
        if self.save_pending is not None:
            self.root.after_cancel(self.save_pending)
        self.flush_store()
        try:
            save({**self.settings, "geometry": self.root.geometry(),
                  "zoom": round(self.zoom, 4), "region": self.choice, "last_region": self.region})
        except OSError:
            logging.exception("保存设置失败")
        self.worker.stop.set()
        self.worker.cancel_asset_download()
        self.root.destroy()
