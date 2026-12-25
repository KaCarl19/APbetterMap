"""「软件更新」卡片：检查、下载、安装，以及 Mirror酱 CDK 设置。

网络和磁盘操作都在后台线程，结果通过队列交回 Tk 线程（poll 由主窗口轮询）。
"""
import logging
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
import tkinter as tk
from tkinter import ttk
import webbrowser

from . import config, update, updater, widgets
from .theme import C
from .version import VERSION
from .widgets import Pill, px

FAMILY = "Microsoft YaHei UI"


class UpdateCard:
    def __init__(self, window):
        self.window = window
        self.kind = updater.install_kind()
        self.cdk = updater.unprotect(window.settings.get("mirror_cdk"))
        self.auto = window.settings.get("mirror_auto") is True
        self.events = SimpleQueue()
        self.work_lock = Lock()      # 清理旧文件和下载不能同时动临时文件夹
        self.stop = Event()
        self.card = None
        self.info = None             # 最近一次检查结果
        self.state = "idle"          # idle / checking / downloading / ready
        self.message = ""
        self.failed = False
        self.progress = (0, 1)
        self.ready = None            # 下载好的文件；关闭软件时安装
        self.reopen = False

    # —— 后台 ——
    def run(self, name, target, *args):
        Thread(target=target, args=args, daemon=True, name=name).start()

    def startup(self):
        self.check(quiet=True)

    def check(self, quiet=False):
        if self.state != "idle":
            return
        self.state, self.failed = "checking", False
        self.message = "正在检查更新…"
        self.refresh()
        self.run("检查新版本", self._check, self.cdk, quiet)

    def _check(self, cdk, quiet):
        if quiet and self.kind:
            with self.work_lock:
                updater.discard_work(attempts=5)
        try:
            info = update.check(cdk, self.kind)
        except Exception as error:  # noqa: BLE001 — 没网时不打扰玩家
            logging.info("检查新版本失败：%s", type(error).__name__)
            info = None
        self.events.put(("checked", (info, quiet)))

    def download(self, source):
        if self.state != "idle" or not self.kind or not self.newer:
            return
        self.state, self.failed, self.progress = "downloading", False, (0, 1)
        self.message = "正在准备下载…"
        self.stop = Event()
        self.refresh()
        self.run("下载更新", self._download, source, self.cdk, self.info, self.stop)

    def _download(self, source, cdk, info, stop):
        try:
            package = info[source]
            if source == "mirror":  # 下载地址几分钟就过期，点下载时重新取
                try:
                    fresh = update.mirror_release(cdk, self.kind)
                except Exception as error:  # noqa: BLE001 — 异常文字里可能有 CDK
                    logging.info("Mirror酱取下载地址失败：%s", type(error).__name__)
                    raise updater.UpdateError("暂时连不上 Mirror酱，可以改用 GitHub 下载") from None
                if fresh["problem"]:
                    raise updater.UpdateError(fresh["problem"])
                package = fresh["package"] if update.is_newer(fresh["tag"]) else None
            if package is None:
                raise updater.UpdateError("这个下载源暂时没有新版安装包，请换一个")
            with self.work_lock:
                path = updater.download(package, self.kind, self._progress, stop)
        except updater.UpdateError as error:
            self.events.put(("failed", str(error)))
        except Exception as error:  # noqa: BLE001
            logging.warning("更新失败：%s", type(error).__name__)
            self.events.put(("failed", "更新失败，请改用「打开发布页」手动下载"))
        else:
            self.events.put(("ready", path) if path else ("cancelled", None))

    def _progress(self, done, total):
        self.progress = done, total  # 界面按自己的节奏读，不为每一块数据发事件

    # —— Tk 线程 ——
    @property
    def newer(self):
        return bool(self.info and update.is_newer(self.info["tag"]))

    def poll(self):
        while True:
            try:
                event, payload = self.events.get_nowait()
            except Empty:
                break
            self.handle(event, payload)
        if self.state == "downloading" and self.card is not None:
            self.show_progress()

    def handle(self, event, payload):
        self.state = "idle"
        if event == "checked":
            info, quiet = payload
            if info is None:
                self.failed, self.message = True, "检查更新失败，请检查网络后重试"
            else:
                self.info = info
                self.message = f"发现新版本 {info['tag']}（当前 v{VERSION}）" if self.newer else f"v{VERSION} 已是最新版本"
                if self.newer:
                    self.window.show_update_link(f"🆕 有新版本 {info['tag']}，点此更新")
                    if quiet and self.auto and info["mirror"] and self.kind:
                        self.refresh()
                        self.download("mirror")
                        return
        elif event == "ready":
            self.state, self.ready = "ready", payload
            self.message = "新版已下载好。点「安装并重启」，或在关闭软件时自动安装。"
            self.window.show_update_link(f"✓ {self.info['tag']} 已下载好，点此安装")
        elif event == "failed":
            self.failed, self.message = True, payload
        else:
            self.message = "已取消下载"
        self.refresh()

    def cancel(self):
        self.stop.set()
        self.message = "正在取消…"
        self.refresh()

    def install(self):
        """正常走关闭流程（先保存进度），主循环结束后再启动安装。"""
        self.reopen = True
        self.window.close()
        self.reopen = self.window.closed  # 玩家在保存失败时选了不退出

    def save_cdk(self):
        value = self.entry.get().strip()
        try:
            secret = updater.protect(value) or None
            config.save_values(mirror_cdk=secret)
        except OSError:
            logging.warning("保存 CDK 失败")
            self.failed, self.message = True, "CDK 保存失败，请稍后重试"
            self.refresh()
            return
        self.cdk = value
        self.window.settings["mirror_cdk"] = secret or ""
        if self.state == "idle":
            self.check()

    def toggle_auto(self):
        self.auto = not self.auto
        self.window.settings["mirror_auto"] = self.auto
        try:
            config.save_values(mirror_auto=self.auto)
        except OSError:
            logging.warning("保存自动下载设置失败")  # 关闭软件时会再存一次
        self.refresh()

    # —— 界面 ——
    def open(self):
        if self.card is not None:
            self.card.lift()
            return
        card = self.card = self.window.floating_card()
        background = {"bg": C.CARD_ELEVATED}
        small = (FAMILY, 9)
        self.window.floating_header(card, "软件更新", self.close)
        self.message_label = tk.Label(card, fg=C.TEXT, font=(FAMILY, 10), justify="left", anchor="w", **background)
        self.message_label.pack(fill="x", pady=(px(6), 0))
        footer = tk.Frame(card, **background)
        footer.pack(side="bottom", fill="x")
        tk.Frame(footer, height=1, bg=C.BORDER).pack(fill="x", pady=(px(12), px(8)))
        tk.Label(footer, text="Mirror酱 CDK（可选）", fg=C.TEXT, font=(FAMILY, 9, "bold"), **background).pack(anchor="w")
        self.hint = tk.Label(footer, text="Mirror酱是第三方付费下载加速，国内更快。不填也能用 GitHub 免费更新。",
                             fg=C.MUTED, font=small, justify="left", **background)
        self.hint.pack(anchor="w", pady=(0, px(4)))
        line = tk.Frame(footer, **background)
        line.pack(fill="x")
        Pill(line, lambda: webbrowser.open(update.MIRROR_PAGE), "获取 CDK", compact=True,
             background=C.CARD_ELEVATED).pack(side="right", padx=(px(4), 0))
        Pill(line, self.save_cdk, "保存", compact=True, background=C.CARD_ELEVATED).pack(side="right", padx=(px(6), 0))
        self.entry = ttk.Entry(line, show="•", font=widgets.FONT)
        self.entry.insert(0, self.cdk)
        self.entry.bind("<Return>", lambda _: self.save_cdk())
        self.entry.pack(side="left", fill="x", expand=True)
        self.auto_pill = Pill(footer, self.toggle_auto, compact=True, background=C.CARD_ELEVATED)
        self.auto_pill.pack(anchor="w", pady=(px(8), 0))
        self.actions = tk.Frame(card, **background)
        self.actions.pack(side="bottom", fill="x", pady=(px(8), 0))
        self.bar = ttk.Progressbar(card, mode="determinate")
        self.notes = tk.Text(card, height=8, width=1, wrap="char", borderwidth=0, highlightthickness=0,
                             bg=C.FIELD, fg=C.TEXT, font=small, padx=px(8), pady=px(6))
        self.refresh()
        if self.info is None and self.state == "idle":
            self.check()

    def close(self, _event=None):
        if self.card is not None:
            self.card.destroy()
            self.card = None
            return "break"

    def refresh(self):
        if self.card is None:
            return
        self.message_label.configure(text=self.message, fg=C.DANGER_TEXT if self.failed else C.TEXT)
        for child in self.actions.winfo_children():
            child.destroy()

        def button(text, command, primary=True):
            primary = primary and not self.actions.winfo_children()
            Pill(self.actions, command, text, kind="primary" if primary else "normal",
                 background=C.CARD_ELEVATED).pack(side="left", padx=(0, px(6)))

        problem = (self.info or {}).get("problem")
        if self.state == "ready":
            button("安装并重启", self.install)
        elif self.state == "downloading":
            if not self.stop.is_set():
                button("取消", self.cancel, primary=False)
        elif self.state == "idle":
            if self.newer and self.kind:
                if self.info["mirror"]:
                    button("Mirror酱高速更新", lambda: self.download("mirror"))
                if self.info["github"]:
                    button("从 GitHub 更新", lambda: self.download("github"))
            if self.newer:
                button("打开发布页", lambda: webbrowser.open(self.info["page"]))
            else:
                button("检查更新", self.check, primary=False)
        if problem and self.cdk and not self.failed:
            self.message_label.configure(text=f"{self.message}\nMirror酱：{problem}")
        self.auto_pill.update_label(("● " if self.auto else "○ ") + "有新版时自动下载（需要 CDK）", self.auto)
        if self.newer:
            self.notes.configure(state="normal")
            self.notes.delete("1.0", "end")
            notes = update.release_notes(self.info["notes"], self.info["tag"])
            self.notes.insert("1.0", notes)
            lines = sum(1 + len(line) // 30 for line in notes.split("\n"))
            self.notes.configure(state="disabled", height=max(3, min(10, lines)))
        self.bar.pack_forget()
        self.notes.pack_forget()
        if self.state == "downloading":
            self.bar.pack(side="bottom", fill="x", pady=(px(8), 0))
            self.show_progress()
        if self.newer:
            self.notes.pack(fill="both", expand=True, pady=(px(8), 0))
        self.place()

    def show_progress(self):
        done, total = self.progress
        self.bar.configure(value=done, maximum=max(total, 1))
        if done and not self.stop.is_set():
            self.message_label.configure(text=f"正在下载 {self.info['tag']} · {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                                         if done < total else "正在校验并解压…")

    def place(self):
        if self.card is None:
            return
        canvas = self.window.canvas
        width = max(1, min(px(440), canvas.winfo_width() - px(16)))
        for label in (self.message_label, self.hint):
            label.configure(wraplength=max(1, width - px(36)))
        self.card.update_idletasks()
        height = max(1, min(self.card.winfo_reqheight(), canvas.winfo_height() - px(16)))
        self.card.place(relx=.5, rely=.5, anchor="center", width=width, height=height)
        self.card.lift()
