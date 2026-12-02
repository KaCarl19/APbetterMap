"""蓝原更好的地图（APbetterMap）入口。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Event, Thread
from time import perf_counter

import cv2

from bsm.assets import download_all, download_bundle, missing_assets
from bsm.capture import Capture, configure_process
from bsm.config import load, setup_logging
from bsm.heading import estimate_heading
from bsm.kibo_catch import analyze_catch_frame
from bsm.poi import FILES, POIIndex
from bsm.locator import Matcher, SCALES, Tracker
from bsm.mapdata import ROOT, MapData, build_maps, read_image


class LiveWorker:
    def __init__(self, hz, region):
        self.events = SimpleQueue()
        self.selection = SimpleQueue()
        self.stop = Event()
        self.sweep_active = Event()
        self.asset_stop = Event()
        self.asset_thread = None
        self.asset_results = SimpleQueue()
        self.region = region
        self.period = 1 / min(15, max(1, hz))

    def drain(self):
        while True:
            try:
                yield self.events.get_nowait()
            except Empty:
                return

    def status(self, value):
        self.events.put(("status", value))

    def start_asset_download(self):
        if self.stop.is_set() or (self.asset_thread and self.asset_thread.is_alive()):
            return False
        self.asset_stop = Event()
        self.asset_thread = Thread(target=self.download_assets, args=(self.asset_stop,),
                                   daemon=True, name="素材下载")
        self.asset_thread.start()
        return True

    def cancel_asset_download(self):
        self.asset_stop.set()

    def download_assets(self, stop_event):
        report = lambda *progress: self.events.put(("assets_progress", progress))  # noqa: E731
        try:
            try:
                # 首选本项目 GitHub 发布页的素材包：一次下载，不给原站逐张抓取增加负担。
                download_bundle(report, stop_event)
            except Exception:  # noqa: BLE001 — 素材包不可用时再回退到原站
                if stop_event.is_set():
                    raise
                logging.warning("GitHub 素材包不可用，改从原站下载", exc_info=True)
            if not stop_event.is_set():
                download_all(report, stop_event)  # 只会补齐仍缺的文件；素材包齐全时这里几乎不发请求
        except Exception:
            logging.exception("地图素材下载失败")
            self.asset_results.put("下载失败，请检查网络和文件夹写入权限")
        else:
            self.asset_results.put("已取消下载" if stop_event.is_set() else None)

    def assets_finished(self):
        if self.asset_thread is None or self.asset_thread.is_alive():
            return False
        try:
            error = self.asset_results.get_nowait()
        except Empty:
            return False
        if error:
            self.events.put(("assets_error", error))
            return False
        return True

    def publish_pois(self, regions):
        points = {}
        for region in regions:
            if not (ROOT / "maps" / "poi" / FILES[region]).is_file():
                continue
            try:
                points[region] = POIIndex.load(region)
            except (OSError, ValueError, KeyError):
                logging.exception("区域 %s 的点位载入失败", region)
        self.events.put(("pois", points))

    def load_maps(self):
        maps = {region: MapData(region) for region in build_maps(status=self.status)}
        self.events.put(("maps", maps))
        self.publish_pois(maps)
        return maps

    def refresh_assets(self):
        try:
            maps = self.load_maps()
        except (OSError, cv2.error):
            logging.exception("生成地图缓存失败")
            self.events.put(("assets_error", "生成地图缓存失败，请检查磁盘空间"))
            return None
        self.events.put(("assets_ready", None))
        summary = missing_assets()
        if any(tile["missing"] for tile in summary["tiles"].values()) or summary["poi"]["missing"]:
            self.events.put(("assets_missing", summary))
        return maps

    def run(self):
        try:
            summary = missing_assets()
            missing = any(tile["missing"] for tile in summary["tiles"].values()) or summary["poi"]["missing"]
            # Cache building already discovers usable regions independently,
            # including native maps and regions with partial tile coverage.
            maps = self.load_maps()
            if missing:
                self.events.put(("assets_missing", summary))
            if not maps and missing:
                self.status("等待下载地图素材")
                while not maps and not self.stop.wait(.1):
                    if self.assets_finished():
                        maps = self.refresh_assets() or {}
            if self.stop.is_set():
                return
            if not maps:
                self.status("未找到地图瓦片")
                return
            matcher = Matcher(maps)
            capture = Capture()
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    self.track(capture, matcher, executor)
            finally:
                capture.close()
        except Exception:
            logging.exception("地图工作线程错误")
            self.status("运行错误，请查看日志")

    def track(self, capture, matcher, executor):
        tracker = Tracker(matcher, self.region)
        generation = epoch = 0
        pending = None
        last_time = None
        previous_state = None
        previous_window = (None, None, None)
        next_catch_check = 0.0
        catch_screen_active = False
        while not self.stop.is_set():
            start = perf_counter()
            if self.assets_finished():
                refreshed = self.refresh_assets()
                if refreshed:
                    matcher = Matcher(refreshed)
                    tracker = Tracker(matcher, tracker.region)
                    epoch += 1
            try:
                while True:
                    generation, region = self.selection.get_nowait()
                    tracker = Tracker(matcher, region)
                    epoch += 1
            except Empty:
                pass
            calibrating = False

            def show_calibration():
                nonlocal calibrating
                calibrating = True
                self.status("正在校准小地图")

            try:
                frame, capture_state = capture.grab(start, show_calibration)
            except Exception:
                if previous_state != "抓屏失败":
                    logging.exception("抓屏失败")
                frame, capture_state = None, "抓屏失败"
            snapshot = capture.window_snapshot
            if snapshot != previous_window:
                previous_window = snapshot
                self.events.put(("roi", snapshot))
            was_visible = tracker.visible
            fix, state, _ = tracker.step(frame, start)
            if tracker.visible != was_visible or (pending and fix):
                epoch += 1
            if pending and pending[0].done():
                future, request_epoch, sample_time, scope = pending
                try:
                    vote, elapsed = future.result()
                    logging.debug("全图搜索 %.1f 毫秒", elapsed)
                    if request_epoch == epoch and start-sample_time <= 1.2:
                        acquired = tracker.finish_search(vote, sample_time, scope)
                        if acquired:
                            # The vote belongs to an older frame. Track forward
                            # before pairing its position with the current heading.
                            fix, state, _ = tracker.step(frame, start)
                except Exception:
                    logging.exception("全图搜索失败")
                pending = None
            state = capture_state or state
            capture.report(state, start)
            if tracker.visible and not fix and pending is None and tracker.search_due(start):
                scope = tracker.search_region
                pending = executor.submit(timed_search, matcher, frame, scope), epoch, start, scope
            located = frame is not None and fix is not None and state == "已定位"
            heading = estimate_heading(frame) if located else None
            elapsed = (perf_counter()-start)*1000
            fps = 1/(start-last_time) if last_time is not None else 0
            last_time = start
            if state != previous_state:
                logging.info("%s", state)
                previous_state = state
            display_state = "正在校准小地图" if calibrating and capture_state != "抓屏失败" else state
            self.events.put(("frame", (generation, fix, display_state, elapsed, fps, heading)))
            if self.sweep_active.is_set():
                if not located and capture_state not in ("未找到游戏", "抓屏失败") and start >= next_catch_check:
                    next_catch_check = start + 0.6
                    full_frame = capture.grab_client()
                    if full_frame is not None:
                        catch_result = analyze_catch_frame(full_frame)
                        if catch_result.is_catch_screen:
                            catch_screen_active = True
                            self.events.put(("catch_frame", catch_result))
                        elif catch_screen_active:
                            catch_screen_active = False
                            self.events.put(("catch_clear", None))
                elif located and catch_screen_active:
                    catch_screen_active = False
                    self.events.put(("catch_clear", None))
            elif catch_screen_active:
                catch_screen_active = False
                self.events.put(("catch_clear", None))
            period = 1 if capture_state == "未找到游戏" else self.period
            self.stop.wait(max(0, period - (perf_counter()-start)))


def timed_search(matcher, frame, region):
    start = perf_counter()
    fix = matcher.global_search(frame, SCALES, region)
    return fix, (perf_counter()-start)*1000


def replay(folder, matcher, region=None):
    tracker = Tracker(matcher, region)
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise ValueError(f"目录中没有截图 {folder}")
    for index, path in enumerate(paths):
        now = int(path.stem)/5 if path.stem.isdecimal() else index/5
        frame = read_image(path)
        start = perf_counter()
        fix, state, mode = tracker.step(frame, now)
        tracking_ms = (perf_counter()-start)*1000 if mode else None
        global_ms = None
        if not fix and state != "小地图不可见" and tracker.search_due(now):
            scope = tracker.search_region
            vote, global_ms = timed_search(matcher, frame, scope)
            fix = tracker.finish_search(vote, now, scope)
            if fix:
                state = "已定位"
        yield path, now, fix, state, tracking_ms, global_ms


def selftest(folder):
    maps = {region: MapData(region) for region in build_maps(status=print)}
    matcher = Matcher(maps)
    total = locked = 0
    for path, now, fix, state, _, _ in replay(folder, matcher):
        frame = read_image(path)
        heading = estimate_heading(frame) if state != "小地图不可见" else None
        total += state != "小地图不可见"
        locked += state == "已定位"
        coordinates = (f"{fix.region} {fix.x:.0f},{fix.y:.0f} "
                       f"分数={fix.score:.3f}") if fix else "—"
        angle = "—" if heading is None else f"{heading:.0f}°"
        print(f"{path.name} {state} {coordinates} 朝向={angle}")
    if total:
        print(f"定位 {locked}/{total} ({locked/total:.1%})")


def make_lan(maps_getter):
    from bsm.lan import LanServer
    return LanServer(maps_getter)


def main():
    parser = argparse.ArgumentParser(description="蓝原更好的地图 APbetterMap")
    parser.add_argument("--selftest", type=Path, metavar="截图目录", help="离线跟踪截图")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.selftest:
        selftest(args.selftest)
        return
    import ctypes
    # 单实例：已经开着就直接退出（不弹窗、不抢焦点）
    _mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\APbetterMap.single")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        return
    configure_process()
    setup_logging(console=sys.stderr is not None)
    import tkinter as tk
    from bsm.ui import MapWindow
    settings = load()
    from bsm.hotkey import GlobalHotkey
    hotkey = GlobalHotkey()
    try:
        from bsm.capture import foreground
        previous = foreground()  # 启动前的前台窗口（通常是游戏），稍后还给它
        try:  # 让任务栏显示本软件自己的图标，而不是 Python 的
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("APbetterMap")
        except (AttributeError, OSError):
            pass
        root = tk.Tk()
        root.withdraw()
        from bsm.mapdata import RESOURCES
        icon = RESOURCES / "assets" / "app.ico"
        if icon.exists():
            root.iconbitmap(default=str(icon))
        worker = LiveWorker(float(settings["hz"]),
                            None if settings["region"] == "auto" else settings["region"])
        window = MapWindow(root, settings, worker, make_lan, hotkey)
        window.show(previous)
        hotkey.start(window.overlay.settings["hotkey"], {"sweep_switch": "S"})
        Thread(target=worker.run, daemon=True, name="地图定位").start()
        root.mainloop()
    except Exception:
        logging.exception("蓝原更好的地图启动失败")
    finally:
        hotkey.stop()


if __name__ == "__main__":
    main()

