"""软件内更新：下载、校验、替换，然后重新打开。

- 安装版（目录里有 unins000.exe）：下载安装包，退出后静默覆盖安装，由安装包重新打开软件。
- 免安装版：下载完整压缩包并解到 .apb-update/new，退出后由**新版程序自己**把文件换进来，失败会换回旧版。
- 从源码运行：不自动更新，只打开发布页。

玩家的 data/、config.json、logs/ 从不改动。
"""
import base64
import ctypes as c
from ctypes import wintypes as w
import filecmp
import hashlib
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
from urllib.request import Request, urlopen
import zipfile

from .mapdata import ROOT
from .update import USER_AGENT

EXE = "APbetterMap.exe"
WORK = ".apb-update"
KEEP = {"data", "logs", "config.json", WORK, "unins000.exe", "unins000.dat"}
PACKAGE_LIMIT = 600_000_000     # 下载大小上限
UNPACKED_LIMIT = 2_000_000_000  # 解压后大小上限


class UpdateError(Exception):
    """可以直接显示给玩家的更新失败原因。"""


def install_kind(root=ROOT, frozen=None):
    """"setup" / "zip"；从源码运行时返回 None。"""
    if not (getattr(sys, "frozen", False) if frozen is None else frozen):
        return None
    return "setup" if (Path(root) / "unins000.exe").is_file() else "zip"


# —— CDK 用 Windows DPAPI 加密保存：config.json 被发给别人也看不到 ——
class _Blob(c.Structure):
    _fields_ = [("size", w.DWORD), ("data", c.POINTER(c.c_char))]


def _dpapi(name, data):
    function = getattr(c.WinDLL("crypt32", use_last_error=True), name)
    function.restype = w.BOOL
    function.argtypes = [c.POINTER(_Blob), c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, w.DWORD, c.POINTER(_Blob)]
    buffer = c.create_string_buffer(data, len(data))
    source, result = _Blob(len(data), c.cast(buffer, c.POINTER(c.c_char))), _Blob()
    if not function(c.byref(source), None, None, None, None, 1, c.byref(result)):  # CRYPTPROTECT_UI_FORBIDDEN
        raise OSError("Windows 加密服务不可用")
    try:
        return c.string_at(result.data, result.size)
    finally:
        free = c.WinDLL("kernel32").LocalFree
        free.argtypes, free.restype = [c.c_void_p], c.c_void_p
        free(result.data)


def protect(text):
    return base64.b64encode(_dpapi("CryptProtectData", text.encode("utf-8"))).decode("ascii") if text else ""


def unprotect(value):
    """解不开（换了电脑或账号、内容损坏）就当没填。"""
    if not value or not isinstance(value, str):
        return ""
    try:
        return _dpapi("CryptUnprotectData", base64.b64decode(value, validate=True)).decode("utf-8")
    except (OSError, ValueError):
        return ""


# —— 下载 ——
def download(package, kind, progress, stop, *, root=ROOT, opener=urlopen):
    """单连接下载并核对 SHA-256；免安装包顺便解压好。返回要启动的文件，取消时返回 None。"""
    work = Path(root) / WORK
    discard_work(root)
    size = package["size"]
    need = (size or 200_000_000) * (4 if kind == "zip" else 2)
    try:
        work.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(work).free < need:
            raise UpdateError(f"磁盘空间不足，至少需要 {need / 1e6:.0f} MB")
        archive = work / ("setup.exe" if kind == "setup" else "package.zip")
        digest, received = hashlib.sha256(), 0
        request = Request(package["url"], headers={"User-Agent": USER_AGENT})
        with opener(request, timeout=30) as reply, open(archive, "wb") as output:
            while chunk := reply.read(1 << 18):
                if stop.is_set():
                    break
                received += len(chunk)
                if received > PACKAGE_LIMIT:
                    raise UpdateError("下载的文件大小异常，已停止")
                output.write(chunk)
                digest.update(chunk)
                progress(received, max(size, received))
        if stop.is_set():
            discard_work(root)
            return None
        if digest.hexdigest() != package["sha256"]:
            raise UpdateError("下载的文件不完整或已损坏，请重试")
        if kind == "setup":
            return archive
        staged = unpack(archive, work / "new", stop)
        archive.unlink(missing_ok=True)
        if staged is None:
            discard_work(root)
        return staged
    except UpdateError:
        discard_work(root)
        raise
    except Exception as error:
        discard_work(root)
        # 不带原始异常：urllib 的异常文字里可能有带签名的下载地址。
        logging.warning("下载更新失败：%s", type(error).__name__)
        raise UpdateError("写入文件失败，请检查磁盘和文件夹权限" if isinstance(error, PermissionError)
                          else "下载失败，请检查网络后重试") from None


def unpack(archive, folder, stop):
    """先检查全部条目再解压，返回新版 exe 的路径。"""
    try:
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            if sum(member.file_size for member in members) > UNPACKED_LIMIT:
                raise UpdateError("更新包内容异常，已停止")
            for member in members:
                name = member.filename.replace("\\", "/")
                parts = PurePosixPath(name).parts
                if (not parts or name.startswith("/") or ".." in parts or ":" in name
                        or (member.external_attr >> 16) & 0o170000 == 0o120000):
                    raise UpdateError("更新包内容异常，已停止")
            for member in members:
                if stop.is_set():
                    return None
                bundle.extract(member, folder)
    except zipfile.BadZipFile:
        raise UpdateError("更新包已损坏，请重试") from None
    # 压缩包里可能直接是文件，也可能多套了一层文件夹。
    for exe in (folder / EXE, *folder.glob(f"*/{EXE}")):
        if exe.is_file() and (exe.parent / "_internal").is_dir():
            return exe
    raise UpdateError("更新包里没有找到程序")


def discard_work(root=ROOT, attempts=1, sleep=time.sleep):
    """删除更新用的临时文件夹（只删本软件自己建的 .apb-update）。"""
    folder = Path(root) / WORK
    for attempt in range(attempts):
        if not folder.exists():
            return True
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists() and attempt < attempts - 1:
            sleep(1)
    return not folder.exists()


# —— 替换 ——
def launch(path, kind, root=ROOT, *, reopen=True):
    """本软件即将退出时调用：交给安装包或新版程序继续。reopen=False：装好后不打开（玩家只是想关掉软件）。"""
    if kind == "setup":
        command = [str(path), "/SILENT" if reopen else "/VERYSILENT", "/NORESTART",
                   f"/RELAUNCH={int(reopen)}", f"/DIR={root}"]
    else:
        command = [str(path), "--apply-update", str(root), "--wait-pid", str(os.getpid())]
        if not reopen:
            command.append("--no-open")
    start(command, cwd=Path(path).parent)


def start(command, cwd):
    """启动另一个程序；清掉 PyInstaller 给自己子进程用的环境，否则新程序会去找旧版的库。"""
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("_PYI_", "_MEIPASS"))}
    environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    if getattr(sys, "frozen", False):
        c.WinDLL("kernel32").SetDllDirectoryW(None)
    subprocess.Popen(command, cwd=cwd, env=environment, close_fds=True)


def wait_exit(pid, timeout=60):
    """等旧版退出。返回 False 表示超时。"""
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = w.HANDLE
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return True
    try:
        return kernel.WaitForSingleObject(handle, round(timeout * 1000)) == 0
    finally:
        kernel.CloseHandle(handle)


def _retry(action, *args, attempts=20, sleep=time.sleep):
    """杀毒软件、索引服务会短暂占用刚退出的程序文件。"""
    for attempt in range(attempts):
        try:
            return action(*args)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            sleep(.5)


def replace_files(source, target, *, sleep=time.sleep):
    """把 source 里的新版换进 target；任何一步失败都换回旧版并抛出异常。"""
    source, target = Path(source), Path(target)
    work = target / WORK
    backup, ready = work / "backup", work / "ready"
    for folder in (backup, ready):
        shutil.rmtree(folder, ignore_errors=True)
    # 最慢的复制先做完，真正动旧文件时只剩改名。
    shutil.copytree(source / "_internal", ready / "_internal")
    swaps = [(ready / "_internal", target / "_internal")]
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if path.is_dir() or relative.parts[0] in KEEP or relative.parts[0] == "_internal" or relative.name == EXE:
            continue
        destination = target / relative
        if destination.is_file() and filecmp.cmp(path, destination, shallow=False):
            continue
        copy = ready / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
        swaps.append((copy, destination))
    shutil.copy2(source / EXE, ready / EXE)
    swaps.append((ready / EXE, target / EXE))
    moved, placed = [], []
    try:
        for new, old in swaps:
            if old.exists():
                kept = backup / old.relative_to(target)
                kept.parent.mkdir(parents=True, exist_ok=True)
                _retry(os.rename, old, kept, sleep=sleep)
                moved.append((kept, old))
            old.parent.mkdir(parents=True, exist_ok=True)
            _retry(os.rename, new, old, sleep=sleep)
            placed.append(old)
    except OSError:
        for path in reversed(placed):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        for kept, old in reversed(moved):
            _retry(os.rename, kept, old, sleep=sleep)
        raise


def apply_update(target, pid, *, source=ROOT, reopen=True, show_error=None):
    """新版程序以 --apply-update 启动时执行：等旧版退出、换文件、打开新版。"""
    target, source = Path(target).resolve(), Path(source).resolve()
    if not (target / EXE).is_file() or (target / WORK).resolve() not in source.parents:
        raise ValueError("更新目录不正确")
    (target / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, filename=target / "logs" / "update.log", encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        if not wait_exit(pid):
            raise UpdateError("旧版本还没有退出")
        replace_files(source, target)
        logging.info("更新完成")
    except (OSError, UpdateError, shutil.Error) as error:
        logging.exception("更新失败，已保留旧版本")
        if show_error:
            show_error(error)
        if isinstance(error, UpdateError):
            return False  # 旧版还开着，不用再打开
    if reopen:
        start([str(target / EXE)], cwd=target)
    return True
