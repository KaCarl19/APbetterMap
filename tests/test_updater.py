"""软件内更新：查询、CDK 错误、校验、解压、替换和失败回滚。不联网，不碰真实安装目录。"""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
import zipfile

from bsm import config, update, updater

SECRET = "my-secret-cdk"


def reply(payload):
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def github(tag, digest="a" * 64):
    base = f"https://github.com/{update.REPO}/releases/"
    return {"tag_name": tag, "html_url": base + f"tag/{tag}", "body": f"**{tag} 更新**\n- 内容", "assets": [
        {"name": f"APbetterMap-{tag}-win64-{end}", "size": 5, "digest": f"sha256:{digest}",
         "browser_download_url": base + f"download/{tag}/APbetterMap-{tag}-win64-{end}"}
        for end in ("setup.exe", "full.zip")]}


def mirror(tag, **data):
    return {"code": 0, "data": {"version_name": tag, "release_note": "", **data}}


def opener(mirror_payload, github_payload, requests=None):
    def open_(request, timeout):
        url = request.full_url
        if requests is not None:
            requests.append(url)
        payload = mirror_payload if url.startswith(update.MIRROR_API) else github_payload
        if isinstance(payload, Exception):
            raise payload
        return reply(payload)
    return open_


class QueryTests(unittest.TestCase):
    def test_request_matches_uploaded_packages(self):
        for kind, arch in (("setup", "x64"), ("zip", "")):
            seen = []
            update.check(SECRET, kind, opener(mirror("v9.0.0"), github("v9.0.0"), seen))
            query = parse_qs(urlsplit(seen[0]).query, keep_blank_values=True)
            self.assertEqual((query["os"], query["arch"], query["cdk"]), (["win"], [arch], [SECRET]))
            self.assertNotIn(SECRET, seen[1])  # CDK 只发给 Mirror酱

    def test_without_cdk_github_package_is_used(self):
        info = update.check("", "zip", opener(mirror("v9.0.0"), github("v9.0.0")))
        self.assertIsNone(info["mirror"])
        self.assertTrue(info["github"]["url"].endswith("full.zip"))

    def test_newest_source_wins_and_stale_package_is_dropped(self):
        old = mirror("v8.0.0", url="https://m/x", sha256="b" * 64)
        info = update.check(SECRET, "setup", opener(old, github("v9.0.0")))
        self.assertEqual(info["tag"], "v9.0.0")
        self.assertIsNone(info["mirror"])

    def test_cdk_problem_is_explained_and_github_still_works(self):
        body = reply({"code": 7001, "msg": "x", "data": {"version_name": "v9.0.0"}})
        error = HTTPError("https://mirrorchyan.com", 403, "Forbidden", {}, body)
        info = update.check(SECRET, "zip", opener(error, github("v9.0.0")))
        self.assertIn("过期", info["problem"])
        self.assertIsNotNone(info["github"])

    def test_one_source_down_or_both(self):
        self.assertEqual(update.check("", "zip", opener(OSError(), github("v9.0.0")))["tag"], "v9.0.0")
        self.assertEqual(update.check("", "zip", opener(mirror("v9.0.0"), OSError()))["tag"], "v9.0.0")
        with self.assertRaises(ConnectionError):
            update.check("", "zip", opener(OSError(), OSError()))

    def test_unverifiable_or_incremental_package_is_refused(self):
        for data in ({"url": "https://m/x"}, {"url": "http://m/x", "sha256": "b" * 64},
                     {"url": "https://m/x", "sha256": "b" * 64, "update_type": "incremental"}):
            self.assertIsNone(update.mirror_release("", opener=opener(mirror("v9", **data) | {
                "data": {"version_name": "v9.0", **data}}, None))["package"])
        self.assertIsNone(update.github_package(update.latest_release(opener=opener(
            None, github("v9.0.0", digest="bad"))), "zip"))

    def test_failures_never_log_the_cdk(self):
        failing = opener(OSError(f"https://x/?cdk={SECRET}"), OSError())
        with self.assertLogs(level="DEBUG") as logs, self.assertRaises(ConnectionError) as caught:
            update.check(SECRET, "zip", failing)
        self.assertNotIn(SECRET, "\n".join(logs.output))
        self.assertIsNone(caught.exception.__cause__)

    def test_release_notes_keep_only_this_version(self):
        text = "介绍\n\n**v1.9.0 更新**\n- ☁️ **云游戏**：[说明](https://x)\n  - 细节\n\n**功能**\n- 其他"
        self.assertEqual(update.release_notes(text, "v1.9.0"), "• ☁ 云游戏：说明\n  • 细节")


class SecretTests(unittest.TestCase):
    def test_round_trip_and_garbage(self):
        stored = updater.protect(SECRET)
        self.assertNotIn(SECRET, stored)
        self.assertEqual(updater.unprotect(stored), SECRET)
        for bad in (None, 3, "", "不是", "QUJD"):
            self.assertEqual(updater.unprotect(bad), "")

    def test_saving_keeps_other_settings(self):
        with TemporaryDirectory() as folder, patch.object(config, "PATH", Path(folder) / "config.json"):
            config.PATH.write_text('{"zoom": 2, "calibration": {"1x1": [1]}}', encoding="utf-8")
            config.save_values(mirror_cdk="x")
            config.save_values(mirror_cdk=None, mirror_auto=True)
            self.assertEqual(json.loads(config.PATH.read_text("utf-8")),
                             {"zoom": 2, "calibration": {"1x1": [1]}, "mirror_auto": True})


def package(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, text in files.items():
            bundle.writestr(name, text)
    return buffer.getvalue()


NEW = {"APbetterMap.exe": "new exe", "_internal/a.dll": "new a", "maps/tiles/1.png": "new tile",
       "maps/tiles/same.png": "same", "说明.txt": "new"}


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name, text in {"APbetterMap.exe": "old exe", "_internal/a.dll": "old a", "_internal/stale.dll": "old",
                           "maps/tiles/1.png": "old tile", "maps/tiles/same.png": "same", "maps/cache/c": "cache",
                           "data/user.json": "progress", "config.json": "settings", "logs/bsm.log": "log"}.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.before = self.snapshot()

    def snapshot(self):
        return {path.relative_to(self.root).as_posix(): path.read_text("utf-8") for path in self.root.rglob("*")
                if path.is_file() and updater.WORK not in path.parts}

    def fetch(self, content, kind="zip", digest=None, stop=None, progress=lambda *_: None):
        spec = {"url": "https://x/p", "size": len(content),
                "sha256": digest or hashlib.sha256(content).hexdigest()}
        return updater.download(spec, kind, progress, stop or Event(), root=self.root,
                                opener=lambda request, timeout: io.BytesIO(content))

    def test_kind(self):
        self.assertIsNone(updater.install_kind(self.root, frozen=False))
        self.assertEqual(updater.install_kind(self.root, frozen=True), "zip")
        (self.root / "unins000.exe").touch()
        self.assertEqual(updater.install_kind(self.root, frozen=True), "setup")

    def test_replaces_program_and_keeps_player_data(self):
        for prefix in ("", "APbetterMap/"):  # 压缩包可能多套一层文件夹
            exe = self.fetch(package({prefix + name: text for name, text in
                                      {**NEW, "data/user.json": "bad", "config.json": "bad"}.items()}))
            updater.replace_files(exe.parent, self.root)
            after = self.snapshot()
            for name, text in NEW.items():
                self.assertEqual(after[name], text)
            for name in ("data/user.json", "config.json", "logs/bsm.log", "maps/cache/c"):
                self.assertEqual(after[name], self.before[name])
            self.assertNotIn("_internal/stale.dll", after)
        self.assertTrue(updater.discard_work(self.root))
        self.assertFalse((self.root / updater.WORK).exists())

    def test_any_failed_step_restores_the_old_version(self):
        exe = self.fetch(package(NEW))
        real, total = updater.os.rename, 7  # _internal 2 步、图块 2 步、新说明 1 步、exe 2 步
        for broken in range(total):
            count = iter(range(100))

            def rename(source, target):
                if next(count) == broken:
                    raise OSError("磁盘错误")
                real(source, target)

            with self.subTest(broken=broken), patch.object(updater.os, "rename", rename):
                with self.assertRaises(OSError):
                    updater.replace_files(exe.parent, self.root, sleep=lambda _: None)
                self.assertEqual(self.snapshot(), self.before)
        with patch.object(updater.os, "rename", side_effect=real) as counted:
            updater.replace_files(exe.parent, self.root)
        self.assertEqual(counted.call_count, total)

    def test_busy_file_is_retried(self):
        exe = self.fetch(package(NEW))
        real, failures = updater.os.rename, iter([PermissionError(), PermissionError()])

        def rename(source, target):
            for error in failures:
                raise error
            real(source, target)

        with patch.object(updater.os, "rename", rename):
            updater.replace_files(exe.parent, self.root, sleep=lambda _: None)
        self.assertEqual(self.snapshot()["APbetterMap.exe"], "new exe")

    def test_bad_downloads_leave_nothing_behind(self):
        content = package(NEW)
        cases = [(content, "0" * 64), (b"not a zip", None), (package({"readme.txt": "x"}), None)]
        cases += [(package({**NEW, name: "x"}), None) for name in ("../evil.txt", "/evil.txt", "C:/evil.txt", "a\\..\\..\\b")]
        for data, digest in cases:
            with self.subTest(size=len(data)), self.assertRaises(updater.UpdateError):
                self.fetch(data, digest=digest)
            self.assertFalse((self.root / updater.WORK).exists())
        self.assertEqual(self.snapshot(), self.before)

    def test_cancel_and_network_error(self):
        stop = Event()
        stop.set()
        self.assertIsNone(self.fetch(package(NEW), stop=stop))
        self.assertFalse((self.root / updater.WORK).exists())
        with self.assertLogs(level="WARNING") as logs, self.assertRaises(updater.UpdateError):
            updater.download({"url": "https://x/?sign=1", "size": 1, "sha256": "0" * 64}, "zip", Mock(), Event(),
                             root=self.root, opener=Mock(side_effect=OSError("https://x/?sign=1")))
        self.assertNotIn("sign", "\n".join(logs.output))

    def test_apply_refuses_unrelated_folder(self):
        with patch.object(updater, "start") as start, self.assertRaises(ValueError):
            updater.apply_update(self.root, 1, source=self.root.parent)
        start.assert_not_called()

    def test_launch_commands(self):
        with patch.object(updater, "start") as start:
            updater.launch(self.root / "setup.exe", "setup", self.root)
            self.assertIn("/RELAUNCH=1", start.call_args.args[0])
            updater.launch(self.root / "setup.exe", "setup", self.root, reopen=False)
            self.assertIn("/VERYSILENT", start.call_args.args[0])
            updater.launch(self.root / "x.exe", "zip", self.root, reopen=False)
            self.assertIn("--no-open", start.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
