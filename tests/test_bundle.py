import io
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
import zipfile

import cv2
import numpy as np

from bsm import assets, update
from bsm.qr import encode
from r18_fixtures import POINT, image_bytes, poi_bytes


def make_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class FakeReply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def fake_opener(release, archive):
    def opener(request, timeout=None):
        url = getattr(request, "full_url", request)
        if url == update.LATEST_API:
            return FakeReply(json.dumps(release).encode("utf-8"))
        if url == "https://example.invalid/assets.zip":
            return FakeReply(archive)
        raise AssertionError(f"unexpected url {url}")
    return opener


RELEASE = {"tag_name": "v9.9.9", "html_url": "https://github.com/KaCarl19/APbetterMap/releases/tag/v9.9.9",
           "assets": [{"name": "APbetterMap-v9.9.9-win64-full.zip", "browser_download_url": "https://x/full.zip", "size": 1},
                      {"name": "APbetterMap-assets-v9.9.9.zip",
                       "browser_download_url": "https://example.invalid/assets.zip", "size": 0}]}


class BundleTests(unittest.TestCase):
    def test_extracts_only_whitelisted_missing_files(self):
        archive = make_zip({
            "maps/tiles/xysg/0_0.png": image_bytes(),
            "maps/tiles/fls/-3_2.png.404": b"",
            "maps/poi/tc-100000.js": poi_bytes([POINT]),
            "maps/poi/icons/chest.png": image_bytes((81, 61)),
            "maps/native/tex_minimap_200000.webp": image_bytes((2048, 2048), "WEBP"),
            "素材来源与免责声明.txt": b"notice",
            "../evil.txt": b"x",
            "maps/../escape.py": b"x",
            "maps/tiles/xll/0_0.png": b"generated-not-shipped",
            "C:/Windows/evil.dll": b"x",
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "maps"
            (root / "poi").mkdir(parents=True)
            (root / "poi" / "tc-100000.js").write_bytes(poi_bytes([POINT]))
            progress = []
            written = assets.download_bundle(lambda *a: progress.append(a), Event(), root=root,
                                             opener=fake_opener(RELEASE, archive))
            self.assertEqual(written, 4)
            self.assertEqual((root / "poi" / "tc-100000.js").read_bytes(), poi_bytes([POINT]))  # 已有文件不覆盖
            self.assertEqual((root / "tiles" / "xysg" / "0_0.png").read_bytes(), image_bytes())
            self.assertTrue((root / "native" / "tex_minimap_200000.webp").is_file())
            self.assertFalse((Path(directory) / "evil.txt").exists())
            self.assertFalse((Path(directory) / "escape.py").exists())
            self.assertFalse((root / "tiles" / "xll").exists())
            self.assertFalse(any(p.name.endswith(".part") for p in root.rglob("*")))
            self.assertTrue(progress)

    def test_cancel_writes_nothing(self):
        archive = make_zip({"maps/tiles/xysg/0_0.png": b"tile"})
        stop = Event()
        stop.set()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "maps"
            self.assertEqual(assets.download_bundle(lambda *a: None, stop, root=root,
                                                    opener=fake_opener(RELEASE, archive)), 0)
            self.assertFalse((root / "tiles").exists())

    def test_missing_bundle_raises_for_fallback(self):
        release = {**RELEASE, "assets": RELEASE["assets"][:1]}
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(LookupError):
            assets.download_bundle(lambda *a: None, Event(), root=Path(directory),
                                   opener=fake_opener(release, b""))


class UpdateTests(unittest.TestCase):
    def test_version_compare(self):
        self.assertTrue(update.is_newer("v1.3.1", "1.3.0"))
        self.assertTrue(update.is_newer("v2.0", "1.9.9"))
        self.assertFalse(update.is_newer("v1.3.0", "1.3.0"))
        self.assertFalse(update.is_newer("v1.2.9", "1.3.0"))
        self.assertFalse(update.is_newer("nightly", "1.3.0"))

    def test_latest_release_parsing(self):
        info = update.latest_release(opener=fake_opener(RELEASE, b""))
        self.assertEqual(info["tag"], "v9.9.9")
        self.assertEqual(update.assets_bundle(info)["name"], "APbetterMap-assets-v9.9.9.zip")


class QRTests(unittest.TestCase):
    def test_round_trip_with_opencv_decoder(self):
        detector = cv2.QRCodeDetector()
        for text in ("http://192.168.1.23:8765/?k=Abc123Xyz789", "http://10.0.0.5:8766/?k=Zz9_-Zz9_-Zz"):
            matrix = encode(text)
            n = len(matrix)
            image = np.full(((n + 8) * 6, (n + 8) * 6), 255, np.uint8)
            for r in range(n):
                for c in range(n):
                    if matrix[r][c]:
                        image[(r + 4) * 6:(r + 5) * 6, (c + 4) * 6:(c + 5) * 6] = 0
            self.assertEqual(detector.detectAndDecode(image)[0], text)


if __name__ == "__main__":
    unittest.main()
