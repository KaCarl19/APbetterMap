import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError

from bsm.update import cached_latest_release, ReleaseCheckDeferred


class ReleaseCacheTests(unittest.TestCase):
    def test_success_reused_across_calls(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "release.json"
            calls = []
            def opener(request, timeout):
                calls.append(request)
                return io.BytesIO(json.dumps({"tag_name": "v1.2.3"}).encode())
            first = cached_latest_release(opener=opener, cache_path=path, clock=lambda: 10000)
            second = cached_latest_release(opener=opener, cache_path=path, clock=lambda: 10020)
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1)

    def test_rate_limit_persisted(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "release.json"
            calls = []
            def opener(request, timeout):
                calls.append(request)
                raise HTTPError(request.full_url, 403, "rate limit exceeded",
                                {"X-RateLimit-Reset": "10200"}, None)
            for now in (10000, 10010, 10210):
                with self.assertRaises(ReleaseCheckDeferred):
                    cached_latest_release(opener=opener, cache_path=path, clock=lambda: now)
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(path.read_text())["retry_at"], 10260)

    def test_stale_release_used_on_network_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "release.json"
            good = lambda request, timeout: io.BytesIO(b'{"tag_name":"v1.2.3"}')
            first = cached_latest_release(opener=good, cache_path=path, clock=lambda: 10000)
            def offline(request, timeout):
                raise OSError("offline")
            stale = cached_latest_release(opener=offline, cache_path=path, clock=lambda: 100000)
            self.assertEqual(first, stale)
