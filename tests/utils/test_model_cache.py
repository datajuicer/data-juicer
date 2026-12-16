import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from data_juicer.utils import model_utils
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ModelCacheTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name) / "models"
        self.requests = []
        self.responses = {}
        self.request_started = threading.Event()
        self.release_response = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(handler):
                self.requests.append(handler.path)
                body, declared_length = self.responses.get(handler.path, (b"partial", 100))
                handler.send_response(200)
                handler.send_header("Content-Length", str(declared_length))
                handler.end_headers()
                handler.wfile.write(body)
                self.request_started.set()
                self.release_response.wait(5)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{server.server_port}"
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release_response.set)
        options = patch.multiple(model_utils, DJEMH=None, DJMC=str(self.cache), MODEL_LINKS=self.base_url + "/")
        options.start()
        self.addCleanup(options.stop)

    def test_concurrent_cold_requests_publish_one_model(self):
        name = "parallel.bin"
        body = b"complete model"
        self.responses[f"/{name}"] = (body, len(body))
        start = threading.Barrier(4, timeout=5)

        def fetch_model():
            start.wait()
            return Path(model_utils.check_model(name)).read_bytes()

        with ThreadPoolExecutor(max_workers=4) as workers:
            results = [workers.submit(fetch_model) for _ in range(4)]
            try:
                self.assertTrue(self.request_started.wait(5))
                self.assertFalse((self.cache / name).exists())
            finally:
                self.release_response.set()
            self.assertEqual([result.result(timeout=5) for result in results], [body] * 4)
        self.assertEqual(self.requests, [f"/{name}"])
        self.assertEqual(list(self.cache.glob("*.bin")), [self.cache / name])

    def test_failed_refresh_preserves_cached_model_then_mirror_can_replace_it(self):
        self.release_response.set()
        self.cache.mkdir()
        name = "refresh.bin"
        cached = self.cache / name
        cached.write_bytes(b"original")

        with self.assertRaisesRegex(RuntimeError, "Downloading model"):
            model_utils.check_model(name, force=True)
        self.assertEqual(cached.read_bytes(), b"original")
        self.assertFalse(any(path.is_dir() for path in self.cache.iterdir()))

        self.responses["/backup/full-name.bin"] = (b"replacement", len(b"replacement"))
        with patch.dict(model_utils.BACKUP_MODEL_LINKS, {name: self.base_url + "/backup/full-name.bin"}):
            self.assertEqual(model_utils.check_model(name, force=True), str(cached))
        self.assertEqual(cached.read_bytes(), b"replacement")
        self.assertEqual(self.requests, [f"/{name}", f"/{name}", "/backup/full-name.bin"])

    def test_external_model_does_not_need_writable_cache(self):
        name = "preloaded.bin"
        preloaded = self.cache.parent / name
        preloaded.write_bytes(b"offline")
        external_paths = os.pathsep.join([str(self.cache), str(preloaded.parent)])
        with patch.object(model_utils, "DJEMH", external_paths):
            self.assertEqual(model_utils.check_model(name), str(preloaded))
        self.assertFalse(self.cache.exists())
        self.assertEqual(self.requests, [])
