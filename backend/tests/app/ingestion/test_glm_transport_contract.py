from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
import json
from threading import Thread
from typing import Iterator

import pytest

from app.core.config import Settings
from app.ingestion.ocr_providers.glm import GlmOcrProvider
from app.ingestion.ocr_providers.glm_runtime import GlmOcrRuntimeProbe
from app.ingestion.ocr_providers.glm_runtime import GlmOcrRuntimeManager


class _GlmTransportHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, str, object | None]] = []

    def do_GET(self) -> None:
        type(self).requests.append(("GET", self.path, None))
        if self.path == "/health":
            self._respond({"status": "ok"})
            return
        if self.path == "/v1/models":
            self._respond({"data": [{"id": "glm-ocr", "object": "model"}]})
            return
        self._respond({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).requests.append(("POST", self.path, payload))
        if self.path == "/v1/chat/completions":
            self._respond(
                {
                    "id": "local-contract",
                    "choices": [{"message": {"content": "ready"}}],
                }
            )
            return
        self._respond({"error": "not found"}, status=404)

    def _respond(self, payload: object, *, status: int = 200) -> None:
        encoded = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:
        del format, args


@contextmanager
def _local_glm_transport() -> Iterator[
    tuple[int, list[tuple[str, str, object | None]]]
]:
    _GlmTransportHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _GlmTransportHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, _GlmTransportHandler.requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


@pytest.mark.loopback
def test_pinned_glm_sdk_identity_and_local_openai_transport_contract() -> None:
    with _local_glm_transport() as (port, requests):
        settings = Settings(
            _env_file=None,
            ocr_api_host="127.0.0.1",
            ocr_api_port=port,
        )
        provider = GlmOcrProvider(
            settings,
            runtime_manager=GlmOcrRuntimeManager(settings),
        )

        assert version("glmocr") == "0.1.5"
        assert provider.identity.version == "0.1.5"
        assert GlmOcrRuntimeProbe(settings).is_runtime_ready(verify_generation=True)

    assert requests[:2] == [
        ("GET", "/health", None),
        ("GET", "/v1/models", None),
    ]
    method, path, generation = requests[2]
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert generation == {
        "model": "glm-ocr",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "max_tokens": 1,
        "temperature": 0.0,
    }
