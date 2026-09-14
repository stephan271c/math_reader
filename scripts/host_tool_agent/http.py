"""Authenticated fixed HTTP dispatch and server lifecycle."""

from __future__ import annotations

import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

from host_tool_wire import (
    AUTH_HEADER,
    CAPABILITIES_PATH,
    CANCEL_PATH_RE as _CANCEL_PATH_RE,
    FIXED_MANIFEST,
    HEALTH_PATH,
    MAX_HTTP_BYTES as MAX_REQUEST_BYTES,
    MINERU_PATH,
    PROTOCOL_VERSION,
    TEX_PATH,
    WireError,
    decode_cancel_request as _parse_cancel_request,
    decode_mineru_request as _parse_mineru_request,
    decode_tex_request as _parse_tex_request,
    loads_strict as _loads_strict,
)

from .process import JobRegistry, ProcessReapError
from .tools import _run_mineru, _run_tex
from .types import Configuration


RequestRejected = WireError


class HostToolRequestHandler(BaseHTTPRequestHandler):
    server: "HostToolServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: object) -> None:
        # Paths, request bodies, tool output, and credentials never enter logs.
        return

    def _authorized(self) -> bool:
        expected = f"Bearer {self.server.configuration.token}"
        supplied = self.headers.get(AUTH_HEADER, "")
        return hmac.compare_digest(supplied.encode(), expected.encode())

    def _send(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "ascii"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, code: str) -> None:
        self._send(
            status,
            {"protocol_version": PROTOCOL_VERSION, "status": "rejected", "code": code},
        )

    def _authenticate(self) -> bool:
        if self._authorized():
            return True
        self._error(HTTPStatus.UNAUTHORIZED, "invalid_authentication")
        return False

    def _read_json(self) -> object:
        if self.headers.get("Transfer-Encoding") is not None:
            raise RequestRejected("invalid_http_body")
        content_type = (
            self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        )
        if content_type != "application/json":
            raise RequestRejected("invalid_content_type")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestRejected("invalid_http_body")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestRejected("invalid_http_body") from exc
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise RequestRejected("request_too_large")
        self.connection.settimeout(10.0)
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise RequestRejected("invalid_http_body")
        return _loads_strict(payload)

    def do_GET(self) -> None:  # noqa: N802
        if not self._authenticate():
            return
        if self.path == HEALTH_PATH:
            self._send(
                HTTPStatus.OK,
                {"protocol_version": PROTOCOL_VERSION, "status": "ok"},
            )
            return
        if self.path == CAPABILITIES_PATH:
            configuration = self.server.configuration
            self._send(
                HTTPStatus.OK,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "status": "ok",
                    "mineru": configuration.mineru.response(),
                    "tex": {
                        "pdflatex": configuration.pdflatex.response(),
                        "lualatex": configuration.lualatex.response(),
                        "xelatex": configuration.xelatex.response(),
                        "latex": configuration.latex.response(),
                        "synctex": configuration.synctex.response(),
                    },
                },
            )
            return
        self._error(HTTPStatus.NOT_FOUND, "unknown_endpoint")

    def do_POST(self) -> None:  # noqa: N802
        if not self._authenticate():
            return
        try:
            value = self._read_json()
            if self.path == MINERU_PATH:
                request = _parse_mineru_request(value)
                self._handle_job(request, "mineru")
                return
            if self.path == TEX_PATH:
                request = _parse_tex_request(value)
                self._handle_job(request, "tex")
                return
            cancel_match = _CANCEL_PATH_RE.fullmatch(self.path)
            if cancel_match is not None:
                _parse_cancel_request(value)
                job_id = cancel_match.group(1)
                status = self.server.registry.cancel(job_id)
                code = {
                    "cancelled": "job_cancelled",
                    "not_active": "job_not_active",
                    "unknown": "job_unknown",
                }[status]
                self._send(
                    HTTPStatus.OK,
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "job_id": job_id,
                        "status": status,
                        "code": code,
                    },
                )
                return
            self._error(HTTPStatus.NOT_FOUND, "unknown_endpoint")
        except RequestRejected as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except ProcessReapError:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "process_reap_failed")
        except (ConnectionError, TimeoutError, OSError):
            self.close_connection = True

    def _handle_job(self, request: dict[str, object], operation: str) -> None:
        job_id = str(request["job_id"])
        admission = self.server.registry.begin(job_id)
        if admission.status == "pre_cancelled":
            self._send(
                HTTPStatus.OK,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "job_id": job_id,
                    "status": "cancelled",
                    "code": "job_cancelled",
                    "result_member": None,
                },
            )
            return
        if admission.status == "duplicate":
            self._send(
                HTTPStatus.CONFLICT,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "job_id": job_id,
                    "status": "rejected",
                    "code": "job_already_seen",
                    "result_member": None,
                },
            )
            return
        active = admission.job
        assert active is not None
        try:
            if operation == "mineru":
                status, code, result_member = _run_mineru(
                    self.server.configuration, request, active
                )
            else:
                status, code, result_member = _run_tex(
                    self.server.configuration, request, active
                )
        except ProcessReapError:
            status, code, result_member = "failed", "process_reap_failed", None
        except Exception:
            status, code, result_member = "failed", "internal_error", None
        finally:
            status = active.complete(status)
            if active.reap_failed.is_set():
                status, code, result_member = "failed", "process_reap_failed", None
            elif status == "cancelled":
                code, result_member = "job_cancelled", None
            elif status == "succeeded":
                code = f"{operation}_succeeded"
                result_member = FIXED_MANIFEST.as_posix()
            self.server.registry.finish(active)
        self._send(
            HTTPStatus.OK,
            {
                "protocol_version": PROTOCOL_VERSION,
                "job_id": job_id,
                "status": status,
                "code": code,
                "result_member": result_member,
            },
        )


class HostToolServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, configuration: Configuration) -> None:
        self.configuration = configuration
        self.registry = JobRegistry()
        super().__init__(
            (configuration.bind, configuration.port), HostToolRequestHandler
        )

    def server_close(self) -> None:
        self.registry.cancel_all()
        super().server_close()
