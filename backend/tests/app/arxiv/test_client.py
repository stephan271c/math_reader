from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
import pytest

from app.arxiv.client import ArxivClient, ArxivRequestLimiter
from app.arxiv.contracts import ArxivSourceStatus
from app.arxiv.exceptions import (
    ArxivDocumentNotFoundError,
    ArxivDownloadTooLargeError,
    ArxivPdfUnavailableError,
)
from app.arxiv.reference import normalize_arxiv_reference
from app.core.config import Settings


class _TelemetryRecorder:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.events: list[dict[str, object]] = []

    async def record(self, **event) -> None:
        if self.fail:
            raise RuntimeError("observability unavailable")
        self.events.append(event)


def _atom(
    *,
    base_id: str = "2012.40013",
    version: int = 2,
    title: str = "  A resolved\n title ",
) -> bytes:
    exact = f"{base_id}v{version}"
    return f"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/{base_id}</id>
    <title>{title}</title>
    <link href="http://arxiv.org/abs/{exact}" rel="alternate" type="text/html"/>
    <link href="http://arxiv.org/pdf/{exact}" rel="related" type="application/pdf"/>
    <arxiv:license href="https://creativecommons.org/licenses/by/4.0/"/>
  </entry>
</feed>""".encode()


def _client(
    handler: Callable[[httpx.Request], Awaitable[httpx.Response]],
    *,
    settings: Settings | None = None,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> tuple[ArxivClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    resolved_settings = settings or Settings(
        _env_file=None,
        arxiv_request_interval_seconds=0,
    )

    async def no_sleep(_: float) -> None:
        return None

    return (
        ArxivClient(
            http_client,
            resolved_settings,
            limiter=ArxivRequestLimiter(0),
            sleep=sleep or no_sleep,
            jitter=lambda _: 0,
        ),
        http_client,
    )


async def test_acquire_pins_latest_from_versioned_atom_links() -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path == "/pdf/2012.40013v2.pdf":
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        if request.url.path == "/e-print/2012.40013v2":
            return httpx.Response(
                200,
                content=b"\\documentclass{article}",
                request=request,
            )
        raise AssertionError(f"unexpected URL {request.url}")

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()

    assert acquired.metadata.reference.requested_id == "2012.40013v2"
    assert acquired.metadata.title == "A resolved title"
    assert acquired.metadata.license_uri == (
        "https://creativecommons.org/licenses/by/4.0/"
    )
    assert acquired.source.status is ArxivSourceStatus.downloaded
    assert requested_urls == [
        "https://export.arxiv.org/api/query?id_list=2012.40013",
        "https://arxiv.org/pdf/2012.40013v2.pdf",
        "https://arxiv.org/e-print/2012.40013v2",
    ]


async def test_acquire_reports_safe_terminal_stage_order() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        return httpx.Response(
            200,
            content=b"\\documentclass{article}",
            request=request,
        )

    recorder = _TelemetryRecorder()
    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(
            normalize_arxiv_reference("2012.40013"),
            observer=recorder,
        )
    finally:
        await http_client.aclose()

    assert acquired.metadata.reference.requested_id == "2012.40013v2"
    assert [(event["stage"], event["status"]) for event in recorder.events] == [
        ("arxiv_metadata", "resolved"),
        ("arxiv_pdf", "downloaded"),
        ("tex_source", "downloaded"),
    ]
    payloads = [event.get("payload_json", {}) for event in recorder.events]
    assert payloads[0] == {"canonical_arxiv_id": "2012.40013v2"}
    assert payloads[1]["remote_pdf_byte_count"] == len(b"%PDF-1.7 exact")
    assert payloads[2]["tex_source_status"] == "downloaded"
    assert "2012.40013" not in repr(recorder.events).replace("2012.40013v2", "")


async def test_observability_failure_does_not_fail_acquisition() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        return httpx.Response(404, request=request)

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(
            normalize_arxiv_reference("2012.40013"),
            observer=_TelemetryRecorder(fail=True),
        )
    finally:
        await http_client.aclose()

    assert acquired.pdf_bytes == b"%PDF-1.7 exact"


async def test_resolve_metadata_requires_requested_exact_version() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, content=_atom(version=3), request=request)

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivDocumentNotFoundError):
            await client.resolve_metadata(normalize_arxiv_reference("2012.40013v2"))
    finally:
        await http_client.aclose()

    assert requests == 1


@pytest.mark.parametrize(
    "payload",
    [
        b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>'
        b"http://arxiv.org/api/errors#incorrect_id_format"
        b"</id><title>Error</title></entry></feed>",
        _atom(base_id="2012.40014"),
    ],
)
async def test_resolve_metadata_rejects_api_errors_and_wrong_identity(
    payload: bytes,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, request=request)

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivDocumentNotFoundError):
            await client.resolve_metadata(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()


async def test_metadata_retry_honors_retry_after() -> None:
    responses = 0
    delays: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal responses
        responses += 1
        if responses == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "2"},
                request=request,
            )
        return httpx.Response(200, content=_atom(), request=request)

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    client, http_client = _client(handler, sleep=record_sleep)
    try:
        metadata = await client.resolve_metadata(
            normalize_arxiv_reference("2012.40013")
        )
    finally:
        await http_client.aclose()

    assert metadata.reference.requested_id == "2012.40013v2"
    assert responses == 2
    assert delays == [2.0]


async def test_acquire_rejects_pdf_redirect_outside_allowlist() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        return httpx.Response(
            302,
            headers={"Location": "https://example.test/stolen.pdf"},
            request=request,
        )

    recorder = _TelemetryRecorder()
    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivPdfUnavailableError) as exc_info:
            await client.acquire(
                normalize_arxiv_reference("2012.40013"), observer=recorder
            )
    finally:
        await http_client.aclose()

    assert exc_info.value.details == {"reason": "unsafe_redirect"}
    assert [(event["stage"], event["status"]) for event in recorder.events] == [
        ("arxiv_metadata", "resolved"),
        ("arxiv_pdf", "failed"),
    ]
    assert recorder.events[-1]["error_type"] == "ArxivPdfUnavailableError"
    assert "error_message" not in recorder.events[-1]


async def test_acquire_follows_bounded_redirect_to_allowlisted_host() -> None:
    pdf_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pdf_requests
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            pdf_requests += 1
            if pdf_requests == 1:
                return httpx.Response(
                    302,
                    headers={"Location": "https://www.arxiv.org/pdf/2012.40013v2.pdf"},
                    request=request,
                )
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        return httpx.Response(404, request=request)

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()

    assert acquired.pdf_bytes == b"%PDF-1.7 exact"
    assert pdf_requests == 2


async def test_source_403_is_unavailable_without_retry() -> None:
    source_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal source_requests
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        source_requests += 1
        return httpx.Response(403, request=request)

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()

    assert source_requests == 1
    assert acquired.source.status is ArxivSourceStatus.unavailable
    assert acquired.source.diagnostic == "source_http_403"


async def test_source_transient_retry_exhaustion_does_not_block_pdf() -> None:
    source_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal source_requests
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        source_requests += 1
        return httpx.Response(503, request=request)

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()

    assert source_requests == 3
    assert acquired.source.status is ArxivSourceStatus.transient_failure
    assert acquired.source.diagnostic == "source_http_503"


async def test_download_limit_is_checked_before_streaming() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_atom(),
            headers={"Content-Length": "999999"},
            request=request,
        )

    settings = Settings(_env_file=None, arxiv_metadata_max_bytes=10)
    client, http_client = _client(handler, settings=settings)
    try:
        with pytest.raises(ArxivDownloadTooLargeError):
            await client.resolve_metadata(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()


async def test_exact_artifacts_are_cached_without_changing_create_new_semantics() -> (
    None
):
    requests_by_kind = {"metadata": 0, "pdf": 0, "source": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            requests_by_kind["metadata"] += 1
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            requests_by_kind["pdf"] += 1
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        requests_by_kind["source"] += 1
        return httpx.Response(
            200,
            content=b"\\documentclass{article}",
            request=request,
        )

    client, http_client = _client(handler)
    try:
        first = await client.acquire(normalize_arxiv_reference("2012.40013"))
        second = await client.acquire(normalize_arxiv_reference("2012.40013"))
    finally:
        await http_client.aclose()

    assert first == second
    assert requests_by_kind == {"metadata": 2, "pdf": 1, "source": 1}


async def test_request_limiter_serializes_starts_at_configured_interval() -> None:
    now = 0.0
    delays: list[float] = []

    def clock() -> float:
        return now

    async def advance(delay: float) -> None:
        nonlocal now
        delays.append(delay)
        now += delay

    limiter = ArxivRequestLimiter(3.0, clock=clock, sleep=advance)

    await limiter.wait_for_turn()
    await limiter.wait_for_turn()
    await limiter.wait_for_turn()

    assert delays == [3.0, 3.0]
