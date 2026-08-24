from __future__ import annotations

from collections.abc import Awaitable, Callable
import asyncio
import hashlib
import threading

import httpx
import pytest

from app.arxiv.admission import ArxivRequestGate
from app.arxiv.client import ArxivClient
from app.arxiv.exceptions import (
    ArxivDocumentNotFoundError,
    ArxivDownloadTooLargeError,
    ArxivMetadataError,
    ArxivPdfUnavailableError,
)
from app.core.config import Settings
from doc_processing.arxiv import (
    ArxivIdentifier,
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ArxivSourceStatus,
    ResolvedArxivMetadata,
    normalize_arxiv_identifier,
)
from doc_processing.arxiv.source_inspection import SourceInspection


class _DiagnosticObserver:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.events: list[dict[str, object]] = []

    async def record(self, **event) -> None:
        if self.fail:
            raise RuntimeError("observability unavailable")
        self.events.append(event)


def _atom(
    *,
    base_id: str = "2012.34567",
    version: int = 2,
    title: str = "  A resolved\n title ",
    entry_id: str | None = None,
    extra_links: tuple[str, ...] = (),
) -> bytes:
    exact = f"{base_id}v{version}"
    entry_identity = entry_id or base_id
    links = "\n".join(
        [
            f'<link href="http://arxiv.org/abs/{exact}" rel="alternate" '
            'type="text/html"/>',
            f'<link href="http://arxiv.org/pdf/{exact}" rel="related" '
            'type="application/pdf"/>',
            *(f'<link href="{href}"/>' for href in extra_links),
        ]
    )
    return f"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/{entry_identity}</id>
    <title>{title}</title>
    {links}
    <arxiv:license href="https://creativecommons.org/licenses/by/4.0/"/>
  </entry>
</feed>""".encode()


def _abstract_html(
    *,
    base_id: str = "2012.34567",
    version: int = 2,
    title: str = "Resolved",
) -> bytes:
    exact = f"{base_id}v{version}"
    return f"""<html><head>
      <link rel="canonical" href="https://arxiv.org/abs/{base_id}">
      <meta property="og:url" content="https://arxiv.org/abs/{exact}">
      <meta name="citation_arxiv_id" content="{base_id}">
      <meta name="citation_title" content="{title}">
    </head></html>""".encode()


def _client(
    handler: Callable[[httpx.Request], Awaitable[httpx.Response]],
    *,
    settings: Settings | None = None,
) -> tuple[ArxivClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def no_wait(_seconds: float) -> None:
        return None

    return (
        ArxivClient(
            http_client,
            settings or Settings(_env_file=None),
            metadata_request_gate=ArxivRequestGate(sleeper=no_wait),
        ),
        http_client,
    )


def _resolved_metadata() -> ResolvedArxivMetadata:
    return ResolvedArxivMetadata(
        identifier=ArxivIdentifier("2012.34567", 2),
        title="Resolved",
        license_uri=None,
    )


async def test_acquire_starts_pdf_and_source_concurrently_after_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_started = asyncio.Event()
    source_started = asyncio.Event()
    release_artifacts = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected HTTP request {request.url}")

    client, http_client = _client(handler)

    async def resolve_metadata(_requested):
        return _resolved_metadata()

    async def download_pdf(_exact):
        pdf_started.set()
        await release_artifacts.wait()
        return b"%PDF-1.7 exact"

    async def fetch_source(_exact):
        source_started.set()
        await release_artifacts.wait()
        return ArxivSourceFetch.downloaded(
            b"\\documentclass{article}",
            magic_type=ArxivSourceMagicType.tex,
        )

    monkeypatch.setattr(client, "resolve_metadata", resolve_metadata)
    monkeypatch.setattr(client, "_download_pdf", download_pdf)
    monkeypatch.setattr(client, "_fetch_source", fetch_source)
    acquisition = asyncio.create_task(
        client.acquire(normalize_arxiv_identifier("2012.34567"))
    )
    try:
        await asyncio.wait_for(pdf_started.wait(), timeout=1)
        await asyncio.wait_for(source_started.wait(), timeout=1)
        assert acquisition.done() is False
        release_artifacts.set()
        acquired = await acquisition
    finally:
        if not acquisition.done():
            acquisition.cancel()
            await asyncio.gather(acquisition, return_exceptions=True)
        await http_client.aclose()

    assert acquired.pdf_bytes == b"%PDF-1.7 exact"
    assert acquired.source.status is ArxivSourceStatus.downloaded


async def test_pdf_failure_is_primary_when_optional_source_also_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_started = asyncio.Event()
    source_started = asyncio.Event()
    release_artifacts = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected HTTP request {request.url}")

    client, http_client = _client(handler)

    async def resolve_metadata(_requested):
        return _resolved_metadata()

    async def fail_pdf(_exact):
        pdf_started.set()
        await release_artifacts.wait()
        raise ArxivPdfUnavailableError(details={"reason": "pdf_failed"})

    async def fail_source(_exact):
        source_started.set()
        await release_artifacts.wait()
        raise RuntimeError("source failed")

    monkeypatch.setattr(client, "resolve_metadata", resolve_metadata)
    monkeypatch.setattr(client, "_download_pdf", fail_pdf)
    monkeypatch.setattr(client, "_fetch_source", fail_source)
    acquisition = asyncio.create_task(
        client.acquire(normalize_arxiv_identifier("2012.34567"))
    )
    try:
        await asyncio.wait_for(pdf_started.wait(), timeout=1)
        await asyncio.wait_for(source_started.wait(), timeout=1)
        release_artifacts.set()
        with pytest.raises(ArxivPdfUnavailableError) as exc_info:
            await acquisition
    finally:
        if not acquisition.done():
            acquisition.cancel()
            await asyncio.gather(acquisition, return_exceptions=True)
        await http_client.aclose()

    assert exc_info.value.details == {"reason": "pdf_failed"}


async def test_pdf_failure_cancels_and_settles_optional_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_started = asyncio.Event()
    source_settled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected HTTP request {request.url}")

    client, http_client = _client(handler)

    async def resolve_metadata(_requested):
        return _resolved_metadata()

    async def fail_pdf(_exact):
        await source_started.wait()
        raise ArxivPdfUnavailableError(details={"reason": "pdf_failed"})

    async def blocked_source(_exact):
        source_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            source_settled.set()

    monkeypatch.setattr(client, "resolve_metadata", resolve_metadata)
    monkeypatch.setattr(client, "_download_pdf", fail_pdf)
    monkeypatch.setattr(client, "_fetch_source", blocked_source)
    try:
        with pytest.raises(ArxivPdfUnavailableError):
            await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert source_settled.is_set()


async def test_acquire_pins_latest_and_requests_one_exact_sequence() -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path == "/pdf/2012.34567v2.pdf":
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        if request.url.path == "/e-print/2012.34567v2":
            return httpx.Response(
                200,
                content=b"\\documentclass{article}",
                request=request,
            )
        raise AssertionError(f"unexpected URL {request.url}")

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.metadata.identifier.requested_id == "2012.34567v2"
    assert acquired.metadata.title == "A resolved title"
    assert acquired.metadata.license_uri == (
        "https://creativecommons.org/licenses/by/4.0/"
    )
    assert acquired.source.status is ArxivSourceStatus.downloaded
    assert acquired.pdf_byte_count == len(b"%PDF-1.7 exact")
    assert acquired.pdf_sha256 == hashlib.sha256(b"%PDF-1.7 exact").hexdigest()
    assert requested_urls == [
        "https://export.arxiv.org/api/query?id_list=2012.34567",
        "https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://arxiv.org/e-print/2012.34567v2",
    ]


async def test_acquire_follows_current_arxiv_pdf_and_source_redirects() -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path == "/pdf/2012.34567v2.pdf":
            return httpx.Response(
                301,
                headers={"Location": "/pdf/2012.34567v2"},
                request=request,
            )
        if request.url.path == "/pdf/2012.34567v2":
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        if request.url.path == "/e-print/2012.34567v2":
            return httpx.Response(
                301,
                headers={"Location": "/src/2012.34567v2"},
                request=request,
            )
        if request.url.path == "/src/2012.34567v2":
            return httpx.Response(
                200,
                content=b"\\documentclass{article}",
                request=request,
            )
        raise AssertionError(f"unexpected URL {request.url}")

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(
            normalize_arxiv_identifier("https://arxiv.org/pdf/2012.34567")
        )
    finally:
        await http_client.aclose()

    assert acquired.pdf_bytes == b"%PDF-1.7 exact"
    assert acquired.source.status is ArxivSourceStatus.downloaded
    assert acquired.source.payload == b"\\documentclass{article}"
    assert requested_urls[0] == (
        "https://export.arxiv.org/api/query?id_list=2012.34567"
    )
    assert set(requested_urls[1:]) == {
        "https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://arxiv.org/e-print/2012.34567v2",
        "https://arxiv.org/pdf/2012.34567v2",
        "https://arxiv.org/src/2012.34567v2",
    }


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

    recorder = _DiagnosticObserver()
    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(
            normalize_arxiv_identifier("2012.34567"),
            observer=recorder,
        )
    finally:
        await http_client.aclose()

    assert acquired.metadata.identifier.requested_id == "2012.34567v2"
    assert [(event["stage"], event["status"]) for event in recorder.events] == [
        ("arxiv_metadata", "resolved"),
        ("arxiv_pdf", "downloaded"),
        ("tex_source", "downloaded"),
    ]
    fields = [event.get("fields", {}) for event in recorder.events]
    assert fields[0] == {"canonical_arxiv_id": "2012.34567v2"}
    assert fields[1]["remote_pdf_byte_count"] == len(b"%PDF-1.7 exact")
    assert fields[1]["remote_pdf_sha256"] == acquired.pdf_sha256
    assert fields[2]["tex_source_status"] == "downloaded"


async def test_acquire_without_observer_skips_observability_timers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    def reject_timer() -> float:
        raise AssertionError("off-mode acquisition must not read the stage timer")

    monkeypatch.setattr("app.arxiv.client.perf_counter", reject_timer)
    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.pdf_bytes == b"%PDF-1.7 exact"
    assert acquired.source.status is ArxivSourceStatus.downloaded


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
            normalize_arxiv_identifier("2012.34567"),
            observer=_DiagnosticObserver(fail=True),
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
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567v2"))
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
        _atom(entry_id="2012.40014", base_id="2012.34567"),
        _atom(extra_links=("https://arxiv.org/pdf/2012.40014v2.pdf",)),
        _atom(extra_links=("https://arxiv.org/abs/2012.34567v3",)),
    ],
)
async def test_resolve_metadata_rejects_wrong_or_contradictory_entry_identity(
    payload: bytes,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, request=request)

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivDocumentNotFoundError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()


async def test_metadata_transient_response_is_retried_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=_atom(), request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    client, http_client = _client(handler)
    try:
        metadata = await client.resolve_metadata(
            normalize_arxiv_identifier("2012.34567")
        )
    finally:
        await http_client.aclose()

    assert metadata.identifier.requested_id == "2012.34567v2"
    assert requests == 2


async def test_metadata_retry_after_extends_shared_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = 0
    clock_value = 0.0
    sleeps: list[float] = []

    def clock() -> float:
        return clock_value

    async def sleeper(seconds: float) -> None:
        nonlocal clock_value
        sleeps.append(seconds)
        clock_value += seconds

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": "8"},
                request=request,
            )
        return httpx.Response(200, content=_atom(), request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = ArxivClient(
        http_client,
        Settings(_env_file=None),
        metadata_request_gate=ArxivRequestGate(clock=clock, sleeper=sleeper),
    )
    try:
        metadata = await client.resolve_metadata(
            normalize_arxiv_identifier("2012.34567")
        )
    finally:
        await http_client.aclose()

    assert metadata.identifier.requested_id == "2012.34567v2"
    assert requests == 2
    assert sleeps == [8.0]


async def test_metadata_503_falls_back_to_canonical_abstract_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.path == "/api/query":
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=_abstract_html(), request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    client, http_client = _client(handler)
    try:
        metadata = await client.resolve_metadata(
            normalize_arxiv_identifier("2012.34567")
        )
    finally:
        await http_client.aclose()

    assert metadata.identifier.requested_id == "2012.34567v2"
    assert metadata.title == "Resolved"
    assert requested_urls == [
        "https://export.arxiv.org/api/query?id_list=2012.34567",
        "https://export.arxiv.org/api/query?id_list=2012.34567",
        "https://export.arxiv.org/api/query?id_list=2012.34567",
        "https://arxiv.org/abs/2012.34567",
    ]


@pytest.mark.parametrize(
    "location",
    [
        "https://arxiv.org/pdf/2012.34567v1.pdf",
        "https://arxiv.org/pdf/2012.40014v2.pdf",
        "https://arxiv.org/pdf/2012.34567.pdf",
        "https://arxiv.org/abs/2012.34567v2",
        "https://example.test/stolen.pdf",
    ],
)
async def test_acquire_rejects_unsafe_pdf_redirect_before_following(
    location: str,
) -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        return httpx.Response(302, headers={"Location": location}, request=request)

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivPdfUnavailableError) as exc_info:
            await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert exc_info.value.details == {"reason": "unsafe_redirect"}
    assert requested_urls[0] == (
        "https://export.arxiv.org/api/query?id_list=2012.34567"
    )
    assert set(requested_urls[1:]) == {
        "https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://arxiv.org/e-print/2012.34567v2",
    }


async def test_metadata_redirect_can_pin_exact_version() -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.params["id_list"] == "2012.34567v2":
            return httpx.Response(200, content=_atom(), request=request)
        return httpx.Response(
            302,
            headers={"Location": "/api/query?id_list=2012.34567v2"},
            request=request,
        )

    client, http_client = _client(handler)
    try:
        metadata = await client.resolve_metadata(
            normalize_arxiv_identifier("2012.34567")
        )
    finally:
        await http_client.aclose()

    assert metadata.identifier.requested_id == "2012.34567v2"
    assert requested_urls == [
        "https://export.arxiv.org/api/query?id_list=2012.34567",
        "https://export.arxiv.org/api/query?id_list=2012.34567v2",
    ]


async def test_source_redirect_is_a_typed_unavailable_outcome() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        return httpx.Response(
            302,
            headers={"Location": "https://arxiv.org/pdf/2012.34567v2.pdf"},
            request=request,
        )

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.source.status is ArxivSourceStatus.unavailable
    assert acquired.source.diagnostic == "source_redirect_rejected"


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            Settings(_env_file=None, arxiv_metadata_max_bytes=10),
            ArxivDownloadTooLargeError,
        ),
        (
            Settings(_env_file=None, pdf_upload_max_bytes=4),
            ArxivDownloadTooLargeError,
        ),
    ],
)
async def test_required_metadata_and_pdf_byte_limits_are_enforced(
    settings: Settings,
    expected: type[Exception],
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)

    client, http_client = _client(handler, settings=settings)
    try:
        with pytest.raises(expected):
            await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()


async def test_source_byte_limit_is_enforced_as_unavailable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        return httpx.Response(200, content=b"\\documentclass{article}", request=request)

    client, http_client = _client(
        handler,
        settings=Settings(_env_file=None, arxiv_source_max_bytes=5),
    )
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.source.status is ArxivSourceStatus.unavailable
    assert acquired.source.diagnostic == "source_download_too_large"


async def test_source_inspection_runs_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspection_started = threading.Event()
    release_inspection = threading.Event()
    loop_progressed = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"source archive bytes",
            request=request,
        )

    def blocking_inspection(payload: bytes, *, max_expanded_bytes: int):
        assert payload == b"source archive bytes"
        assert max_expanded_bytes > 0
        inspection_started.set()
        assert release_inspection.wait(timeout=1)
        return SourceInspection(ArxivSourceMagicType.tex, True)

    async def prove_loop_progress() -> None:
        while not inspection_started.is_set():
            await asyncio.sleep(0)
        loop_progressed.set()
        release_inspection.set()

    monkeypatch.setattr("app.arxiv.client.inspect_source_payload", blocking_inspection)
    client, http_client = _client(handler)
    try:
        source, _ = await asyncio.gather(
            client._fetch_source(normalize_arxiv_identifier("2012.34567v2")),
            prove_loop_progress(),
        )
    finally:
        release_inspection.set()
        await http_client.aclose()

    assert loop_progressed.is_set()
    assert source.status is ArxivSourceStatus.downloaded


async def test_source_cancellation_waits_for_started_inspection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspection_started = asyncio.Event()
    inspection_running = threading.Event()
    release_inspection = threading.Event()
    inspection_finished = threading.Event()
    loop = asyncio.get_running_loop()

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"source archive bytes",
            request=request,
        )

    def blocking_inspection(payload: bytes, *, max_expanded_bytes: int):
        assert payload == b"source archive bytes"
        assert max_expanded_bytes > 0
        inspection_running.set()
        loop.call_soon_threadsafe(inspection_started.set)
        try:
            assert release_inspection.wait(timeout=1)
            raise RuntimeError("inspection failed while cancellation was settling")
        finally:
            inspection_running.clear()
            inspection_finished.set()

    monkeypatch.setattr("app.arxiv.client.inspect_source_payload", blocking_inspection)
    client, http_client = _client(handler)
    source_task = asyncio.create_task(
        client._fetch_source(normalize_arxiv_identifier("2012.34567v2"))
    )
    try:
        await asyncio.wait_for(inspection_started.wait(), timeout=1)
        source_task.cancel()

        cancellation_delivered = asyncio.Event()
        loop.call_soon(cancellation_delivered.set)
        await cancellation_delivered.wait()

        assert source_task.done() is False
        assert inspection_running.is_set()
        release_inspection.set()
        with pytest.raises(asyncio.CancelledError):
            await source_task
    finally:
        release_inspection.set()
        await asyncio.gather(source_task, return_exceptions=True)
        await http_client.aclose()

    assert inspection_finished.is_set()
    assert inspection_running.is_set() is False


async def test_corrupt_gzip_source_is_a_typed_unavailable_outcome() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        return httpx.Response(200, content=b"\x1f\x8bnotgzip", request=request)

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.source.status is ArxivSourceStatus.unavailable
    assert acquired.source.diagnostic == "source_archive_invalid_or_oversized"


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
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert source_requests == 1
    assert acquired.source.status is ArxivSourceStatus.unavailable
    assert acquired.source.diagnostic == "source_http_403"


async def test_source_transient_response_stops_after_three_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal source_requests
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"%PDF-1.7 exact", request=request)
        source_requests += 1
        return httpx.Response(503, request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert source_requests == 3
    assert acquired.source.status is ArxivSourceStatus.transient_failure
    assert acquired.source.diagnostic == "source_http_503"


async def test_exact_source_refetch_uses_one_direct_attempt() -> None:
    source_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal source_requests
        source_requests += 1
        assert str(request.url) == "https://arxiv.org/e-print/2012.34567v2"
        return httpx.Response(503, request=request)

    client, http_client = _client(handler)
    try:
        source = await client.fetch_source_once(
            normalize_arxiv_identifier("2012.34567v2")
        )
    finally:
        await http_client.aclose()

    assert source_requests == 1
    assert source.status is ArxivSourceStatus.transient_failure
    assert source.diagnostic == "source_http_503"


async def test_repeated_imports_do_not_reuse_artifact_bytes() -> None:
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
        first = await client.acquire(normalize_arxiv_identifier("2012.34567"))
        second = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert first == second
    assert requests_by_kind == {"metadata": 2, "pdf": 2, "source": 2}


async def test_pdf_and_source_retryable_statuses_retry_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {"pdf": 0, "source": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        kind = "pdf" if request.url.path.startswith("/pdf/") else "source"
        counts[kind] += 1
        if counts[kind] == 1:
            return httpx.Response(429 if kind == "pdf" else 502, request=request)
        payload = b"%PDF-1.7 exact" if kind == "pdf" else b"\\documentclass{article}"
        return httpx.Response(200, content=payload, request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.pdf_bytes == b"%PDF-1.7 exact"
    assert acquired.source.status is ArxivSourceStatus.downloaded
    assert counts == {"pdf": 2, "source": 2}


async def test_retryable_transport_exception_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            raise httpx.ConnectError("reset", request=request)
        return httpx.Response(200, content=_atom(), request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    client, http_client = _client(handler)
    try:
        metadata = await client.resolve_metadata(
            normalize_arxiv_identifier("2012.34567")
        )
    finally:
        await http_client.aclose()

    assert metadata.identifier.requested_version == 2
    assert requests == 2


async def test_retryable_transport_exception_exhausts_both_metadata_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        raise httpx.ReadTimeout("timed out", request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivMetadataError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert requests == 6


async def test_permanent_status_is_not_retried() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(400, request=request)

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivMetadataError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert requests == 1


async def test_byte_limit_failure_is_not_retried() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, content=_atom(), request=request)

    client, http_client = _client(
        handler,
        settings=Settings(_env_file=None, arxiv_metadata_max_bytes=4),
    )
    try:
        with pytest.raises(ArxivDownloadTooLargeError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert requests == 1


async def test_redirect_pinned_metadata_must_match_atom_entry() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["id_list"] == "2012.34567":
            return httpx.Response(
                302,
                headers={"Location": "/api/query?id_list=2012.34567v2"},
                request=request,
            )
        return httpx.Response(200, content=_atom(version=3), request=request)

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivDocumentNotFoundError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()


async def test_exact_metadata_redirect_cannot_change_version() -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"Location": "/api/query?id_list=2012.34567v3"},
            request=request,
        )

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivMetadataError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567v2"))
    finally:
        await http_client.aclose()

    assert requested_urls == ["https://export.arxiv.org/api/query?id_list=2012.34567v2"]


async def test_exact_pdf_and_source_same_identity_redirects_succeed() -> None:
    requested_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.host == "arxiv.org":
            return httpx.Response(
                302,
                headers={"Location": str(request.url.copy_with(host="www.arxiv.org"))},
                request=request,
            )
        payload = (
            b"%PDF-1.7 exact"
            if request.url.path.startswith("/pdf/")
            else b"\\documentclass{article}"
        )
        return httpx.Response(200, content=payload, request=request)

    client, http_client = _client(handler)
    try:
        acquired = await client.acquire(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert acquired.source.status is ArxivSourceStatus.downloaded
    assert requested_urls[-4:] == [
        "https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://www.arxiv.org/pdf/2012.34567v2.pdf",
        "https://arxiv.org/e-print/2012.34567v2",
        "https://www.arxiv.org/e-print/2012.34567v2",
    ]


async def test_redirect_missing_location_and_excessive_hops_are_rejected() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            302,
            headers={"Location": "/api/query?id_list=2012.34567"},
            request=request,
        )

    client, http_client = _client(handler)
    try:
        with pytest.raises(ArxivMetadataError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()
    assert requests == 3

    async def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, request=request)

    client, http_client = _client(missing)
    try:
        with pytest.raises(ArxivMetadataError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()


async def test_cancellation_during_retry_wait_is_not_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(503, request=request)

    async def cancel(_: float) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("app.arxiv.client.asyncio.sleep", cancel)
    client, http_client = _client(handler)
    try:
        with pytest.raises(asyncio.CancelledError):
            await client.resolve_metadata(normalize_arxiv_identifier("2012.34567"))
    finally:
        await http_client.aclose()

    assert requests == 1
