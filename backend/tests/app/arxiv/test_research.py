from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import func, select

from app.arxiv.client import ArxivClient
from app.arxiv.models import ArxivReadSnapshot
from app.arxiv.research import (
    ArxivHtmlUnavailableError,
    ArxivMetadataResponseError,
    ArxivMetadataUnavailableError,
    ArxivRendererIdentityError,
    ArxivRequestGate,
    ArxivResearchRateLimitedError,
    ArxivResearchService,
    ArxivResearchServiceError,
    ArxivResponseTooLargeError,
    BoundedTtlCache,
)
from app.core.config import Settings
from doc_processing.arxiv import normalize_arxiv_identifier
from doc_processing.arxiv.research import (
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
)


def _atom(versioned_arxiv_id: str = "2012.40076v2") -> bytes:
    return f"""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/{versioned_arxiv_id}</id>
        <updated>2024-02-03T04:05:06Z</updated>
        <published>2024-01-02T03:04:05Z</published>
        <title>Paper</title><summary>Abstract.</summary>
        <author><name>Author</name></author><category term="math.CT"/>
      </entry>
    </feed>""".encode()


def _html(
    *,
    request: httpx.Request,
    title: str = "Paper",
    content: str = "Body",
) -> bytes:
    versioned_arxiv_id = request.url.path.removeprefix("/html/")
    identity = (
        f'<link rel="canonical" href="/abs/{versioned_arxiv_id}">'
        if request.url.host == "arxiv.org"
        else (
            f'<link rel="canonical" href="https://ar5iv.labs.arxiv.org/'
            f'html/{versioned_arxiv_id}">'
        )
    )
    return (
        f"<html><head><title>{title}</title>{identity}</head><body>"
        '<article class="ltx_document">'
        f"<h1>Introduction</h1><p>{content}</p></article></body></html>"
    ).encode()


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.value

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.value += seconds


class _FailingBodyStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.iterated = False

    async def __aiter__(self):
        self.iterated = True
        yield b"partial"
        raise httpx.ReadError("metadata body failed")


class _ChunkedBodyStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"1234"
        yield b"5678"


class _BlockingBodyStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def __aiter__(self):
        self.entered.set()
        await self.release.wait()
        yield b"late"


async def test_request_gate_serializes_whole_operations_and_spaces_starts() -> None:
    clock = _Clock()
    gate = ArxivRequestGate(clock=clock, sleeper=clock.sleep)
    first_inside = asyncio.Event()
    release_first = asyncio.Event()
    order: list[str] = []

    async def first() -> str:
        order.append("first-start")
        first_inside.set()
        await release_first.wait()
        order.append("first-end")
        return "first"

    async def second() -> str:
        order.append("second-start")
        return "second"

    first_task = asyncio.create_task(gate.run(first))
    await first_inside.wait()
    second_task = asyncio.create_task(gate.run(second))
    await asyncio.sleep(0)
    assert order == ["first-start"]
    release_first.set()

    assert await first_task == "first"
    assert await second_task == "second"
    assert order == ["first-start", "first-end", "second-start"]
    assert clock.sleeps == [3.0]


async def test_cancelled_gate_waiter_does_not_consume_or_corrupt_admission() -> None:
    clock = _Clock()
    sleep_started = asyncio.Event()
    release_sleep = asyncio.Event()
    sleeps: list[float] = []

    async def blocking_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        sleep_started.set()
        await release_sleep.wait()

    gate = ArxivRequestGate(clock=clock, sleeper=blocking_sleep)

    async def completed() -> str:
        return "completed"

    assert await gate.run(completed) == "completed"
    cancelled = asyncio.create_task(gate.run(completed))
    await sleep_started.wait()
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    sleep_started.clear()
    next_waiter = asyncio.create_task(gate.run(completed))
    await sleep_started.wait()
    release_sleep.set()
    assert await next_waiter == "completed"
    assert sleeps == [3.0, 3.0]


def test_bounded_ttl_cache_expires_and_evicts_least_recently_used() -> None:
    clock = _Clock()
    cache: BoundedTtlCache[str] = BoundedTtlCache(
        max_entries=2, ttl_seconds=10, clock=clock
    )
    one = ArxivSearchQuery("one")
    two = ArxivSearchQuery("two")
    three = ArxivSearchQuery("three")
    cache.put(one, "1")
    cache.put(two, "2")
    assert cache.get(one) == "1"
    cache.put(three, "3")
    assert cache.get(two) is None
    assert cache.get(one) == "1"
    clock.value = 11
    assert cache.get(one) is None


async def test_search_caches_normalized_query_and_avoids_second_request() -> None:
    request_urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        request_urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "application/atom+xml"},
            content=_atom(),
            request=request,
        )

    clock = _Clock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
        )
        query = ArxivSearchQuery("  adjunction   categories ")
        first = await service.search(query)
        second = await service.search(ArxivSearchQuery("adjunction categories"))

    assert first == second
    assert len(request_urls) == 1
    assert "sortBy=relevance" in request_urls[0]
    assert "max_results=5" in request_urls[0]
    assert clock.sleeps == []


async def test_concurrent_identical_searches_single_flight_through_gate_cache() -> None:
    calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return httpx.Response(200, content=_atom(), request=request)

    clock = _Clock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
        )
        query = ArxivSearchQuery("same")
        first = asyncio.create_task(service.search(query))
        await entered.wait()
        second = asyncio.create_task(service.search(query))
        await asyncio.sleep(0)
        release.set()
        assert await first == await second

    assert calls == 1
    # The queued cache hit returns before waiting or consuming another admission.
    assert clock.sleeps == []


async def test_search_rate_limit_is_typed_and_not_cached() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, request=request)
        return httpx.Response(200, content=_atom(), request=request)

    clock = _Clock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
        )
        with pytest.raises(ArxivResearchRateLimitedError) as exc_info:
            await service.search(ArxivSearchQuery("retry"))
        assert exc_info.value.retry_after_seconds == 7
        assert len(await service.search(ArxivSearchQuery("retry"))) == 1
    assert calls == 2
    assert clock.sleeps == [7.0]


@pytest.mark.parametrize("declared_size", [None, "1000"])
async def test_search_rate_limit_does_not_consume_disposable_error_body(
    declared_size: str | None,
) -> None:
    stream = _FailingBodyStream()

    async def handler(request: httpx.Request) -> httpx.Response:
        headers = {"Retry-After": "7"}
        if declared_size is not None:
            headers["Content-Length"] = declared_size
        return httpx.Response(
            429,
            headers=headers,
            stream=stream,
            request=request,
        )

    clock = _Clock()
    gate = ArxivRequestGate(clock=clock, sleeper=clock.sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=gate,
            metadata_max_bytes=10,
        )
        with pytest.raises(ArxivResearchRateLimitedError) as exc_info:
            await service.search(ArxivSearchQuery("rate limited"))

    assert exc_info.value.retry_after_seconds == 7
    assert stream.iterated is False

    async def completed() -> None:
        return None

    await gate.run(completed)
    assert clock.sleeps == [7.0]


async def test_search_rejects_overflow_retry_after_before_gate_deferral() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1e309"},
                request=request,
            )
        return httpx.Response(200, content=_atom(), request=request)

    clock = _Clock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
        )
        with pytest.raises(ArxivResearchRateLimitedError) as exc_info:
            await service.search(ArxivSearchQuery("overflow retry"))
        assert exc_info.value.retry_after_seconds is None
        assert len(await service.search(ArxivSearchQuery("overflow retry"))) == 1

    assert clock.sleeps == [3.0]


async def test_search_records_retry_after_before_content_length_overflow() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Length": "100", "Retry-After": "9"},
            request=request,
        )

    clock = _Clock()
    gate = ArxivRequestGate(clock=clock, sleeper=clock.sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=gate,
            metadata_max_bytes=10,
        )
        with pytest.raises(ArxivResponseTooLargeError):
            await service.search(ArxivSearchQuery("overflow"))

    async def completed() -> None:
        return None

    await gate.run(completed)
    assert clock.sleeps == [9.0]


async def test_search_records_retry_after_before_midstream_failure() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Retry-After": "8"},
            stream=_FailingBodyStream(),
            request=request,
        )

    clock = _Clock()
    gate = ArxivRequestGate(clock=clock, sleeper=clock.sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(client, request_gate=gate)
        with pytest.raises(ArxivResearchServiceError):
            await service.search(ArxivSearchQuery("failure"))

    async def completed() -> None:
        return None

    await gate.run(completed)
    assert clock.sleeps == [8.0]


async def test_successful_renderer_body_failure_keeps_transport_classification(
    session_factory,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_FailingBodyStream(),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivResearchServiceError, match="request failed"):
            await service.read("2012.40076v2")


@pytest.mark.parametrize("target", ["metadata", "renderer"])
async def test_successful_streamed_bodies_remain_byte_bounded(
    target: str, session_factory
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedBodyStream(),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
            metadata_max_bytes=5,
            html_max_bytes=5,
        )
        with pytest.raises(ArxivResponseTooLargeError):
            if target == "metadata":
                await service.search(ArxivSearchQuery("streamed overflow"))
            else:
                await service.read("2012.40076v2")


async def test_search_records_retry_after_before_body_cancellation() -> None:
    stream = _BlockingBodyStream()

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Retry-After": "11"},
            stream=stream,
            request=request,
        )

    clock = _Clock()
    gate = ArxivRequestGate(clock=clock, sleeper=clock.sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(client, request_gate=gate)
        search = asyncio.create_task(service.search(ArxivSearchQuery("cancel")))
        await stream.entered.wait()
        search.cancel()
        with pytest.raises(asyncio.CancelledError):
            await search

    async def completed() -> None:
        return None

    await gate.run(completed)
    assert clock.sleeps == [11.0]


async def test_import_metadata_and_research_search_share_one_gate() -> None:
    active_requests = 0
    max_active_requests = 0
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    request_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_requests, max_active_requests, request_count
        request_count += 1
        active_requests += 1
        max_active_requests = max(max_active_requests, active_requests)
        try:
            if request_count == 1:
                first_entered.set()
                await release_first.wait()
            return httpx.Response(200, content=_atom(), request=request)
        finally:
            active_requests -= 1

    async def no_wait(_seconds: float) -> None:
        return None

    gate = ArxivRequestGate(sleeper=no_wait)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        import_client = ArxivClient(
            client,
            Settings(_env_file=None),
            metadata_request_gate=gate,
        )
        research_service = ArxivResearchService(client, request_gate=gate)
        import_task = asyncio.create_task(
            import_client.resolve_metadata(normalize_arxiv_identifier("2012.40076"))
        )
        await first_entered.wait()
        search_task = asyncio.create_task(
            research_service.search(ArxivSearchQuery("adjunction"))
        )
        await asyncio.sleep(0)
        assert request_count == 1
        release_first.set()
        metadata, results = await asyncio.gather(import_task, search_task)

    assert metadata.identifier.requested_id == "2012.40076v2"
    assert results[0].versioned_arxiv_id == "2012.40076v2"
    assert request_count == 2
    assert max_active_requests == 1


async def test_read_prefers_official_html_and_persists_complete_snapshot(
    session_factory,
) -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=_html(request=request, content="word " * 100),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        first = await service.read("2012.40076v2", limit=1)
        second = await service.read("2012.40076v2", offset=2, limit=1)
        assert second.next_offset is not None
        third = await service.read("2012.40076v2", offset=second.next_offset, limit=1)

    async with session_factory() as session:
        snapshot = await session.get(ArxivReadSnapshot, "2012.40076v2")

    assert urls == ["https://arxiv.org/html/2012.40076v2"]
    assert snapshot is not None
    assert snapshot.markdown == f"# Introduction\n\n{('word ' * 100).strip()}"
    assert snapshot.content_hash == first.content_hash
    assert first.renderer is ArxivRenderer.official
    assert first.text == "# Introduction"
    assert first.next_offset == 2
    assert second.text == ""
    assert second.canonical_text == ""
    assert second.next_offset == 3
    assert third.text == ("word " * 100).strip()
    assert third.next_offset is None
    assert first.content_hash == second.content_hash


async def test_read_reports_whitespace_only_snapshot_as_unavailable(
    session_factory,
) -> None:
    now = datetime.now(UTC)
    async with session_factory() as session:
        session.add(
            ArxivReadSnapshot(
                versioned_arxiv_id="2012.40076v2",
                title="Empty paper",
                markdown=" \n\t\n",
                content_hash="a" * 64,
                renderer="official",
                converter_fingerprint="test-converter-v1",
                fetched_at=now,
                last_read_at=now,
            )
        )
        await session.commit()

    async def reject_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected persisted-snapshot request: {request.url}")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reject_network)
    ) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivResearchServiceError, match="no readable text"):
            await service.read("2012.40076v2")


async def test_read_falls_back_to_ar5iv_but_keeps_arxiv_identity(
    session_factory,
) -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.host == "arxiv.org":
            return httpx.Response(404, request=request)
        return httpx.Response(
            200,
            content=_html(request=request, title="Fallback"),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        result = await service.read("math/0312999v2")

    assert urls == [
        "https://arxiv.org/html/math/0312999v2",
        "https://ar5iv.labs.arxiv.org/html/math/0312999v2",
    ]
    assert result.renderer is ArxivRenderer.ar5iv
    assert result.versioned_arxiv_id == "math/0312999v2"
    assert result.canonical_text == "# Introduction\n\nBody"
    assert result.text == "# Introduction\n\nBody"


@pytest.mark.parametrize("declared_size", [None, "1000"])
async def test_read_fallback_does_not_consume_disposable_error_body(
    declared_size: str | None,
    session_factory,
) -> None:
    stream = _FailingBodyStream()
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.host == "arxiv.org":
            headers = (
                {"Content-Length": declared_size} if declared_size is not None else None
            )
            return httpx.Response(
                404,
                headers=headers,
                stream=stream,
                request=request,
            )
        return httpx.Response(
            200,
            content=_html(request=request, title="Fallback"),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
            html_max_bytes=512,
        )
        result = await service.read("2012.40076v2")

    assert urls == [
        "https://arxiv.org/html/2012.40076v2",
        "https://ar5iv.labs.arxiv.org/html/2012.40076v2",
    ]
    assert result.renderer is ArxivRenderer.ar5iv
    assert stream.iterated is False


async def test_later_process_reads_persisted_fallback_without_body_request(
    session_factory,
) -> None:
    urls: list[str] = []
    ar5iv_body = "ar5iv sentence " * 40

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.host == "arxiv.org":
            return httpx.Response(404, request=request)
        return httpx.Response(
            200,
            content=_html(request=request, title="Fallback", content=ar5iv_body),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first_service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        first = await first_service.read("2012.40076v2", limit=2)

    async def reject_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected cache-hit request: {request.url}")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reject_network)
    ) as client:
        second_service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        assert first.next_offset is not None
        second = await second_service.read(
            "2012.40076v2", offset=first.next_offset, limit=2
        )

    assert urls == [
        "https://arxiv.org/html/2012.40076v2",
        "https://ar5iv.labs.arxiv.org/html/2012.40076v2",
    ]
    assert first.renderer is ArxivRenderer.ar5iv
    assert second.renderer is ArxivRenderer.ar5iv
    assert first.content_hash == second.content_hash
    assert second.text == ar5iv_body.strip()


async def test_concurrent_reads_in_one_process_acquire_the_body_once(
    session_factory,
) -> None:
    body_started = asyncio.Event()
    release_body = asyncio.Event()
    body_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal body_requests
        body_requests += 1
        body_started.set()
        await release_body.wait()
        return httpx.Response(
            200,
            content=_html(request=request, content="stable"),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        first_task = asyncio.create_task(service.read("2012.40076v2", limit=1))
        await body_started.wait()
        second_task = asyncio.create_task(service.read("2012.40076v2", limit=1))
        await asyncio.sleep(0)
        release_body.set()
        first, second = await asyncio.gather(first_task, second_task)

    assert body_requests == 1
    assert first.content_hash == second.content_hash
    assert first.text == second.text


@pytest.mark.postgres_concurrency
async def test_cross_service_race_converges_on_one_immutable_snapshot(
    session_factory,
) -> None:
    both_bodies_started = asyncio.Event()
    body_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal body_requests
        body_requests += 1
        candidate_number = body_requests
        if body_requests == 2:
            both_bodies_started.set()
        await both_bodies_started.wait()
        return httpx.Response(
            200,
            content=_html(
                request=request,
                content=f"candidate {candidate_number}",
            ),
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as first_client,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as second_client,
    ):
        first_service = ArxivResearchService(
            first_client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        second_service = ArxivResearchService(
            second_client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        first, second = await asyncio.gather(
            first_service.read("2012.40076v2"),
            second_service.read("2012.40076v2"),
        )

    async with session_factory() as session:
        snapshot_count = await session.scalar(
            select(func.count()).select_from(ArxivReadSnapshot)
        )
    assert body_requests == 2
    assert snapshot_count == 1
    assert first.content_hash == second.content_hash
    assert first.canonical_text == second.canonical_text


async def test_invalid_line_window_is_rejected_before_io(session_factory) -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, content=_html(request=request), request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivResearchContractError, match="offset"):
            await service.read("2012.40076v2", offset=0)
        with pytest.raises(ArxivResearchContractError, match="limit"):
            await service.read("2012.40076v2", limit=2_001)

    assert urls == []


async def test_read_rejects_renderer_redirect_without_fallback(
    session_factory,
) -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"location": "https://attacker.example/paper"},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivRendererIdentityError):
            await service.read("2012.40076v2")

    assert urls == ["https://arxiv.org/html/2012.40076v2"]


async def test_read_rejects_wrong_paper_identity_without_storing_or_fallback(
    session_factory,
) -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(
            200,
            content=(
                b"<html><head><title>Wrong paper</title>"
                b"<link href='/abs/2012.40075v1'></head><body>"
                b"<article class='ltx_document'><p>Unrelated body.</p></article>"
                b"</body></html>"
            ),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivRendererIdentityError):
            await service.read("2012.40076v2")

    assert urls == ["https://arxiv.org/html/2012.40076v2"]
    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, "2012.40076v2") is None


async def test_read_rejects_http_200_service_notice_without_storing(
    session_factory,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        identity = (
            b"<link href='/abs/2012.40076v2'>"
            if request.url.host == "arxiv.org"
            else (
                b"<link rel='canonical' "
                b"href='https://ar5iv.labs.arxiv.org/html/2012.40076v2'>"
            )
        )
        return httpx.Response(
            200,
            content=(
                b"<html><head><title>Temporarily unavailable</title>"
                + identity
                + b"</head><body><article class='ltx_document'>"
                b"<script>script text</script><style>style text</style>"
                b"<noscript>noscript text</noscript><svg>svg text</svg>"
                b"<nav>navigation text</nav><footer>footer text</footer>"
                b"</article><p>Retry later.</p></body></html>"
            ),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivHtmlUnavailableError):
            await service.read("2012.40076v2")

    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, "2012.40076v2") is None


async def test_read_rejects_truncated_paper_without_storing(session_factory) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=(
                b"<html><head><title>Truncated</title>"
                b"<link href='/abs/2012.40076v2'></head><body>"
                b"<article class='ltx_document'><p>Partial paper text.</p>"
            ),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivHtmlUnavailableError):
            await service.read("2012.40076v2")

    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, "2012.40076v2") is None


async def test_read_reports_title_only_renderers_as_conversion_unavailable(
    session_factory,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<html><head><title>Only a title</title></head><body></body></html>",
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivHtmlUnavailableError) as exc_info:
            await service.read("2012.40076v2")

    assert exc_info.value.attempts == (
        (ArxivRenderer.official, "conversion:ArxivHtmlConversionError"),
        (ArxivRenderer.ar5iv, "conversion:ArxivHtmlConversionError"),
    )
    async with session_factory() as session:
        snapshot = await session.get(ArxivReadSnapshot, "2012.40076v2")
    assert snapshot is None


async def test_read_reports_independent_renderer_failures(session_factory) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
        )
        with pytest.raises(ArxivHtmlUnavailableError) as exc_info:
            await service.read("2012.40076v2")

    assert exc_info.value.attempts == (
        (ArxivRenderer.official, "http_404"),
        (ArxivRenderer.ar5iv, "http_404"),
    )


async def test_read_response_byte_limit_fails_before_conversion(
    session_factory,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_html(request=request, content="oversized"),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            session_factory=session_factory,
            html_max_bytes=5,
        )
        with pytest.raises(ArxivResponseTooLargeError):
            await service.read("2012.40076v2")


@pytest.mark.parametrize(
    ("reference", "base_id"),
    (
        ("2012.40076", "2012.40076"),
        ("2012.40076v1", "2012.40076"),
        ("math/0312999", "math/0312999"),
        ("math/0312999v1", "math/0312999"),
    ),
)
async def test_current_read_resolves_base_identity_and_seeks_latest_snapshot(
    reference: str,
    base_id: str,
    session_factory,
) -> None:
    requests: list[httpx.Request] = []
    exact_id = f"{base_id}v2"

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(exact_id), request=request)
        return httpx.Response(
            200, content=_html(request=request, content="Latest body"), request=request
        )

    clock = _Clock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
            session_factory=session_factory,
        )
        first = await service.read_current(reference, limit=1)
        assert first.next_offset == 2
        second = await service.read_current(
            reference, offset=first.next_offset, limit=2
        )
        backward = await service.read_current(reference, offset=1, limit=2)
        forward = await service.read_current(reference, offset=3, limit=1)
        with pytest.raises(ArxivResearchContractError, match="restart at 1"):
            await service.read_current(reference, offset=4, limit=1)

    assert len(requests) == 2
    assert requests[0].url.params["id_list"] == base_id
    assert str(requests[1].url) == f"https://arxiv.org/html/{exact_id}"
    assert first.versioned_arxiv_id == exact_id
    assert first.text == "# Introduction"
    assert second.text == "\nLatest body"
    assert second.next_offset is None
    assert backward.text == "# Introduction\n"
    assert backward.next_offset == 3
    assert forward.text == "Latest body"
    assert forward.next_offset is None
    assert {item.content_hash for item in (first, second, backward, forward)} == {
        first.content_hash
    }
    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, exact_id) is not None
        assert await session.get(ArxivReadSnapshot, f"{base_id}v1") is None


async def test_current_read_refreshes_metadata_after_existing_cache_ttl(
    session_factory,
) -> None:
    clock = _Clock()
    metadata_versions = iter(("2012.40076v2", "2012.40076v3"))
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "export.arxiv.org":
            return httpx.Response(
                200, content=_atom(next(metadata_versions)), request=request
            )
        if request.url.host == "arxiv.org":
            return httpx.Response(404, request=request)
        return httpx.Response(
            200,
            content=_html(request=request, content=request.url.path),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
            session_factory=session_factory,
            metadata_cache=BoundedTtlCache(clock=clock),
        )
        first = await service.read_current("2012.40076v1", limit=1)
        clock.value = 899
        cached = await service.read_current("2012.40076", offset=3, limit=1)
        assert len(requests) == 3
        clock.value = 900
        refreshed = await service.read_current("2012.40076v1", offset=3, limit=1)

    assert first.versioned_arxiv_id == cached.versioned_arxiv_id == "2012.40076v2"
    assert first.content_hash == cached.content_hash
    assert cached.text == "/html/2012.40076v2"
    assert refreshed.versioned_arxiv_id == "2012.40076v3"
    assert refreshed.text == "/html/2012.40076v3"
    assert refreshed.content_hash != cached.content_hash
    assert refreshed.renderer is ArxivRenderer.ar5iv
    assert len(requests) == 6
    async with session_factory() as session:
        previous = await session.get(ArxivReadSnapshot, "2012.40076v2")
        current = await session.get(ArxivReadSnapshot, "2012.40076v3")
        assert previous is not None and current is not None
        assert previous.content_hash == first.content_hash
        assert current.content_hash == refreshed.content_hash
        assert current.renderer == "ar5iv"


@pytest.mark.parametrize(
    ("status_code", "metadata", "expected_error"),
    (
        (503, b"temporarily unavailable", ArxivMetadataUnavailableError),
        (
            200,
            b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>',
            ArxivMetadataUnavailableError,
        ),
        (200, _atom("2012.40075v3"), ArxivMetadataResponseError),
    ),
)
async def test_current_read_never_uses_expired_resolution_when_metadata_fails(
    status_code: int,
    metadata: bytes,
    expected_error: type[Exception],
    session_factory,
) -> None:
    clock = _Clock()
    metadata_calls = 0
    renderer_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal metadata_calls, renderer_calls
        if request.url.host == "export.arxiv.org":
            metadata_calls += 1
            if metadata_calls > 1:
                return httpx.Response(status_code, content=metadata, request=request)
            return httpx.Response(200, content=_atom(), request=request)
        renderer_calls += 1
        return httpx.Response(200, content=_html(request=request), request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
            session_factory=session_factory,
            metadata_cache=BoundedTtlCache(clock=clock),
        )
        previous = await service.read_current("2012.40076")
        assert previous.versioned_arxiv_id == "2012.40076v2"
        clock.value = 900
        with pytest.raises(expected_error):
            await service.read_current("2012.40076v2")

    assert metadata_calls == 2
    assert renderer_calls == 1
    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, "2012.40076v2") is not None


async def test_current_read_does_not_fall_back_to_an_older_available_snapshot(
    session_factory,
) -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=_atom(), request=request)
        if request.url.path.endswith("v1"):
            return httpx.Response(200, content=_html(request=request), request=request)
        return httpx.Response(404, request=request)

    clock = _Clock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
            session_factory=session_factory,
        )
        await service.read("2012.40076v1")
        with pytest.raises(ArxivHtmlUnavailableError):
            await service.read_current("2012.40076v1")

    assert urls[-2:] == [
        "https://arxiv.org/html/2012.40076v2",
        "https://ar5iv.labs.arxiv.org/html/2012.40076v2",
    ]
    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, "2012.40076v1") is not None
        assert await session.get(ArxivReadSnapshot, "2012.40076v2") is None


async def test_current_read_can_restart_when_an_update_shortens_continuation(
    session_factory,
) -> None:
    clock = _Clock()
    metadata_versions = iter(("2012.40076v2", "2012.40076v3"))

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(
                200, content=_atom(next(metadata_versions)), request=request
            )
        content = (
            "First paragraph.</p><p>Second paragraph."
            if request.url.path.endswith("v2")
            else "Replacement body."
        )
        return httpx.Response(
            200, content=_html(request=request, content=content), request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(clock=clock, sleeper=clock.sleep),
            session_factory=session_factory,
            metadata_cache=BoundedTtlCache(clock=clock),
        )
        first = await service.read_current("2012.40076", limit=3)
        assert first.next_offset == 4
        clock.value = 900
        with pytest.raises(ArxivResearchContractError, match="from 1 to 3"):
            await service.read_current("2012.40076", offset=first.next_offset)
        restarted = await service.read_current("2012.40076", offset=1)

    assert restarted.versioned_arxiv_id == "2012.40076v3"
    assert restarted.text == "# Introduction\n\nReplacement body."
    assert restarted.next_offset is None
