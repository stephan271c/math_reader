from __future__ import annotations

import asyncio

import httpx
import pytest

from app.arxiv.research import (
    ArxivHtmlUnavailableError,
    ArxivRequestGate,
    ArxivResearchRateLimitedError,
    ArxivResearchService,
    ArxivResponseTooLargeError,
    BoundedTtlCache,
)
from doc_processing.arxiv.research import ArxivRenderer, ArxivSearchQuery


def _atom() -> bytes:
    return b"""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2012.40076v2</id>
        <updated>2024-02-03T04:05:06Z</updated>
        <published>2024-01-02T03:04:05Z</published>
        <title>Paper</title><summary>Abstract.</summary>
        <author><name>Author</name></author><category term="math.CT"/>
      </entry>
    </feed>"""


def _html(*, title: str = "Paper", content: str = "Body") -> bytes:
    return (
        f"<html><head><title>{title}</title></head><body>"
        f"<h1>Introduction</h1><p>{content}</p></body></html>"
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
    # The second waiter acquired the gate but rechecked cache before starting I/O.
    assert clock.sleeps == [3.0]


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
    assert clock.sleeps == [3.0]


async def test_read_prefers_official_html_and_returns_bounded_section() -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=_html(content="word " * 100),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(client, request_gate=ArxivRequestGate())
        result = await service.read(
            "2012.40076v2", section_id="section-1", max_chars=80
        )

    assert urls == ["https://arxiv.org/html/2012.40076v2"]
    assert result.renderer is ArxivRenderer.official
    assert len(result.content) <= 80
    assert result.next_cursor is not None
    assert result.canonical_abstract_url == "https://arxiv.org/abs/2012.40076v2"


async def test_read_falls_back_to_ar5iv_but_keeps_arxiv_identity() -> None:
    urls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.host == "arxiv.org":
            return httpx.Response(404, request=request)
        return httpx.Response(200, content=_html(title="Fallback"), request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(client, request_gate=ArxivRequestGate())
        result = await service.read("math/0312999v2")

    assert urls == [
        "https://arxiv.org/html/math/0312999v2",
        "https://ar5iv.labs.arxiv.org/html/math/0312999v2",
    ]
    assert result.renderer is ArxivRenderer.ar5iv
    assert result.versioned_arxiv_id == "math/0312999v2"
    assert result.canonical_abstract_url == "https://arxiv.org/abs/math/0312999v2"


async def test_read_reports_independent_renderer_failures() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(client, request_gate=ArxivRequestGate())
        with pytest.raises(ArxivHtmlUnavailableError) as exc_info:
            await service.read("2012.40076v2")

    assert exc_info.value.attempts == (
        (ArxivRenderer.official, "http_404"),
        (ArxivRenderer.ar5iv, "http_404"),
    )


async def test_read_response_byte_limit_fails_before_conversion() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_html(content="oversized"), request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            html_max_bytes=5,
        )
        with pytest.raises(ArxivResponseTooLargeError):
            await service.read("2012.40076v2")
