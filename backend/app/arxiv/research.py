"""Operational arXiv research service with conservative upstream traffic.

The legacy metadata API permits one connection and one request every three
seconds across the application.  ``ArxivRequestGate`` holds its lock for the
whole request and spaces request starts.  Callers should share one gate for all
``ArxivResearchService`` instances in a process.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from time import monotonic
from typing import Generic, TypeVar

import httpx

from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivHtmlConversionError,
    ArxivMetadataResult,
    ArxivReadWindow,
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
    convert_arxiv_html,
    parse_arxiv_atom,
    read_arxiv_window,
    renderer_url,
)


_T = TypeVar("_T")


class ArxivResearchServiceError(RuntimeError):
    """Base class for independent research-tool operational failures."""


class ArxivResearchRateLimitedError(ArxivResearchServiceError):
    def __init__(self, retry_after_seconds: float | None = None) -> None:
        super().__init__("arXiv rate limited the research request")
        self.retry_after_seconds = retry_after_seconds


class ArxivMetadataUnavailableError(ArxivResearchServiceError):
    pass


class ArxivMetadataResponseError(ArxivResearchServiceError):
    pass


class ArxivHtmlUnavailableError(ArxivResearchServiceError):
    def __init__(self, attempts: tuple[tuple[ArxivRenderer, str], ...]) -> None:
        super().__init__("no admitted arXiv HTML renderer was available")
        self.attempts = attempts


class ArxivRendererIdentityError(ArxivResearchServiceError):
    pass


class ArxivResponseTooLargeError(ArxivResearchServiceError):
    pass


class ArxivHtmlResponseError(ArxivResearchServiceError):
    pass


@dataclass(frozen=True, slots=True)
class _HttpPayload:
    status_code: int
    headers: httpx.Headers
    content: bytes


class ArxivRequestGate:
    """Serialize requests and keep their start times at least three seconds apart."""

    def __init__(
        self,
        *,
        minimum_interval_seconds: float = 3.0,
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if minimum_interval_seconds < 3.0:
            raise ValueError("arXiv metadata requests require at least three seconds")
        self._minimum_interval_seconds = minimum_interval_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._lock = asyncio.Lock()
        self._last_started_at: float | None = None

    async def run(self, operation: Callable[[], Awaitable[_T]]) -> _T:
        """Run one operation while owning the sole admitted connection."""

        async with self._lock:
            now = self._clock()
            if self._last_started_at is not None:
                delay = self._minimum_interval_seconds - (now - self._last_started_at)
                if delay > 0:
                    await self._sleeper(delay)
            self._last_started_at = self._clock()
            return await operation()


class BoundedTtlCache(Generic[_T]):
    """Small LRU cache for operational metadata responses, never paper bodies."""

    def __init__(
        self,
        *,
        max_entries: int = 128,
        ttl_seconds: float = 15 * 60,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("cache max_entries must be positive")
        if ttl_seconds <= 0:
            raise ValueError("cache ttl_seconds must be positive")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[ArxivSearchQuery, tuple[float, _T]] = OrderedDict()

    def get(self, key: ArxivSearchQuery) -> _T | None:
        item = self._entries.get(key)
        if item is None:
            return None
        stored_at, value = item
        if self._clock() - stored_at >= self._ttl_seconds:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: ArxivSearchQuery, value: _T) -> None:
        self._entries[key] = (self._clock(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)


class ArxivResearchService:
    """Search official metadata and read identity-pinned renderer HTML."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        request_gate: ArxivRequestGate,
        metadata_cache: BoundedTtlCache[tuple[ArxivMetadataResult, ...]] | None = None,
        metadata_max_bytes: int = 2 * 1024 * 1024,
        html_max_bytes: int = 8 * 1024 * 1024,
        allow_ar5iv: bool = True,
    ) -> None:
        if metadata_max_bytes < 1 or html_max_bytes < 1:
            raise ValueError("arXiv response limits must be positive")
        self._http_client = http_client
        self._gate = request_gate
        self._cache = (
            metadata_cache if metadata_cache is not None else BoundedTtlCache()
        )
        self._metadata_max_bytes = metadata_max_bytes
        self._html_max_bytes = html_max_bytes
        self._allow_ar5iv = allow_ar5iv

    async def search(self, query: ArxivSearchQuery) -> tuple[ArxivMetadataResult, ...]:
        """Search with relevance ranking and cache only admitted metadata values."""

        cached = self._cache.get(query)
        if cached is not None:
            return cached

        async def request_once() -> tuple[ArxivMetadataResult, ...]:
            # A queued duplicate checks again after it acquires the global gate.
            queued_cache = self._cache.get(query)
            if queued_cache is not None:
                return queued_cache
            response = await self._bounded_get(
                "https://export.arxiv.org/api/query",
                params=query.api_params(),
                max_bytes=self._metadata_max_bytes,
            )
            if response.status_code == 429:
                raise ArxivResearchRateLimitedError(
                    _retry_after_seconds(response.headers)
                )
            if response.status_code != 200:
                raise ArxivMetadataUnavailableError(
                    f"arXiv metadata returned HTTP {response.status_code}"
                )
            try:
                results = parse_arxiv_atom(response.content, limit=query.limit)
            except (ArxivAtomParseError, ArxivResearchContractError) as exc:
                raise ArxivMetadataResponseError(
                    "arXiv metadata response was malformed"
                ) from exc
            self._cache.put(query, results)
            return results

        return await self._gate.run(request_once)

    async def read(
        self,
        versioned_arxiv_id: str,
        *,
        section_id: str | None = None,
        cursor: str | None = None,
        max_chars: int = 8_000,
    ) -> ArxivReadWindow:
        """Fetch one selected paper and return a bounded Markdown window."""

        renderers = [ArxivRenderer.official]
        if self._allow_ar5iv:
            renderers.append(ArxivRenderer.ar5iv)
        attempts: list[tuple[ArxivRenderer, str]] = []
        for renderer in renderers:
            try:
                payload = await self._fetch_renderer(versioned_arxiv_id, renderer)
                converted = convert_arxiv_html(
                    payload,
                    versioned_arxiv_id=versioned_arxiv_id,
                    renderer=renderer,
                )
                return read_arxiv_window(
                    converted,
                    section_id=section_id,
                    cursor=cursor,
                    max_chars=max_chars,
                )
            except ArxivResearchRateLimitedError:
                raise
            except ArxivRendererIdentityError:
                raise
            except ArxivResponseTooLargeError:
                raise
            except ArxivHtmlConversionError as exc:
                attempts.append((renderer, f"conversion:{type(exc).__name__}"))
            except ArxivResearchContractError:
                # Invalid IDs/cursors are caller failures, never fallback signals.
                raise
            except ArxivHtmlResponseError as exc:
                attempts.append((renderer, str(exc)))
        raise ArxivHtmlUnavailableError(tuple(attempts))

    async def _fetch_renderer(
        self,
        versioned_arxiv_id: str,
        renderer: ArxivRenderer,
    ) -> bytes:
        # URL construction performs strict exact-version admission before I/O.
        url = renderer_url(renderer, versioned_arxiv_id)
        response = await self._bounded_get(
            url,
            params=None,
            max_bytes=self._html_max_bytes,
        )
        if response.status_code == 429:
            raise ArxivResearchRateLimitedError(_retry_after_seconds(response.headers))
        if 300 <= response.status_code < 400:
            raise ArxivRendererIdentityError(
                f"{renderer.value} renderer attempted a redirect"
            )
        if response.status_code in {403, 404, 410}:
            raise ArxivHtmlResponseError(f"http_{response.status_code}")
        if response.status_code != 200:
            raise ArxivHtmlResponseError(f"http_{response.status_code}")
        content_type = response.headers.get("content-type", "").lower()
        if content_type and not any(
            expected in content_type
            for expected in ("text/html", "application/xhtml+xml")
        ):
            raise ArxivHtmlResponseError("unexpected_content_type")
        return response.content

    async def _bounded_get(
        self,
        url: str,
        *,
        params: tuple[tuple[str, str], ...] | None,
        max_bytes: int,
    ) -> _HttpPayload:
        try:
            async with self._http_client.stream(
                "GET",
                url,
                params=params,
                follow_redirects=False,
            ) as response:
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_bytes:
                            raise ArxivResponseTooLargeError(
                                "arXiv response exceeded its byte limit"
                            )
                    except ValueError:
                        pass
                payload = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    payload.extend(chunk)
                    if len(payload) > max_bytes:
                        raise ArxivResponseTooLargeError(
                            "arXiv response exceeded its byte limit"
                        )
                return _HttpPayload(
                    status_code=response.status_code,
                    headers=httpx.Headers(response.headers),
                    content=bytes(payload),
                )
        except ArxivResearchServiceError:
            raise
        except httpx.HTTPError as exc:
            raise ArxivResearchServiceError("arXiv request failed") from exc


def _retry_after_seconds(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            return None
        return max(0.0, retry_at.timestamp() - __import__("time").time())


__all__ = [
    "ArxivHtmlResponseError",
    "ArxivHtmlUnavailableError",
    "ArxivMetadataResponseError",
    "ArxivMetadataUnavailableError",
    "ArxivRendererIdentityError",
    "ArxivRequestGate",
    "ArxivResearchRateLimitedError",
    "ArxivResearchService",
    "ArxivResearchServiceError",
    "ArxivResponseTooLargeError",
    "BoundedTtlCache",
]
