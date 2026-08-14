"""Operational arXiv research service with conservative upstream traffic.

The legacy metadata API permits one connection and one request every three
seconds across the application.  ``ArxivRequestGate`` holds its lock for the
whole request and spaces request starts.  Callers should share one gate for all
``ArxivResearchService`` instances in a process.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Generic, TypeVar

import httpx

from app.arxiv.admission import (
    ArxivRequestGate,
    retry_after_seconds,
)
from doc_processing.arxiv import ArxivDownloadLimitError
from doc_processing.arxiv.acquisition import collect_bounded_async
from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivHtmlConversionError,
    ArxivMetadataResult,
    ArxivReadWindow,
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
    admit_arxiv_read_cursor,
    admit_versioned_arxiv_id,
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
            retry_after: float | None = None

            def record_retry_after(headers: httpx.Headers) -> None:
                nonlocal retry_after
                retry_after = retry_after_seconds(headers)
                if retry_after is not None:
                    self._gate.defer_for(retry_after)

            response = await self._bounded_get(
                "https://export.arxiv.org/api/query",
                params=query.api_params(),
                max_bytes=self._metadata_max_bytes,
                on_headers=record_retry_after,
            )
            if response.status_code == 429:
                raise ArxivResearchRateLimitedError(retry_after)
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

        return await self._gate.run(
            request_once,
            before_admission=lambda: self._cache.get(query),
        )

    async def read(
        self,
        versioned_arxiv_id: str,
        *,
        section_id: str | None = None,
        cursor: str | None = None,
        max_chars: int = 8_000,
    ) -> ArxivReadWindow:
        """Fetch one selected paper and return a bounded Markdown window."""

        exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
        if section_id is not None and cursor is not None:
            raise ArxivResearchContractError(
                "section_id and cursor are mutually exclusive"
            )
        if cursor is not None:
            continuation = admit_arxiv_read_cursor(
                cursor,
                versioned_arxiv_id=exact_id,
            )
            renderers = [continuation.renderer]
        else:
            renderers = [ArxivRenderer.official]
            if self._allow_ar5iv:
                renderers.append(ArxivRenderer.ar5iv)
        attempts: list[tuple[ArxivRenderer, str]] = []
        for renderer in renderers:
            try:
                payload = await self._fetch_renderer(exact_id, renderer)
                converted = convert_arxiv_html(
                    payload,
                    versioned_arxiv_id=exact_id,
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
            raise ArxivResearchRateLimitedError(retry_after_seconds(response.headers))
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
        on_headers: Callable[[httpx.Headers], None] | None = None,
    ) -> _HttpPayload:
        try:
            async with self._http_client.stream(
                "GET",
                url,
                params=params,
                follow_redirects=False,
            ) as response:
                headers = httpx.Headers(response.headers)
                if on_headers is not None:
                    on_headers(headers)
                if response.status_code != 200:
                    return _HttpPayload(
                        status_code=response.status_code,
                        headers=headers,
                        content=b"",
                    )
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_bytes:
                            raise ArxivResponseTooLargeError(
                                "arXiv response exceeded its byte limit"
                            )
                    except ValueError:
                        pass
                try:
                    payload = await collect_bounded_async(
                        response.aiter_bytes(chunk_size=64 * 1024),
                        max_bytes=max_bytes,
                    )
                except ArxivDownloadLimitError as exc:
                    raise ArxivResponseTooLargeError(
                        "arXiv response exceeded its byte limit"
                    ) from exc
                return _HttpPayload(
                    status_code=response.status_code,
                    headers=headers,
                    content=payload,
                )
        except ArxivResearchServiceError:
            raise
        except httpx.HTTPError as exc:
            raise ArxivResearchServiceError("arXiv request failed") from exc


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
