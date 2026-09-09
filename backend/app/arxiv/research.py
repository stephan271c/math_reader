"""Operational arXiv research service with conservative upstream traffic.

The legacy metadata API permits one connection and one request every three
seconds across the application.  ``ArxivRequestGate`` holds its lock for the
whole request and spaces request starts.  Callers should share one gate for all
``ArxivResearchService`` instances in a process.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import Generic, TypeVar

import httpx
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.admission import (
    ArxivRequestGate,
    retry_after_seconds,
)
from app.arxiv.models import ArxivReadSnapshot
from app.arxiv.repository import (
    ArxivReadSnapshotDraft,
    ArxivReadSnapshotRepository,
)
from app.db.session import get_session_factory
from app.line_window import (
    DEFAULT_LINE_WINDOW_LIMIT,
    MAX_LINE_WINDOW_LIMIT,
    render_line_window,
)
from doc_processing.arxiv import (
    ArxivDownloadLimitError,
    InvalidArxivIdentifierError,
    normalize_arxiv_identifier,
)
from doc_processing.arxiv.acquisition import collect_bounded_async
from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivHtmlConversionError,
    ArxivHtmlIdentityError,
    ArxivMetadataResult,
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
    admit_versioned_arxiv_id,
    convert_arxiv_html,
    parse_arxiv_atom,
    renderer_url,
)


_T = TypeVar("_T")
ARXIV_MARKDOWN_CONVERTER_FINGERPRINT = "arxiv-html-markdown-v1"
ARXIV_READ_DEFAULT_LIMIT = DEFAULT_LINE_WINDOW_LIMIT
ARXIV_READ_MAX_LIMIT = MAX_LINE_WINDOW_LIMIT


class ArxivResearchServiceError(RuntimeError):
    """Base class for independent research-tool operational failures."""


class ArxivReadPositionError(ArxivResearchContractError):
    """Application-owned corrective guidance for a one-based read position."""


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


@dataclass(frozen=True, slots=True)
class ArxivReadWindow:
    """One unnumbered line window and the actually read snapshot provenance."""

    versioned_arxiv_id: str
    title: str
    renderer: ArxivRenderer
    content_hash: str
    converter_fingerprint: str
    fetched_at: datetime
    text: str
    canonical_text: str
    next_offset: int | None


class _KeyedReadLocks:
    """Bounded-lifetime process-local single-flight locks by exact paper version."""

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._entries: dict[str, tuple[asyncio.Lock, int]] = {}

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        async with self._guard:
            lock, users = self._entries.get(key, (asyncio.Lock(), 0))
            self._entries[key] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            async with self._guard:
                current_lock, current_users = self._entries[key]
                if current_lock is not lock:
                    raise RuntimeError(
                        "arXiv read lock ownership changed unexpectedly."
                    )
                if current_users == 1:
                    del self._entries[key]
                else:
                    self._entries[key] = (lock, current_users - 1)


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
        self._entries: OrderedDict[ArxivSearchQuery | str, tuple[float, _T]] = (
            OrderedDict()
        )

    def get(self, key: ArxivSearchQuery | str) -> _T | None:
        item = self._entries.get(key)
        if item is None:
            return None
        stored_at, value = item
        if self._clock() - stored_at >= self._ttl_seconds:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: ArxivSearchQuery | str, value: _T) -> None:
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
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        metadata_cache: BoundedTtlCache[tuple[ArxivMetadataResult, ...]] | None = None,
        metadata_max_bytes: int = 2 * 1024 * 1024,
        html_max_bytes: int = 8 * 1024 * 1024,
        allow_ar5iv: bool = True,
        utc_now: Callable[[], datetime] | None = None,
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
        self._session_factory = session_factory or get_session_factory()
        self._utc_now = utc_now or (lambda: datetime.now(UTC))
        self._read_locks = _KeyedReadLocks()

    async def search(self, query: ArxivSearchQuery) -> tuple[ArxivMetadataResult, ...]:
        """Search with relevance ranking and cache only admitted metadata values."""

        return await self._metadata(query, params=query.api_params(), limit=query.limit)

    async def _metadata(
        self,
        key: ArxivSearchQuery | str,
        *,
        params: tuple[tuple[str, str], ...],
        limit: int,
    ) -> tuple[ArxivMetadataResult, ...]:
        cached = self._cache.get(key)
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
                params=params,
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
                results = parse_arxiv_atom(response.content, limit=limit)
            except (ArxivAtomParseError, ArxivResearchContractError) as exc:
                raise ArxivMetadataResponseError(
                    "arXiv metadata response was malformed"
                ) from exc
            if isinstance(key, str):
                if not results:
                    raise ArxivMetadataUnavailableError(
                        "The current arXiv version could not be resolved."
                    )
                if (
                    normalize_arxiv_identifier(results[0].versioned_arxiv_id).base_id
                    != key
                ):
                    raise ArxivMetadataResponseError(
                        "arXiv metadata returned a different paper identity."
                    )
            self._cache.put(key, results)
            return results

        return await self._gate.run(
            request_once,
            before_admission=lambda: self._cache.get(key),
        )

    async def read_current(
        self,
        reference: str,
        *,
        offset: int = 1,
        limit: int = ARXIV_READ_DEFAULT_LIMIT,
    ) -> ArxivReadWindow:
        """Resolve current metadata before reading its immutable exact snapshot.

        A supplied version suffix does not pin research reads. Metadata freshness
        uses the existing fifteen-minute cache; updates may shift line offsets.
        """

        try:
            base_id = normalize_arxiv_identifier(reference).base_id
        except InvalidArxivIdentifierError as exc:
            raise ArxivResearchContractError(
                "Use an arXiv identifier from search_arxiv with source='arxiv'."
            ) from exc
        if type(offset) is not int or offset < 1:
            raise ArxivReadPositionError(
                "arXiv offset must be a positive one-based line; restart at 1."
            )
        if type(limit) is not int or not 1 <= limit <= ARXIV_READ_MAX_LIMIT:
            raise ArxivResearchContractError(
                f"arXiv read limit must be from 1 to {ARXIV_READ_MAX_LIMIT}."
            )
        results = await self._metadata(
            base_id,
            params=(("id_list", base_id), ("max_results", "1")),
            limit=1,
        )
        exact_id = results[0].versioned_arxiv_id
        return await self.read(exact_id, offset=offset, limit=limit)

    async def read(
        self,
        versioned_arxiv_id: str,
        *,
        offset: int = 1,
        limit: int = ARXIV_READ_DEFAULT_LIMIT,
    ) -> ArxivReadWindow:
        """Read one already resolved exact-version snapshot."""

        exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
        if type(offset) is not int or offset < 1:
            raise ArxivReadPositionError("arXiv read offset must be a positive integer")
        if type(limit) is not int or not 1 <= limit <= ARXIV_READ_MAX_LIMIT:
            raise ArxivResearchContractError(
                f"arXiv read limit must be from 1 to {ARXIV_READ_MAX_LIMIT}"
            )
        read_at = self._utc_now()
        snapshot = await self._load_and_touch_snapshot(exact_id, read_at=read_at)
        if snapshot is None:
            async with self._read_locks.hold(exact_id):
                snapshot = await self._load_and_touch_snapshot(
                    exact_id, read_at=read_at
                )
                if snapshot is None:
                    draft = await self._acquire_snapshot(exact_id)
                    snapshot = await self._publish_snapshot(draft, read_at=read_at)
        lines = snapshot.markdown.splitlines()
        if not snapshot.markdown.strip():
            raise ArxivResearchServiceError("The arXiv snapshot has no readable text.")
        if offset > len(lines):
            raise ArxivReadPositionError(
                f"arXiv offset {offset} is beyond the paper. Choose a one-based "
                f"offset from 1 to {len(lines)}, or restart at 1."
            )
        window = render_line_window(lines, offset=offset, limit=limit)
        return ArxivReadWindow(
            versioned_arxiv_id=snapshot.versioned_arxiv_id,
            title=snapshot.title,
            renderer=ArxivRenderer(snapshot.renderer),
            content_hash=snapshot.content_hash,
            converter_fingerprint=snapshot.converter_fingerprint,
            fetched_at=snapshot.fetched_at,
            text=window.text,
            canonical_text=window.canonical_text,
            next_offset=window.next_offset,
        )

    async def _load_and_touch_snapshot(
        self,
        exact_id: str,
        *,
        read_at: datetime,
    ) -> ArxivReadSnapshot | None:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    return await ArxivReadSnapshotRepository(session).get(
                        exact_id,
                        read_at=read_at,
                    )
        except SQLAlchemyError as exc:
            raise ArxivResearchServiceError("arXiv snapshot storage failed") from exc

    async def _publish_snapshot(
        self,
        draft: ArxivReadSnapshotDraft,
        *,
        read_at: datetime,
    ) -> ArxivReadSnapshot:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    return await ArxivReadSnapshotRepository(session).insert_if_absent(
                        draft,
                        read_at=read_at,
                    )
        except SQLAlchemyError as exc:
            raise ArxivResearchServiceError("arXiv snapshot storage failed") from exc

    async def _acquire_snapshot(self, exact_id: str) -> ArxivReadSnapshotDraft:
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
                return ArxivReadSnapshotDraft(
                    versioned_arxiv_id=converted.versioned_arxiv_id,
                    title=converted.title,
                    markdown=converted.markdown,
                    renderer=converted.renderer,
                    converter_fingerprint=ARXIV_MARKDOWN_CONVERTER_FINGERPRINT,
                    fetched_at=self._utc_now(),
                )
            except ArxivResearchRateLimitedError:
                raise
            except ArxivRendererIdentityError:
                raise
            except ArxivResponseTooLargeError:
                raise
            except ArxivHtmlIdentityError as exc:
                raise ArxivRendererIdentityError(
                    "arXiv renderer returned a different paper identity"
                ) from exc
            except ArxivHtmlConversionError as exc:
                attempts.append((renderer, f"conversion:{type(exc).__name__}"))
            except ArxivResearchContractError:
                # Caller contract failures are never renderer fallback signals.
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
    "ARXIV_MARKDOWN_CONVERTER_FINGERPRINT",
    "ARXIV_READ_DEFAULT_LIMIT",
    "ARXIV_READ_MAX_LIMIT",
    "ArxivHtmlResponseError",
    "ArxivHtmlUnavailableError",
    "ArxivMetadataResponseError",
    "ArxivMetadataUnavailableError",
    "ArxivRendererIdentityError",
    "ArxivRequestGate",
    "ArxivResearchRateLimitedError",
    "ArxivReadWindow",
    "ArxivReadPositionError",
    "ArxivResearchService",
    "ArxivResearchServiceError",
    "ArxivResponseTooLargeError",
    "BoundedTtlCache",
]
