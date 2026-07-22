"""Bounded, version-pinned arXiv metadata and artifact acquisition."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import hashlib
import logging
import random
import time
from time import perf_counter
from typing import Any
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET

import httpx

from app.arxiv.contracts import (
    AcquiredArxivDocument,
    ArxivSourceFetch,
    ArxivSourceStatus,
    ResolvedArxivMetadata,
)
from app.arxiv.exceptions import (
    ArxivDocumentNotFoundError,
    ArxivDownloadTooLargeError,
    ArxivMetadataError,
    ArxivPdfUnavailableError,
)
from app.arxiv.reference import ArxivReference, normalize_arxiv_reference
from app.arxiv.source_inspection import inspect_source_payload
from app.arxiv.observability import (
    ArxivAcquisitionObserver,
    pdf_download_payload,
    source_fetch_payload,
)
from app.core.config import Settings
from app.observability.timing import duration_ms_since


_ALLOWED_REDIRECT_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
_ATOM_NAMESPACE = "http://www.w3.org/2005/Atom"
_ARXIV_NAMESPACE = "http://arxiv.org/schemas/atom"

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _HttpResult:
    status_code: int
    payload: bytes | None
    headers: httpx.Headers


@dataclass(frozen=True, slots=True)
class _CachedArtifacts:
    pdf_bytes: bytes
    source: ArxivSourceFetch


class ArxivRequestLimiter:
    """Serialize process-wide arXiv request starts with a minimum interval."""

    def __init__(
        self,
        interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.interval_seconds = interval_seconds
        self.clock = clock
        self.sleep = sleep
        self._lock = asyncio.Lock()
        self._last_started_at: float | None = None

    async def wait_for_turn(self) -> None:
        async with self._lock:
            now = self.clock()
            if self._last_started_at is not None:
                remaining = self.interval_seconds - (now - self._last_started_at)
                if remaining > 0:
                    await self.sleep(remaining)
            self._last_started_at = self.clock()


async def _observe_best_effort(
    observer: ArxivAcquisitionObserver | None,
    **event: Any,
) -> None:
    if observer is None:
        return
    try:
        await observer.record(**event)
    except Exception:
        logger.warning("Failed to record arXiv acquisition telemetry.", exc_info=True)


class ArxivClient:
    """Resolve one exact version and download its bounded PDF/source pair."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        settings: Settings,
        *,
        limiter: ArxivRequestLimiter,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float], float] | None = None,
    ) -> None:
        self.http_client = http_client
        self.settings = settings
        self.limiter = limiter
        self.sleep = sleep
        self.jitter = jitter or (lambda upper: random.uniform(0.0, upper))
        self._artifact_cache: OrderedDict[str, _CachedArtifacts] = OrderedDict()
        self._artifact_tasks: dict[str, asyncio.Task[_CachedArtifacts]] = {}
        self._artifact_cache_lock = asyncio.Lock()

    async def acquire(
        self,
        requested: ArxivReference,
        *,
        observer: ArxivAcquisitionObserver | None = None,
    ) -> AcquiredArxivDocument:
        metadata_started_at = perf_counter()
        try:
            metadata = await self.resolve_metadata(requested)
        except Exception as exc:
            await _observe_best_effort(
                observer,
                stage="arxiv_metadata",
                status="failed",
                message="arXiv metadata resolution failed.",
                level="error",
                duration_ms=duration_ms_since(metadata_started_at),
                error_type=type(exc).__name__,
            )
            raise
        exact = metadata.reference
        await _observe_best_effort(
            observer,
            stage="arxiv_metadata",
            status="resolved",
            message="arXiv metadata resolved to an exact version.",
            duration_ms=duration_ms_since(metadata_started_at),
            payload_json={"canonical_arxiv_id": exact.requested_id},
        )

        pdf_started_at = perf_counter()
        try:
            artifacts = await self._artifacts_for_exact_reference(exact)
        except Exception as exc:
            await _observe_best_effort(
                observer,
                stage="arxiv_pdf",
                status="failed",
                message="arXiv PDF acquisition failed.",
                level="error",
                duration_ms=duration_ms_since(pdf_started_at),
                error_type=type(exc).__name__,
                payload_json={"canonical_arxiv_id": exact.requested_id},
            )
            raise
        await _observe_best_effort(
            observer,
            stage="arxiv_pdf",
            status="downloaded",
            message="arXiv PDF acquired.",
            duration_ms=duration_ms_since(pdf_started_at),
            payload_json={
                "canonical_arxiv_id": exact.requested_id,
                **pdf_download_payload(artifacts.pdf_bytes),
            },
        )
        source_status = artifacts.source.status.value
        await _observe_best_effort(
            observer,
            stage="tex_source",
            status=source_status,
            message=f"arXiv TeX source {source_status.replace('_', ' ')}.",
            level=(
                "info"
                if source_status == ArxivSourceStatus.downloaded.value
                else "warning"
            ),
            payload_json={
                "canonical_arxiv_id": exact.requested_id,
                **source_fetch_payload(artifacts.source),
            },
        )
        return AcquiredArxivDocument(
            metadata=metadata,
            pdf_bytes=artifacts.pdf_bytes,
            source=artifacts.source,
        )

    async def _artifacts_for_exact_reference(
        self,
        exact: ArxivReference,
    ) -> _CachedArtifacts:
        cache_key = exact.requested_id
        async with self._artifact_cache_lock:
            cached = self._artifact_cache.get(cache_key)
            if cached is not None:
                self._artifact_cache.move_to_end(cache_key)
                return cached
            task = self._artifact_tasks.get(cache_key)
            if task is None:
                task = asyncio.create_task(self._download_and_cache_artifacts(exact))
                self._artifact_tasks[cache_key] = task
        return await asyncio.shield(task)

    async def _download_and_cache_artifacts(
        self,
        exact: ArxivReference,
    ) -> _CachedArtifacts:
        try:
            artifacts = await self._download_artifacts(exact)
            if artifacts.source.status is not ArxivSourceStatus.transient_failure:
                async with self._artifact_cache_lock:
                    self._artifact_cache[exact.requested_id] = artifacts
                    self._artifact_cache.move_to_end(exact.requested_id)
                    while (
                        len(self._artifact_cache)
                        > self.settings.arxiv_artifact_cache_entries
                    ):
                        self._artifact_cache.popitem(last=False)
            return artifacts
        finally:
            async with self._artifact_cache_lock:
                self._artifact_tasks.pop(exact.requested_id, None)

    async def _download_artifacts(self, exact: ArxivReference) -> _CachedArtifacts:
        try:
            pdf_result = await self._request_with_retries(
                exact.pdf_url,
                max_bytes=self.settings.pdf_upload_max_bytes,
            )
        except (httpx.RequestError, TimeoutError) as exc:
            raise ArxivPdfUnavailableError(
                details={
                    "arxiv_id": exact.requested_id,
                    "reason": "request_failed",
                }
            ) from exc
        if pdf_result.status_code == 404:
            raise ArxivDocumentNotFoundError(details={"arxiv_id": exact.requested_id})
        if pdf_result.status_code != 200 or pdf_result.payload is None:
            raise ArxivPdfUnavailableError(
                details={
                    "arxiv_id": exact.requested_id,
                    "status_code": pdf_result.status_code,
                }
            )

        source = await self._fetch_source(exact)
        return _CachedArtifacts(
            pdf_bytes=pdf_result.payload,
            source=source,
        )

    async def resolve_metadata(
        self,
        requested: ArxivReference,
    ) -> ResolvedArxivMetadata:
        try:
            result = await self._request_with_retries(
                requested.metadata_url,
                max_bytes=self.settings.arxiv_metadata_max_bytes,
            )
        except (httpx.RequestError, TimeoutError) as exc:
            raise ArxivMetadataError(
                details={
                    "arxiv_id": requested.requested_id,
                    "reason": "request_failed",
                }
            ) from exc
        if result.status_code == 404:
            raise ArxivDocumentNotFoundError(
                details={"arxiv_id": requested.requested_id}
            )
        if result.status_code != 200 or result.payload is None:
            raise ArxivMetadataError(
                details={
                    "arxiv_id": requested.requested_id,
                    "status_code": result.status_code,
                }
            )
        return _parse_metadata(result.payload, requested=requested)

    async def _fetch_source(self, exact: ArxivReference) -> ArxivSourceFetch:
        try:
            result = await self._request_with_retries(
                exact.source_url,
                max_bytes=self.settings.arxiv_source_max_bytes,
            )
        except (httpx.HTTPError, TimeoutError):
            return ArxivSourceFetch(
                status=ArxivSourceStatus.transient_failure,
                diagnostic="source_request_failed",
            )
        except ArxivDownloadTooLargeError:
            return ArxivSourceFetch(
                status=ArxivSourceStatus.unavailable,
                diagnostic="source_download_too_large",
            )
        except ArxivPdfUnavailableError:
            return ArxivSourceFetch(
                status=ArxivSourceStatus.unavailable,
                diagnostic="source_redirect_rejected",
            )

        if result.status_code in {403, 404}:
            return ArxivSourceFetch(
                status=ArxivSourceStatus.unavailable,
                diagnostic=f"source_http_{result.status_code}",
            )
        if result.status_code != 200 or result.payload is None:
            return ArxivSourceFetch(
                status=ArxivSourceStatus.transient_failure,
                diagnostic=f"source_http_{result.status_code}",
            )

        payload = result.payload
        digest = hashlib.sha256(payload).hexdigest()
        try:
            inspection = inspect_source_payload(
                payload,
                max_expanded_bytes=(
                    self.settings.arxiv_source_expanded_inspection_max_bytes
                ),
            )
        except ValueError:
            return ArxivSourceFetch(
                status=ArxivSourceStatus.unavailable,
                diagnostic="source_archive_invalid_or_oversized",
                size_bytes=len(payload),
                sha256=digest,
            )
        if not inspection.contains_tex:
            return ArxivSourceFetch(
                status=ArxivSourceStatus.unavailable,
                diagnostic="source_contains_no_tex",
                size_bytes=len(payload),
                sha256=digest,
                magic_type=inspection.magic_type,
            )
        return ArxivSourceFetch(
            status=ArxivSourceStatus.downloaded,
            diagnostic="source_downloaded",
            payload=payload,
            size_bytes=len(payload),
            sha256=digest,
            magic_type=inspection.magic_type,
        )

    async def _request_with_retries(self, url: str, *, max_bytes: int) -> _HttpResult:
        async with asyncio.timeout(self.settings.arxiv_total_timeout_seconds):
            last_result: _HttpResult | None = None
            for attempt in range(self.settings.arxiv_max_retries + 1):
                try:
                    result = await self._request_following_redirects(
                        url,
                        max_bytes=max_bytes,
                    )
                except httpx.RequestError:
                    if attempt >= self.settings.arxiv_max_retries:
                        raise
                    await self.sleep(self._retry_delay(attempt, None))
                    continue
                last_result = result
                if result.status_code not in _TRANSIENT_STATUSES:
                    return result
                if attempt >= self.settings.arxiv_max_retries:
                    return result
                await self.sleep(
                    self._retry_delay(attempt, result.headers.get("retry-after"))
                )
            if last_result is None:
                raise RuntimeError("arXiv request retry loop produced no result")
            return last_result

    async def _request_following_redirects(
        self,
        url: str,
        *,
        max_bytes: int,
    ) -> _HttpResult:
        current_url = _validated_arxiv_url(url)
        for redirect_count in range(self.settings.arxiv_max_redirects + 1):
            await self.limiter.wait_for_turn()
            async with self.http_client.stream(
                "GET",
                current_url,
                follow_redirects=False,
            ) as response:
                if response.status_code in _REDIRECT_STATUSES:
                    location = response.headers.get("location")
                    if (
                        location is None
                        or redirect_count >= self.settings.arxiv_max_redirects
                    ):
                        return _HttpResult(
                            status_code=response.status_code,
                            payload=None,
                            headers=response.headers,
                        )
                    current_url = _validated_arxiv_url(urljoin(current_url, location))
                    continue
                if response.status_code != 200:
                    return _HttpResult(
                        status_code=response.status_code,
                        payload=None,
                        headers=response.headers,
                    )
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_bytes:
                            raise ArxivDownloadTooLargeError()
                    except ValueError:
                        pass
                payload = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    payload.extend(chunk)
                    if len(payload) > max_bytes:
                        raise ArxivDownloadTooLargeError()
                return _HttpResult(
                    status_code=200,
                    payload=bytes(payload),
                    headers=response.headers,
                )
        raise RuntimeError("arXiv redirect loop exceeded configured bound")

    def _retry_delay(self, attempt: int, retry_after: str | None) -> float:
        parsed_retry_after = _retry_after_seconds(retry_after)
        if parsed_retry_after is not None:
            return min(
                parsed_retry_after,
                self.settings.arxiv_max_retry_after_seconds,
            )
        base = self.settings.arxiv_retry_backoff_seconds * (2**attempt)
        return base + self.jitter(base * 0.25)


def build_httpx_client(settings: Settings) -> httpx.AsyncClient:
    """Create the single-connection product client used by the app lifespan."""

    return httpx.AsyncClient(
        headers={
            "User-Agent": settings.arxiv_user_agent,
            "Accept-Encoding": "identity",
        },
        follow_redirects=False,
        timeout=httpx.Timeout(
            settings.arxiv_read_timeout_seconds,
            connect=settings.arxiv_connect_timeout_seconds,
            pool=settings.arxiv_connect_timeout_seconds,
        ),
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
    )


def _validated_arxiv_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ArxivPdfUnavailableError(
            "arXiv returned an unsafe redirect target.",
            details={"reason": "unsafe_redirect"},
        ) from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname not in _ALLOWED_REDIRECT_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
    ):
        raise ArxivPdfUnavailableError(
            "arXiv returned an unsafe redirect target.",
            details={"reason": "unsafe_redirect"},
        )
    return url


def _parse_metadata(
    payload: bytes,
    *,
    requested: ArxivReference,
) -> ResolvedArxivMetadata:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ArxivMetadataError(
            "arXiv returned malformed metadata.",
            details={"arxiv_id": requested.requested_id},
        ) from exc

    matching: list[tuple[ArxivReference, ET.Element]] = []
    for entry in root.findall(f"{{{_ATOM_NAMESPACE}}}entry"):
        raw_id = entry.findtext(f"{{{_ATOM_NAMESPACE}}}id")
        if raw_id is None:
            continue
        try:
            entry_identity = normalize_arxiv_reference(raw_id)
        except ValueError:
            continue
        if entry_identity.base_id != requested.base_id:
            continue
        exact_candidates: set[ArxivReference] = set()
        if entry_identity.requested_version is not None:
            exact_candidates.add(entry_identity)
        for link in entry.findall(f"{{{_ATOM_NAMESPACE}}}link"):
            href = link.get("href")
            if href is None:
                continue
            try:
                linked_reference = normalize_arxiv_reference(href)
            except ValueError:
                continue
            if (
                linked_reference.base_id == requested.base_id
                and linked_reference.requested_version is not None
            ):
                exact_candidates.add(linked_reference)
        if len(exact_candidates) != 1:
            continue
        reference = exact_candidates.pop()
        if (
            requested.requested_version is not None
            and reference.requested_version != requested.requested_version
        ):
            continue
        matching.append((reference, entry))

    if len(matching) != 1:
        raise ArxivDocumentNotFoundError(details={"arxiv_id": requested.requested_id})
    exact, entry = matching[0]
    title = _normalized_optional_text(entry.findtext(f"{{{_ATOM_NAMESPACE}}}title"))
    license_element = entry.find(f"{{{_ARXIV_NAMESPACE}}}license")
    license_uri = None
    if license_element is not None:
        license_uri = _normalized_optional_text(license_element.get("href"))
    return ResolvedArxivMetadata(
        reference=exact,
        title=title,
        license_uri=license_uri,
    )


def _normalized_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = " ".join(value.split())
    return normalized or None


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()
    return max(0.0, seconds)
