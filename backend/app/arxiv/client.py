"""Application adapter for canonical production-neutral arXiv acquisition."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import random
from time import perf_counter
from typing import Any

import httpx

from app.arxiv.exceptions import (
    ArxivDocumentNotFoundError,
    ArxivDownloadTooLargeError,
    ArxivMetadataError,
    ArxivPdfUnavailableError,
)
from app.arxiv.observability import (
    ArxivAcquisitionObserver,
    pdf_download_payload,
    source_fetch_payload,
)
from app.core.config import Settings
from app.observability.timing import duration_ms_since
from doc_processing.arxiv import (
    AcquiredArxivDocument,
    AcquisitionPolicy,
    ArtifactKind,
    ArxivAcquisitionClient,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivReference,
    ArxivRequestGate,
    ArxivSourceFetch,
    ArxivSourceStatus,
    ArxivTransportError,
    ResolvedArxivMetadata,
)
from doc_processing.arxiv.httpx_transport import HttpxArxivTransport


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _CachedArtifacts:
    pdf_bytes: bytes
    source: ArxivSourceFetch

    @property
    def byte_size(self) -> int:
        return len(self.pdf_bytes) + len(self.source.payload or b"")


async def _observe_best_effort(
    observer: ArxivAcquisitionObserver | None, **event: Any
) -> None:
    if observer is None:
        return
    try:
        await observer.record(**event)
    except Exception:
        logger.warning("Failed to record arXiv acquisition telemetry.", exc_info=True)


def _policy(settings: Settings) -> AcquisitionPolicy:
    return AcquisitionPolicy(
        max_redirects=settings.arxiv_max_redirects,
        max_retries=settings.arxiv_max_retries,
        retry_backoff_seconds=settings.arxiv_retry_backoff_seconds,
        max_retry_after_seconds=settings.arxiv_max_retry_after_seconds,
        total_timeout_seconds=settings.arxiv_total_timeout_seconds,
        metadata_max_bytes=settings.arxiv_metadata_max_bytes,
        pdf_max_bytes=settings.pdf_upload_max_bytes,
        source_max_bytes=settings.arxiv_source_max_bytes,
        source_expanded_max_bytes=settings.arxiv_source_expanded_inspection_max_bytes,
    )


class ArxivClient:
    """Attach app errors, observability, and byte-budgeted reuse to the shared core."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        settings: Settings,
        *,
        limiter: ArxivRequestGate,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float], float] | None = None,
    ) -> None:
        self.http_client = http_client
        self.settings = settings
        self.core = ArxivAcquisitionClient(
            HttpxArxivTransport(http_client),
            _policy(settings),
            gate=limiter,
            sleep=sleep,
            jitter=jitter or (lambda upper: random.uniform(0.0, upper)),
        )
        self._artifact_cache: OrderedDict[str, _CachedArtifacts] = OrderedDict()
        self._artifact_cache_bytes = 0
        self._artifact_tasks: dict[str, asyncio.Task[_CachedArtifacts]] = {}
        self._artifact_condition = asyncio.Condition()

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
            level="info" if source_status == "downloaded" else "warning",
            payload_json={
                "canonical_arxiv_id": exact.requested_id,
                **source_fetch_payload(artifacts.source),
            },
        )
        return AcquiredArxivDocument(metadata, artifacts.pdf_bytes, artifacts.source)

    async def resolve_metadata(
        self, requested: ArxivReference
    ) -> ResolvedArxivMetadata:
        try:
            return await self.core.resolve_metadata(requested)
        except ArxivDownloadLimitError as exc:
            raise ArxivDownloadTooLargeError() from exc
        except ArxivRedirectError as exc:
            raise ArxivMetadataError(details={"reason": "unsafe_redirect"}) from exc
        except ArxivTransportError as exc:
            if str(exc) in {"metadata_http_404", "metadata_identity_mismatch"}:
                raise ArxivDocumentNotFoundError(
                    details={"arxiv_id": requested.requested_id}
                ) from exc
            raise ArxivMetadataError(
                details={"arxiv_id": requested.requested_id, "reason": str(exc)}
            ) from exc
        except TimeoutError as exc:
            raise ArxivMetadataError(
                details={"arxiv_id": requested.requested_id, "reason": "request_failed"}
            ) from exc

    async def _artifacts_for_exact_reference(
        self, exact: ArxivReference
    ) -> _CachedArtifacts:
        key = exact.requested_id
        async with self._artifact_condition:
            while True:
                cached = self._artifact_cache.get(key)
                if cached is not None:
                    self._artifact_cache.move_to_end(key)
                    return cached
                task = self._artifact_tasks.get(key)
                if task is not None:
                    break
                if (
                    len(self._artifact_tasks)
                    < self.settings.arxiv_max_in_flight_acquisitions
                ):
                    task = asyncio.create_task(
                        self._download_and_cache_artifacts(exact)
                    )
                    self._artifact_tasks[key] = task
                    break
                await self._artifact_condition.wait()
        return await asyncio.shield(task)

    async def _download_and_cache_artifacts(
        self, exact: ArxivReference
    ) -> _CachedArtifacts:
        try:
            artifacts = await self._download_artifacts(exact)
            if (
                artifacts.source.status is not ArxivSourceStatus.transient_failure
                and artifacts.byte_size <= self.settings.arxiv_artifact_cache_max_bytes
            ):
                async with self._artifact_condition:
                    replaced = self._artifact_cache.pop(exact.requested_id, None)
                    if replaced is not None:
                        self._artifact_cache_bytes -= replaced.byte_size
                    self._artifact_cache[exact.requested_id] = artifacts
                    self._artifact_cache_bytes += artifacts.byte_size
                    while (
                        len(self._artifact_cache)
                        > self.settings.arxiv_artifact_cache_entries
                        or self._artifact_cache_bytes
                        > self.settings.arxiv_artifact_cache_max_bytes
                    ):
                        _, evicted = self._artifact_cache.popitem(last=False)
                        self._artifact_cache_bytes -= evicted.byte_size
            return artifacts
        finally:
            async with self._artifact_condition:
                self._artifact_tasks.pop(exact.requested_id, None)
                self._artifact_condition.notify_all()

    async def _download_artifacts(self, exact: ArxivReference) -> _CachedArtifacts:
        try:
            pdf = await self.core.request(
                exact, ArtifactKind.pdf, max_bytes=self.settings.pdf_upload_max_bytes
            )
        except ArxivDownloadLimitError as exc:
            raise ArxivDownloadTooLargeError() from exc
        except ArxivRedirectError as exc:
            raise ArxivPdfUnavailableError(
                details={"reason": "unsafe_redirect"}
            ) from exc
        except (ArxivTransportError, TimeoutError) as exc:
            raise ArxivPdfUnavailableError(
                details={"arxiv_id": exact.requested_id, "reason": "request_failed"}
            ) from exc
        if pdf.status_code == 404:
            raise ArxivDocumentNotFoundError(details={"arxiv_id": exact.requested_id})
        if pdf.status_code != 200 or pdf.payload is None:
            raise ArxivPdfUnavailableError(
                details={"arxiv_id": exact.requested_id, "status_code": pdf.status_code}
            )
        return _CachedArtifacts(pdf.payload, await self.core.fetch_source(exact))


def build_httpx_client(settings: Settings) -> httpx.AsyncClient:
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


__all__ = ["ArxivClient", "build_httpx_client"]
