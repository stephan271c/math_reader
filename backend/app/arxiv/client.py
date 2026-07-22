"""One-shot application acquisition of an exact arXiv document."""

from __future__ import annotations

import logging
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
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivReference,
    ArxivSourceFetch,
    ArxivTransportError,
    ResolvedArxivMetadata,
)
from doc_processing.arxiv.acquisition import (
    artifact_url,
    collect_bounded_async,
    parse_metadata,
    validate_artifact_url,
)
from doc_processing.arxiv.contracts import HttpResult
from doc_processing.arxiv.source_inspection import inspect_source_payload


logger = logging.getLogger(__name__)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


async def _observe_best_effort(
    observer: ArxivAcquisitionObserver | None, **event: Any
) -> None:
    if observer is None:
        return
    try:
        await observer.record(**event)
    except Exception:
        logger.warning("Failed to record arXiv acquisition telemetry.", exc_info=True)


class ArxivClient:
    """Perform one bounded metadata, PDF, and source request sequence."""

    def __init__(self, http_client: httpx.AsyncClient, settings: Settings) -> None:
        self.http_client = http_client
        self.settings = settings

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
            pdf_bytes = await self._download_pdf(exact)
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
                **pdf_download_payload(pdf_bytes),
            },
        )

        source = await self._fetch_source(exact)
        source_status = source.status.value
        await _observe_best_effort(
            observer,
            stage="tex_source",
            status=source_status,
            message=f"arXiv TeX source {source_status.replace('_', ' ')}.",
            level="info" if source_status == "downloaded" else "warning",
            payload_json={
                "canonical_arxiv_id": exact.requested_id,
                **source_fetch_payload(source),
            },
        )
        return AcquiredArxivDocument(metadata, pdf_bytes, source)

    async def resolve_metadata(
        self, requested: ArxivReference
    ) -> ResolvedArxivMetadata:
        try:
            result = await self._request(
                requested,
                ArtifactKind.metadata,
                max_bytes=self.settings.arxiv_metadata_max_bytes,
            )
            if result.status_code != 200 or result.payload is None:
                raise ArxivTransportError(f"metadata_http_{result.status_code}")
            return parse_metadata(result.payload, requested=requested)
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

    async def _download_pdf(self, exact: ArxivReference) -> bytes:
        try:
            result = await self._request(
                exact,
                ArtifactKind.pdf,
                max_bytes=self.settings.pdf_upload_max_bytes,
            )
        except ArxivDownloadLimitError as exc:
            raise ArxivDownloadTooLargeError() from exc
        except ArxivRedirectError as exc:
            raise ArxivPdfUnavailableError(
                details={"reason": "unsafe_redirect"}
            ) from exc
        except ArxivTransportError as exc:
            raise ArxivPdfUnavailableError(
                details={"arxiv_id": exact.requested_id, "reason": "request_failed"}
            ) from exc
        if result.status_code == 404:
            raise ArxivDocumentNotFoundError(details={"arxiv_id": exact.requested_id})
        if result.status_code != 200 or result.payload is None:
            raise ArxivPdfUnavailableError(
                details={
                    "arxiv_id": exact.requested_id,
                    "status_code": result.status_code,
                }
            )
        return result.payload

    async def _fetch_source(self, exact: ArxivReference) -> ArxivSourceFetch:
        try:
            result = await self._request(
                exact,
                ArtifactKind.source,
                max_bytes=self.settings.arxiv_source_max_bytes,
            )
        except ArxivDownloadLimitError:
            return ArxivSourceFetch.unavailable("source_download_too_large")
        except ArxivRedirectError:
            return ArxivSourceFetch.unavailable("source_redirect_rejected")
        except ArxivTransportError:
            return ArxivSourceFetch.transient("source_request_failed")
        if result.status_code in {403, 404}:
            return ArxivSourceFetch.unavailable(f"source_http_{result.status_code}")
        if result.status_code != 200 or result.payload is None:
            return ArxivSourceFetch.transient(f"source_http_{result.status_code}")
        try:
            inspection = inspect_source_payload(
                result.payload,
                max_expanded_bytes=(
                    self.settings.arxiv_source_expanded_inspection_max_bytes
                ),
            )
        except ValueError:
            return ArxivSourceFetch.unavailable("source_archive_invalid_or_oversized")
        if not inspection.contains_tex:
            return ArxivSourceFetch.unavailable("source_contains_no_tex")
        return ArxivSourceFetch.downloaded(
            result.payload,
            magic_type=inspection.magic_type,
        )

    async def _request(
        self,
        reference: ArxivReference,
        kind: ArtifactKind,
        *,
        max_bytes: int,
    ) -> HttpResult:
        url = validate_artifact_url(
            artifact_url(reference, kind),
            reference=reference,
            kind=kind,
        )
        try:
            async with self.http_client.stream(
                "GET", url, follow_redirects=False
            ) as response:
                headers = {
                    name.lower(): value for name, value in response.headers.items()
                }
                if response.status_code in _REDIRECT_STATUSES:
                    raise ArxivRedirectError("redirect_rejected")
                if response.status_code != 200:
                    return HttpResult(response.status_code, None, headers)
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_bytes:
                            raise ArxivDownloadLimitError()
                    except ValueError:
                        pass
                payload = await collect_bounded_async(
                    response.aiter_bytes(chunk_size=64 * 1024),
                    max_bytes=max_bytes,
                )
                return HttpResult(200, payload, headers)
        except (ArxivDownloadLimitError, ArxivRedirectError):
            raise
        except httpx.HTTPError as exc:
            raise ArxivTransportError("request_failed") from exc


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
    )


__all__ = ["ArxivClient", "build_httpx_client"]
