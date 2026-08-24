"""One-shot application acquisition of an exact arXiv document."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from time import perf_counter
from urllib.parse import urljoin

import httpx

from app.arxiv.admission import ArxivRequestGate, retry_after_seconds
from app.arxiv.exceptions import (
    ArxivDocumentNotFoundError,
    ArxivDownloadTooLargeError,
    ArxivMetadataError,
    ArxivPdfUnavailableError,
)
from app.arxiv.observability import (
    ArxivAcquisitionObserver,
    observe_arxiv_acquisition_best_effort,
    pdf_download_fields,
    source_fetch_fields,
)
from app.core.config import Settings
from app.observability.timing import duration_ms
from core.digests import sha256_hex
from doc_processing.arxiv import (
    AcquiredArxivDocument,
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivIdentifier,
    ArxivSourceFetch,
    ArxivTransportError,
    ResolvedArxivMetadata,
)
from doc_processing.arxiv.acquisition import (
    artifact_url,
    collect_bounded_async,
    parse_abstract_metadata,
    parse_metadata,
    validate_artifact_url,
)
from doc_processing.arxiv.contracts import HttpResult
from doc_processing.arxiv.source_inspection import inspect_source_payload


_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_ATTEMPTS = 3
_MAX_REDIRECTS = 2
_RETRY_DELAY_SECONDS = 0.25
_RETRYABLE_EXCEPTIONS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)


class ArxivClient:
    """Resolve metadata, then own concurrent bounded PDF and source requests."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        settings: Settings,
        *,
        metadata_request_gate: ArxivRequestGate,
    ) -> None:
        self.http_client = http_client
        self.settings = settings
        self.metadata_request_gate = metadata_request_gate

    async def acquire(
        self,
        requested_identifier: ArxivIdentifier,
        *,
        observer: ArxivAcquisitionObserver | None = None,
    ) -> AcquiredArxivDocument:
        if observer is None:
            metadata = await self.resolve_metadata(requested_identifier)
        else:
            metadata = await self._resolve_observed_metadata(
                requested_identifier, observer
            )
        exact_identifier = metadata.identifier

        pdf_task = asyncio.create_task(
            self._download_observed_pdf(exact_identifier, observer=observer)
        )
        source_task = asyncio.create_task(
            self._fetch_observed_source(exact_identifier, observer=observer)
        )
        try:
            # Await the required artifact first so a PDF failure remains the
            # deterministic import failure even if optional source work also fails.
            pdf_bytes, pdf_byte_count, pdf_sha256 = await pdf_task
            source = await source_task
        finally:
            # Acquisition directly owns both tasks. A failed/cancelled required
            # download cannot leave the optional request running in the background.
            for task in (pdf_task, source_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(pdf_task, source_task, return_exceptions=True)

        return AcquiredArxivDocument(
            metadata=metadata,
            pdf_bytes=pdf_bytes,
            pdf_byte_count=pdf_byte_count,
            pdf_sha256=pdf_sha256,
            source=source,
        )

    async def _resolve_observed_metadata(
        self,
        requested_identifier: ArxivIdentifier,
        observer: ArxivAcquisitionObserver,
    ) -> ResolvedArxivMetadata:
        metadata_started_at = perf_counter()
        try:
            metadata = await self.resolve_metadata(requested_identifier)
        except Exception as exc:
            await observe_arxiv_acquisition_best_effort(
                observer,
                stage="arxiv_metadata",
                status="failed",
                message="arXiv metadata resolution failed.",
                level="error",
                duration_ms=duration_ms(metadata_started_at, perf_counter()),
                error_type=type(exc).__name__,
                exception=exc,
            )
            raise
        exact_identifier = metadata.identifier
        await observe_arxiv_acquisition_best_effort(
            observer,
            stage="arxiv_metadata",
            status="resolved",
            message="arXiv metadata resolved to an exact version.",
            duration_ms=duration_ms(metadata_started_at, perf_counter()),
            fields={"canonical_arxiv_id": exact_identifier.requested_id},
        )
        return metadata

    async def _download_observed_pdf(
        self,
        exact_identifier: ArxivIdentifier,
        *,
        observer: ArxivAcquisitionObserver | None,
    ) -> tuple[bytes, int, str]:
        """Download and observe the required exact-version PDF."""

        if observer is None:
            pdf_bytes = await self._download_pdf(exact_identifier)
            return pdf_bytes, len(pdf_bytes), sha256_hex(pdf_bytes)

        pdf_started_at = perf_counter()
        try:
            pdf_bytes = await self._download_pdf(exact_identifier)
        except Exception as exc:
            await observe_arxiv_acquisition_best_effort(
                observer,
                stage="arxiv_pdf",
                status="failed",
                message="arXiv PDF acquisition failed.",
                level="error",
                duration_ms=duration_ms(pdf_started_at, perf_counter()),
                error_type=type(exc).__name__,
                fields={"canonical_arxiv_id": exact_identifier.requested_id},
                exception=exc,
            )
            raise
        pdf_byte_count = len(pdf_bytes)
        pdf_sha256 = sha256_hex(pdf_bytes)
        await observe_arxiv_acquisition_best_effort(
            observer,
            stage="arxiv_pdf",
            status="downloaded",
            message="arXiv PDF acquired.",
            duration_ms=duration_ms(pdf_started_at, perf_counter()),
            fields={
                "canonical_arxiv_id": exact_identifier.requested_id,
                **pdf_download_fields(
                    byte_count=pdf_byte_count,
                    sha256=pdf_sha256,
                ),
            },
        )
        return pdf_bytes, pdf_byte_count, pdf_sha256

    async def _fetch_observed_source(
        self,
        exact_identifier: ArxivIdentifier,
        *,
        observer: ArxivAcquisitionObserver | None,
    ) -> ArxivSourceFetch:
        """Fetch and observe optional source without masking typed outcomes."""

        if observer is None:
            return await self._fetch_source(exact_identifier)

        source_started_at = perf_counter()
        try:
            source = await self._fetch_source(exact_identifier)
        except Exception as exc:
            await observe_arxiv_acquisition_best_effort(
                observer,
                stage="tex_source",
                status="failed",
                message="arXiv TeX source acquisition failed.",
                level="error",
                duration_ms=duration_ms(source_started_at, perf_counter()),
                error_type=type(exc).__name__,
                fields={"canonical_arxiv_id": exact_identifier.requested_id},
                exception=exc,
            )
            raise
        source_status = source.status.value
        await observe_arxiv_acquisition_best_effort(
            observer,
            stage="tex_source",
            status=source_status,
            message=f"arXiv TeX source {source_status.replace('_', ' ')}.",
            level="info" if source_status == "downloaded" else "warning",
            duration_ms=duration_ms(source_started_at, perf_counter()),
            fields={
                "canonical_arxiv_id": exact_identifier.requested_id,
                **source_fetch_fields(source),
            },
        )
        return source

    async def resolve_metadata(
        self, requested_identifier: ArxivIdentifier
    ) -> ResolvedArxivMetadata:
        try:
            result = await self._request(
                requested_identifier,
                ArtifactKind.metadata,
                max_bytes=self.settings.arxiv_metadata_max_bytes,
            )
            if result.status_code != 200 or result.payload is None:
                raise ArxivTransportError(f"metadata_http_{result.status_code}")
            return parse_metadata(
                result.payload,
                requested_identifier=result.request_identifier,
            )
        except ArxivDownloadLimitError as exc:
            raise ArxivDownloadTooLargeError() from exc
        except ArxivRedirectError as exc:
            raise ArxivMetadataError(details={"reason": "unsafe_redirect"}) from exc
        except ArxivTransportError as exc:
            reason = str(exc)
            if reason in {"metadata_http_404", "metadata_identity_mismatch"}:
                raise ArxivDocumentNotFoundError(
                    details={"arxiv_id": requested_identifier.requested_id}
                ) from exc
            if reason in {
                "metadata_http_429",
                "metadata_http_500",
                "metadata_http_502",
                "metadata_http_503",
                "metadata_http_504",
                "request_failed",
            }:
                return await self._resolve_abstract_metadata(requested_identifier)
            raise ArxivMetadataError(
                details={
                    "arxiv_id": requested_identifier.requested_id,
                    "reason": reason,
                }
            ) from exc

    async def _resolve_abstract_metadata(
        self,
        requested_identifier: ArxivIdentifier,
    ) -> ResolvedArxivMetadata:
        try:
            result = await self._request(
                requested_identifier,
                ArtifactKind.abstract,
                max_bytes=self.settings.arxiv_metadata_max_bytes,
            )
            if result.status_code == 404:
                raise ArxivDocumentNotFoundError(
                    details={"arxiv_id": requested_identifier.requested_id}
                )
            if result.status_code != 200 or result.payload is None:
                raise ArxivTransportError(f"abstract_http_{result.status_code}")
            return parse_abstract_metadata(
                result.payload,
                requested_identifier=result.request_identifier,
            )
        except ArxivDocumentNotFoundError:
            raise
        except ArxivDownloadLimitError as exc:
            raise ArxivDownloadTooLargeError() from exc
        except ArxivRedirectError as exc:
            raise ArxivMetadataError(details={"reason": "unsafe_redirect"}) from exc
        except ArxivTransportError as exc:
            if str(exc) == "metadata_identity_mismatch":
                raise ArxivDocumentNotFoundError(
                    details={"arxiv_id": requested_identifier.requested_id}
                ) from exc
            raise ArxivMetadataError(
                details={
                    "arxiv_id": requested_identifier.requested_id,
                    "reason": str(exc),
                }
            ) from exc

    async def _download_pdf(self, exact_identifier: ArxivIdentifier) -> bytes:
        try:
            result = await self._request(
                exact_identifier,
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
                details={
                    "arxiv_id": exact_identifier.requested_id,
                    "reason": "request_failed",
                }
            ) from exc
        if result.status_code == 404:
            raise ArxivDocumentNotFoundError(
                details={"arxiv_id": exact_identifier.requested_id}
            )
        if result.status_code != 200 or result.payload is None:
            raise ArxivPdfUnavailableError(
                details={
                    "arxiv_id": exact_identifier.requested_id,
                    "status_code": result.status_code,
                }
            )
        return result.payload

    async def _fetch_source(
        self,
        exact_identifier: ArxivIdentifier,
        *,
        max_attempts: int = _MAX_ATTEMPTS,
    ) -> ArxivSourceFetch:
        try:
            result = await self._request(
                exact_identifier,
                ArtifactKind.source,
                max_bytes=self.settings.arxiv_source_max_bytes,
                max_attempts=max_attempts,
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
        # Keep the bounded thread work owned through cancellation; cancelling the
        # shielded await must not discard the only handle to the running inspector.
        inspection_task = asyncio.create_task(
            asyncio.to_thread(
                inspect_source_payload,
                result.payload,
                max_expanded_bytes=(
                    self.settings.arxiv_source_expanded_inspection_max_bytes
                ),
            )
        )
        try:
            inspection = await asyncio.shield(inspection_task)
        except asyncio.CancelledError:
            while not inspection_task.done():
                with suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(inspection_task)
            if not inspection_task.cancelled():
                with suppress(Exception):
                    inspection_task.result()
            raise
        except ValueError:
            return ArxivSourceFetch.unavailable("source_archive_invalid_or_oversized")
        if not inspection.contains_tex:
            return ArxivSourceFetch.unavailable("source_contains_no_tex")
        return ArxivSourceFetch.downloaded(
            result.payload,
            magic_type=inspection.magic_type,
        )

    async def fetch_source_once(
        self, exact_identifier: ArxivIdentifier
    ) -> ArxivSourceFetch:
        """Acquire one exact source archive without transport retries."""

        if exact_identifier.requested_version is None:
            raise ValueError("arXiv source re-fetch requires an exact version.")
        return await self._fetch_source(exact_identifier, max_attempts=1)

    async def _request(
        self,
        identifier: ArxivIdentifier,
        kind: ArtifactKind,
        *,
        max_bytes: int,
        max_attempts: int = _MAX_ATTEMPTS,
    ) -> HttpResult:
        if max_attempts < 1 or max_attempts > _MAX_ATTEMPTS:
            raise ValueError("arXiv request attempt count is out of bounds.")
        original_url = artifact_url(identifier, kind)
        validate_artifact_url(original_url, identifier=identifier, kind=kind)
        is_metadata_traffic = kind in {
            ArtifactKind.metadata,
            ArtifactKind.abstract,
        }
        for attempt in range(max_attempts):
            current_url = original_url
            current_identifier = identifier
            redirects_followed = 0
            try:
                while True:
                    redirect_target: tuple[str, ArxivIdentifier] | None = None
                    result: HttpResult | None = None

                    async def request_once() -> None:
                        nonlocal redirect_target, result
                        async with self.http_client.stream(
                            "GET", current_url, follow_redirects=False
                        ) as response:
                            headers = {
                                name.lower(): value
                                for name, value in response.headers.items()
                            }
                            if is_metadata_traffic:
                                retry_after = retry_after_seconds(headers)
                                if retry_after is not None:
                                    self.metadata_request_gate.defer_for(retry_after)
                            if response.status_code in _REDIRECT_STATUSES:
                                location = response.headers.get("location")
                                if not location or not location.strip():
                                    raise ArxivRedirectError(
                                        "redirect_missing_location"
                                    )
                                if any(
                                    ord(character) < 0x20 or ord(character) == 0x7F
                                    for character in location
                                ):
                                    raise ArxivRedirectError("unsafe_redirect")
                                if redirects_followed >= _MAX_REDIRECTS:
                                    raise ArxivRedirectError("too_many_redirects")
                                try:
                                    target_url = urljoin(current_url, location)
                                except ValueError as exc:
                                    raise ArxivRedirectError("unsafe_redirect") from exc
                                target_identifier = validate_artifact_url(
                                    target_url,
                                    identifier=current_identifier,
                                    kind=kind,
                                )
                                redirect_target = (target_url, target_identifier)
                            elif response.status_code != 200:
                                result = HttpResult(
                                    response.status_code,
                                    None,
                                    headers,
                                    current_identifier,
                                )
                            else:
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
                                result = HttpResult(
                                    200,
                                    payload,
                                    headers,
                                    current_identifier,
                                )

                    if is_metadata_traffic:
                        await self.metadata_request_gate.run(request_once)
                    else:
                        await request_once()

                    if result is not None and result.status_code == 200:
                        return result
                    if redirect_target is not None:
                        current_url, current_identifier = redirect_target
                        redirects_followed += 1
                        continue
                    if result is None:
                        raise AssertionError("arXiv request produced no result")
                    if result.status_code not in _RETRYABLE_STATUSES:
                        return result
                    if attempt == max_attempts - 1:
                        return result
                    break
            except (ArxivDownloadLimitError, ArxivRedirectError):
                raise
            except _RETRYABLE_EXCEPTIONS as exc:
                if attempt == max_attempts - 1:
                    raise ArxivTransportError("request_failed") from exc
            except httpx.HTTPError as exc:
                raise ArxivTransportError("request_failed") from exc
            await asyncio.sleep(_RETRY_DELAY_SECONDS)
        raise AssertionError("bounded arXiv request loop did not terminate")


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
