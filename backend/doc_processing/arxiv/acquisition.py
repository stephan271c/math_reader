"""Canonical exact-version retry, redirect, pacing, and acquisition behavior."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import random
import time
from typing import Protocol, TypeVar
from urllib.parse import parse_qs, urljoin, urlsplit
import xml.etree.ElementTree as ET

from .contracts import (
    AcquiredArxivDocument,
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivSourceFetch,
    ArxivTransportError,
    HttpResult,
    ResolvedArxivMetadata,
)
from .reference import ArxivReference, normalize_arxiv_reference
from .source_inspection import inspect_source_payload


_ALLOWED_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
_ATOM_NAMESPACE = "http://www.w3.org/2005/Atom"
_ARXIV_NAMESPACE = "http://arxiv.org/schemas/atom"
_T = TypeVar("_T")


class ArxivHttpTransport(Protocol):
    async def request(self, url: str, *, max_bytes: int) -> HttpResult: ...


@dataclass(frozen=True, slots=True)
class AcquisitionPolicy:
    max_redirects: int = 2
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0
    max_retry_after_seconds: float = 30.0
    total_timeout_seconds: float = 180.0
    metadata_max_bytes: int = 2 * 1024 * 1024
    pdf_max_bytes: int = 50 * 1024 * 1024
    source_max_bytes: int = 25 * 1024 * 1024
    source_expanded_max_bytes: int = 100 * 1024 * 1024


class ArxivRequestGate:
    """Own one process-local request start and its execution.

    Multi-process or multi-machine deployments require a shared limiter later.
    """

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

    async def run(self, operation: Callable[[], Awaitable[_T]]) -> _T:
        async with self._lock:
            now = self.clock()
            if self._last_started_at is not None:
                remaining = self.interval_seconds - (now - self._last_started_at)
                if remaining > 0:
                    await self.sleep(remaining)
            self._last_started_at = self.clock()
            return await operation()


async def collect_bounded_async(
    chunks: AsyncIterator[bytes], *, max_bytes: int
) -> bytes:
    payload = bytearray()
    async for chunk in chunks:
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise ArxivDownloadLimitError()
    return bytes(payload)


def collect_bounded(chunks, *, max_bytes: int) -> bytes:
    payload = bytearray()
    for chunk in chunks:
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise ArxivDownloadLimitError()
    return bytes(payload)


class ArxivAcquisitionClient:
    def __init__(
        self,
        transport: ArxivHttpTransport,
        policy: AcquisitionPolicy,
        *,
        gate: ArxivRequestGate,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float], float] | None = None,
    ) -> None:
        self.transport = transport
        self.policy = policy
        self.gate = gate
        self.sleep = sleep
        self.jitter = jitter or (lambda upper: random.uniform(0.0, upper))

    async def acquire(self, requested: ArxivReference) -> AcquiredArxivDocument:
        metadata = await self.resolve_metadata(requested)
        exact = metadata.reference
        pdf = await self.request(
            exact, ArtifactKind.pdf, max_bytes=self.policy.pdf_max_bytes
        )
        if pdf.status_code != 200 or pdf.payload is None:
            raise ArxivTransportError(f"pdf_http_{pdf.status_code}")
        source = await self.fetch_source(exact)
        return AcquiredArxivDocument(metadata, pdf.payload, source)

    async def resolve_metadata(
        self, requested: ArxivReference
    ) -> ResolvedArxivMetadata:
        result = await self.request(
            requested,
            ArtifactKind.metadata,
            max_bytes=self.policy.metadata_max_bytes,
        )
        if result.status_code != 200 or result.payload is None:
            raise ArxivTransportError(f"metadata_http_{result.status_code}")
        return parse_metadata(result.payload, requested=requested)

    async def fetch_source(self, exact: ArxivReference) -> ArxivSourceFetch:
        try:
            result = await self.request(
                exact, ArtifactKind.source, max_bytes=self.policy.source_max_bytes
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
                max_expanded_bytes=self.policy.source_expanded_max_bytes,
            )
        except ValueError:
            return ArxivSourceFetch.unavailable("source_archive_invalid_or_oversized")
        if not inspection.contains_tex:
            return ArxivSourceFetch.unavailable("source_contains_no_tex")
        return ArxivSourceFetch.downloaded(
            result.payload, magic_type=inspection.magic_type
        )

    async def request(
        self, reference: ArxivReference, kind: ArtifactKind, *, max_bytes: int
    ) -> HttpResult:
        async with asyncio.timeout(self.policy.total_timeout_seconds):
            url = artifact_url(reference, kind)
            last: HttpResult | None = None
            for attempt in range(self.policy.max_retries + 1):
                try:
                    result = await self._follow_redirects(
                        url, reference, kind, max_bytes=max_bytes
                    )
                except ArxivTransportError:
                    if attempt >= self.policy.max_retries:
                        raise
                    await self.sleep(self._retry_delay(attempt, None))
                    continue
                last = result
                if result.status_code not in _TRANSIENT_STATUSES:
                    return result
                if attempt >= self.policy.max_retries:
                    return result
                await self.sleep(
                    self._retry_delay(attempt, result.headers.get("retry-after"))
                )
            assert last is not None
            return last

    async def _follow_redirects(
        self,
        url: str,
        reference: ArxivReference,
        kind: ArtifactKind,
        *,
        max_bytes: int,
    ) -> HttpResult:
        current = validate_artifact_url(url, reference=reference, kind=kind)
        for redirect_count in range(self.policy.max_redirects + 1):
            result = await self.gate.run(
                lambda: self.transport.request(current, max_bytes=max_bytes)
            )
            if result.status_code not in _REDIRECT_STATUSES:
                return result
            location = result.headers.get("location")
            if location is None or redirect_count >= self.policy.max_redirects:
                return result
            current = validate_artifact_url(
                urljoin(current, location), reference=reference, kind=kind
            )
        raise AssertionError("bounded redirect loop did not terminate")

    def _retry_delay(self, attempt: int, retry_after: str | None) -> float:
        parsed = retry_after_seconds(retry_after)
        if parsed is not None:
            return min(parsed, self.policy.max_retry_after_seconds)
        base = self.policy.retry_backoff_seconds * (2**attempt)
        return base + self.jitter(base * 0.25)


def artifact_url(reference: ArxivReference, kind: ArtifactKind) -> str:
    if kind is ArtifactKind.metadata:
        return reference.metadata_url
    if reference.requested_version is None:
        raise ValueError("PDF/source acquisition requires an exact arXiv version")
    return reference.pdf_url if kind is ArtifactKind.pdf else reference.source_url


def validate_artifact_url(
    url: str, *, reference: ArxivReference, kind: ArtifactKind
) -> str:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ArxivRedirectError("unsafe_redirect") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname not in _ALLOWED_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or parsed.fragment
        or "%" in parsed.path
        or "\\" in parsed.path
    ):
        raise ArxivRedirectError("unsafe_redirect")
    expected_id = reference.requested_id
    if kind is ArtifactKind.metadata:
        query = parse_qs(parsed.query, keep_blank_values=True)
        valid = parsed.path == "/api/query" and query == {"id_list": [expected_id]}
    elif kind is ArtifactKind.pdf:
        valid = not parsed.query and parsed.path == f"/pdf/{expected_id}.pdf"
    else:
        valid = not parsed.query and parsed.path in {
            f"/e-print/{expected_id}",
            f"/src/{expected_id}",
        }
    if not valid:
        raise ArxivRedirectError("redirect_identity_mismatch")
    return url


def parse_metadata(
    payload: bytes, *, requested: ArxivReference
) -> ResolvedArxivMetadata:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ArxivTransportError("metadata_malformed") from exc
    matches: list[tuple[ArxivReference, ET.Element]] = []
    for entry in root.findall(f"{{{_ATOM_NAMESPACE}}}entry"):
        candidates: set[ArxivReference] = set()
        for raw in [
            entry.findtext(f"{{{_ATOM_NAMESPACE}}}id"),
            *(link.get("href") for link in entry.findall(f"{{{_ATOM_NAMESPACE}}}link")),
        ]:
            if raw is None:
                continue
            try:
                candidate = normalize_arxiv_reference(raw)
            except ValueError:
                continue
            if candidate.base_id == requested.base_id and candidate.requested_version:
                candidates.add(candidate)
        if len(candidates) != 1:
            continue
        exact = candidates.pop()
        if requested.requested_version not in {None, exact.requested_version}:
            continue
        matches.append((exact, entry))
    if len(matches) != 1:
        raise ArxivTransportError("metadata_identity_mismatch")
    exact, entry = matches[0]
    title = _normalized(entry.findtext(f"{{{_ATOM_NAMESPACE}}}title"))
    license_element = entry.find(f"{{{_ARXIV_NAMESPACE}}}license")
    license_uri = (
        _normalized(license_element.get("href"))
        if license_element is not None
        else None
    )
    return ResolvedArxivMetadata(exact, title, license_uri)


def _normalized(value: str | None) -> str | None:
    normalized = " ".join(value.split()) if value else ""
    return normalized or None


def retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value.strip())
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()
    return max(0.0, seconds)


__all__ = [
    "AcquisitionPolicy",
    "ArxivAcquisitionClient",
    "ArxivHttpTransport",
    "ArxivRequestGate",
    "artifact_url",
    "collect_bounded",
    "collect_bounded_async",
    "parse_metadata",
    "retry_after_seconds",
    "validate_artifact_url",
]
