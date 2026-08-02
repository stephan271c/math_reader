"""Load immutable OCR source snapshots from stored document artifacts."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.alignment.service import (
    AlignmentIndexService,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import (
    AlignmentReadSource,
    AlignmentSourceOcrNotReadyError,
)
from app.documents.repositories.documents import DocumentsRepository
from app.documents.repositories.alignment import (
    AlignmentPageIdentityRow,
    DocumentAlignmentRepository,
)
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexInvariantError,
    DocumentPdfLineIndexStaleError,
    DocumentPdfLineIndexUnavailableError,
    require_pdf_line_index_artifact,
)
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    PdfLineIndex,
)
from doc_processing.selection.shards import ALIGNMENT_VERSION
from doc_processing.selection.shards import SelectionAlignmentIndex
from doc_processing.selection.source_hashes import AlignmentSourceHashes

AlignmentMode = Literal["persisted", "dynamic"]
AlignmentFallbackReason = Literal["missing_source_hashes", "alignment_unavailable"]

_OCR_LAYOUT_SOURCE_CACHE_MAX_ENTRIES = 8


@dataclass(frozen=True, slots=True)
class PersistedAlignmentCacheIdentity:
    alignment_version: int
    source_ocr_markdown_sha256: str
    source_ocr_blocks_sha256: str
    source_pdf_sha256: str
    page_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DynamicAlignmentCacheIdentity:
    marker: Literal["dynamic_fallback"] = "dynamic_fallback"
    observed_page_identities: tuple[AlignmentPageIdentityRow, ...] = ()


AlignmentCacheIdentity = PersistedAlignmentCacheIdentity | DynamicAlignmentCacheIdentity


@dataclass(frozen=True, slots=True)
class OcrLayoutSourceCacheKey:
    """Immutable OCR, PDF-line, and alignment identity for a shared snapshot."""

    document_id: UUID
    ocr_markdown_sha256: str
    ocr_blocks_sha256: str
    source_pdf_sha256: str
    pdf_line_index_version: int
    pdf_line_index_source_pdf_sha256: str
    alignment_identity: AlignmentCacheIdentity


@dataclass(frozen=True, slots=True)
class OcrLayoutSourceLoadMetrics:
    cache_hit: bool = False
    verbose_details: bool = False
    database_hydration_ms: int = 0
    alignment_hydration_ms: int = 0
    layout_context_construction_ms: int = 0
    cache_build_duration_ms: int = 0
    cache_entry_count: int = 0
    cache_eviction_count: int = 0

    def to_fields(self) -> dict[str, bool | int]:
        fields: dict[str, bool | int] = {
            "ocr_layout_cache_hit": self.cache_hit,
        }
        if not self.verbose_details:
            return fields
        return {
            **fields,
            "ocr_layout_database_hydration_ms": self.database_hydration_ms,
            "ocr_layout_alignment_hydration_ms": self.alignment_hydration_ms,
            "ocr_layout_context_construction_ms": (self.layout_context_construction_ms),
            "ocr_layout_cache_build_duration_ms": self.cache_build_duration_ms,
            "ocr_layout_cache_entry_count": self.cache_entry_count,
            "ocr_layout_cache_eviction_count": self.cache_eviction_count,
        }


@dataclass(frozen=True, slots=True)
class _SourceIdentity:
    document_id: UUID
    ocr_markdown_sha256: str
    ocr_blocks_sha256: str
    source_pdf_sha256: str
    pdf_line_index_version: int
    pdf_line_index_source_pdf_sha256: str


@dataclass(frozen=True, slots=True)
class _IdentityProbe:
    source: _SourceIdentity | None
    alignment_rows: tuple[AlignmentPageIdentityRow, ...]
    database_hydration_ms: int


@dataclass(frozen=True, slots=True)
class _FlightKey:
    source: _SourceIdentity | None
    document_id: UUID
    alignment_rows: tuple[AlignmentPageIdentityRow, ...]
    cache_generation: int


_OCR_LAYOUT_SOURCE_CACHE: OrderedDict[
    OcrLayoutSourceCacheKey, PdfBackedOcrLayoutSource
] = OrderedDict()
_OCR_LAYOUT_SOURCE_INFLIGHT: dict[
    _FlightKey, asyncio.Task[PdfBackedOcrLayoutSource]
] = {}
_OCR_LAYOUT_SOURCE_CACHE_EVICTIONS = 0
_OCR_LAYOUT_SOURCE_CACHE_GENERATION = 0


@dataclass(frozen=True, slots=True)
class DocumentOcrSource:
    """Hydrated canonical OCR content and its stored source provenance."""

    document_id: UUID
    source_pdf_byte_count: int
    content: CanonicalOcrContent
    pdf_line_index: PdfLineIndex
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("DocumentOcrSource.document_id must be UUID.")
        if (
            not isinstance(self.source_pdf_byte_count, int)
            or isinstance(self.source_pdf_byte_count, bool)
            or self.source_pdf_byte_count <= 0
        ):
            raise ValueError(
                "DocumentOcrSource.source_pdf_byte_count must be a positive integer."
            )
        if not isinstance(self.content, CanonicalOcrContent):
            raise TypeError("DocumentOcrSource.content must be CanonicalOcrContent.")
        if not isinstance(self.pdf_line_index, PdfLineIndex):
            raise TypeError("DocumentOcrSource.pdf_line_index must be PdfLineIndex.")


@dataclass(frozen=True, slots=True)
class PdfBackedOcrLayoutSource:
    """Read-only OCR/layout snapshot shared by statement and RAG consumers.

    Consumer audit: statement extraction and RAG indexing only read ``ocr_source``
    fields and call resolver methods; neither assigns into OCR blocks, alignment
    indexes, bounding-box indexes, or resolver state. New consumers must preserve
    that contract because cache hits intentionally share the nested object graph.
    """

    ocr_source: DocumentOcrSource
    layout_context: PdfBackedDocumentLayoutContext
    alignment_mode: AlignmentMode
    alignment_fallback_reason: AlignmentFallbackReason | None
    load_metrics: OcrLayoutSourceLoadMetrics = OcrLayoutSourceLoadMetrics()


async def load_document_ocr_source(
    session: AsyncSession,
    *,
    document_id: UUID,
) -> DocumentOcrSource:
    """Load the artifact pieces required by OCR-backed downstream pipelines."""

    document = await DocumentsRepository(session).get_for_ocr_source_load(document_id)
    if document is None:
        raise DocumentPipelineDocumentMissing(f"Document {document_id} was not found.")

    artifact = document.artifact
    if artifact is None:
        raise ValueError(f"Document {document_id} does not have an OCR artifact.")
    content = CanonicalOcrContent.from_persisted(
        markdown=artifact.ocr_markdown,
        blocks=artifact.ocr_blocks_json,
    )
    pdf_line_index = require_pdf_line_index_artifact(
        artifact,
        document_id=document_id,
    )

    return DocumentOcrSource(
        document_id=document_id,
        source_pdf_byte_count=document.file_size,
        content=content,
        pdf_line_index=pdf_line_index,
        ocr_markdown_sha256=artifact.ocr_markdown_sha256,
        ocr_blocks_sha256=artifact.ocr_blocks_sha256,
        source_pdf_sha256=artifact.source_pdf_sha256,
    )


def build_pdf_backed_ocr_layout_source(
    ocr_source: DocumentOcrSource,
    *,
    alignment_index: SelectionAlignmentIndex | None = None,
    alignment_fallback_reason: AlignmentFallbackReason | None = None,
) -> PdfBackedOcrLayoutSource:
    """Attach PDF line geometry to a stored OCR source snapshot."""

    return PdfBackedOcrLayoutSource(
        ocr_source=ocr_source,
        layout_context=build_document_layout_context(
            document_id=str(ocr_source.document_id),
            markdown_text=ocr_source.content.markdown,
            ocr_blocks=ocr_source.content.borrow_blocks(),
            pdf_line_index=ocr_source.pdf_line_index,
            alignment_index=alignment_index,
        ),
        alignment_mode="persisted" if alignment_index is not None else "dynamic",
        alignment_fallback_reason=alignment_fallback_reason,
    )


async def load_document_ocr_source_with_alignment(
    session: AsyncSession,
    *,
    document_id: UUID,
) -> tuple[
    DocumentOcrSource,
    SelectionAlignmentIndex | None,
    AlignmentFallbackReason | None,
]:
    """Load one OCR snapshot and its complete current persisted alignment cache."""

    ocr_source = await load_document_ocr_source(session, document_id=document_id)
    alignment_index, fallback_reason = await _load_alignment_for_ocr_source(
        session,
        ocr_source=ocr_source,
    )
    return ocr_source, alignment_index, fallback_reason


async def _load_alignment_for_ocr_source(
    session: AsyncSession,
    *,
    ocr_source: DocumentOcrSource,
) -> tuple[SelectionAlignmentIndex | None, AlignmentFallbackReason | None]:
    source_hash_values = (
        ocr_source.ocr_markdown_sha256,
        ocr_source.ocr_blocks_sha256,
        ocr_source.source_pdf_sha256,
    )
    if any(value is None for value in source_hash_values):
        return None, "missing_source_hashes"

    markdown_sha256, blocks_sha256, pdf_sha256 = source_hash_values
    assert markdown_sha256 is not None
    assert blocks_sha256 is not None
    assert pdf_sha256 is not None
    try:
        alignment_source = AlignmentReadSource(
            document_id=ocr_source.document_id,
            ocr_markdown=ocr_source.content.markdown,
            source_hashes=AlignmentSourceHashes(
                ocr_markdown_sha256=markdown_sha256,
                ocr_blocks_sha256=blocks_sha256,
                source_pdf_sha256=pdf_sha256,
            ),
        )
        alignment_index = await AlignmentIndexService().require_current_alignment_index(
            source=alignment_source,
            page_indices={page.page_index for page in ocr_source.pdf_line_index.pages},
            session=session,
        )
    except (AlignmentSourceOcrNotReadyError, AlignmentUnavailableError):
        return None, "alignment_unavailable"
    return alignment_index, None


async def load_pdf_backed_ocr_layout_source(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    collect_diagnostics: bool = False,
) -> PdfBackedOcrLayoutSource:
    """Resolve a bounded process-local immutable layout snapshot."""

    probe = await _probe_layout_source_identity(
        session_factory,
        document_id=document_id,
        collect_diagnostics=collect_diagnostics,
    )
    cached = _find_cached_layout_source(probe)
    if cached is not None:
        metrics = OcrLayoutSourceLoadMetrics(
            cache_hit=True,
            verbose_details=collect_diagnostics,
            database_hydration_ms=probe.database_hydration_ms,
            cache_entry_count=(
                len(_OCR_LAYOUT_SOURCE_CACHE) if collect_diagnostics else 0
            ),
            cache_eviction_count=(
                _OCR_LAYOUT_SOURCE_CACHE_EVICTIONS if collect_diagnostics else 0
            ),
        )
        return replace(cached, load_metrics=metrics)

    generation = _OCR_LAYOUT_SOURCE_CACHE_GENERATION
    flight_key = _FlightKey(
        source=probe.source,
        document_id=document_id,
        alignment_rows=probe.alignment_rows,
        cache_generation=generation,
    )
    task = _OCR_LAYOUT_SOURCE_INFLIGHT.get(flight_key)
    if task is None:
        task = asyncio.create_task(
            _build_and_remember_layout_source(
                session_factory,
                document_id=document_id,
                probe=probe,
                flight_key=flight_key,
                generation=generation,
                collect_diagnostics=collect_diagnostics,
            )
        )
        task.add_done_callback(_consume_background_task_exception)
        _OCR_LAYOUT_SOURCE_INFLIGHT[flight_key] = task

    source = await asyncio.shield(task)
    if collect_diagnostics:
        metrics = replace(
            source.load_metrics,
            verbose_details=True,
            cache_entry_count=len(_OCR_LAYOUT_SOURCE_CACHE),
            cache_eviction_count=_OCR_LAYOUT_SOURCE_CACHE_EVICTIONS,
        )
    else:
        metrics = OcrLayoutSourceLoadMetrics()
    return replace(source, load_metrics=metrics)


async def _probe_layout_source_identity(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    collect_diagnostics: bool,
) -> _IdentityProbe:
    started_at = perf_counter() if collect_diagnostics else None
    async with session_factory() as session:
        row = await DocumentsRepository(session).get_ocr_layout_source_identity(
            document_id
        )
        if row is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
        alignment_rows = await DocumentAlignmentRepository(
            session
        ).list_alignment_page_identities(document_id=document_id)

    source: _SourceIdentity | None = None
    has_ocr_payloads = (
        row.artifact_document_id is not None
        and row.has_ocr_markdown
        and row.has_ocr_blocks
    )
    if not has_ocr_payloads:
        return _IdentityProbe(
            source=None,
            alignment_rows=alignment_rows,
            database_hydration_ms=_optional_duration_ms(started_at),
        )
    line_metadata = (
        row.has_pdf_line_index,
        row.pdf_line_index_version is not None,
        row.pdf_line_index_source_pdf_sha256 is not None,
    )
    if not any(line_metadata):
        raise DocumentPdfLineIndexUnavailableError(
            f"Document {document_id} OCR artifact predates the persisted PDF line "
            "index; retry OCR once to repair it."
        )
    if not all(line_metadata):
        raise DocumentPdfLineIndexInvariantError(
            f"Document {document_id} has partially populated PDF line index metadata."
        )
    if row.pdf_line_index_version != PDF_LINE_INDEX_VERSION:
        raise DocumentPdfLineIndexStaleError(
            f"Document {document_id} PDF line index version "
            f"{row.pdf_line_index_version} is not supported; expected "
            f"{PDF_LINE_INDEX_VERSION}."
        )
    if row.pdf_line_index_source_pdf_sha256 != row.source_pdf_sha256:
        raise DocumentPdfLineIndexStaleError(
            f"Document {document_id} PDF line index does not match the current "
            "source PDF digest."
        )
    hashes = (
        row.ocr_markdown_sha256,
        row.ocr_blocks_sha256,
        row.source_pdf_sha256,
    )
    if all(value is not None for value in hashes):
        markdown_sha256, blocks_sha256, pdf_sha256 = hashes
        assert markdown_sha256 is not None
        assert blocks_sha256 is not None
        assert pdf_sha256 is not None
        assert row.pdf_line_index_version is not None
        assert row.pdf_line_index_source_pdf_sha256 is not None
        source = _SourceIdentity(
            document_id=document_id,
            ocr_markdown_sha256=markdown_sha256,
            ocr_blocks_sha256=blocks_sha256,
            source_pdf_sha256=pdf_sha256,
            pdf_line_index_version=row.pdf_line_index_version,
            pdf_line_index_source_pdf_sha256=(row.pdf_line_index_source_pdf_sha256),
        )
    return _IdentityProbe(
        source=source,
        alignment_rows=alignment_rows,
        database_hydration_ms=_optional_duration_ms(started_at),
    )


async def _build_and_remember_layout_source(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    probe: _IdentityProbe,
    flight_key: _FlightKey,
    generation: int,
    collect_diagnostics: bool,
) -> PdfBackedOcrLayoutSource:
    build_started_at = perf_counter() if collect_diagnostics else None
    try:
        async with session_factory() as session:
            database_started_at = perf_counter() if collect_diagnostics else None
            ocr_source = await load_document_ocr_source(
                session,
                document_id=document_id,
            )
            database_hydration_ms = probe.database_hydration_ms + _optional_duration_ms(
                database_started_at
            )
            alignment_started_at = perf_counter() if collect_diagnostics else None
            alignment_index, fallback_reason = await _load_alignment_for_ocr_source(
                session,
                ocr_source=ocr_source,
            )
            alignment_hydration_ms = _optional_duration_ms(alignment_started_at)

        layout_started_at = perf_counter() if collect_diagnostics else None
        source = build_pdf_backed_ocr_layout_source(
            ocr_source,
            alignment_index=alignment_index,
            alignment_fallback_reason=fallback_reason,
        )
        layout_context_construction_ms = _optional_duration_ms(layout_started_at)
        metrics = OcrLayoutSourceLoadMetrics(
            verbose_details=collect_diagnostics,
            database_hydration_ms=database_hydration_ms,
            alignment_hydration_ms=alignment_hydration_ms,
            layout_context_construction_ms=layout_context_construction_ms,
            cache_build_duration_ms=_optional_duration_ms(build_started_at),
        )
        source = replace(source, load_metrics=metrics)
        cache_key = _cache_key_for_built_source(
            source,
            probe.source,
            alignment_rows=probe.alignment_rows,
        )
        if cache_key is not None and generation == _OCR_LAYOUT_SOURCE_CACHE_GENERATION:
            _remember_layout_source(cache_key, source)
        return source
    finally:
        current = _OCR_LAYOUT_SOURCE_INFLIGHT.get(flight_key)
        if current is asyncio.current_task():
            _OCR_LAYOUT_SOURCE_INFLIGHT.pop(flight_key, None)


def alignment_diagnostic_fields(
    source: PdfBackedOcrLayoutSource,
) -> dict[str, str | bool | int | None]:
    return {
        "alignment_mode": source.alignment_mode,
        "alignment_fallback_reason": source.alignment_fallback_reason,
        **source.load_metrics.to_fields(),
    }


def clear_ocr_layout_source_cache() -> None:
    """Clear completed snapshots for tests and process lifecycle management."""

    global _OCR_LAYOUT_SOURCE_CACHE_EVICTIONS
    global _OCR_LAYOUT_SOURCE_CACHE_GENERATION
    _OCR_LAYOUT_SOURCE_CACHE.clear()
    _OCR_LAYOUT_SOURCE_CACHE_EVICTIONS = 0
    _OCR_LAYOUT_SOURCE_CACHE_GENERATION += 1


def _find_cached_layout_source(
    probe: _IdentityProbe,
) -> PdfBackedOcrLayoutSource | None:
    if probe.source is None:
        return None
    for key in reversed(_OCR_LAYOUT_SOURCE_CACHE):
        if not _key_has_source(key, probe.source):
            continue
        source = _OCR_LAYOUT_SOURCE_CACHE[key]
        expected_pages = tuple(
            page.page_index for page in source.ocr_source.pdf_line_index.pages
        )
        persisted_identity = _persisted_alignment_identity(
            probe.source,
            probe.alignment_rows,
            expected_pages=expected_pages,
        )
        expected_alignment: AlignmentCacheIdentity = (
            persisted_identity
            if persisted_identity is not None
            else DynamicAlignmentCacheIdentity(
                observed_page_identities=probe.alignment_rows
            )
        )
        if key.alignment_identity != expected_alignment:
            continue
        _OCR_LAYOUT_SOURCE_CACHE.move_to_end(key)
        return source
    return None


def _cache_key_for_built_source(
    source: PdfBackedOcrLayoutSource,
    probed_source: _SourceIdentity | None,
    *,
    alignment_rows: tuple[AlignmentPageIdentityRow, ...],
) -> OcrLayoutSourceCacheKey | None:
    ocr_source = source.ocr_source
    hashes = (
        ocr_source.ocr_markdown_sha256,
        ocr_source.ocr_blocks_sha256,
        ocr_source.source_pdf_sha256,
    )
    if probed_source is None or any(value is None for value in hashes):
        return None
    if (
        probed_source.document_id != ocr_source.document_id
        or probed_source.ocr_markdown_sha256 != ocr_source.ocr_markdown_sha256
        or probed_source.ocr_blocks_sha256 != ocr_source.ocr_blocks_sha256
        or probed_source.source_pdf_sha256 != ocr_source.source_pdf_sha256
    ):
        return None
    if source.alignment_mode == "persisted":
        alignment_identity: AlignmentCacheIdentity = PersistedAlignmentCacheIdentity(
            alignment_version=ALIGNMENT_VERSION,
            source_ocr_markdown_sha256=probed_source.ocr_markdown_sha256,
            source_ocr_blocks_sha256=probed_source.ocr_blocks_sha256,
            source_pdf_sha256=probed_source.source_pdf_sha256,
            page_indices=tuple(
                page.page_index for page in ocr_source.pdf_line_index.pages
            ),
        )
    else:
        alignment_identity = DynamicAlignmentCacheIdentity(
            observed_page_identities=alignment_rows
        )
    return OcrLayoutSourceCacheKey(
        document_id=probed_source.document_id,
        ocr_markdown_sha256=probed_source.ocr_markdown_sha256,
        ocr_blocks_sha256=probed_source.ocr_blocks_sha256,
        source_pdf_sha256=probed_source.source_pdf_sha256,
        pdf_line_index_version=probed_source.pdf_line_index_version,
        pdf_line_index_source_pdf_sha256=(
            probed_source.pdf_line_index_source_pdf_sha256
        ),
        alignment_identity=alignment_identity,
    )


def _persisted_alignment_identity(
    source: _SourceIdentity,
    rows: tuple[AlignmentPageIdentityRow, ...],
    *,
    expected_pages: tuple[int, ...],
) -> PersistedAlignmentCacheIdentity | None:
    current_pages = tuple(
        row.page_index
        for row in rows
        if row.alignment_version == ALIGNMENT_VERSION
        and row.source_ocr_markdown_sha256 == source.ocr_markdown_sha256
        and row.source_ocr_blocks_sha256 == source.ocr_blocks_sha256
        and row.source_pdf_sha256 == source.source_pdf_sha256
    )
    if current_pages != expected_pages:
        return None
    return PersistedAlignmentCacheIdentity(
        alignment_version=ALIGNMENT_VERSION,
        source_ocr_markdown_sha256=source.ocr_markdown_sha256,
        source_ocr_blocks_sha256=source.ocr_blocks_sha256,
        source_pdf_sha256=source.source_pdf_sha256,
        page_indices=expected_pages,
    )


def _key_has_source(key: OcrLayoutSourceCacheKey, source: _SourceIdentity) -> bool:
    return (
        key.document_id == source.document_id
        and key.ocr_markdown_sha256 == source.ocr_markdown_sha256
        and key.ocr_blocks_sha256 == source.ocr_blocks_sha256
        and key.source_pdf_sha256 == source.source_pdf_sha256
        and key.pdf_line_index_version == source.pdf_line_index_version
        and key.pdf_line_index_source_pdf_sha256
        == source.pdf_line_index_source_pdf_sha256
    )


def _remember_layout_source(
    key: OcrLayoutSourceCacheKey,
    source: PdfBackedOcrLayoutSource,
) -> None:
    global _OCR_LAYOUT_SOURCE_CACHE_EVICTIONS
    _OCR_LAYOUT_SOURCE_CACHE[key] = source
    _OCR_LAYOUT_SOURCE_CACHE.move_to_end(key)
    while len(_OCR_LAYOUT_SOURCE_CACHE) > _OCR_LAYOUT_SOURCE_CACHE_MAX_ENTRIES:
        _OCR_LAYOUT_SOURCE_CACHE.popitem(last=False)
        _OCR_LAYOUT_SOURCE_CACHE_EVICTIONS += 1


def _consume_background_task_exception(
    task: asyncio.Task[PdfBackedOcrLayoutSource],
) -> None:
    if not task.cancelled():
        task.exception()


def _duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


def _optional_duration_ms(started_at: float | None) -> int:
    if started_at is None:
        return 0
    return _duration_ms(started_at)
