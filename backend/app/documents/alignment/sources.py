"""Build alignment source DTOs from already-loaded document artifacts.

Read sources carry persisted artifact hashes for cache currentness checks. Build
sources require OCR markdown, OCR page blocks, and source PDF bytes so shard
hashes describe the exact artifacts used to create the cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import inspect

from app.documents.repositories.artifacts import (
    require_pdf_line_index_artifact,
    require_ocr_markdown_artifact,
)
from app.documents.models import Document, DocumentArtifact
from doc_processing.layout.ocr_content import CanonicalOcrContent
from doc_processing.layout.pdf_line_index import PdfLineIndex
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
    compute_ocr_markdown_sha256,
)

_SOURCE_HASH_FIELDS = (
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
    "source_pdf_sha256",
)


class AlignmentSourceOcrNotReadyError(ValueError):
    """Required OCR alignment source artifact data is not available yet."""


class AlignmentSourceInvariantError(ValueError):
    """Alignment source construction received a broken loaded shape."""


@dataclass(frozen=True, slots=True)
class AlignmentReadSource:
    """Read boundary for serving shards against current OCR markdown and hashes."""

    document_id: UUID
    ocr_markdown: str
    source_hashes: AlignmentSourceHashes

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("AlignmentReadSource.document_id must be UUID.")
        if not isinstance(self.ocr_markdown, str) or not self.ocr_markdown.strip():
            raise AlignmentSourceOcrNotReadyError(
                "Alignment read source requires non-empty OCR markdown."
            )
        if not isinstance(self.source_hashes, AlignmentSourceHashes):
            raise TypeError(
                "AlignmentReadSource.source_hashes must be AlignmentSourceHashes."
            )
        if compute_ocr_markdown_sha256(self.ocr_markdown) != (
            self.source_hashes.ocr_markdown_sha256
        ):
            raise AlignmentSourceOcrNotReadyError(
                "Alignment read source OCR markdown does not match source hashes."
            )


@dataclass(frozen=True, slots=True)
class PageAlignmentSummaryReadSource:
    """Minimal source-hash context for serving page alignment summaries."""

    document_id: UUID
    source_hashes: AlignmentSourceHashes

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("PageAlignmentSummaryReadSource.document_id must be UUID.")
        if not isinstance(self.source_hashes, AlignmentSourceHashes):
            raise TypeError(
                "PageAlignmentSummaryReadSource.source_hashes must be "
                "AlignmentSourceHashes."
            )


@dataclass(frozen=True, slots=True)
class AlignmentPageBuildSource:
    """Ready artifact snapshot used to build page shards and source hashes."""

    document_id: UUID
    source: AlignmentSourceSnapshot
    pdf_line_index: PdfLineIndex

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("AlignmentPageBuildSource.document_id must be UUID.")
        if not isinstance(self.source, AlignmentSourceSnapshot):
            raise TypeError(
                "AlignmentPageBuildSource.source must be AlignmentSourceSnapshot."
            )
        if not isinstance(self.pdf_line_index, PdfLineIndex):
            raise TypeError(
                "AlignmentPageBuildSource.pdf_line_index must be PdfLineIndex."
            )


def alignment_read_source_from_document(
    document: Document,
) -> AlignmentReadSource:
    """Project a loaded document artifact into the shard-read source contract."""

    context = "alignment read source"
    artifact = _loaded_artifact(
        document,
        context=context,
    )
    _require_loaded_fields(
        artifact,
        ("ocr_markdown", *_SOURCE_HASH_FIELDS),
        context=context,
    )
    document_id = _document_id(document, context=context)
    try:
        require_ocr_markdown_artifact(artifact, document_id=document_id)
    except ValueError as exc:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires available OCR markdown"
        ) from exc
    ocr_markdown = artifact.ocr_markdown
    if ocr_markdown is None:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires available OCR markdown"
        )
    return AlignmentReadSource(
        document_id=document_id,
        ocr_markdown=ocr_markdown,
        source_hashes=_source_hashes_from_loaded_artifact(
            artifact,
            context=context,
        ),
    )


def alignment_page_build_source_from_document(
    document: Document,
) -> AlignmentPageBuildSource:
    """Require markdown, OCR blocks, and PDF bytes before shard production."""

    context = "alignment page build source"
    artifact = _loaded_artifact(
        document,
        context=context,
    )
    _require_loaded_fields(
        artifact,
        (
            "ocr_markdown",
            "ocr_blocks_json",
            "source_pdf",
            "source_pdf_sha256",
            "pdf_line_index_json",
            "pdf_line_index_version",
            "pdf_line_index_source_pdf_sha256",
        ),
        context=context,
    )
    document_id = _document_id(document, context=context)
    if not isinstance(artifact.source_pdf, bytes) or not artifact.source_pdf:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires source PDF bytes for document {document_id}"
        )

    assert isinstance(artifact.source_pdf, bytes)
    try:
        content = CanonicalOcrContent.from_persisted(
            markdown=artifact.ocr_markdown,
            blocks=artifact.ocr_blocks_json,
        )
        return AlignmentPageBuildSource(
            document_id=document_id,
            source=AlignmentSourceSnapshot(
                content=content,
                source_pdf=artifact.source_pdf,
                source_pdf_sha256=_required_source_hash(
                    artifact.source_pdf_sha256,
                    field_name="source_pdf_sha256",
                    context=context,
                ),
            ),
            pdf_line_index=require_pdf_line_index_artifact(
                artifact,
                document_id=document_id,
            ),
        )
    except TypeError as exc:
        raise AlignmentSourceInvariantError(str(exc)) from exc
    except ValueError as exc:
        raise AlignmentSourceOcrNotReadyError(str(exc)) from exc


def page_alignment_summary_read_source_from_document(
    document: Document,
) -> PageAlignmentSummaryReadSource:
    """Project only source hashes needed to check summary-row currentness."""

    context = "page alignment summary read source"
    artifact = _loaded_artifact(
        document,
        context=context,
    )
    _require_loaded_fields(
        artifact,
        _SOURCE_HASH_FIELDS,
        context=context,
    )
    return PageAlignmentSummaryReadSource(
        document_id=_document_id(document, context=context),
        source_hashes=_source_hashes_from_loaded_artifact(
            artifact,
            context=context,
        ),
    )


def _loaded_artifact(
    document: Document,
    *,
    context: str,
) -> DocumentArtifact:
    """Return the preloaded artifact without triggering lazy SQLAlchemy IO."""

    state = inspect(document)
    if "artifact" in state.unloaded or "artifact" in state.expired_attributes:
        raise AlignmentSourceInvariantError(
            f"{context} requires the artifact relationship to be loaded"
        )
    artifact = state.attrs.artifact.value
    if artifact is None:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires a loaded document artifact"
        )
    return artifact


def _require_loaded_fields(
    artifact: DocumentArtifact,
    fields: tuple[str, ...],
    *,
    context: str,
) -> None:
    """Fail fast when a repository query omitted required artifact columns."""

    state = inspect(artifact)
    unloaded = state.unloaded | state.expired_attributes
    missing = [field for field in fields if field in unloaded]
    if missing:
        joined = ", ".join(f"artifact.{field}" for field in missing)
        raise AlignmentSourceInvariantError(
            f"{context} requires loaded fields: {joined}"
        )


def _source_hashes_from_loaded_artifact(
    artifact: DocumentArtifact,
    *,
    context: str,
) -> AlignmentSourceHashes:
    """Validate persisted artifact digests before cache currentness comparisons."""

    try:
        return AlignmentSourceHashes(
            ocr_markdown_sha256=_required_source_hash(
                artifact.ocr_markdown_sha256,
                field_name="ocr_markdown_sha256",
                context=context,
            ),
            ocr_blocks_sha256=_required_source_hash(
                artifact.ocr_blocks_sha256,
                field_name="ocr_blocks_sha256",
                context=context,
            ),
            source_pdf_sha256=_required_source_hash(
                artifact.source_pdf_sha256,
                field_name="source_pdf_sha256",
                context=context,
            ),
        )
    except ValueError as exc:
        raise AlignmentSourceOcrNotReadyError(str(exc)) from exc


def _required_source_hash(
    value: str | None,
    *,
    field_name: str,
    context: str,
) -> str:
    if value is None:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires artifact.{field_name}"
        )
    return value


def _document_id(document: Document, *, context: str) -> UUID:
    if document.id is None:
        raise AlignmentSourceInvariantError(f"{context} requires a document id")
    return document.id
