"""Build alignment source DTOs from already-loaded document artifacts.

Read sources carry the document pipeline generation for cache currentness.
Build sources require normalized OCR markdown, coherently normalized OCR page
blocks, and the persisted PDF line index from that same generation. Persisted
OCR Markdown is the sole character-offset authority.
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
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot


class AlignmentSourceOcrNotReadyError(ValueError):
    """Required OCR alignment source artifact data is not available yet."""


class AlignmentSourceInvariantError(ValueError):
    """Alignment source construction received a broken loaded shape."""


@dataclass(frozen=True, slots=True)
class AlignmentReadSource:
    """Read boundary for serving shards against current generation OCR."""

    document_id: UUID
    pipeline_generation_id: UUID
    ocr_revision: int
    ocr_markdown: str
    pdf_line_index: PdfLineIndex

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("AlignmentReadSource.document_id must be UUID.")
        if not isinstance(self.pipeline_generation_id, UUID):
            raise TypeError("AlignmentReadSource.pipeline_generation_id must be UUID.")
        _require_ocr_revision(self.ocr_revision, context="AlignmentReadSource")
        if not isinstance(self.ocr_markdown, str) or not self.ocr_markdown.strip():
            raise AlignmentSourceOcrNotReadyError(
                "Alignment read source requires non-empty OCR markdown."
            )
        if not isinstance(self.pdf_line_index, PdfLineIndex):
            raise AlignmentSourceOcrNotReadyError(
                "Alignment read source requires the canonical PDF line index."
            )


@dataclass(frozen=True, slots=True)
class PageAlignmentSummaryReadSource:
    """Minimal generation context for serving page alignment summaries."""

    document_id: UUID
    pipeline_generation_id: UUID
    ocr_revision: int

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("PageAlignmentSummaryReadSource.document_id must be UUID.")
        if not isinstance(self.pipeline_generation_id, UUID):
            raise TypeError(
                "PageAlignmentSummaryReadSource.pipeline_generation_id must be UUID."
            )
        _require_ocr_revision(
            self.ocr_revision,
            context="PageAlignmentSummaryReadSource",
        )


@dataclass(frozen=True, slots=True)
class AlignmentPageBuildSource:
    """Ready artifact snapshot used to build page shards."""

    document_id: UUID
    source: AlignmentSourceSnapshot
    pdf_line_index: PdfLineIndex
    ocr_revision: int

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
        _require_ocr_revision(self.ocr_revision, context="AlignmentPageBuildSource")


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
        (
            "ocr_markdown",
            "ocr_revision",
            "pdf_line_index_json",
            "pdf_line_index_version",
        ),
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
        pipeline_generation_id=_pipeline_generation_id(document, context=context),
        ocr_revision=artifact.ocr_revision,
        ocr_markdown=ocr_markdown,
        pdf_line_index=require_pdf_line_index_artifact(
            artifact,
            document_id=document_id,
        ),
    )


def alignment_page_build_source_from_document(
    document: Document,
) -> AlignmentPageBuildSource:
    """Require markdown, OCR blocks, and PDF line geometry for shard production."""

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
            "pdf_line_index_json",
            "pdf_line_index_version",
            "ocr_revision",
        ),
        context=context,
    )
    document_id = _document_id(document, context=context)
    try:
        content = CanonicalOcrContent.from_persisted(
            markdown=artifact.ocr_markdown,
            blocks=artifact.ocr_blocks_json,
        )
        return AlignmentPageBuildSource(
            document_id=document_id,
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_pipeline_generation_id(
                    document, context=context
                ),
                content=content,
            ),
            pdf_line_index=require_pdf_line_index_artifact(
                artifact,
                document_id=document_id,
            ),
            ocr_revision=artifact.ocr_revision,
        )
    except TypeError as exc:
        raise AlignmentSourceInvariantError(str(exc)) from exc
    except ValueError as exc:
        raise AlignmentSourceOcrNotReadyError(str(exc)) from exc


def page_alignment_summary_read_source_from_document(
    document: Document,
) -> PageAlignmentSummaryReadSource:
    """Project the generation needed to check summary-row currentness."""

    context = "page alignment summary read source"
    artifact = _loaded_artifact(
        document,
        context=context,
    )
    _require_loaded_fields(artifact, ("ocr_revision",), context=context)
    return PageAlignmentSummaryReadSource(
        document_id=_document_id(document, context=context),
        pipeline_generation_id=_pipeline_generation_id(document, context=context),
        ocr_revision=artifact.ocr_revision,
    )


def _require_ocr_revision(value: object, *, context: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise TypeError(f"{context}.ocr_revision must be a non-negative integer.")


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


def _document_id(document: Document, *, context: str) -> UUID:
    if document.id is None:
        raise AlignmentSourceInvariantError(f"{context} requires a document id")
    return document.id


def _pipeline_generation_id(document: Document, *, context: str) -> UUID:
    generation_id = document.pipeline_generation_id
    if not isinstance(generation_id, UUID):
        raise AlignmentSourceInvariantError(
            f"{context} requires a document pipeline generation"
        )
    return generation_id
