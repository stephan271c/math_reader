from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import inspect

from app.documents.artifact_repository import (
    require_ocr_markdown_artifact,
    require_ocr_source_artifact,
)
from app.documents.models import Document, DocumentArtifact
from doc_processing.layout.bbox_index import OcrBlocksPayload

_SOURCE_HASH_FIELDS = (
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
    "source_pdf_sha256",
)


class AlignmentReadSourceOcrNotReadyError(ValueError):
    """Required OCR read-source artifact data is not available yet."""


class AlignmentReadSourceInvariantError(ValueError):
    """Alignment read-source construction received a broken loaded shape."""


@dataclass(frozen=True, slots=True)
class SelectionAlignmentReadSource:
    document_id: UUID
    ocr_markdown: str
    source_hashes: dict[str, str | None]


@dataclass(frozen=True, slots=True)
class PageAlignmentSummaryReadSource:
    document_id: UUID
    source_hashes: dict[str, str | None]


@dataclass(frozen=True, slots=True)
class AlignmentRebuildSource:
    document_id: UUID
    markdown_text: str
    ocr_blocks: OcrBlocksPayload
    source_pdf: bytes | None


def selection_alignment_read_source_from_document(
    document: Document,
) -> SelectionAlignmentReadSource:
    context = "selection alignment read source"
    artifact = _loaded_artifact(
        document,
        context=context,
        missing_error=AlignmentReadSourceOcrNotReadyError,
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
        raise AlignmentReadSourceOcrNotReadyError(
            f"{context} requires available OCR markdown"
        ) from exc
    return SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown=artifact.ocr_markdown,
        source_hashes=_source_hashes_from_loaded_artifact(artifact),
    )


def page_alignment_summary_read_source_from_document(
    document: Document,
) -> PageAlignmentSummaryReadSource:
    context = "page alignment summary read source"
    artifact = _loaded_artifact(
        document,
        context=context,
        missing_error=AlignmentReadSourceInvariantError,
    )
    _require_loaded_fields(
        artifact,
        _SOURCE_HASH_FIELDS,
        context=context,
    )
    return PageAlignmentSummaryReadSource(
        document_id=_document_id(document, context=context),
        source_hashes=_source_hashes_from_loaded_artifact(artifact),
    )


def alignment_rebuild_source_from_document(
    document: Document,
) -> AlignmentRebuildSource | None:
    context = "alignment rebuild source"
    try:
        artifact = _loaded_artifact(
            document,
            context=context,
            missing_error=AlignmentReadSourceOcrNotReadyError,
        )
    except AlignmentReadSourceOcrNotReadyError:
        return None
    _require_loaded_fields(
        artifact,
        ("ocr_markdown", "ocr_blocks_json", "source_pdf"),
        context=context,
    )
    document_id = _document_id(document, context=context)
    try:
        require_ocr_source_artifact(artifact, document_id=document_id)
    except ValueError:
        return None
    assert isinstance(artifact.ocr_markdown, str)
    assert artifact.ocr_blocks_json is not None
    return AlignmentRebuildSource(
        document_id=document_id,
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )


def _loaded_artifact(
    document: Document,
    *,
    context: str,
    missing_error: type[ValueError],
) -> DocumentArtifact:
    state = inspect(document)
    if "artifact" in state.unloaded or "artifact" in state.expired_attributes:
        raise AlignmentReadSourceInvariantError(
            f"{context} requires the artifact relationship to be loaded"
        )
    artifact = state.attrs.artifact.value
    if artifact is None:
        raise missing_error(f"{context} requires a loaded document artifact")
    return artifact


def _require_loaded_fields(
    artifact: DocumentArtifact,
    fields: tuple[str, ...],
    *,
    context: str,
) -> None:
    state = inspect(artifact)
    unloaded = state.unloaded | state.expired_attributes
    missing = [field for field in fields if field in unloaded]
    if missing:
        joined = ", ".join(f"artifact.{field}" for field in missing)
        raise AlignmentReadSourceInvariantError(
            f"{context} requires loaded fields: {joined}"
        )


def _source_hashes_from_loaded_artifact(
    artifact: DocumentArtifact,
) -> dict[str, str | None]:
    return {
        "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
        "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
        "source_pdf_sha256": artifact.source_pdf_sha256,
    }


def _document_id(document: Document, *, context: str) -> UUID:
    if document.id is None:
        raise AlignmentReadSourceInvariantError(f"{context} requires a document id")
    return UUID(str(document.id))
