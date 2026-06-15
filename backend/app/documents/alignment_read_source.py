from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import inspect

from app.documents.artifact_repository import (
    require_ocr_markdown_artifact,
)
from app.documents.models import Document, DocumentArtifact
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
)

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
    source_hashes: AlignmentSourceHashes

    def __post_init__(self) -> None:
        if not isinstance(self.source_hashes, AlignmentSourceHashes):
            raise TypeError(
                "SelectionAlignmentReadSource.source_hashes must be "
                "AlignmentSourceHashes."
            )


@dataclass(frozen=True, slots=True)
class PageAlignmentSummaryReadSource:
    document_id: UUID
    source_hashes: AlignmentSourceHashes

    def __post_init__(self) -> None:
        if not isinstance(self.source_hashes, AlignmentSourceHashes):
            raise TypeError(
                "PageAlignmentSummaryReadSource.source_hashes must be "
                "AlignmentSourceHashes."
            )


@dataclass(frozen=True, slots=True)
class AlignmentRebuildSource:
    document_id: UUID
    source: AlignmentSourceSnapshot

    def __post_init__(self) -> None:
        if not isinstance(self.source, AlignmentSourceSnapshot):
            raise TypeError(
                "AlignmentRebuildSource.source must be AlignmentSourceSnapshot."
            )

    @property
    def markdown_text(self) -> str:
        return self.source.markdown_text

    @property
    def ocr_blocks(self) -> OcrBlocksPayload:
        return self.source.ocr_blocks

    @property
    def source_pdf(self) -> bytes | None:
        return self.source.source_pdf

    @property
    def source_hashes(self) -> AlignmentSourceHashes:
        return self.source.source_hashes


def selection_alignment_read_source_from_document(
    document: Document,
) -> SelectionAlignmentReadSource:
    context = "selection alignment read source"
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
        raise AlignmentReadSourceOcrNotReadyError(
            f"{context} requires available OCR markdown"
        ) from exc
    return SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown=artifact.ocr_markdown,
        source_hashes=_source_hashes_from_loaded_artifact(
            artifact,
            context=context,
        ),
    )


def page_alignment_summary_read_source_from_document(
    document: Document,
) -> PageAlignmentSummaryReadSource:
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
    state = inspect(document)
    if "artifact" in state.unloaded or "artifact" in state.expired_attributes:
        raise AlignmentReadSourceInvariantError(
            f"{context} requires the artifact relationship to be loaded"
        )
    artifact = state.attrs.artifact.value
    if artifact is None:
        raise AlignmentReadSourceOcrNotReadyError(
            f"{context} requires a loaded document artifact"
        )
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
    *,
    context: str,
) -> AlignmentSourceHashes:
    source_hashes = AlignmentSourceHashes(
        ocr_markdown_sha256=artifact.ocr_markdown_sha256,
        ocr_blocks_sha256=artifact.ocr_blocks_sha256,
        source_pdf_sha256=artifact.source_pdf_sha256,
    )
    try:
        source_hashes.require_ocr_currentness(context=context)
    except ValueError as exc:
        raise AlignmentReadSourceOcrNotReadyError(str(exc)) from exc
    return source_hashes


def _document_id(document: Document, *, context: str) -> UUID:
    if document.id is None:
        raise AlignmentReadSourceInvariantError(f"{context} requires a document id")
    return UUID(str(document.id))
