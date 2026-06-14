from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import inspect

from app.documents.models import Document, DocumentArtifact

_SOURCE_HASH_FIELDS = (
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
    "source_pdf_sha256",
)


@dataclass(frozen=True, slots=True)
class SelectionAlignmentReadSource:
    document_id: UUID
    ocr_markdown: str
    source_hashes: dict[str, str | None]


@dataclass(frozen=True, slots=True)
class PageAlignmentSummaryReadSource:
    document_id: UUID
    source_hashes: dict[str, str | None]


def selection_alignment_read_source_from_document(
    document: Document,
) -> SelectionAlignmentReadSource:
    artifact = _loaded_artifact(
        document,
        context="selection alignment read source",
    )
    _require_loaded_fields(
        artifact,
        ("ocr_markdown", *_SOURCE_HASH_FIELDS),
        context="selection alignment read source",
    )
    if not isinstance(artifact.ocr_markdown, str):
        raise ValueError("selection alignment read source requires loaded OCR markdown")
    return SelectionAlignmentReadSource(
        document_id=_document_id(document, context="selection alignment read source"),
        ocr_markdown=artifact.ocr_markdown,
        source_hashes=_source_hashes_from_loaded_artifact(artifact),
    )


def page_alignment_summary_read_source_from_document(
    document: Document,
) -> PageAlignmentSummaryReadSource:
    artifact = _loaded_artifact(
        document,
        context="page alignment summary read source",
    )
    _require_loaded_fields(
        artifact,
        _SOURCE_HASH_FIELDS,
        context="page alignment summary read source",
    )
    return PageAlignmentSummaryReadSource(
        document_id=_document_id(
            document, context="page alignment summary read source"
        ),
        source_hashes=_source_hashes_from_loaded_artifact(artifact),
    )


def _loaded_artifact(
    document: Document,
    *,
    context: str,
) -> DocumentArtifact:
    state = inspect(document)
    if "artifact" in state.unloaded or "artifact" in state.expired_attributes:
        raise ValueError(f"{context} requires the artifact relationship to be loaded")
    artifact = state.attrs.artifact.value
    if artifact is None:
        raise ValueError(f"{context} requires a loaded document artifact")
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
        raise ValueError(f"{context} requires loaded fields: {joined}")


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
        raise ValueError(f"{context} requires a document id")
    return UUID(str(document.id))
