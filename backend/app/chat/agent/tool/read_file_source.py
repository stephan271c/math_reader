"""Response-scoped source selection for project-document text reads."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex


@dataclass(frozen=True, slots=True)
class ReadFileSource:
    """One pinned line space and its exact OCR provenance for an assistant run."""

    kind: Literal["ocr_markdown", "raw_pdf_text"]
    title: str
    lines: tuple[str, ...]
    markdown: str | None = None
    pdf_line_index: PdfLineIndex | None = None
    ocr_revision: int | None = None

    def __post_init__(self) -> None:
        if self.kind == "ocr_markdown" and (
            not isinstance(self.ocr_revision, int)
            or isinstance(self.ocr_revision, bool)
            or self.ocr_revision < 0
        ):
            raise ValueError("Pinned OCR Markdown requires its non-negative revision.")
        if self.kind == "raw_pdf_text" and self.ocr_revision is not None:
            raise ValueError("Raw PDF text cannot carry OCR revision provenance.")


@dataclass(slots=True)
class ReadFileSourceRegistry:
    """Pin successful document source resolutions for one graph invocation."""

    _sources: dict[UUID, ReadFileSource] = field(default_factory=dict)
    _locks: dict[UUID, asyncio.Lock] = field(default_factory=dict)

    def get(self, document_id: UUID) -> ReadFileSource | None:
        return self._sources.get(document_id)

    def pin(self, document_id: UUID, source: ReadFileSource) -> ReadFileSource:
        return self._sources.setdefault(document_id, source)

    def lock_for(self, document_id: UUID) -> asyncio.Lock:
        lock = self._locks.get(document_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[document_id] = lock
        return lock


__all__ = ["ReadFileSource", "ReadFileSourceRegistry"]
