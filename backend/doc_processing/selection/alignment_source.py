"""Immutable inputs and durable ownership for selection alignment builds."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent


@dataclass(frozen=True, slots=True)
class AlignmentSourceSnapshot:
    """Canonical OCR/PDF material owned by one document pipeline generation."""

    content: CanonicalOcrContent
    source_pdf: bytes
    pipeline_generation_id: UUID

    def __post_init__(self) -> None:
        if not isinstance(self.pipeline_generation_id, UUID):
            raise TypeError(
                "AlignmentSourceSnapshot.pipeline_generation_id must be UUID."
            )
        if not isinstance(self.content, CanonicalOcrContent):
            raise TypeError(
                "AlignmentSourceSnapshot.content must be CanonicalOcrContent."
            )
        if not isinstance(self.source_pdf, bytes):
            raise TypeError(
                "AlignmentSourceSnapshot.source_pdf must be non-empty bytes."
            )
        if not self.source_pdf:
            raise ValueError(
                "AlignmentSourceSnapshot.source_pdf must be non-empty bytes."
            )
