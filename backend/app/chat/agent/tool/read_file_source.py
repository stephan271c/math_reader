"""Per-call source representation for project-document text reads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex


@dataclass(frozen=True, slots=True)
class ReadFileSource:
    """One loaded line space and its exact OCR provenance for a completed read."""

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
            raise ValueError("OCR Markdown requires its non-negative revision.")
        if self.kind == "raw_pdf_text" and self.ocr_revision is not None:
            raise ValueError("Raw PDF text cannot carry OCR revision provenance.")


__all__ = ["ReadFileSource"]
