"""Provider-neutral contracts for canonical OCR results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.ocr_normalization import (
    normalize_canonical_ocr_content,
)


class OcrProviderUnavailableError(RuntimeError):
    """The selected OCR provider cannot execute in the current process boot."""


@dataclass(frozen=True, slots=True)
class OcrRawResult:
    """Unmodified provider response, saved before interpretation or normalization."""

    markdown: str | None
    blocks: object


@dataclass(frozen=True, slots=True)
class OcrParseResult:
    """OCR artifact data admitted through one provider-output canonical pass."""

    content: CanonicalOcrContent

    def __post_init__(self) -> None:
        if not isinstance(self.content, CanonicalOcrContent):
            raise TypeError("OcrParseResult.content must be CanonicalOcrContent.")
        object.__setattr__(
            self,
            "content",
            normalize_canonical_ocr_content(self.content),
        )


class OcrProvider(Protocol):
    """Small execution boundary used by the document OCR orchestrator."""

    name: str

    async def ensure_ready(self, *, verify_generation: bool = True) -> None: ...

    async def parse_pdf(self, source_pdf: bytes) -> OcrRawResult: ...

    def normalize(self, result: OcrRawResult) -> OcrParseResult: ...
