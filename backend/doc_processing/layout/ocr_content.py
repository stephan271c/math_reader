"""Owned provider-neutral canonical OCR content."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import cast

from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    OcrBlocksView,
    iter_ocr_page_blocks,
)


@dataclass(frozen=True, slots=True, init=False)
class CanonicalOcrContent:
    """Validated Markdown and page blocks with isolated mutation ownership."""

    markdown: str
    _blocks: OcrBlocksPayload = field(repr=False)
    page_count: int
    block_count: int

    def __init__(
        self,
        *,
        markdown: str,
        blocks: OcrBlocksPayload,
        _take_ownership: bool = False,
    ) -> None:
        """Copy already-canonical blocks to isolate them from caller mutation."""

        owned_blocks = blocks if _take_ownership else deepcopy(blocks)

        if not isinstance(markdown, str) or not markdown.strip():
            raise ValueError("OCR markdown output was empty.")
        if not owned_blocks:
            raise ValueError("OCR blocks output must contain at least one page.")
        if not any(iter_ocr_page_blocks(owned_blocks)):
            raise ValueError(
                "OCR blocks output must contain at least one retained text block."
            )

        object.__setattr__(self, "markdown", markdown)
        object.__setattr__(self, "_blocks", owned_blocks)
        object.__setattr__(self, "page_count", len(owned_blocks))
        object.__setattr__(
            self,
            "block_count",
            sum(len(page) for page in owned_blocks),
        )

    @classmethod
    def from_owned(
        cls,
        *,
        markdown: str,
        blocks: OcrBlocksPayload,
    ) -> CanonicalOcrContent:
        """Take ownership of a freshly built canonical block graph without copying."""

        return cls(markdown=markdown, blocks=blocks, _take_ownership=True)

    @classmethod
    def from_persisted(
        cls,
        *,
        markdown: object,
        blocks: object,
    ) -> CanonicalOcrContent:
        """Mechanically hydrate canonical application-written SQL values."""

        if not isinstance(markdown, str):
            raise ValueError("Stored OCR markdown has an invalid canonical shape.")
        if not isinstance(blocks, list):
            raise ValueError("Stored OCR blocks have an invalid canonical shape.")
        return cls(
            markdown=markdown,
            blocks=cast(OcrBlocksPayload, blocks),
            _take_ownership=True,
        )

    def copy_blocks(self) -> OcrBlocksPayload:
        """Return a mutable JSON-safe copy for an explicit consumer boundary."""

        return deepcopy(self._blocks)

    def borrow_blocks(self) -> OcrBlocksView:
        """Borrow blocks for trusted process-local reads; do not mutate them."""

        return self._blocks
