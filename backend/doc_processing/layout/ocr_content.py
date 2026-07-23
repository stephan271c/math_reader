"""Owned provider-neutral canonical OCR content."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import cast

from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    OcrBlocksView,
    iter_ocr_page_blocks,
    parse_external_ocr_blocks_payload,
)


_CONSTRUCTION_TOKEN = object()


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
        _construction_token: object,
        markdown: str,
        blocks: OcrBlocksPayload,
    ) -> None:
        """Assemble already-owned canonical blocks behind the trust factories."""

        if _construction_token is not _CONSTRUCTION_TOKEN:
            raise TypeError(
                "CanonicalOcrContent must be built through from_admitted(), "
                "from_owned_admitted(), or from_external()."
            )

        if not isinstance(markdown, str) or not markdown.strip():
            raise ValueError("OCR markdown output was empty.")
        if not blocks:
            raise ValueError("OCR blocks output must contain at least one page.")
        if not any(iter_ocr_page_blocks(blocks)):
            raise ValueError(
                "OCR blocks output must contain at least one retained text block."
            )

        object.__setattr__(self, "markdown", markdown)
        object.__setattr__(self, "_blocks", blocks)
        object.__setattr__(self, "page_count", len(blocks))
        object.__setattr__(
            self,
            "block_count",
            sum(len(page) for page in blocks),
        )

    @classmethod
    def from_owned_admitted(
        cls,
        *,
        markdown: str,
        blocks: OcrBlocksPayload,
    ) -> CanonicalOcrContent:
        """Take sole ownership of a freshly admitted canonical block graph."""

        return cls(
            _construction_token=_CONSTRUCTION_TOKEN,
            markdown=markdown,
            blocks=blocks,
        )

    @classmethod
    def from_admitted(
        cls,
        *,
        markdown: str,
        blocks: OcrBlocksPayload,
    ) -> CanonicalOcrContent:
        """Own canonical blocks already admitted by a typed provider adapter."""

        return cls.from_owned_admitted(markdown=markdown, blocks=deepcopy(blocks))

    @classmethod
    def from_external(
        cls,
        *,
        markdown: object,
        blocks: object,
    ) -> CanonicalOcrContent:
        """Validate external/file-erased values into owned canonical content."""

        if not isinstance(markdown, str):
            raise ValueError("OCR markdown output was empty.")
        return cls.from_owned_admitted(
            markdown=markdown,
            blocks=parse_external_ocr_blocks_payload(blocks),
        )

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
        return cls.from_owned_admitted(
            markdown=markdown,
            blocks=cast(OcrBlocksPayload, blocks),
        )

    def copy_blocks(self) -> OcrBlocksPayload:
        """Return a mutable JSON-safe copy for an explicit consumer boundary."""

        return deepcopy(self._blocks)

    def borrow_blocks(self) -> OcrBlocksView:
        """Borrow blocks for trusted process-local reads; do not mutate them."""

        return self._blocks
