from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from doc_processing.layout.bbox_index import OcrBlocksPayload


@dataclass(frozen=True, slots=True)
class AlignmentSourceHashes:
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    def as_alignment_json(self) -> dict[str, str | None]:
        return {
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
        }

    def as_artifact_update(self) -> dict[str, str | None]:
        return {
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
        }

    def require_ocr_currentness(self, *, context: str) -> None:
        if self.ocr_markdown_sha256 is None or self.ocr_blocks_sha256 is None:
            raise ValueError(f"{context} requires OCR source hashes")


@dataclass(frozen=True, slots=True, init=False)
class AlignmentSourceSnapshot:
    markdown_text: str
    _ocr_blocks: OcrBlocksPayload = field(repr=False)
    source_pdf: bytes | None
    source_hashes: AlignmentSourceHashes = field(init=False)

    def __init__(
        self,
        *,
        markdown_text: str,
        ocr_blocks: OcrBlocksPayload,
        source_pdf: bytes | None,
    ) -> None:
        owned_ocr_blocks = deepcopy(ocr_blocks)
        object.__setattr__(self, "markdown_text", markdown_text)
        object.__setattr__(self, "_ocr_blocks", owned_ocr_blocks)
        object.__setattr__(self, "source_pdf", source_pdf)
        object.__setattr__(
            self,
            "source_hashes",
            build_alignment_source_hashes(
                markdown_text=self.markdown_text,
                ocr_blocks=owned_ocr_blocks,
                source_pdf=self.source_pdf,
            ),
        )

    @property
    def ocr_blocks(self) -> OcrBlocksPayload:
        return deepcopy(self._ocr_blocks)


def _sha256(data: bytes | str | None) -> str | None:
    if data is None:
        return None
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def build_alignment_source_hashes(
    *,
    markdown_text: str | None,
    ocr_blocks: OcrBlocksPayload | None,
    source_pdf: bytes | None,
) -> AlignmentSourceHashes:
    return AlignmentSourceHashes(
        ocr_markdown_sha256=_sha256(markdown_text),
        ocr_blocks_sha256=_canonical_json_sha256(ocr_blocks),
        source_pdf_sha256=_sha256(source_pdf),
    )
