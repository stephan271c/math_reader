from __future__ import annotations

import hashlib
import json
from typing import Any

from doc_processing.layout.bbox_index import OcrBlocksPayload

SourceHashes = dict[str, str | None]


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
) -> SourceHashes:
    return {
        "ocr_markdown_sha256": _sha256(markdown_text),
        "ocr_blocks_sha256": _canonical_json_sha256(ocr_blocks),
        "source_pdf_sha256": _sha256(source_pdf),
    }
