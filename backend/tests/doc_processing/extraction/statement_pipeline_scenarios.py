from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pymupdf

from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksPayload,
    OcrPageBlocks,
    OcrTextBlock,
)
from doc_processing.extraction.chunks import build_markdown_chunks
from doc_processing.extraction.contracts import ExtractionPart, ExtractionStageResult
from doc_processing.extraction.normalization import as_normalized_extraction_payload
from doc_processing.extraction.parts import ExtractionPartPayloadError
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndex,
    build_pdf_line_index,
)
from doc_processing.reconciliation.contracts import (
    RECONCILIATION_POLICY_VERSION,
)
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementLinkCounts,
)


def _statement_payload(
    *,
    statement: str,
    proof: str | None = None,
    statement_type: str = "Theorem",
) -> dict:
    return {
        "type": statement_type,
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": statement,
        "proof": proof,
        "references": [],
        "equations": [],
    }


def _normalized_payload(*, source_file: str, response: list[object]) -> dict:
    return {
        "source_file": source_file,
        "model": "fixture-model",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": response,
    }


def build_test_extraction_stage_result(
    markdown_text: str,
    extraction_payloads: list[dict[str, Any]],
    *,
    chunk_limit: int = 30_000,
) -> ExtractionStageResult:
    """Build a strict typed post-extraction input from literal test payloads."""

    chunks = build_markdown_chunks(markdown_text, limit=chunk_limit)
    if len(extraction_payloads) != len(chunks):
        raise ValueError(
            "Test extraction payload count must match markdown chunk count."
        )

    parts: list[ExtractionPart] = []
    for chunk, raw_payload in zip(chunks, extraction_payloads, strict=True):
        part_name = f"{chunk.chunk_id}.json"
        response = raw_payload.get("response")
        if not isinstance(response, list):
            raise ExtractionPartPayloadError(
                f"Extraction part {part_name} payload['response'] must be a list; "
                f"got {type(response).__name__}"
            )
        for local_index, item in enumerate(response):
            if not isinstance(item, Mapping):
                raise ExtractionPartPayloadError(
                    f"Extraction part {part_name} response[{local_index}] "
                    f"must be an object; got {type(item).__name__}"
                )
        try:
            payload = as_normalized_extraction_payload(raw_payload)
        except ValueError as exc:
            raise ExtractionPartPayloadError(
                f"Extraction part {part_name} violates normalized extraction "
                f"contract: {exc}"
            ) from exc
        parts.append(
            ExtractionPart(
                part_name=part_name,
                source_chunk_id=chunk.chunk_id,
                source_text=chunk.source_text,
                source_start=chunk.start,
                source_end=chunk.end,
                payload=payload,
                source_metadata=dict(chunk.metadata),
            )
        )

    return ExtractionStageResult(
        summary={
            "provider": "test-fixture",
            "model": "fixture-model",
            "prompt_file": "test-owned-fixture",
            "processed": len(parts),
            "skipped": 0,
            "errors": 0,
        },
        parts=tuple(parts),
    )


def _empty_reconciliation_summary() -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        link_counts=StatementLinkCounts(),
        proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
    )


def _build_pdf(lines: list[str]) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _pdf_backed_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
) -> PdfBackedDocumentLayoutContext:
    return build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        pdf_line_index=build_pdf_line_index(_build_pdf([markdown_text])),
    )


def _build_pdf_pages(
    pages: list[list[str]],
    *,
    page_height: float = 400.0,
    y_starts: list[float] | None = None,
) -> bytes:
    document = pymupdf.open()
    for page_index, lines in enumerate(pages):
        page = document.new_page(width=360, height=page_height)
        y = y_starts[page_index] if y_starts is not None else 72.0
        for line in lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _ocr_block(
    index: int,
    content: str,
    *,
    bbox_2d: list[int] | None = None,
) -> OcrTextBlock:
    bbox = (
        list(bbox_2d)
        if bbox_2d
        else [
            10,
            20 * index,
            200,
            20 * index + 12,
        ]
    )
    x0, y0, x1, y1 = bbox
    return {
        "index": index,
        "label": "text",
        "native_label": "plain_text",
        "bbox_2d": bbox,
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "content": content,
    }


def _ocr_1000_bbox_from_pdf_bbox(
    line_index: PdfLineIndex,
    bbox: list[float] | PdfRect,
    *,
    page_index: int,
) -> list[int]:
    page = next(page for page in line_index.pages if page.page_index == page_index)
    values = bbox.to_list() if isinstance(bbox, PdfRect) else bbox
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _ocr_blocks_from_lines(
    *,
    page_lines: list[list[str]],
    source_pdf: bytes,
) -> OcrBlocksPayload:
    line_index = build_pdf_line_index(source_pdf)

    pages: OcrBlocksPayload = []
    for page_index, lines in enumerate(page_lines):
        page_line_ids = line_index.page_to_lines[page_index]
        page_blocks: OcrPageBlocks = []
        for local_index, (line_text, line_id) in enumerate(
            zip(lines, page_line_ids, strict=True),
            start=1,
        ):
            page_blocks.append(
                _ocr_block(
                    local_index,
                    line_text,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        line_index.lines[line_id].bbox_2d,
                        page_index=page_index,
                    ),
                )
            )
        pages.append(page_blocks)
    return pages


__all__ = (
    "_build_pdf",
    "_build_pdf_pages",
    "_empty_reconciliation_summary",
    "_normalized_payload",
    "_ocr_1000_bbox_from_pdf_bbox",
    "_ocr_block",
    "_ocr_blocks_from_lines",
    "_pdf_backed_layout_context",
    "_statement_payload",
    "build_test_extraction_stage_result",
)
