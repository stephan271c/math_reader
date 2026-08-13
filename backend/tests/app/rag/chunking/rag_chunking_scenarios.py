import math
from uuid import UUID

import pymupdf

from app.documents.regions import AppLineRegion, AppPdfRegion
from app.statement_index.location_evidence import StatementLocationEvidence
from app.statement_index.schemas import (
    RAGStatementSourceRecord,
    StatementIndexRecord,
    statement_page_coverage,
    statement_source_span,
)
from doc_processing.layout.artifacts.ocr_blocks import OcrTextBlock
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndex,
    build_pdf_line_index,
)
from doc_processing.selection.shards import SelectionAlignmentIndex


def build_pdf(pages: list[list[str]]) -> tuple[bytes, PdfLineIndex]:
    document = pymupdf.open()
    for page_lines in pages:
        page = document.new_page(width=900, height=400)
        y = 72.0
        for line in page_lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes, build_pdf_line_index(pdf_bytes)


def build_layout_context(
    markdown: str,
    *,
    ocr_blocks: list | None = None,
    source_pdf: bytes | None = None,
    alignment_index: SelectionAlignmentIndex | None = None,
):
    if source_pdf is None:
        source_pdf, _line_index = build_pdf([[], []])
    return build_document_layout_context(
        document_id="doc-1",
        markdown_text=markdown,
        ocr_blocks=ocr_blocks,
        pdf_line_index=build_pdf_line_index(source_pdf),
        alignment_index=alignment_index,
    )


def ocr_1000_bbox_from_pdf_bbox(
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


def make_ocr_block(*, index: int, content: str, bbox_2d: list[int]) -> OcrTextBlock:
    bbox = list(bbox_2d)
    return {
        "index": index,
        "label": "text",
        "native_label": "paragraph",
        "bbox_2d": bbox,
        "polygon": [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        "content": content,
    }


def make_statement_record(
    *,
    statement_index: int,
    statement_text: str,
    statement_type: str = "Statement",
    author_label: str | None = None,
    system_number: str | None = None,
    proof_text: str | None = None,
    labels: list[dict[str, str]] | None = None,
    markdown_start_offset: int | None = None,
    markdown_end_offset: int | None = None,
    markdown_start_line: int | None = None,
    markdown_end_line: int | None = None,
    page_start_index: int | None = None,
    page_end_index: int | None = None,
    page_indices: list[int] | None = None,
    pdf_regions: list[AppPdfRegion] | None = None,
    line_regions: list[AppLineRegion] | None = None,
    proof_markdown_start_offset: int | None = None,
    proof_markdown_end_offset: int | None = None,
    proof_markdown_start_line: int | None = None,
    proof_markdown_end_line: int | None = None,
    proof_page_start_index: int | None = None,
    proof_page_end_index: int | None = None,
    proof_page_indices: list[int] | None = None,
    proof_pdf_regions: list[AppPdfRegion] | None = None,
    proof_line_regions: list[AppLineRegion] | None = None,
    equations: list[str] | None = None,
    references: list[int] | None = None,
    used_by: list[int] | None = None,
    statement_location: StatementLocationEvidence | None = None,
    proof_location: StatementLocationEvidence | None = None,
) -> StatementIndexRecord:
    if (
        markdown_start_offset is not None
        and markdown_end_offset is not None
        and markdown_start_line is None
        and markdown_end_line is None
    ):
        markdown_start_line = 1
        markdown_end_line = 1
    if (
        proof_markdown_start_offset is not None
        and proof_markdown_end_offset is not None
        and proof_markdown_start_line is None
        and proof_markdown_end_line is None
    ):
        proof_markdown_start_line = 1
        proof_markdown_end_line = 1
    return StatementIndexRecord(
        id=UUID("00000000-0000-0000-0000-000000000002"),
        document_id=UUID("00000000-0000-0000-0000-000000000001"),
        statement_index=statement_index,
        statement_type=statement_type,
        author_label=author_label,
        system_number=system_number or str(statement_index),
        statement_text=statement_text,
        proof_text=proof_text,
        labels=list(labels or []),
        source_span=statement_source_span(
            start_offset=markdown_start_offset,
            end_offset=markdown_end_offset,
            start_line=markdown_start_line,
            end_line=markdown_end_line,
        ),
        page_coverage=statement_page_coverage(
            start_index=page_start_index,
            end_index=page_end_index,
            page_indices=list(page_indices or []),
        ),
        pdf_regions=list(pdf_regions or []),
        line_regions=list(line_regions or []),
        proof_source_span=statement_source_span(
            start_offset=proof_markdown_start_offset,
            end_offset=proof_markdown_end_offset,
            start_line=proof_markdown_start_line,
            end_line=proof_markdown_end_line,
        ),
        proof_page_coverage=statement_page_coverage(
            start_index=proof_page_start_index,
            end_index=proof_page_end_index,
            page_indices=list(proof_page_indices or []),
        ),
        proof_pdf_regions=list(proof_pdf_regions or []),
        proof_line_regions=list(proof_line_regions or []),
        equations=list(equations or []),
        references=list(references or []),
        used_by=list(used_by or []),
        statement_location=statement_location,
        proof_location=proof_location,
    )


def make_rag_statement_source_record(
    *,
    statement_index: int,
    statement_text: str,
    statement_text_origin: str = "llm",
    markdown_start_offset: int | None = None,
    markdown_end_offset: int | None = None,
    proof_markdown_start_offset: int | None = None,
    proof_markdown_end_offset: int | None = None,
    statement_location: StatementLocationEvidence | None = None,
    proof_location: StatementLocationEvidence | None = None,
    pdf_regions: list[AppPdfRegion] | None = None,
    line_regions: list[AppLineRegion] | None = None,
    proof_pdf_regions: list[AppPdfRegion] | None = None,
    proof_line_regions: list[AppLineRegion] | None = None,
) -> RAGStatementSourceRecord:
    return RAGStatementSourceRecord(
        statement_index=statement_index,
        statement_type="Theorem",
        author_label=None,
        system_number=str(statement_index),
        statement_text=statement_text,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        pdf_regions=list(pdf_regions or []),
        proof_markdown_start_offset=proof_markdown_start_offset,
        proof_markdown_end_offset=proof_markdown_end_offset,
        proof_pdf_regions=list(proof_pdf_regions or []),
        statement_text_origin=statement_text_origin,
        statement_location=statement_location,
        proof_location=proof_location,
        line_regions=list(line_regions or []),
        proof_line_regions=list(proof_line_regions or []),
    )


__all__ = (
    "build_layout_context",
    "build_pdf",
    "make_ocr_block",
    "make_rag_statement_source_record",
    "make_statement_record",
    "ocr_1000_bbox_from_pdf_bbox",
)
