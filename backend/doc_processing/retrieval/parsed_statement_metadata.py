from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, cast

from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    normalize_line_regions_for_app,
)
from app.statement_index.schemas import StatementIndexRecord
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan


@dataclass(frozen=True, slots=True)
class StatementRecordItem:
    position: int
    index: int
    statement: StatementIndexRecord


@dataclass(frozen=True, slots=True)
class ParsedStatementMetadata:
    position: int
    index: int
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    labels: list[Any]
    statement_text: str
    statement_span: TextSpan | None
    statement_span_validation: StatementSpanValidation
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: list[PdfRegion]
    line_regions: list[LineRegion]
    proof_text: str | None
    proof_span: TextSpan | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: list[PdfRegion]
    proof_line_regions: list[LineRegion]
    references: list[int]
    used_by: list[int]
    page_indices: list[int]
    proof_page_indices: list[int]


def parse_statement_metadata_from_records(
    statement_records: Sequence[StatementIndexRecord],
    *,
    document_markdown: str,
) -> list[ParsedStatementMetadata]:
    return _parse_statement_metadata(
        [
            StatementRecordItem(
                position=position,
                index=statement.statement_index,
                statement=statement,
            )
            for position, statement in enumerate(statement_records)
        ],
        document_markdown=document_markdown,
    )


def _non_negative_page_indices(
    values: Sequence[int], *, field_name: str, statement_index: int
) -> list[int]:
    output = list(values)
    for item_index, item in enumerate(output):
        if item < 0:
            raise ValueError(
                f"RAG statement {statement_index} "
                f"{field_name}[{item_index}] must be non-negative"
            )
    return output


def _pdf_region_list(
    regions: Sequence[AppPdfRegion], *, field_name: str, statement_index: int
) -> list[PdfRegion]:
    output: list[PdfRegion] = []
    for region_index, region in enumerate(regions):
        page_index = _validate_region_page_index(
            region.page_index,
            field_path=f"{field_name}[{region_index}].page_index",
            statement_index=statement_index,
        )
        bbox = _validate_region_bbox(
            list(region.bbox_2d),
            field_path=f"{field_name}[{region_index}].bbox_2d",
            statement_index=statement_index,
        )
        output.append(
            {
                "page_index": page_index,
                "bbox_2d": bbox,
                "coordinate_space": "pdf_page",
            }
        )
    return output


def _line_region_list(
    regions: Sequence[AppLineRegion], *, field_name: str, statement_index: int
) -> list[LineRegion]:
    output: list[dict[str, Any]] = []
    for region_index, region in enumerate(regions):
        page_index = _validate_region_page_index(
            region.page_index,
            field_path=f"{field_name}[{region_index}].page_index",
            statement_index=statement_index,
        )
        payload: dict[str, Any] = {
            "page_index": page_index,
            "bbox_2d": None,
        }
        if region.bbox_2d is not None:
            payload["bbox_2d"] = _validate_region_bbox(
                list(region.bbox_2d),
                field_path=f"{field_name}[{region_index}].bbox_2d",
                statement_index=statement_index,
            )
        if region.global_line_index is not None:
            payload["global_line_index"] = region.global_line_index
        if region.block_index is not None:
            payload["block_index"] = region.block_index
        if region.line_index is not None:
            payload["line_index"] = region.line_index
        output.append(payload)
    try:
        normalize_line_regions_for_app(output, field_name=field_name)
    except RegionGeometryContractError as exc:
        raise ValueError(f"RAG statement {statement_index} {exc}") from exc
    return cast(list[LineRegion], output)


def _validate_region_page_index(
    value: Any, *, field_path: str, statement_index: int
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_path} "
            "must be a non-negative integer"
        )
    if value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {field_path} "
            "must be a non-negative integer"
        )
    return value


def _validate_region_bbox(
    value: Any, *, field_path: str, statement_index: int
) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"RAG statement {statement_index} {field_path} is invalid")
    bbox: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(f"RAG statement {statement_index} {field_path} is invalid")
        number = float(item)
        if not isfinite(number):
            raise ValueError(f"RAG statement {statement_index} {field_path} is invalid")
        bbox.append(number)
    x0, y0, x1, y1 = bbox
    if x0 > x1 or y0 > y1:
        raise ValueError(f"RAG statement {statement_index} {field_path} is invalid")
    return bbox


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _valid_span_from_offsets(
    text: str,
    start_value: Any,
    end_value: Any,
) -> TextSpan | None:
    start = _strict_int_or_none(start_value)
    end = _strict_int_or_none(end_value)
    if start is None or end is None or not (0 <= start < end <= len(text)):
        return None
    return TextSpan(start, end)


def _optional_line_hint(
    value: Any, *, field_name: str, statement_index: int
) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be an integer or null"
        )
    if value < 1:
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be a one-based line"
        )
    return value


def _validate_line_hint_pair(
    start_line: int | None,
    end_line: int | None,
    *,
    start_field_name: str,
    end_field_name: str,
    statement_index: int,
) -> None:
    if start_line is None or end_line is None:
        return
    if start_line > end_line:
        raise ValueError(
            f"RAG statement {statement_index} line hints must satisfy "
            f"{start_field_name} <= {end_field_name}"
        )


def _optional_page_index_hint(
    value: Any, *, field_name: str, statement_index: int
) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be an integer or null"
        )
    if value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be non-negative"
        )
    return value


def _validate_page_index_hint_pair(
    start_page: int | None,
    end_page: int | None,
    *,
    start_field_name: str,
    end_field_name: str,
    statement_index: int,
) -> None:
    start_page = _optional_page_index_hint(
        start_page,
        field_name=start_field_name,
        statement_index=statement_index,
    )
    end_page = _optional_page_index_hint(
        end_page,
        field_name=end_field_name,
        statement_index=statement_index,
    )
    if start_page is None or end_page is None:
        return
    if start_page > end_page:
        raise ValueError(
            f"RAG statement {statement_index} page hints must satisfy "
            f"{start_field_name} <= {end_field_name}"
        )


def _optional_proof_span_from_record(
    statement: StatementIndexRecord,
    *,
    statement_index: int,
    text_length: int | None,
) -> TextSpan | None:
    start_field = "proof_markdown_start_offset"
    end_field = "proof_markdown_end_offset"
    start_value = statement.proof_markdown_start_offset
    end_value = statement.proof_markdown_end_offset
    if start_value is None and end_value is None:
        return None
    if start_value is None or end_value is None:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must include both "
            f"{start_field} and {end_field}"
        )
    if not isinstance(start_value, int) or isinstance(start_value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {start_field} must be an integer"
        )
    if not isinstance(end_value, int) or isinstance(end_value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {end_field} must be an integer"
        )
    if start_value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {start_field} must be non-negative"
        )
    if end_value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {end_field} must be non-negative"
        )
    if start_value >= end_value:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must satisfy "
            f"{start_field} < {end_field}"
        )
    if text_length is not None and end_value > text_length:
        raise ValueError(f"RAG statement {statement_index} {end_field} is out of range")
    return TextSpan(start_value, end_value)


def _statement_display_name(
    *,
    statement_type: str | None,
    author_label: str | None,
    system_number: str | None,
    fallback_index: int,
) -> str:
    label = author_label or system_number
    if statement_type and label:
        return f"{statement_type} {label}"
    if statement_type:
        return f"{statement_type} {fallback_index}"
    return f"Statement {fallback_index}"


def _parse_statement_metadata(
    statement_items: list[StatementRecordItem],
    *,
    document_markdown: str,
) -> list[ParsedStatementMetadata]:
    parsed: list[ParsedStatementMetadata] = []
    for item in statement_items:
        statement = item.statement
        statement_type = statement.statement_type
        author_label = statement.author_label
        system_number = statement.system_number
        statement_text = statement.statement_text
        span_validation = classify_statement_span_offsets(
            document_markdown=document_markdown,
            statement_text=statement_text,
            start=statement.markdown_start_offset,
            end=statement.markdown_end_offset,
        )
        statement_span = (
            _valid_span_from_offsets(
                document_markdown,
                statement.markdown_start_offset,
                statement.markdown_end_offset,
            )
            if span_validation.accepted
            else None
        )
        if span_validation.accepted:
            assert statement_span is not None
        markdown_start_line = _optional_line_hint(
            statement.markdown_start_line,
            field_name="markdown_start_line",
            statement_index=item.index,
        )
        markdown_end_line = _optional_line_hint(
            statement.markdown_end_line,
            field_name="markdown_end_line",
            statement_index=item.index,
        )
        _validate_line_hint_pair(
            markdown_start_line,
            markdown_end_line,
            start_field_name="markdown_start_line",
            end_field_name="markdown_end_line",
            statement_index=item.index,
        )
        proof_markdown_start_line = _optional_line_hint(
            statement.proof_markdown_start_line,
            field_name="proof_markdown_start_line",
            statement_index=item.index,
        )
        proof_markdown_end_line = _optional_line_hint(
            statement.proof_markdown_end_line,
            field_name="proof_markdown_end_line",
            statement_index=item.index,
        )
        _validate_line_hint_pair(
            proof_markdown_start_line,
            proof_markdown_end_line,
            start_field_name="proof_markdown_start_line",
            end_field_name="proof_markdown_end_line",
            statement_index=item.index,
        )
        _validate_page_index_hint_pair(
            statement.page_start_index,
            statement.page_end_index,
            start_field_name="page_start_index",
            end_field_name="page_end_index",
            statement_index=item.index,
        )
        _validate_page_index_hint_pair(
            statement.proof_page_start_index,
            statement.proof_page_end_index,
            start_field_name="proof_page_start_index",
            end_field_name="proof_page_end_index",
            statement_index=item.index,
        )
        parsed.append(
            ParsedStatementMetadata(
                position=item.position,
                index=item.index,
                name=_statement_display_name(
                    statement_type=statement_type,
                    author_label=author_label,
                    system_number=system_number,
                    fallback_index=item.index,
                ),
                statement_type=statement_type,
                author_label=author_label,
                system_number=system_number,
                labels=list(statement.labels),
                statement_text=statement_text,
                statement_span=statement_span,
                statement_span_validation=span_validation,
                markdown_start_line=markdown_start_line,
                markdown_end_line=markdown_end_line,
                pdf_regions=_pdf_region_list(
                    statement.pdf_regions,
                    field_name="pdf_regions",
                    statement_index=item.index,
                ),
                line_regions=_line_region_list(
                    statement.line_regions,
                    field_name="line_regions",
                    statement_index=item.index,
                ),
                proof_text=statement.proof_text,
                proof_span=_optional_proof_span_from_record(
                    statement,
                    statement_index=item.index,
                    text_length=len(document_markdown),
                ),
                proof_markdown_start_line=proof_markdown_start_line,
                proof_markdown_end_line=proof_markdown_end_line,
                proof_pdf_regions=_pdf_region_list(
                    statement.proof_pdf_regions,
                    field_name="proof_pdf_regions",
                    statement_index=item.index,
                ),
                proof_line_regions=_line_region_list(
                    statement.proof_line_regions,
                    field_name="proof_line_regions",
                    statement_index=item.index,
                ),
                references=list(statement.references),
                used_by=list(statement.used_by),
                page_indices=_non_negative_page_indices(
                    statement.page_indices,
                    field_name="page_indices",
                    statement_index=item.index,
                ),
                proof_page_indices=_non_negative_page_indices(
                    statement.proof_page_indices,
                    field_name="proof_page_indices",
                    statement_index=item.index,
                ),
            )
        )
    return parsed
