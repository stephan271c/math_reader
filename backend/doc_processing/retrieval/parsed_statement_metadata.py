from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from app.region_geometry import (
    RegionGeometryContractError,
    normalize_line_regions_for_app,
)
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.layout.region_payloads import (
    line_region_list_from_payload,
    pdf_region_list_from_payload,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan


@dataclass(frozen=True, slots=True)
class StatementPayloadItem:
    position: int
    index: int
    statement: dict[str, Any]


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
    part_file: str | None


def parse_statement_metadata_from_payload(
    resolved_payload: dict[str, Any],
    *,
    document_markdown: str,
) -> list[ParsedStatementMetadata]:
    return _parse_statement_metadata(
        _validated_statement_items(resolved_payload),
        document_markdown=document_markdown,
    )


def _required_statement_index(
    statement: dict[str, Any],
    *,
    position: int,
    context: str,
) -> int:
    index = statement.get("index")
    if isinstance(index, bool):
        raise ValueError(
            f"{context} statement at position {position} has invalid bool index"
        )
    if not isinstance(index, int):
        raise ValueError(
            f"{context} statement at position {position} is missing integer index"
        )
    return index


def _validated_statement_items(
    resolved_payload: dict[str, Any],
) -> list[StatementPayloadItem]:
    if "statements" not in resolved_payload:
        return []
    raw_statements = resolved_payload["statements"]
    if not isinstance(raw_statements, list):
        raise ValueError("RAG statements payload must be a list")

    items: list[StatementPayloadItem] = []
    seen: set[int] = set()
    for position, statement in enumerate(raw_statements):
        if not isinstance(statement, dict):
            raise ValueError(f"RAG statement at position {position} is not an object")
        index = _required_statement_index(statement, position=position, context="RAG")
        if index in seen:
            raise ValueError(f"RAG statement index {index} appears more than once")
        seen.add(index)
        items.append(
            StatementPayloadItem(position=position, index=index, statement=statement)
        )
    return items


def _optional_strict_int_list(
    value: Any, *, field_name: str, statement_index: int
) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"RAG statement {statement_index} {field_name} must be a list")
    output: list[int] = []
    seen: set[int] = set()
    for item_index, item in enumerate(value):
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(
                f"RAG statement {statement_index} "
                f"{field_name}[{item_index}] must be an integer"
            )
        if item in seen:
            raise ValueError(
                f"RAG statement {statement_index} {field_name} contains "
                f"duplicate value {item}"
            )
        seen.add(item)
        output.append(item)
    return output


def _optional_non_negative_int_list(
    value: Any, *, field_name: str, statement_index: int
) -> list[int]:
    output = _optional_strict_int_list(
        value,
        field_name=field_name,
        statement_index=statement_index,
    )
    for item_index, item in enumerate(output):
        if item < 0:
            raise ValueError(
                f"RAG statement {statement_index} "
                f"{field_name}[{item_index}] must be non-negative"
            )
    return output


def _optional_list_field(
    value: Any, *, field_name: str, statement_index: int
) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"RAG statement {statement_index} {field_name} must be a list")
    return list(value)


def _pdf_region_list(
    value: Any, *, field_name: str, statement_index: int
) -> list[PdfRegion]:
    regions = pdf_region_list_from_payload(
        value,
        field_name=field_name,
        context=f"RAG statement {statement_index}",
    )
    for region_index, region in enumerate(regions):
        _validate_region_page_index(
            region.get("page_index"),
            field_path=f"{field_name}[{region_index}].page_index",
            statement_index=statement_index,
        )
        _validate_region_bbox(
            region.get("bbox_2d"),
            field_path=f"{field_name}[{region_index}].bbox_2d",
            statement_index=statement_index,
        )
    return regions


def _line_region_list(
    value: Any, *, field_name: str, statement_index: int
) -> list[LineRegion]:
    regions = line_region_list_from_payload(
        value,
        field_name=field_name,
        context=f"RAG statement {statement_index}",
    )
    for region_index, region in enumerate(regions):
        if "bbox_2d" in region:
            _validate_region_bbox(
                region["bbox_2d"],
                field_path=f"{field_name}[{region_index}].bbox_2d",
                statement_index=statement_index,
            )
    try:
        normalize_line_regions_for_app(regions, field_name=field_name)
    except RegionGeometryContractError as exc:
        raise ValueError(f"RAG statement {statement_index} {exc}") from exc
    return regions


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


def _optional_string_value(
    value: Any, *, field_name: str, statement_index: int
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be a string or null"
        )
    return value


def _required_statement_text(value: Any, *, statement_index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"RAG statement index {statement_index} is missing non-empty statement text"
        )
    return value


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
    statement: dict[str, Any],
    *,
    start_field_name: str,
    end_field_name: str,
    statement_index: int,
) -> None:
    start_page = _optional_page_index_hint(
        statement.get(start_field_name),
        field_name=start_field_name,
        statement_index=statement_index,
    )
    end_page = _optional_page_index_hint(
        statement.get(end_field_name),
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


def _optional_part_file(value: Any, *, statement_index: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"RAG statement {statement_index} part_file must be a string or null"
        )
    return value


def _optional_proof_span_from_payload(
    statement: dict[str, Any],
    *,
    statement_index: int,
    text_length: int | None,
) -> TextSpan | None:
    start_field = "proof_markdown_start_offset"
    end_field = "proof_markdown_end_offset"
    start_present = start_field in statement
    end_present = end_field in statement
    if not start_present and not end_present:
        return None
    if start_present != end_present:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must include both "
            f"{start_field} and {end_field}"
        )
    start_value = statement.get(start_field)
    end_value = statement.get(end_field)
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
    statement_items: list[StatementPayloadItem],
    *,
    document_markdown: str,
) -> list[ParsedStatementMetadata]:
    parsed: list[ParsedStatementMetadata] = []
    for item in statement_items:
        statement = item.statement
        statement_type = _optional_string_value(
            statement.get("type"),
            field_name="type",
            statement_index=item.index,
        )
        author_label = _optional_string_value(
            statement.get("author_label"),
            field_name="author_label",
            statement_index=item.index,
        )
        system_number = _optional_string_value(
            statement.get("system_number"),
            field_name="system_number",
            statement_index=item.index,
        )
        statement_text = _required_statement_text(
            statement.get("statement"),
            statement_index=item.index,
        )
        span_validation = classify_statement_span_offsets(
            document_markdown=document_markdown,
            statement_text=statement_text,
            start=statement.get("markdown_start_offset"),
            end=statement.get("markdown_end_offset"),
        )
        statement_span = (
            _valid_span_from_offsets(
                document_markdown,
                statement.get("markdown_start_offset"),
                statement.get("markdown_end_offset"),
            )
            if span_validation.accepted
            else None
        )
        if span_validation.accepted:
            assert statement_span is not None
        markdown_start_line = _optional_line_hint(
            statement.get("markdown_start_line"),
            field_name="markdown_start_line",
            statement_index=item.index,
        )
        markdown_end_line = _optional_line_hint(
            statement.get("markdown_end_line"),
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
            statement.get("proof_markdown_start_line"),
            field_name="proof_markdown_start_line",
            statement_index=item.index,
        )
        proof_markdown_end_line = _optional_line_hint(
            statement.get("proof_markdown_end_line"),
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
            statement,
            start_field_name="page_start_index",
            end_field_name="page_end_index",
            statement_index=item.index,
        )
        _validate_page_index_hint_pair(
            statement,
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
                labels=_optional_list_field(
                    statement.get("labels"),
                    field_name="labels",
                    statement_index=item.index,
                ),
                statement_text=statement_text,
                statement_span=statement_span,
                statement_span_validation=span_validation,
                markdown_start_line=markdown_start_line,
                markdown_end_line=markdown_end_line,
                pdf_regions=_pdf_region_list(
                    statement.get("pdf_regions"),
                    field_name="pdf_regions",
                    statement_index=item.index,
                ),
                line_regions=_line_region_list(
                    statement.get("line_regions"),
                    field_name="line_regions",
                    statement_index=item.index,
                ),
                proof_text=_optional_string_value(
                    statement.get("proof"),
                    field_name="proof",
                    statement_index=item.index,
                ),
                proof_span=_optional_proof_span_from_payload(
                    statement,
                    statement_index=item.index,
                    text_length=len(document_markdown),
                ),
                proof_markdown_start_line=proof_markdown_start_line,
                proof_markdown_end_line=proof_markdown_end_line,
                proof_pdf_regions=_pdf_region_list(
                    statement.get("proof_pdf_regions"),
                    field_name="proof_pdf_regions",
                    statement_index=item.index,
                ),
                proof_line_regions=_line_region_list(
                    statement.get("proof_line_regions"),
                    field_name="proof_line_regions",
                    statement_index=item.index,
                ),
                references=_optional_strict_int_list(
                    statement.get("references"),
                    field_name="references",
                    statement_index=item.index,
                ),
                used_by=_optional_strict_int_list(
                    statement.get("used_by"),
                    field_name="used_by",
                    statement_index=item.index,
                ),
                page_indices=_optional_non_negative_int_list(
                    statement.get("page_indices"),
                    field_name="page_indices",
                    statement_index=item.index,
                ),
                proof_page_indices=_optional_non_negative_int_list(
                    statement.get("proof_page_indices"),
                    field_name="proof_page_indices",
                    statement_index=item.index,
                ),
                part_file=_optional_part_file(
                    statement.get("part_file"),
                    statement_index=item.index,
                ),
            )
        )
    return parsed
