"""Validate statement-index records for RAG chunk planning and geometry.

Statement records are app-owned inputs. This module preserves stored markdown
offsets exactly when validation accepts them and retains only the PDF geometry
needed for statement-aware chunk citation fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from app.documents.regions import AppPdfRegion
from app.statement_index.schemas import StatementIndexRecord
from doc_processing.layout.layout_region_types import PdfRegion
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan


@dataclass(frozen=True, slots=True)
class ParsedStatementMetadata:
    """Validated spans and PDF geometry used while planning chunks."""

    index: int
    name: str
    statement_span: TextSpan | None
    statement_span_validation: StatementSpanValidation
    pdf_regions: tuple[PdfRegion, ...]
    proof_span: TextSpan | None
    proof_pdf_regions: tuple[PdfRegion, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "statement_span",
            _validated_statement_span(
                self.statement_span,
                self.statement_span_validation,
                statement_index=self.index,
            ),
        )
        object.__setattr__(
            self,
            "proof_span",
            _validated_text_span(
                self.proof_span,
                field_name="proof_span",
                statement_index=self.index,
            ),
        )
        object.__setattr__(self, "pdf_regions", tuple(self.pdf_regions))
        object.__setattr__(self, "proof_pdf_regions", tuple(self.proof_pdf_regions))

    @classmethod
    def from_record(
        cls,
        statement: StatementIndexRecord,
        *,
        document_markdown: str,
    ) -> ParsedStatementMetadata:
        """Parse one app statement record without repairing persisted offsets."""

        statement_index = statement.statement_index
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
            TextSpan.try_from_offsets(
                statement.markdown_start_offset,
                statement.markdown_end_offset,
                text_length=len(document_markdown),
            )
            if span_validation.accepted
            else None
        )
        _validate_page_index_range(
            statement.page_start_index,
            statement.page_end_index,
            start_field_name="page_start_index",
            end_field_name="page_end_index",
            statement_index=statement_index,
        )
        _validate_page_index_range(
            statement.proof_page_start_index,
            statement.proof_page_end_index,
            start_field_name="proof_page_start_index",
            end_field_name="proof_page_end_index",
            statement_index=statement_index,
        )
        _validate_one_based_line_range(
            statement.markdown_start_line,
            statement.markdown_end_line,
            start_field_name="markdown_start_line",
            end_field_name="markdown_end_line",
            statement_index=statement_index,
        )
        _validate_one_based_line_range(
            statement.proof_markdown_start_line,
            statement.proof_markdown_end_line,
            start_field_name="proof_markdown_start_line",
            end_field_name="proof_markdown_end_line",
            statement_index=statement_index,
        )
        _non_negative_page_indices(
            statement.page_indices,
            field_name="page_indices",
            statement_index=statement_index,
        )
        _non_negative_page_indices(
            statement.proof_page_indices,
            field_name="proof_page_indices",
            statement_index=statement_index,
        )

        return cls(
            index=statement_index,
            name=_statement_display_name(
                statement_type=statement_type,
                author_label=author_label,
                system_number=system_number,
                fallback_index=statement_index,
            ),
            statement_span=statement_span,
            statement_span_validation=span_validation,
            pdf_regions=_rag_pdf_regions_from_app_regions(statement.pdf_regions),
            proof_span=_proof_span_from_record_offsets(
                statement,
                statement_index=statement_index,
                text_length=len(document_markdown),
            ),
            proof_pdf_regions=_rag_pdf_regions_from_app_regions(
                statement.proof_pdf_regions
            ),
        )


def parse_statement_metadata_from_records(
    statement_records: Sequence[StatementIndexRecord],
    *,
    document_markdown: str,
) -> list[ParsedStatementMetadata]:
    """Validate statement records in source order for chunk construction."""

    return [
        ParsedStatementMetadata.from_record(
            statement,
            document_markdown=document_markdown,
        )
        for statement in statement_records
    ]


def _non_negative_page_indices(
    values: Sequence[int], *, field_name: str, statement_index: int
) -> tuple[int, ...]:
    output = tuple(values)
    for item_index, item in enumerate(output):
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(
                f"RAG statement {statement_index} "
                f"{field_name}[{item_index}] must be an integer"
            )
        if item < 0:
            raise ValueError(
                f"RAG statement {statement_index} "
                f"{field_name}[{item_index}] must be non-negative"
            )
    return output


def _rag_pdf_regions_from_app_regions(
    regions: Sequence[AppPdfRegion],
) -> tuple[PdfRegion, ...]:
    """Translate app PDF regions into the RAG JSON geometry convention."""

    return tuple(
        {
            "page_index": region.page_index,
            "bbox_2d": list(region.bbox_2d),
            "coordinate_space": "pdf_page",
        }
        for region in regions
    )


def _one_based_line_hint(
    value: object, *, field_name: str, statement_index: int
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


def _validate_one_based_line_range(
    start: object,
    end: object,
    *,
    start_field_name: str,
    end_field_name: str,
    statement_index: int,
) -> None:
    start_line = _one_based_line_hint(
        start,
        field_name=start_field_name,
        statement_index=statement_index,
    )
    end_line = _one_based_line_hint(
        end,
        field_name=end_field_name,
        statement_index=statement_index,
    )
    if start_line is not None and end_line is not None and start_line > end_line:
        raise ValueError(
            f"RAG statement {statement_index} line hints must satisfy "
            f"{start_field_name} <= {end_field_name}"
        )


def _validate_page_index_range(
    start: object,
    end: object,
    *,
    start_field_name: str,
    end_field_name: str,
    statement_index: int,
) -> None:
    start_page = _page_index_hint(
        start,
        field_name=start_field_name,
        statement_index=statement_index,
    )
    end_page = _page_index_hint(
        end,
        field_name=end_field_name,
        statement_index=statement_index,
    )
    if start_page is not None and end_page is not None and start_page > end_page:
        raise ValueError(
            f"RAG statement {statement_index} page hints must satisfy "
            f"{start_field_name} <= {end_field_name}"
        )


def _page_index_hint(
    value: object, *, field_name: str, statement_index: int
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


def _validated_text_span(
    value: TextSpan | None, *, field_name: str, statement_index: int
) -> TextSpan | None:
    """Validate zero-based half-open markdown offsets."""

    if value is None:
        return None
    if not isinstance(value, TextSpan):
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must be a TextSpan or null"
        )
    if not isinstance(value.start, int) or isinstance(value.start, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_name}.start must be an integer"
        )
    if not isinstance(value.end, int) or isinstance(value.end, bool):
        raise ValueError(
            f"RAG statement {statement_index} {field_name}.end must be an integer"
        )
    if value.start < 0:
        raise ValueError(
            f"RAG statement {statement_index} {field_name}.start must be non-negative"
        )
    if value.start >= value.end:
        raise ValueError(
            f"RAG statement {statement_index} {field_name} must satisfy start < end"
        )
    return value


def _validated_statement_span(
    value: TextSpan | None,
    validation: StatementSpanValidation,
    *,
    statement_index: int,
) -> TextSpan | None:
    """Keep statement spans only when span-content validation accepted them."""

    if not isinstance(validation, StatementSpanValidation):
        raise ValueError(
            f"RAG statement {statement_index} "
            "statement_span_validation must be a StatementSpanValidation"
        )
    statement_span = _validated_text_span(
        value,
        field_name="statement_span",
        statement_index=statement_index,
    )
    if validation.accepted and statement_span is None:
        raise ValueError(
            f"RAG statement {statement_index} "
            "accepted statement span validation requires statement_span"
        )
    if not validation.accepted and statement_span is not None:
        raise ValueError(
            f"RAG statement {statement_index} "
            "rejected statement span validation must not retain statement_span"
        )
    return statement_span


def _proof_span_from_record_offsets(
    statement: StatementIndexRecord,
    *,
    statement_index: int,
    text_length: int | None,
) -> TextSpan | None:
    """Parse optional proof offsets as an all-or-nothing half-open span."""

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
