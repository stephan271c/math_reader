"""Validate statement-index records for RAG chunk planning and geometry.

Statement records are app-owned inputs. This module preserves stored markdown
offsets exactly when validation accepts them and retains only the PDF geometry
needed for statement-aware chunk citation fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from app.documents.regions import AppPdfRegion
from app.statement_index.schemas import (
    RAGStatementSourceRecord,
    StatementIndexRecord,
    statement_source_span_offsets,
)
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
        statement: StatementIndexRecord | RAGStatementSourceRecord,
        *,
        document_markdown: str,
    ) -> ParsedStatementMetadata:
        """Parse one app statement record without repairing persisted offsets."""

        statement_index = statement.statement_index
        statement_type = statement.statement_type
        author_label = statement.author_label
        system_number = statement.system_number
        statement_text = statement.statement_text
        markdown_start_offset, markdown_end_offset = statement_record_source_offsets(
            statement
        )
        span_validation = classify_statement_span_offsets(
            document_markdown=document_markdown,
            statement_text=statement_text,
            start=markdown_start_offset,
            end=markdown_end_offset,
        )
        statement_span = (
            TextSpan.try_from_offsets(
                markdown_start_offset,
                markdown_end_offset,
                text_length=len(document_markdown),
            )
            if span_validation.accepted
            else None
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


def statement_record_source_offsets(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> tuple[int | None, int | None]:
    """Project offsets from the typed read model or focused RAG row."""

    if isinstance(statement, StatementIndexRecord):
        return statement_source_span_offsets(statement.source_span)
    return statement.markdown_start_offset, statement.markdown_end_offset


def statement_record_proof_source_offsets(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> tuple[int | None, int | None]:
    """Project proof offsets from the typed read model or focused RAG row."""

    if isinstance(statement, StatementIndexRecord):
        return statement_source_span_offsets(statement.proof_source_span)
    return (
        statement.proof_markdown_start_offset,
        statement.proof_markdown_end_offset,
    )


def parse_statement_metadata_from_records(
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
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
    statement: StatementIndexRecord | RAGStatementSourceRecord,
    *,
    statement_index: int,
    text_length: int | None,
) -> TextSpan | None:
    """Parse optional proof offsets as an all-or-nothing half-open span."""

    start_field = "proof_markdown_start_offset"
    end_field = "proof_markdown_end_offset"
    start_value, end_value = statement_record_proof_source_offsets(statement)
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
