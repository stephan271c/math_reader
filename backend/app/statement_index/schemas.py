"""Repository read models for app-visible statement-index data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID


def _require_non_empty_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_non_bool_int(value: object, *, field_name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum}")
    return value


@dataclass(slots=True, frozen=True)
class SelectedStatementSpan:
    """Accepted zero-based half-open Markdown range."""

    start_offset: int
    end_offset: int

    def __post_init__(self) -> None:
        start_offset = _require_non_bool_int(
            self.start_offset,
            field_name="selected statement span start_offset",
            minimum=0,
        )
        end_offset = _require_non_bool_int(
            self.end_offset,
            field_name="selected statement span end_offset",
            minimum=0,
        )
        if start_offset >= end_offset:
            raise ValueError(
                "selected statement span requires start_offset < end_offset"
            )


type StatementSourceSpan = SelectedStatementSpan | None


def statement_source_span_offsets(
    span: StatementSourceSpan,
) -> tuple[int | None, int | None]:
    """Flatten accepted offsets at a consumer boundary."""

    if isinstance(span, SelectedStatementSpan):
        return span.start_offset, span.end_offset
    return None, None


@dataclass(slots=True, frozen=True)
class StatementSelectionRecord:
    """Published identity and accepted spans needed by selection expansion."""

    statement_index: int
    source_span: SelectedStatementSpan
    proof_source_span: SelectedStatementSpan | None


@dataclass(slots=True, frozen=True)
class StatementIndexRecord:
    """Mechanically hydrated statement row detached from ORM state."""

    id: UUID
    document_id: UUID
    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str
    statement_text: str
    proof_text: str | None
    labels: list[dict[str, str]]
    source_span: SelectedStatementSpan
    proof_source_span: SelectedStatementSpan | None
    references: list[int]
    used_by: list[int]

    def __post_init__(self) -> None:
        if not isinstance(self.id, UUID):
            raise ValueError("statement index record id must be a UUID")
        _require_non_empty_string(
            self.statement_type,
            field_name="statement index record statement_type",
        )
        _require_non_empty_string(
            self.system_number,
            field_name="statement index record system_number",
        )
        if not isinstance(self.source_span, SelectedStatementSpan):
            raise ValueError(
                "statement index record source_span must be an accepted Markdown span"
            )
        if self.proof_source_span is not None and not isinstance(
            self.proof_source_span, SelectedStatementSpan
        ):
            raise ValueError(
                "statement index record proof_source_span must be an accepted "
                "Markdown span or null"
            )


@dataclass(slots=True, frozen=True)
class RAGStatementSourceRecord:
    """Compact text/range projection used only for RAG chunk planning."""

    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str
    statement_text: str
    markdown_start_offset: int
    markdown_end_offset: int
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None


@dataclass(slots=True, frozen=True)
class StatementRetrievalGraphRecord:
    """Narrow statement graph projection used to enrich retrieved chunks."""

    document_id: UUID
    statement_index: int
    name: str
    statement_text: str
    references: tuple[int, ...]
    used_by: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class StatementDisplayNameRecord:
    """Canonical display name for one targeted relationship endpoint."""

    document_id: UUID
    statement_index: int
    name: str


@dataclass(slots=True, frozen=True)
class DocumentStatementIndexRecord:
    """Statement record paired with its document title for response assembly."""

    document_title: str
    statement: StatementIndexRecord


@dataclass(slots=True, frozen=True)
class StatementSearchRecord:
    """Resolved statement-name match with categorical evidence."""

    document_title: str
    document_reference: str
    markdown_start_line: int | None
    statement: StatementIndexRecord
    references: list[StatementIndexRecord]
    used_by: list[StatementIndexRecord]
    name_resolution: dict[str, Any]
