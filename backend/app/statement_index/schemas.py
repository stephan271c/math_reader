"""Repository read models for app-visible statement-index data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from app.documents.regions import AppLineRegion, AppPdfRegion
from app.statement_index.identifier_presentations import (
    StatementNameIdentifierPresentation,
)
from app.statement_index.location_evidence import StatementLocationEvidence


def _require_non_empty_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_non_bool_int(value: object, *, field_name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum}")
    return value


@dataclass(slots=True, frozen=True)
class CanonicalStatementSpan:
    """Canonical zero-based offsets paired with their one-based line range."""

    start_offset: int
    end_offset: int
    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        start_offset = _require_non_bool_int(
            self.start_offset,
            field_name="canonical statement span start_offset",
            minimum=0,
        )
        end_offset = _require_non_bool_int(
            self.end_offset,
            field_name="canonical statement span end_offset",
            minimum=0,
        )
        start_line = _require_non_bool_int(
            self.start_line,
            field_name="canonical statement span start_line",
            minimum=1,
        )
        end_line = _require_non_bool_int(
            self.end_line,
            field_name="canonical statement span end_line",
            minimum=1,
        )
        if start_offset >= end_offset:
            raise ValueError(
                "canonical statement span requires start_offset < end_offset"
            )
        if start_line > end_line:
            raise ValueError("canonical statement span requires start_line <= end_line")


@dataclass(slots=True, frozen=True)
class StatementLineSpan:
    """One-based line-only location retained when canonical offsets are unavailable."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        start_line = _require_non_bool_int(
            self.start_line,
            field_name="statement line span start_line",
            minimum=1,
        )
        end_line = _require_non_bool_int(
            self.end_line,
            field_name="statement line span end_line",
            minimum=1,
        )
        if start_line > end_line:
            raise ValueError("statement line span requires start_line <= end_line")


type StatementSourceSpan = CanonicalStatementSpan | StatementLineSpan | None


def statement_source_span(
    *,
    start_offset: int | None,
    end_offset: int | None,
    start_line: int | None,
    end_line: int | None,
) -> StatementSourceSpan:
    """Build the sole valid canonical, line-only, or unlocated span state."""

    if (start_offset is None) != (end_offset is None):
        raise ValueError("statement source offsets must be both present or both absent")
    if (start_line is None) != (end_line is None):
        raise ValueError("statement source lines must be both present or both absent")
    if start_offset is None:
        if start_line is None:
            return None
        assert end_line is not None
        return StatementLineSpan(start_line=start_line, end_line=end_line)
    assert end_offset is not None
    if start_line is None:
        raise ValueError("canonical statement source offsets require line numbers")
    assert end_line is not None
    return CanonicalStatementSpan(
        start_offset=start_offset,
        end_offset=end_offset,
        start_line=start_line,
        end_line=end_line,
    )


@dataclass(slots=True, frozen=True)
class StatementPageCoverage:
    """Complete immutable zero-based page coverage for one statement part."""

    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.indices, tuple) or not self.indices:
            raise ValueError(
                "statement page coverage indices must be a non-empty tuple"
            )
        if any(
            not isinstance(page_index, int)
            or isinstance(page_index, bool)
            or page_index < 0
            for page_index in self.indices
        ):
            raise ValueError("statement page indices must be non-negative integers")
        if self.indices != tuple(sorted(set(self.indices))):
            raise ValueError("statement page indices must be sorted and unique")

    @property
    def start_index(self) -> int:
        return self.indices[0]

    @property
    def end_index(self) -> int:
        return self.indices[-1]


def statement_page_coverage(
    *,
    start_index: int | None,
    end_index: int | None,
    page_indices: list[int],
) -> StatementPageCoverage | None:
    """Validate stored page bounds against their sorted, unique page indices."""
    if not page_indices:
        if start_index is not None or end_index is not None:
            raise ValueError("empty statement page indices require absent page bounds")
        return None
    if start_index is None or end_index is None:
        raise ValueError("statement page indices require page bounds")
    stored_start_index = _require_non_bool_int(
        start_index,
        field_name="statement page coverage start_index",
        minimum=0,
    )
    stored_end_index = _require_non_bool_int(
        end_index,
        field_name="statement page coverage end_index",
        minimum=0,
    )
    coverage = StatementPageCoverage(indices=tuple(page_indices))
    if (stored_start_index, stored_end_index) != (
        coverage.start_index,
        coverage.end_index,
    ):
        raise ValueError(
            "statement page bounds must match the first and last page indices"
        )
    return coverage


def statement_source_span_offsets(
    span: StatementSourceSpan,
) -> tuple[int | None, int | None]:
    """Flatten canonical offsets only at a consumer boundary."""

    if isinstance(span, CanonicalStatementSpan):
        return span.start_offset, span.end_offset
    return None, None


def statement_source_span_lines(
    span: StatementSourceSpan,
) -> tuple[int | None, int | None]:
    """Flatten one-based line bounds for canonical or line-only evidence."""

    if span is None:
        return None, None
    return span.start_line, span.end_line


def statement_page_indices(
    coverage: StatementPageCoverage | None,
) -> list[int]:
    """Create the mutable list required by JSON and Pydantic boundaries."""

    return list(coverage.indices) if coverage is not None else []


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
    source_span: StatementSourceSpan
    page_coverage: StatementPageCoverage | None
    pdf_regions: list[AppPdfRegion]
    line_regions: list[AppLineRegion]
    proof_source_span: StatementSourceSpan
    proof_page_coverage: StatementPageCoverage | None
    proof_pdf_regions: list[AppPdfRegion]
    proof_line_regions: list[AppLineRegion]
    equations: list[str]
    references: list[int]
    used_by: list[int]
    statement_text_origin: Literal["llm", "ocr", "tex"] = "llm"
    body_repair: dict[str, object] | None = None
    statement_location: StatementLocationEvidence | None = None
    proof_location: StatementLocationEvidence | None = None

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
        for field_name, span in (
            ("source_span", self.source_span),
            ("proof_source_span", self.proof_source_span),
        ):
            if span is not None and not isinstance(
                span, (CanonicalStatementSpan, StatementLineSpan)
            ):
                raise ValueError(
                    f"statement index record {field_name} must be a typed span or null"
                )
        for field_name, coverage in (
            ("page_coverage", self.page_coverage),
            ("proof_page_coverage", self.proof_page_coverage),
        ):
            if coverage is not None and not isinstance(coverage, StatementPageCoverage):
                raise ValueError(
                    "statement index record "
                    f"{field_name} must be typed page coverage or null"
                )


@dataclass(slots=True, frozen=True)
class RAGStatementSourceRecord:
    """Focused statement projection used only for RAG chunk planning."""

    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str
    statement_text: str
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    pdf_regions: list[AppPdfRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_pdf_regions: list[AppPdfRegion]
    statement_text_origin: str = "llm"


@dataclass(slots=True, frozen=True)
class StatementCatalogRecord:
    """Structured name projection with a legacy flat-alias adapter."""

    document_id: UUID
    statement_index: int
    name: str
    statement_type: str
    author_label: str | None
    system_number: str
    identifiers: list[StatementNameIdentifierPresentation]
    aliases: list[str]


@dataclass(slots=True, frozen=True)
class StatementRetrievalGraphRecord:
    """Narrow statement graph projection used to enrich retrieved chunks."""

    document_id: UUID
    statement_index: int
    name: str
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
    statement: StatementIndexRecord
    references: list[StatementIndexRecord]
    used_by: list[StatementIndexRecord]
    name_resolution: dict[str, Any]
