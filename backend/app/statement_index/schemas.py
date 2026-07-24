"""Repository read models for app-visible statement-index data."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.documents.regions import AppLineRegion, AppPdfRegion


@dataclass(slots=True, frozen=True)
class StatementIndexRecord:
    """Mechanically hydrated statement row detached from ORM state."""

    id: object
    document_id: UUID
    statement_index: int
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    statement_text: str
    proof_text: str | None
    labels: list[dict[str, str]]
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_start_index: int | None
    page_end_index: int | None
    page_indices: list[int]
    pdf_regions: list[AppPdfRegion]
    line_regions: list[AppLineRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_start_index: int | None
    proof_page_end_index: int | None
    proof_page_indices: list[int]
    proof_pdf_regions: list[AppPdfRegion]
    proof_line_regions: list[AppLineRegion]
    equations: list[str]
    references: list[int]
    used_by: list[int]


@dataclass(slots=True, frozen=True)
class RAGStatementSourceRecord:
    """Focused statement projection used only for RAG chunk planning."""

    statement_index: int
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    statement_text: str
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    pdf_regions: list[AppPdfRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_pdf_regions: list[AppPdfRegion]


@dataclass(slots=True, frozen=True)
class StatementCatalogRecord:
    """Name and alias projection used by lookup, mention, and graph context."""

    document_id: UUID
    statement_index: int
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None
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
    """Resolved exact-name search match with its relationship records."""

    document_title: str
    statement: StatementIndexRecord
    references: list[StatementIndexRecord]
    used_by: list[StatementIndexRecord]
    match_score: float
    matched_fields: list[str]
