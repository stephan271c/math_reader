from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from app.region_geometry import AppLineRegionPayload, AppPdfRegionPayload


class MentionedStatementContext(TypedDict):
    document_id: str
    document_title: str
    statement_index: int
    name: str
    reference_names: list[str]
    used_by_names: list[str]
    markdown_start_line: int | None
    markdown_end_line: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None


class StatementContextResult(TypedDict):
    document_id: str
    document_title: str | None
    statement_index: int
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    labels: list[dict[str, str]]
    aliases: list[str]
    references: NotRequired[list[int]]
    used_by: NotRequired[list[int]]
    reference_names: NotRequired[list[str]]
    used_by_names: NotRequired[list[str]]
    statement: str
    proof: str | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_indices: list[int]
    pdf_regions: list[AppPdfRegionPayload]
    line_regions: list[AppLineRegionPayload]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_indices: list[int]
    proof_pdf_regions: list[AppPdfRegionPayload]
    proof_line_regions: list[AppLineRegionPayload]
    snippet: str | None
    matched_parts: NotRequired[list[str]]
    coverage: NotRequired[float]


class StatementMarkdownLocation(TypedDict):
    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


MARKDOWN_LOCATION_KEYS = (
    "start_line",
    "end_line",
    "start_offset",
    "end_offset",
)


def statement_markdown_location(
    *,
    start_line: int | None,
    end_line: int | None,
    start_offset: int | None,
    end_offset: int | None,
) -> StatementMarkdownLocation:
    return {
        "start_line": start_line,
        "end_line": end_line,
        "start_offset": start_offset,
        "end_offset": end_offset,
    }


class StatementRelationshipResult(TypedDict):
    document_id: str
    statement_index: int
    citation_id: str
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None


class StatementSearchResult(TypedDict):
    document_id: str
    document_title: str
    name: str
    statement: str
    proof: str | None
    markdown_location: StatementMarkdownLocation
    proof_markdown_location: StatementMarkdownLocation
    equations: list[Any]
    references: list[str]
    used_by: list[str]


class StatementSearchSourceTarget(TypedDict):
    kind: str
    label: str
    page_indices: list[int]
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]


class StatementSearchSourceArtifact(TypedDict):
    toolCallId: str | None
    document_id: str
    document_title: str
    statement_index: int
    name: str
    targets: list[StatementSearchSourceTarget]
