"""Typed response and metadata payloads emitted by the statement index.

These shapes are app-owned API/metadata contracts. They use canonical statement
display names and preserve persisted markdown offsets and one-based line
numbers as nullable fields.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NotRequired, TypeGuard, TypedDict

from app.documents.regions import AppLineRegionPayload, AppPdfRegionPayload


class MentionedStatementContext(TypedDict):
    """Compact statement context persisted in retrieval-result metadata."""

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


_MENTIONED_STATEMENT_CONTEXT_KEYS = frozenset(
    (
        "document_id",
        "document_title",
        "statement_index",
        "name",
        "reference_names",
        "used_by_names",
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    )
)

_MENTIONED_STATEMENT_LINE_KEYS = (
    "markdown_start_line",
    "markdown_end_line",
    "proof_markdown_start_line",
    "proof_markdown_end_line",
)


def mentioned_statement_context_from_metadata(
    value: object,
) -> MentionedStatementContext | None:
    """Validate one mentioned-statement metadata object without repairing it."""

    if not _is_mentioned_statement_context_mapping(value):
        return None

    document_id = value["document_id"]
    document_title = value["document_title"]
    statement_index = value["statement_index"]
    name = value["name"]
    if (
        not isinstance(document_id, str)
        or not isinstance(document_title, str)
        or not _is_strict_int(statement_index)
        or not isinstance(name, str)
    ):
        return None

    line_fields: dict[str, int | None] = {}
    for key in _MENTIONED_STATEMENT_LINE_KEYS:
        valid, line = _required_nullable_strict_int_field(value, key)
        if not valid:
            return None
        line_fields[key] = line

    reference_names = _required_string_list_field(value, "reference_names")
    used_by_names = _required_string_list_field(value, "used_by_names")
    if reference_names is None or used_by_names is None:
        return None

    return {
        "document_id": document_id,
        "document_title": document_title,
        "statement_index": statement_index,
        "name": name,
        "reference_names": reference_names,
        "used_by_names": used_by_names,
        "markdown_start_line": line_fields["markdown_start_line"],
        "markdown_end_line": line_fields["markdown_end_line"],
        "proof_markdown_start_line": line_fields["proof_markdown_start_line"],
        "proof_markdown_end_line": line_fields["proof_markdown_end_line"],
    }


def mentioned_statement_contexts_from_metadata(
    value: object,
) -> tuple[MentionedStatementContext, ...] | None:
    """Validate a non-empty metadata list of mentioned-statement contexts."""

    if not isinstance(value, list) or not value:
        return None

    statements: list[MentionedStatementContext] = []
    for item in value:
        statement = mentioned_statement_context_from_metadata(item)
        if statement is None:
            return None
        statements.append(statement)
    return tuple(statements)


def mentioned_statement_context_to_metadata(
    statement: MentionedStatementContext,
) -> MentionedStatementContext:
    """Return the canonical metadata object or fail for non-canonical input."""

    parsed = mentioned_statement_context_from_metadata(statement)
    if parsed is None:
        raise ValueError("mentioned statement context has non-canonical shape")
    return parsed


def mentioned_statement_contexts_to_metadata(
    statements: Sequence[MentionedStatementContext],
) -> list[MentionedStatementContext]:
    if not statements:
        raise ValueError("mentioned statement contexts have non-canonical shape")
    return [
        mentioned_statement_context_to_metadata(statement) for statement in statements
    ]


def _is_mentioned_statement_context_mapping(
    value: object,
) -> TypeGuard[Mapping[str, object]]:
    return (
        isinstance(value, Mapping)
        and frozenset(value) == _MENTIONED_STATEMENT_CONTEXT_KEYS
    )


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _required_nullable_strict_int_field(
    metadata: Mapping[str, object],
    key: str,
) -> tuple[bool, int | None]:
    value = metadata[key]
    if value is None:
        return True, None
    if _is_strict_int(value):
        return True, value
    return False, None


def _required_string_list_field(
    metadata: Mapping[str, object],
    key: str,
) -> list[str] | None:
    value = metadata[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return list(value)


class StatementContextResult(TypedDict):
    """Full app response for one statement and its source locations."""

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


class StatementMarkdownLocation(TypedDict):
    """Nullable markdown span using persisted offsets and one-based lines."""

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
    """Minimal relationship target exposed in detailed statement responses."""

    document_id: str
    statement_index: int
    citation_id: str
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None


class StatementSearchResult(TypedDict):
    """Compact search response returned to model-facing statement tools."""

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
    """Highlight target for one source span in a statement search artifact."""

    kind: str
    label: str
    page_indices: list[int]
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]


class StatementSearchSourceArtifact(TypedDict):
    """Tool-call source artifact that lets clients highlight statement regions."""

    toolCallId: str | None
    document_id: str
    document_title: str
    statement_index: int
    name: str
    targets: list[StatementSearchSourceTarget]
