from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Mapping, TypedDict

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.layout.region_payloads import (
    line_region_list_from_payload,
    pdf_region_list_from_payload,
)


class UsedByReferencePayload(TypedDict, total=False):
    raw: str
    kind: str
    resolved_type: str
    resolution_method: str
    resolution_confidence: str


class UsedByStatementPayload(TypedDict):
    statement_index: int
    references: list[UsedByReferencePayload]


class ReferenceResolverStatementPayload(TypedDict, total=False):
    """Statement payload shape owned by the shared reference resolver."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[Any]
    index: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: list[PdfRegion]
    line_regions: list[LineRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: list[PdfRegion]
    proof_line_regions: list[LineRegion]
    used_by: list[UsedByStatementPayload]


RESOLVER_STATEMENT_FIELDS = frozenset(
    {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
        "index",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "pdf_regions",
        "line_regions",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_pdf_regions",
        "proof_line_regions",
    }
)


def build_reference_resolver_statements(
    statements: Sequence[Mapping[str, Any]],
) -> list[ReferenceResolverStatementPayload]:
    """Project inputs into the statement payload shape owned by the resolver."""
    resolver_statements: list[ReferenceResolverStatementPayload] = []
    for statement in statements:
        resolver_statement: ReferenceResolverStatementPayload = {}
        for key, value in statement.items():
            if key not in RESOLVER_STATEMENT_FIELDS:
                continue
            if key in {"pdf_regions", "proof_pdf_regions"}:
                resolver_statement[key] = pdf_region_list_from_payload(
                    value,
                    field_name=key,
                    context="reference resolver statement",
                )
                continue
            if key in {"line_regions", "proof_line_regions"}:
                resolver_statement[key] = line_region_list_from_payload(
                    value,
                    field_name=key,
                    context="reference resolver statement",
                )
                continue
            resolver_statement[key] = value
        resolver_statements.append(resolver_statement)
    return resolver_statements


__all__ = [
    "ReferenceResolverStatementPayload",
    "RESOLVER_STATEMENT_FIELDS",
    "UsedByReferencePayload",
    "UsedByStatementPayload",
    "build_reference_resolver_statements",
]
