from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID


@dataclass(slots=True, frozen=True)
class StatementIndexRecord:
    id: object
    document_id: UUID
    statement_index: int
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    part_file: str | None
    part_statement_index: int | None
    statement_text: str
    proof_text: str | None
    labels: list[dict[str, str]]
    source_offsets: dict[str, int | None]
    document_offsets: dict[str, int | None]
    highlight_regions: list[dict[str, Any]]
    line_regions: list[dict[str, Any]]
    proof_source_offsets: dict[str, int | None] | None
    proof_document_offsets: dict[str, int | None] | None
    proof_highlight_regions: list[dict[str, Any]]
    proof_line_regions: list[dict[str, Any]]
    equations: list[Any]
    references: list[Any]
    used_by: list[Any]
