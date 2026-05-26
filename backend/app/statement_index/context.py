from __future__ import annotations

from typing import Any

from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.schemas import StatementIndexRecord, StatementSearchRecord

SNIPPET_MAX_CHARS = 320


def statement_display_name(statement: StatementIndexRecord) -> str:
    return require_statement_display_name_from_parts(
        statement.statement_type,
        statement.author_label,
        statement.system_number,
    )


def _snippet(text: str | None) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if len(normalized) <= SNIPPET_MAX_CHARS:
        return normalized
    return f"{normalized[: SNIPPET_MAX_CHARS - 3].rstrip()}..."


def _statement_page_indices(statement: StatementIndexRecord) -> list[int]:
    if statement.page_indices:
        return statement.page_indices
    return statement.proof_page_indices


def _statement_pdf_regions(statement: StatementIndexRecord) -> list[dict[str, Any]]:
    if statement.pdf_regions:
        return statement.pdf_regions
    return statement.proof_pdf_regions


def _statement_line_regions(statement: StatementIndexRecord) -> list[dict[str, Any]]:
    if statement.line_regions:
        return statement.line_regions
    return statement.proof_line_regions


def _statement_markdown_start_line(statement: StatementIndexRecord) -> int | None:
    return (
        statement.markdown_start_line
        if statement.markdown_start_line is not None
        else statement.proof_markdown_start_line
    )


def _statement_markdown_end_line(statement: StatementIndexRecord) -> int | None:
    return (
        statement.markdown_end_line
        if statement.markdown_end_line is not None
        else statement.proof_markdown_end_line
    )


def _aliases(statement: StatementIndexRecord) -> list[str]:
    aliases: list[str] = []
    for value in (
        statement_display_name(statement),
        statement.author_label,
        statement.system_number,
        *[
            label.get("label")
            for label in statement.labels
            if isinstance(label.get("label"), str)
        ],
    ):
        if isinstance(value, str) and value and value not in aliases:
            aliases.append(value)
    return aliases


def statement_context(
    statement: StatementIndexRecord,
    *,
    matched_parts: list[str] | None = None,
    coverage: float | None = None,
) -> dict[str, Any]:
    display_name = statement_display_name(statement)
    payload: dict[str, Any] = {
        "document_id": str(statement.document_id),
        "statement_index": statement.statement_index,
        "name": display_name,
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "labels": statement.labels,
        "aliases": _aliases(statement),
        "references": statement.references,
        "used_by": statement.used_by,
        "markdown_start_line": _statement_markdown_start_line(statement),
        "markdown_end_line": _statement_markdown_end_line(statement),
        "page_indices": _statement_page_indices(statement),
        "pdf_regions": _statement_pdf_regions(statement),
        "line_regions": _statement_line_regions(statement),
        "snippet": _snippet(statement.statement_text or statement.proof_text),
    }
    if matched_parts is not None:
        payload["matched_parts"] = matched_parts
    if coverage is not None:
        payload["coverage"] = round(coverage, 4)
    return payload


def _statement_citation_id(statement: StatementIndexRecord) -> str:
    return f"{statement.document_id}:statement:{statement.statement_index}"


def _statement_relationship(statement: StatementIndexRecord) -> dict[str, Any]:
    return {
        "document_id": str(statement.document_id),
        "statement_index": statement.statement_index,
        "citation_id": _statement_citation_id(statement),
        "name": statement_display_name(statement),
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
    }


def statement_search_result(record: StatementSearchRecord) -> dict[str, Any]:
    statement = record.statement
    return {
        "document_id": str(statement.document_id),
        "document_title": record.document_title,
        "statement_id": str(statement.id),
        "statement_index": statement.statement_index,
        "citation_id": _statement_citation_id(statement),
        "name": statement_display_name(statement),
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "labels": statement.labels,
        "aliases": _aliases(statement),
        "statement": statement.statement_text,
        "proof": statement.proof_text,
        "markdown_start_offset": statement.markdown_start_offset,
        "markdown_end_offset": statement.markdown_end_offset,
        "markdown_start_line": statement.markdown_start_line,
        "markdown_end_line": statement.markdown_end_line,
        "page_start_index": statement.page_start_index,
        "page_end_index": statement.page_end_index,
        "page_indices": statement.page_indices,
        "pdf_regions": statement.pdf_regions,
        "line_regions": statement.line_regions,
        "proof_markdown_start_offset": statement.proof_markdown_start_offset,
        "proof_markdown_end_offset": statement.proof_markdown_end_offset,
        "proof_markdown_start_line": statement.proof_markdown_start_line,
        "proof_markdown_end_line": statement.proof_markdown_end_line,
        "proof_page_start_index": statement.proof_page_start_index,
        "proof_page_end_index": statement.proof_page_end_index,
        "proof_page_indices": statement.proof_page_indices,
        "proof_pdf_regions": statement.proof_pdf_regions,
        "proof_line_regions": statement.proof_line_regions,
        "equations": statement.equations,
        "references": [
            _statement_relationship(reference) for reference in record.references
        ],
        "used_by": [_statement_relationship(source) for source in record.used_by],
        "match_score": round(record.match_score, 4),
        "matched_fields": record.matched_fields,
    }
