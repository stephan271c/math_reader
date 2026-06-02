from __future__ import annotations

from collections.abc import Sequence
import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.types import MentionedStatementContext
from app.statement_index.context import statement_display_name
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    StatementIndexRecord,
)
from app.statement_index.service import (
    _normalize_statement_label_candidates,
    _normalize_statement_type_with_typos,
)

MAX_MENTIONED_STATEMENTS = 5
_MENTION_RE = re.compile(
    r"(?=(?<![A-Za-z0-9_])"
    r"([A-Za-z]{2,24})\.?"
    r"\s+"
    r"([A-Za-z0-9]+(?:[.\-:][A-Za-z0-9]+)*(?:\([A-Za-z0-9]+\))*))",
    re.IGNORECASE,
)


async def resolve_mentioned_statement_context(
    *,
    session: AsyncSession,
    document_id: UUID,
    text: str,
    limit: int = MAX_MENTIONED_STATEMENTS,
) -> tuple[MentionedStatementContext, ...]:
    if limit <= 0 or not text.strip():
        return ()

    records = await StatementIndexRepository(session).list_document_statement_records(
        document_id=document_id,
    )
    if not records:
        return ()

    matched_records = _matched_records_in_text(text, records, limit=limit)
    if not matched_records:
        return ()

    by_index = {
        record.statement.statement_index: record.statement for record in records
    }
    return tuple(
        _mentioned_statement_context(record, by_index=by_index)
        for record in matched_records
    )


def _matched_records_in_text(
    text: str,
    records: Sequence[DocumentStatementIndexRecord],
    *,
    limit: int,
) -> list[DocumentStatementIndexRecord]:
    matches: list[DocumentStatementIndexRecord] = []
    seen_statement_indices: set[int] = set()
    for match in _MENTION_RE.finditer(text):
        named_query = _parse_mentioned_statement_name(
            raw_type=match.group(1),
            raw_label=match.group(2),
        )
        if named_query is None:
            continue
        record = _first_exact_label_match(records, named_query)
        if record is None:
            continue
        statement_index = record.statement.statement_index
        if statement_index in seen_statement_indices:
            continue
        seen_statement_indices.add(statement_index)
        matches.append(record)
        if len(matches) >= limit:
            break
    return matches


def _parse_mentioned_statement_name(
    *,
    raw_type: str,
    raw_label: str,
) -> tuple[str, tuple[str, ...]] | None:
    normalized_type = _normalize_statement_type_with_typos(raw_type)
    normalized_labels = _normalize_statement_label_candidates(raw_label)
    if normalized_type is None or not normalized_labels:
        return None
    return normalized_type, normalized_labels


def _first_exact_label_match(
    records: Sequence[DocumentStatementIndexRecord],
    named_query: tuple[str, tuple[str, ...]],
) -> DocumentStatementIndexRecord | None:
    normalized_type, normalized_labels = named_query
    for record in records:
        for label in record.statement.labels:
            if (
                label.get("type") == normalized_type
                and label.get("label") in normalized_labels
            ):
                return record
    return None


def _mentioned_statement_context(
    record: DocumentStatementIndexRecord,
    *,
    by_index: dict[int, StatementIndexRecord],
) -> MentionedStatementContext:
    statement = record.statement
    return {
        "document_id": str(statement.document_id),
        "document_title": record.document_title,
        "statement_index": statement.statement_index,
        "name": statement_display_name(statement),
        "reference_names": _relationship_names(statement.references, by_index=by_index),
        "used_by_names": _relationship_names(statement.used_by, by_index=by_index),
        "markdown_start_line": statement.markdown_start_line,
        "markdown_end_line": statement.markdown_end_line,
        "proof_markdown_start_line": statement.proof_markdown_start_line,
        "proof_markdown_end_line": statement.proof_markdown_end_line,
    }


def _relationship_names(
    statement_indices: Sequence[int],
    *,
    by_index: dict[int, StatementIndexRecord],
) -> list[str]:
    names: list[str] = []
    for statement_index in statement_indices:
        statement = by_index.get(statement_index)
        if statement is None:
            continue
        names.append(statement_display_name(statement))
    return names
