"""Resolve prose mentions like `Theorem 1.2` to indexed statements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.context import statement_display_name
from app.statement_index.normalization import (
    normalize_statement_label_candidates,
    normalize_statement_type_with_typos,
)
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    StatementIndexRecord,
)
from app.statement_index.types import MentionedStatementSnapshot

MAX_MENTIONED_STATEMENTS = 5
_MENTION_RE = re.compile(
    r"(?=(?<![A-Za-z0-9_])"
    r"([A-Za-z]{2,24})\.?"
    r"\s+"
    r"([A-Za-z0-9]+(?:[.\-:][A-Za-z0-9]+)*))",
    re.IGNORECASE,
)
_TERMINATING_BOUNDARY_CHARS = frozenset(".,;?!)]}")
_POSSESSIVE_APOSTROPHES = frozenset("'’")
_ROMAN_NUMERAL_RE = re.compile(
    r"M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _MentionName:
    raw_type: str
    raw_label: str
    fallback_base_label: str | None = None


@dataclass(frozen=True)
class _ParenthesizedSuffix:
    raw_text: str
    content: str
    end_index: int


@dataclass(frozen=True)
class _InvalidMentionSuffix:
    pass


_INVALID_MENTION_SUFFIX = _InvalidMentionSuffix()


async def resolve_mentioned_statement_context(
    *,
    session: AsyncSession,
    document_id: UUID,
    text: str,
    limit: int = MAX_MENTIONED_STATEMENTS,
) -> tuple[MentionedStatementSnapshot, ...]:
    """Return canonical statement contexts mentioned in document-local prose."""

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
        mention_name = _mention_name_from_match(text, match)
        if mention_name is None:
            continue
        named_query = _parse_mentioned_statement_name(
            raw_type=mention_name.raw_type,
            raw_label=mention_name.raw_label,
            fallback_base_label=mention_name.fallback_base_label,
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


def _mention_name_from_match(
    text: str,
    match: re.Match[str],
) -> _MentionName | None:
    raw_type = match.group(1)
    base_label = match.group(2)
    end_index = match.end(2)
    raw_label = base_label
    fallback_base_label = None

    # Mention auto-detection intentionally accepts at most one parenthesized
    # suffix; a second group is rejected later by the label boundary check.
    parenthesized_suffix = _single_parenthesized_suffix_after_label(text, end_index)
    if isinstance(parenthesized_suffix, _InvalidMentionSuffix):
        return None
    if parenthesized_suffix is not None:
        raw_label += parenthesized_suffix.raw_text
        end_index = parenthesized_suffix.end_index
        if _is_allowed_subpart(parenthesized_suffix.content):
            fallback_base_label = base_label

    possessive_end_index = _possessive_suffix_end_index(text, end_index)
    if isinstance(possessive_end_index, _InvalidMentionSuffix):
        return None
    if possessive_end_index is not None:
        end_index = possessive_end_index

    if not _accepted_label_boundary(text, end_index):
        return None

    return _MentionName(
        raw_type=raw_type,
        raw_label=raw_label,
        fallback_base_label=fallback_base_label,
    )


def _single_parenthesized_suffix_after_label(
    text: str,
    index: int,
) -> _ParenthesizedSuffix | _InvalidMentionSuffix | None:
    if index >= len(text):
        return None

    cursor = index
    if text[cursor].isspace():
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "(":
            return None
    elif text[cursor] != "(":
        return None

    content_start = cursor + 1
    content_end = content_start
    while content_end < len(text) and text[content_end].isalnum():
        content_end += 1
    if (
        content_end == content_start
        or content_end >= len(text)
        or text[content_end] != ")"
    ):
        return _INVALID_MENTION_SUFFIX

    return _ParenthesizedSuffix(
        raw_text=text[index : content_end + 1],
        content=text[content_start:content_end],
        end_index=content_end + 1,
    )


def _possessive_suffix_end_index(
    text: str,
    index: int,
) -> int | _InvalidMentionSuffix | None:
    if index >= len(text) or text[index] not in _POSSESSIVE_APOSTROPHES:
        return None
    suffix_end_index = index + 2
    if (
        index + 1 >= len(text)
        or text[index + 1].lower() != "s"
        or not _accepted_label_boundary(text, suffix_end_index)
    ):
        return _INVALID_MENTION_SUFFIX
    return suffix_end_index


def _accepted_label_boundary(text: str, index: int) -> bool:
    if index >= len(text):
        return True
    character = text[index]
    return character.isspace() or character in _TERMINATING_BOUNDARY_CHARS


def _is_allowed_subpart(content: str) -> bool:
    if content.isdigit():
        return True
    if len(content) == 1 and content.isalpha():
        return True
    return bool(_ROMAN_NUMERAL_RE.fullmatch(content))


def _parse_mentioned_statement_name(
    *,
    raw_type: str,
    raw_label: str,
    fallback_base_label: str | None = None,
) -> tuple[str, tuple[tuple[str, ...], ...]] | None:
    """Normalize a prose mention into exact label groups for lookup."""

    normalized_type = normalize_statement_type_with_typos(raw_type)
    if normalized_type is None:
        return None

    normalized_label_groups = []
    seen_label_groups: set[tuple[str, ...]] = set()
    for label in (raw_label, fallback_base_label):
        if label is None:
            continue
        normalized_labels = normalize_statement_label_candidates(label)
        if not normalized_labels or normalized_labels in seen_label_groups:
            continue
        seen_label_groups.add(normalized_labels)
        normalized_label_groups.append(normalized_labels)

    if not normalized_label_groups:
        return None
    return normalized_type, tuple(normalized_label_groups)


def _first_exact_label_match(
    records: Sequence[DocumentStatementIndexRecord],
    named_query: tuple[str, tuple[tuple[str, ...], ...]],
) -> DocumentStatementIndexRecord | None:
    normalized_type, normalized_label_groups = named_query
    for normalized_labels in normalized_label_groups:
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
) -> MentionedStatementSnapshot:
    statement = record.statement
    return MentionedStatementSnapshot(
        document_id=str(statement.document_id),
        document_title=record.document_title,
        statement_index=statement.statement_index,
        name=statement_display_name(statement),
        reference_names=tuple(
            _relationship_names(
                statement.references,
                by_index=by_index,
                source_statement=statement,
                field_name="references",
            )
        ),
        used_by_names=tuple(
            _relationship_names(
                statement.used_by,
                by_index=by_index,
                source_statement=statement,
                field_name="used_by",
            )
        ),
        markdown_start_line=statement.markdown_start_line,
        markdown_end_line=statement.markdown_end_line,
        proof_markdown_start_line=statement.proof_markdown_start_line,
        proof_markdown_end_line=statement.proof_markdown_end_line,
    )


def _relationship_names(
    statement_indices: Sequence[int],
    *,
    by_index: dict[int, StatementIndexRecord],
    source_statement: StatementIndexRecord,
    field_name: str,
) -> list[str]:
    names: list[str] = []
    for statement_index in statement_indices:
        statement = by_index.get(statement_index)
        if statement is None:
            raise StatementIndexContractError(
                "Statement relationship pointer does not resolve for "
                f"document_id={source_statement.document_id!s}, "
                f"statement_index={source_statement.statement_index}, "
                f"field={field_name}, target_statement_index={statement_index}."
            )
        names.append(statement_display_name(statement))
    return names
