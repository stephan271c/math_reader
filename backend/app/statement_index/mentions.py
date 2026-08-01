"""Resolve prose mentions like `Theorem 1.2` to indexed statements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import logging
import re
from typing import Generic, TypeVar
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.context import statement_display_name
from app.statement_index.normalization import (
    is_plausible_statement_type_surface,
    match_statement_type,
    normalize_statement_label_variants,
)
from app.statement_index.resolution import (
    ParsedStatementName,
    StatementNameRegistryEntry,
    StatementNameResolution,
    resolve_statement_name,
    statement_name_identifiers,
    statement_name_registry_entry,
)
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    StatementIndexRecord,
    statement_source_span_lines,
)
from app.statement_index.types import MentionedStatementSnapshot

MAX_MENTIONED_STATEMENTS = 5
MAX_STATEMENT_RANGE_EXPANSION = 8
_MENTION_RE = re.compile(
    r"(?=(?<![A-Za-z0-9_])"
    r"([A-Za-z]{2,24})\.?"
    r"\s+"
    r"([A-Za-z0-9]+(?:[.\-:][A-Za-z0-9]+)*))",
    re.IGNORECASE,
)
_NUMERIC_LOCATOR_PATTERN = r"\d+(?:\.\d+)*"
_TYPED_NUMERIC_START_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?P<type>[A-Za-z]{{2,24}})\.?\s+"
    rf"(?P<label>{_NUMERIC_LOCATOR_PATTERN})",
    re.IGNORECASE,
)
_RANGE_CONTINUATION_RE = re.compile(
    rf"\s*[-–—]\s*(?P<label>{_NUMERIC_LOCATOR_PATTERN})"
)
_LIST_CONTINUATION_RE = re.compile(
    rf"(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
    rf"(?:(?P<type>[A-Za-z]{{2,24}})\.?\s+)?"
    rf"(?P<label>{_NUMERIC_LOCATOR_PATTERN})",
    re.IGNORECASE,
)
_TERMINATING_BOUNDARY_CHARS = frozenset(".,;?!)]}")
_POSSESSIVE_APOSTROPHES = frozenset("'’")
_ROMAN_NUMERAL_RE = re.compile(
    r"M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})",
    re.IGNORECASE,
)
_FALLBACK_METHODS = frozenset(
    {
        "type_typo",
        "unique_label_fallback",
        "parent_label_fallback",
        "duplicate_fallback",
    }
)
logger = logging.getLogger(__name__)
_ARTICLE_PREFIXES = frozenset({"a", "an", "the"})
_NON_LOCATOR_WORDS = frozenset(
    {"a", "an", "and", "for", "from", "in", "of", "or", "the"}
)
TargetT = TypeVar("TargetT")


@dataclass(frozen=True, slots=True)
class ResolvedStatementNameOccurrence(Generic[TargetT]):
    """One source occurrence paired with its canonical registry resolution."""

    start: int
    end: int
    overlap_group: str | None
    resolution: StatementNameResolution[TargetT]

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("Statement occurrence must have a non-empty span.")


def python_span_to_utf16(
    text: str,
    *,
    start: int,
    end: int,
) -> tuple[int, int]:
    """Convert one valid Python code-point span to JavaScript UTF-16 offsets."""

    if start < 0 or end <= start or end > len(text):
        raise ValueError("Python source span must be non-empty and inside the text.")
    start_utf16 = sum(2 if ord(character) > 0xFFFF else 1 for character in text[:start])
    span_length_utf16 = sum(
        2 if ord(character) > 0xFFFF else 1 for character in text[start:end]
    )
    return start_utf16, start_utf16 + span_length_utf16


@dataclass(frozen=True, slots=True)
class ParsedStatementNameOccurrence:
    """One valid parsed query anchored to its source-text occurrence."""

    query: ParsedStatementName
    start: int
    end: int
    overlap_group: str | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("Parsed statement occurrence must have a non-empty span.")
        if not self.query.raw_name:
            raise ValueError("Parsed statement occurrence must retain its raw name.")

    @property
    def raw_type(self) -> str | None:
        """Expose the existing parser-facing query field."""

        return self.query.raw_type

    @property
    def raw_label(self) -> str:
        """Expose the existing parser-facing query field."""

        return self.query.raw_label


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
    registry = statement_name_registry_from_document_records(records)
    for occurrence in resolve_statement_name_occurrences(text, registry):
        resolution = occurrence.resolution
        _log_resolution_fallback(resolution.to_metadata())
        record = resolution.target
        statement_index = record.statement.statement_index
        if statement_index in seen_statement_indices:
            continue
        seen_statement_indices.add(statement_index)
        matches.append(record)
        if len(matches) >= limit:
            break
    return matches


def statement_name_registry_from_document_records(
    records: Sequence[DocumentStatementIndexRecord],
) -> tuple[StatementNameRegistryEntry[DocumentStatementIndexRecord], ...]:
    """Build the canonical resolver registry for detached document records."""

    return tuple(
        statement_name_registry_entry(
            target=record,
            statement_index=record.statement.statement_index,
            statement_type=record.statement.statement_type,
            display_name=statement_display_name(record.statement),
            author_label=record.statement.author_label,
            system_number=record.statement.system_number,
            identifiers=statement_name_identifiers(record.statement.labels),
        )
        for record in records
    )


def resolve_statement_name_occurrences(
    text: str,
    registry: tuple[StatementNameRegistryEntry[TargetT], ...],
) -> tuple[ResolvedStatementNameOccurrence[TargetT], ...]:
    """Resolve every parsed source occurrence without UI/model deduplication."""

    if not text or not registry:
        return ()

    parsed_mentions = list(parse_statement_name_mentions(text))
    typed_surfaces = {
        (mention.start, mention.end, text[mention.start : mention.end].casefold())
        for mention in parsed_mentions
    }
    parsed_mentions.extend(
        mention
        for mention in _exact_untyped_display_name_mentions(text, registry)
        if (
            mention.start,
            mention.end,
            text[mention.start : mention.end].casefold(),
        )
        not in typed_surfaces
    )
    parsed_mentions.sort(key=lambda item: (item.start, -item.end))

    occurrences: list[ResolvedStatementNameOccurrence[TargetT]] = []
    for parsed_occurrence in parsed_mentions:
        resolution = resolve_statement_name(parsed_occurrence.query, registry)
        if resolution is None:
            continue
        occurrences.append(
            ResolvedStatementNameOccurrence(
                start=parsed_occurrence.start,
                end=parsed_occurrence.end,
                overlap_group=parsed_occurrence.overlap_group,
                resolution=resolution,
            )
        )
    return tuple(occurrences)


def _exact_untyped_display_name_mentions(
    text: str,
    registry: tuple[StatementNameRegistryEntry[TargetT], ...],
) -> list[ParsedStatementNameOccurrence]:
    """Find exact display names that the typed prose grammar cannot discover."""

    mentions: list[ParsedStatementNameOccurrence] = []
    seen_names: set[str] = set()
    for entry in registry:
        if entry.canonical_type is not None or not entry.display_name:
            continue
        display_name_atoms = entry.display_name.split()
        normalized_name = " ".join(atom.casefold() for atom in display_name_atoms)
        if not normalized_name or normalized_name in seen_names:
            continue
        seen_names.add(normalized_name)
        pattern = r"\s+".join(re.escape(atom) for atom in display_name_atoms)
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            start, end = match.span()
            if start > 0 and re.match(r"[A-Za-z0-9_]", text[start - 1]):
                continue
            if end < len(text) and re.match(r"[A-Za-z0-9_]", text[end]):
                continue
            mentions.append(
                ParsedStatementNameOccurrence(
                    query=ParsedStatementName(
                        raw_type=None,
                        raw_label=match.group(0),
                        raw_name=match.group(0),
                    ),
                    start=start,
                    end=end,
                )
            )
    return mentions


def parse_statement_name_mentions(
    text: str,
) -> tuple[ParsedStatementNameOccurrence, ...]:
    """Parse bounded typed groups before ordinary statement-name mentions."""

    grouped, occupied = _grouped_numeric_mentions(text)
    mentions = list(grouped)
    for match in _MENTION_RE.finditer(text):
        start = match.start(1)
        if any(left <= start < right for left, right in occupied):
            continue
        raw_type = match.group(1)
        if _article_prefixed_surface(text, start=start, raw_type=raw_type):
            continue
        if not _admitted_occurrence_type(raw_type, match.group(2)):
            continue
        occurrence = _typed_occurrence_from_match(text, match)
        if occurrence is not None:
            mentions.append(occurrence)
    mentions.sort(key=lambda item: (item.start, item.end))
    return tuple(mentions)


def _grouped_numeric_mentions(
    text: str,
) -> tuple[list[ParsedStatementNameOccurrence], list[tuple[int, int]]]:
    mentions: list[ParsedStatementNameOccurrence] = []
    occupied: list[tuple[int, int]] = []
    cursor_floor = 0
    for start_match in _TYPED_NUMERIC_START_RE.finditer(text):
        if start_match.start() < cursor_floor:
            continue
        raw_type = start_match.group("type")
        type_match = match_statement_type(raw_type)
        if (
            type_match is None
            or type_match.method == "type_typo"
            or _article_prefixed_surface(
                text,
                start=start_match.start("type"),
                raw_type=raw_type,
            )
        ):
            continue

        first_label = start_match.group("label")
        range_match = _RANGE_CONTINUATION_RE.match(text, start_match.end("label"))
        if range_match is not None:
            expanded = _expanded_simple_range(first_label, range_match.group("label"))
            if expanded is None:
                cursor_floor = range_match.end()
                occupied.append((start_match.start(), range_match.end()))
                continue
            group_id = f"{start_match.start()}:{range_match.end()}"
            for label in expanded:
                occurrence = _typed_statement_name_occurrence(
                    raw_type=raw_type,
                    raw_label=label,
                    start=start_match.start(),
                    end=range_match.end(),
                    overlap_group=group_id,
                )
                if occurrence is not None:
                    mentions.append(occurrence)
            occupied.append((start_match.start(), range_match.end()))
            cursor_floor = range_match.end()
            continue

        first_occurrence = _typed_statement_name_occurrence(
            raw_type=raw_type,
            raw_label=first_label,
            start=start_match.start(),
            end=start_match.end("label"),
        )
        if first_occurrence is None:
            continue
        atoms = [first_occurrence]
        cursor = start_match.end("label")
        while (continuation := _LIST_CONTINUATION_RE.match(text, cursor)) is not None:
            repeated_type = continuation.group("type")
            atom_type = repeated_type or raw_type
            if repeated_type is not None:
                repeated_match = match_statement_type(repeated_type)
                if (
                    repeated_match is None
                    or repeated_match.method == "type_typo"
                    or repeated_match.canonical_type != type_match.canonical_type
                ):
                    break
                atom_start = continuation.start("type")
            else:
                atom_start = continuation.start("label")
            occurrence = _typed_statement_name_occurrence(
                raw_type=atom_type,
                raw_label=continuation.group("label"),
                start=atom_start,
                end=continuation.end("label"),
            )
            if occurrence is None:
                break
            atoms.append(occurrence)
            cursor = continuation.end("label")
        if len(atoms) < 2:
            continue
        group_id = f"{start_match.start()}:{cursor}"
        mentions.extend(replace(atom, overlap_group=group_id) for atom in atoms)
        occupied.append((start_match.start(), cursor))
        cursor_floor = cursor
    return mentions, occupied


def _expanded_simple_range(start: str, end: str) -> tuple[str, ...] | None:
    if not start.isdigit() or not end.isdigit():
        return None
    first = int(start)
    last = int(end)
    count = last - first + 1
    if count < 2 or count > MAX_STATEMENT_RANGE_EXPANSION:
        return None
    return tuple(str(value) for value in range(first, last + 1))


def _article_prefixed_surface(text: str, *, start: int, raw_type: str) -> bool:
    if raw_type.casefold() in _ARTICLE_PREFIXES:
        return True
    prefix = text[:start].rstrip()
    previous = re.search(r"([A-Za-z]+)$", prefix)
    return bool(previous and previous.group(1).casefold() in _ARTICLE_PREFIXES)


def _admitted_occurrence_type(raw_type: str, raw_label: str) -> bool:
    if raw_label.casefold().rstrip(".") in _NON_LOCATOR_WORDS:
        return False
    if raw_type.casefold() == "statement" or match_statement_type(raw_type) is not None:
        return True
    return any(character.isdigit() for character in raw_label) and (
        is_plausible_statement_type_surface(raw_type)
    )


def _typed_occurrence_from_match(
    text: str,
    match: re.Match[str],
) -> ParsedStatementNameOccurrence | None:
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

    return _typed_statement_name_occurrence(
        raw_type=raw_type,
        raw_label=raw_label,
        parent_label=fallback_base_label,
        start=match.start(1),
        end=end_index,
    )


def _typed_statement_name_occurrence(
    *,
    raw_type: str,
    raw_label: str,
    start: int,
    end: int,
    parent_label: str | None = None,
    overlap_group: str | None = None,
) -> ParsedStatementNameOccurrence | None:
    query = _parse_mentioned_statement_name(
        raw_type=raw_type,
        raw_label=raw_label,
        fallback_base_label=parent_label,
    )
    if query is None:
        return None
    return ParsedStatementNameOccurrence(
        query=query,
        start=start,
        end=end,
        overlap_group=overlap_group,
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
) -> ParsedStatementName | None:
    """Normalize a prose mention without resolving its type globally."""

    if not _admitted_occurrence_type(raw_type, raw_label):
        return None
    if not normalize_statement_label_variants(
        raw_label,
        parent_label=fallback_base_label,
    ):
        return None
    return ParsedStatementName(
        raw_type=raw_type,
        raw_label=raw_label,
        parent_label=fallback_base_label,
        raw_name=f"{raw_type} {raw_label}",
    )


def _log_resolution_fallback(metadata: dict[str, object]) -> None:
    if metadata["method"] not in _FALLBACK_METHODS:
        return
    logger.info(
        "statement_name_resolution_fallback",
        extra={
            "statement_name_consumer": "prose_mention",
            "statement_name_resolution": metadata,
        },
    )


def _mentioned_statement_context(
    record: DocumentStatementIndexRecord,
    *,
    by_index: dict[int, StatementIndexRecord],
) -> MentionedStatementSnapshot:
    statement = record.statement
    markdown_start_line, markdown_end_line = statement_source_span_lines(
        statement.source_span
    )
    proof_markdown_start_line, proof_markdown_end_line = statement_source_span_lines(
        statement.proof_source_span
    )
    return MentionedStatementSnapshot(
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
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        proof_markdown_start_line=proof_markdown_start_line,
        proof_markdown_end_line=proof_markdown_end_line,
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
