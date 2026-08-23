"""Shared validation rules for persisted and draft RAG chunk locations.

Markdown offsets are zero-based half-open spans. Markdown line numbers are
one-based citation metadata, and page indices are zero-based PDF page indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, field_validator

from app.db.sanitization import strip_nul_chars_from_string


class RagSourceOffsetsPayload(TypedDict):
    """Canonical JSON payload for a chunk's optional source offsets."""

    start: int | None
    end: int | None


RagStatementPartKind = Literal["statement", "proof"]
RAG_STATEMENT_PART_ORDER: tuple[RagStatementPartKind, ...] = (
    "statement",
    "proof",
)


class RagStatementPartMembershipPayload(TypedDict):
    """Canonical JSON payload identifying statement parts present in a chunk."""

    statement_index: int
    parts: list[RagStatementPartKind]


class RagStatementPartMembership(BaseModel):
    """One deterministic statement owner and the parts represented by a chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    statement_index: int
    parts: tuple[RagStatementPartKind, ...]

    @field_validator("statement_index", mode="before")
    @classmethod
    def _validate_statement_index(cls, value: object) -> int:
        return strict_nonnegative_int(value)

    @field_validator("parts", mode="before")
    @classmethod
    def _validate_parts(cls, value: object) -> tuple[RagStatementPartKind, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("Statement membership parts must be a list or tuple.")
        parts = tuple(value)
        if not parts:
            raise ValueError("Statement membership parts must not be empty.")
        expected = tuple(part for part in RAG_STATEMENT_PART_ORDER if part in parts)
        if parts != expected:
            raise ValueError(
                "Statement membership parts must be unique and ordered as "
                "statement, proof."
            )
        return parts  # type: ignore[return-value]

    def to_payload(self) -> RagStatementPartMembershipPayload:
        return {
            "statement_index": self.statement_index,
            "parts": list(self.parts),
        }


def validate_statement_part_memberships(
    value: object,
) -> tuple[RagStatementPartMembership, ...] | None:
    """Validate optional canonical membership JSON without guessing legacy parts."""

    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("Statement part memberships must be a list or tuple.")
    memberships = tuple(
        item
        if isinstance(item, RagStatementPartMembership)
        else RagStatementPartMembership.model_validate(item)
        for item in value
    )
    indices = tuple(item.statement_index for item in memberships)
    if indices != tuple(sorted(set(indices))):
        raise ValueError(
            "Statement part memberships must have unique owners ordered by "
            "statement index."
        )
    return memberships


class RAGChunkContractError(ValueError):
    """Raised when RAG chunk data violates the chunk contract."""


def require_non_blank_search_text(
    value: object,
    *,
    chunk_id: str,
    owner: str,
) -> str:
    """Canonicalize required search text at the RAG storage boundary."""

    if isinstance(value, str):
        normalized = strip_nul_chars_from_string(value)
        if normalized.strip():
            return normalized
    raise RAGChunkContractError(
        f"{owner} search_text must be a non-empty persisted value "
        f"for chunk_id={chunk_id!r}."
    )


@dataclass(frozen=True, slots=True)
class RagChunkLocationSpans:
    """Validated optional chunk spans in markdown, citation, and PDF domains."""

    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_start_index: int | None
    page_end_index: int | None

    @classmethod
    def validate(
        cls,
        *,
        chunk_id: str,
        owner: str,
        markdown_start_offset: object,
        markdown_end_offset: object,
        markdown_start_line: object,
        markdown_end_line: object,
        page_start_index: object,
        page_end_index: object,
    ) -> RagChunkLocationSpans:
        start_offset = _validated_field(
            markdown_start_offset,
            field_name="markdown_start_offset",
            chunk_id=chunk_id,
            owner=owner,
            validator=strict_optional_nonnegative_int,
        )
        end_offset = _validated_field(
            markdown_end_offset,
            field_name="markdown_end_offset",
            chunk_id=chunk_id,
            owner=owner,
            validator=strict_optional_nonnegative_int,
        )
        start_line = _validated_field(
            markdown_start_line,
            field_name="markdown_start_line",
            chunk_id=chunk_id,
            owner=owner,
            validator=strict_optional_positive_int,
        )
        end_line = _validated_field(
            markdown_end_line,
            field_name="markdown_end_line",
            chunk_id=chunk_id,
            owner=owner,
            validator=strict_optional_positive_int,
        )
        start_page = _validated_field(
            page_start_index,
            field_name="page_start_index",
            chunk_id=chunk_id,
            owner=owner,
            validator=strict_optional_nonnegative_int,
        )
        end_page = _validated_field(
            page_end_index,
            field_name="page_end_index",
            chunk_id=chunk_id,
            owner=owner,
            validator=strict_optional_nonnegative_int,
        )

        _validate_ordering(
            validate_half_open_range,
            start_offset,
            end_offset,
            start_field="markdown_start_offset",
            end_field="markdown_end_offset",
            chunk_id=chunk_id,
            owner=owner,
        )
        _validate_ordering(
            validate_closed_range,
            start_line,
            end_line,
            start_field="markdown_start_line",
            end_field="markdown_end_line",
            chunk_id=chunk_id,
            owner=owner,
        )
        _validate_ordering(
            validate_closed_range,
            start_page,
            end_page,
            start_field="page_start_index",
            end_field="page_end_index",
            chunk_id=chunk_id,
            owner=owner,
        )
        return cls(
            markdown_start_offset=start_offset,
            markdown_end_offset=end_offset,
            markdown_start_line=start_line,
            markdown_end_line=end_line,
            page_start_index=start_page,
            page_end_index=end_page,
        )


def validate_chunk_location_spans(
    *,
    chunk_id: str,
    owner: str,
    markdown_start_offset: object,
    markdown_end_offset: object,
    markdown_start_line: object,
    markdown_end_line: object,
    page_start_index: object,
    page_end_index: object,
) -> RagChunkLocationSpans:
    """Validate the common location span contract used by drafts and DB rows."""

    return RagChunkLocationSpans.validate(
        chunk_id=chunk_id,
        owner=owner,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        page_start_index=page_start_index,
        page_end_index=page_end_index,
    )


def strict_int(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError("Value must be a strict integer.")


def strict_nonnegative_int(value: object) -> int:
    value = strict_int(value)
    if value < 0:
        raise ValueError("Value must be a nonnegative integer.")
    return value


def strict_optional_nonnegative_int(value: object) -> int | None:
    if value is None:
        return value
    return strict_nonnegative_int(value)


def strict_optional_positive_int(value: object) -> int | None:
    if value is None:
        return value
    value = strict_int(value)
    if value <= 0:
        raise ValueError("Value must be a positive integer.")
    return value


def strict_optional_nonnegative_int_list(value: object) -> tuple[int, ...] | None:
    if value is None:
        return value
    if not isinstance(value, list):
        raise ValueError("Value must be a list of nonnegative integers.")
    return tuple(strict_nonnegative_int(item) for item in value)


def validate_half_open_range(
    start: int | None,
    end: int | None,
    *,
    start_field: str,
    end_field: str,
) -> None:
    if start is not None and end is not None and start >= end:
        raise ValueError(f"{start_field} must be less than {end_field}.")


def validate_closed_range(
    start: int | None,
    end: int | None,
    *,
    start_field: str,
    end_field: str,
) -> None:
    if start is not None and end is not None and start > end:
        raise ValueError(f"{start_field} must be less than or equal to {end_field}.")


def _validated_field(
    value: object,
    *,
    field_name: str,
    chunk_id: str,
    owner: str,
    validator,
) -> int | None:
    try:
        return validator(value)
    except ValueError as exc:
        raise RAGChunkContractError(
            f"{owner} {field_name} violates the chunk location contract "
            f"for chunk_id={chunk_id!r}: {exc}"
        ) from exc


def _validate_ordering(
    validator,
    start: int | None,
    end: int | None,
    *,
    start_field: str,
    end_field: str,
    chunk_id: str,
    owner: str,
) -> None:
    try:
        validator(start, end, start_field=start_field, end_field=end_field)
    except ValueError as exc:
        raise RAGChunkContractError(
            f"{owner} {start_field}/{end_field} violates the chunk location "
            f"contract for chunk_id={chunk_id!r}: {exc}"
        ) from exc
