"""Shared validation rules for persisted and draft RAG chunk locations.

Markdown offsets are zero-based half-open spans. Markdown line numbers are
one-based citation metadata, and page indices are zero-based PDF page indices.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, field_validator

from app.db.sanitization import strip_nul_chars_from_string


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


def strict_int(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError("Value must be a strict integer.")


def strict_nonnegative_int(value: object) -> int:
    value = strict_int(value)
    if value < 0:
        raise ValueError("Value must be a nonnegative integer.")
    return value
