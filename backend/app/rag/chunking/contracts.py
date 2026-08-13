from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, InstanceOf, field_validator


@dataclass(slots=True, frozen=True)
class RAGChunkingConfig:
    """Validated chunking limits recorded in the RAG chunking manifest."""

    max_chars: int = 4_000
    min_chunk_chars: int = 1_000

    def __post_init__(self) -> None:
        self._validate_int("max_chars", self.max_chars)
        self._validate_int("min_chunk_chars", self.min_chunk_chars)
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must be non-negative")

    @staticmethod
    def _validate_int(field_name: str, value: int) -> None:
        if type(value) is not int:
            raise TypeError(f"{field_name} must be an int")

    def to_manifest_config(self) -> dict[str, int]:
        """Return the stable config payload stored with generated chunks."""

        return {
            "max_chars": self.max_chars,
            "min_chunk_chars": self.min_chunk_chars,
        }


class RagChunkerSnapshot(BaseModel):
    """Chunker implementation and canonical configuration for one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    config: InstanceOf[RAGChunkingConfig]


class RagStatementSpanMatchCounts(BaseModel):
    """Counts for every statement-span classification emitted by chunking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    exact: int = Field(ge=0)
    compact_whitespace: int = Field(ge=0)
    fuzzy: int = Field(ge=0)
    partial: int = Field(ge=0)
    mismatch: int = Field(ge=0)
    invalid_offsets: int = Field(ge=0)

    @field_validator("*", mode="before")
    @classmethod
    def _validate_strict_count(cls, value: object) -> object:
        return _strict_nonnegative_int(value)


class RagSkippedStatementSpanExample(BaseModel):
    """One rejected statement span retained for manifest diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    statement_index: int = Field(ge=0)
    name: str
    kind: Literal[
        "partial",
        "mismatch",
        "invalid_offsets",
    ]
    span_length: int | None = Field(default=None, ge=0)
    statement_length: int = Field(ge=0)
    reason: str | None = None
    len_ratio: float | None = None
    char_similarity: float | None = None
    token_precision: float | None = None
    token_recall: float | None = None

    @field_validator("statement_index", "statement_length", mode="before")
    @classmethod
    def _validate_strict_nonnegative_int(cls, value: object) -> object:
        return _strict_nonnegative_int(value)

    @field_validator("span_length", mode="before")
    @classmethod
    def _validate_strict_optional_span_length(cls, value: object) -> object:
        if value is None:
            return value
        return _strict_nonnegative_int(value)


class RagStatementSpanValidationSnapshot(BaseModel):
    """Run-level statement-span validation diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_kind_counts: RagStatementSpanMatchCounts
    skipped_examples: tuple[RagSkippedStatementSpanExample, ...]

    @property
    def accepted_count(self) -> int:
        counts = self.match_kind_counts
        return counts.exact + counts.compact_whitespace + counts.fuzzy

    @property
    def skipped_count(self) -> int:
        counts = self.match_kind_counts
        return counts.partial + counts.mismatch + counts.invalid_offsets

    def to_manifest_metadata(self) -> dict[str, Any]:
        """Project canonical diagnostics into the persisted manifest shape."""

        return {
            "accepted_count": self.accepted_count,
            "skipped_count": self.skipped_count,
            "match_kind_counts": self.match_kind_counts.model_dump(mode="json"),
            "skipped_examples": [
                example.model_dump(mode="json") for example in self.skipped_examples
            ],
        }


class RagLocationAtomSizeDistribution(BaseModel):
    """Bounded histogram of protected atom lengths in Markdown characters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    up_to_100: int = Field(default=0, ge=0)
    from_101_to_500: int = Field(default=0, ge=0)
    from_501_to_1000: int = Field(default=0, ge=0)
    from_1001_to_4000: int = Field(default=0, ge=0)
    over_4000: int = Field(default=0, ge=0)

    @field_validator("*", mode="before")
    @classmethod
    def _validate_strict_count(cls, value: object) -> object:
        return _strict_nonnegative_int(value)


class RagLocationAtomDiagnosticsSnapshot(BaseModel):
    """Run-level counts for independently protected location atoms."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    canonical_atom_count: int = Field(default=0, ge=0)
    best_effort_atom_count: int = Field(default=0, ge=0)
    statement_atom_count: int = Field(default=0, ge=0)
    proof_atom_count: int = Field(default=0, ge=0)
    multi_atom_row_count: int = Field(default=0, ge=0)
    oversized_contiguous_atom_count: int = Field(default=0, ge=0)
    protected_gap_chars_avoided: int = Field(default=0, ge=0)
    size_distribution: RagLocationAtomSizeDistribution = Field(
        default_factory=RagLocationAtomSizeDistribution
    )

    @field_validator(
        "canonical_atom_count",
        "best_effort_atom_count",
        "statement_atom_count",
        "proof_atom_count",
        "multi_atom_row_count",
        "oversized_contiguous_atom_count",
        "protected_gap_chars_avoided",
        mode="before",
    )
    @classmethod
    def _validate_strict_count(cls, value: object) -> object:
        return _strict_nonnegative_int(value)

    @classmethod
    def empty(cls) -> RagLocationAtomDiagnosticsSnapshot:
        """Return the canonical empty snapshot used by compatibility callers."""

        return cls()

    def to_manifest_metadata(self) -> dict[str, Any]:
        """Project atom diagnostics into the persisted manifest shape."""

        return self.model_dump(mode="json")


def _strict_nonnegative_int(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Value must be a strict integer.")
    if value < 0:
        raise ValueError("Value must be a nonnegative integer.")
    return value
