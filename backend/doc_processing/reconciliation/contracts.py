"""Typed output of the deterministic TeX/LLM/OCR reconciliation pass."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

from doc_processing.statement_span_validation import StatementSpanValidation
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import ProofOwnershipResolution

if TYPE_CHECKING:
    from doc_processing.extraction.contracts import FlattenedStatementPayload


RECONCILIATION_SCHEMA_VERSION = 3
RECONCILIATION_POLICY_VERSION = "deterministic-union-v1"

StatementDecisionKind = Literal[
    "matched", "recovered", "ambiguous", "unmatched", "invalid"
]
ProofDecisionKind = Literal[
    "attached",
    "already_complete",
    "ambiguous",
    "unmatched",
    "before_owner",
    "statement_overlap",
    "attachment_conflict",
    "owner_not_represented",
]


@dataclass(frozen=True, slots=True)
class _CanonicalStatementLocation:
    """One accepted OCR span plus its single admission-time classification."""

    span: TextSpan
    validation: StatementSpanValidation
    source_span: TextSpan | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationPolicy:
    """Precision thresholds; changing recovery only changes union admission."""

    automatic_recovery_enabled: bool = False
    duplicate_min_composite: float = 0.86
    duplicate_min_recall: float = 0.92
    duplicate_min_precision: float = 0.82
    duplicate_min_order: float = 0.78
    duplicate_min_char: float = 0.76
    duplicate_min_length_ratio: float = 0.72
    duplicate_max_length_ratio: float = 1.35
    duplicate_ambiguity_margin: float = 0.025
    location_min_composite: float = 0.90
    location_min_recall: float = 0.94
    location_min_precision: float = 0.90
    location_min_order: float = 0.84
    location_min_char: float = 0.80
    location_min_length_ratio: float = 0.82
    location_max_length_ratio: float = 1.22
    location_ambiguity_margin: float = 0.035
    proof_min_composite: float = 0.88
    proof_min_recall: float = 0.92
    proof_min_precision: float = 0.88
    proof_min_order: float = 0.80
    proof_min_char: float = 0.76
    proof_min_length_ratio: float = 0.78
    proof_max_length_ratio: float = 1.28
    proof_ambiguity_margin: float = 0.035
    edge_ngram_sizes: tuple[int, ...] = (12, 8, 6, 4)

    def __post_init__(self) -> None:
        bounded_thresholds = (
            self.duplicate_min_composite,
            self.duplicate_min_recall,
            self.duplicate_min_precision,
            self.duplicate_min_order,
            self.duplicate_min_char,
            self.duplicate_ambiguity_margin,
            self.location_min_composite,
            self.location_min_recall,
            self.location_min_precision,
            self.location_min_order,
            self.location_min_char,
            self.location_ambiguity_margin,
            self.proof_min_composite,
            self.proof_min_recall,
            self.proof_min_precision,
            self.proof_min_order,
            self.proof_min_char,
            self.proof_ambiguity_margin,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in bounded_thresholds
        ):
            raise ValueError("matching thresholds and margins must be within [0, 1]")

        ratio_bounds = (
            (
                self.duplicate_min_length_ratio,
                self.duplicate_max_length_ratio,
            ),
            (
                self.location_min_length_ratio,
                self.location_max_length_ratio,
            ),
            (
                self.proof_min_length_ratio,
                self.proof_max_length_ratio,
            ),
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for bounds in ratio_bounds
            for value in bounds
        ):
            raise ValueError("matching length ratios must be finite and positive")
        if any(minimum > maximum for minimum, maximum in ratio_bounds):
            raise ValueError("minimum length ratios cannot exceed maximum ratios")

        if not self.edge_ngram_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 3
            for size in self.edge_ngram_sizes
        ):
            raise ValueError("edge n-gram sizes must contain values of at least three")


@dataclass(frozen=True, slots=True)
class ReconciliationScores:
    multiset_recall: float
    multiset_precision: float
    ordered_similarity: float
    character_similarity: float
    prefix_similarity: float
    suffix_similarity: float
    length_ratio: float
    composite: float
    order_proximity: float = 1.0


@dataclass(frozen=True, slots=True)
class StatementDecision:
    tex_index: int
    tex_id: str
    decision: StatementDecisionKind
    final_index: int | None
    llm_index: int | None
    method: str | None
    canonical_type: str
    scores: ReconciliationScores | None = None
    score: float | None = None
    runner_up_score: float | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.tex_index, bool)
            or not isinstance(self.tex_index, int)
            or self.tex_index < 0
        ):
            raise ValueError("TeX statement index must be non-negative")
        for field_name, value in (
            ("final", self.final_index),
            ("LLM", self.llm_index),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"statement {field_name} index must be non-negative")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("statement span offsets must be present together")
        start = self.markdown_start_offset
        end = self.markdown_end_offset
        if start is not None and end is not None:
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (start, end)
            ):
                raise ValueError("statement span offsets must be integers")
            if start < 0 or start >= end:
                raise ValueError("statement span must be ordered")


@dataclass(frozen=True, slots=True)
class ProofDecision:
    proof_id: str
    ownership: ProofOwnershipResolution
    owner_tex_index: int | None
    decision: ProofDecisionKind
    owner_final_index: int | None
    location_method: str | None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    score: float | None = None
    runner_up_score: float | None = None
    reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.decision in {"attached", "already_complete"}

    @property
    def owner_tex_id(self) -> str | None:
        return self.ownership.owner_statement_id

    @property
    def ownership_method(self) -> str | None:
        return self.ownership.method

    def __post_init__(self) -> None:
        for field_name, value in (
            ("owner TeX", self.owner_tex_index),
            ("owner final", self.owner_final_index),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"proof {field_name} index must be non-negative")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("proof span offsets must be present together")
        start = self.markdown_start_offset
        end = self.markdown_end_offset
        if start is not None and end is not None:
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (start, end)
            ):
                raise ValueError("proof span offsets must be integers")
            if start < 0 or start >= end:
                raise ValueError("proof span must be ordered")
        if self.decision == "attached" and (
            self.owner_tex_id is None
            or self.owner_tex_index is None
            or self.owner_final_index is None
            or self.markdown_start_offset is None
        ):
            raise ValueError("attached proof requires an admitted owner and OCR span")
        if (self.ownership.status == "resolved") != (self.owner_tex_index is not None):
            raise ValueError("resolved proof ownership requires its TeX owner index")


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """The final union and the decisions that produced it."""

    statements: tuple[FlattenedStatementPayload, ...]
    tex_to_final_index: tuple[tuple[int, int], ...]
    statement_decisions: tuple[StatementDecision, ...]
    proof_decisions: tuple[ProofDecision, ...]
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
    statement_locations: tuple[tuple[int, _CanonicalStatementLocation], ...] = field(
        default_factory=tuple,
        repr=False,
        compare=False,
    )
    schema_version: int = RECONCILIATION_SCHEMA_VERSION
    policy_version: str = RECONCILIATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RECONCILIATION_SCHEMA_VERSION:
            raise ValueError("unsupported reconciliation schema version")
        for index, statement in enumerate(self.statements):
            if statement.get("index") != index:
                raise ValueError("final statement union has non-contiguous indices")
            text = statement.get("statement")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("final statement union contains invalid text")
            if statement.get("system_number") != str(index + 1):
                raise ValueError(
                    "final statement union has inconsistent system numbers"
                )
        if tuple(row.tex_index for row in self.statement_decisions) != tuple(
            range(len(self.statement_decisions))
        ):
            raise ValueError("statement decisions must use contiguous TeX indices")
        if len({row.tex_id for row in self.statement_decisions}) != len(
            self.statement_decisions
        ):
            raise ValueError("statement decision TeX identities must be unique")
        matched_llm_indices: list[int] = []
        for row in self.statement_decisions:
            if row.decision == "matched":
                if row.final_index is None or row.llm_index is None:
                    raise ValueError("matched statement requires LLM and final indices")
                matched_llm_indices.append(row.llm_index)
            elif row.decision == "recovered":
                if row.llm_index is not None or row.markdown_start_offset is None:
                    raise ValueError(
                        "recovered statement requires only a canonical OCR span"
                    )
            elif row.final_index is not None or row.llm_index is not None:
                raise ValueError("abstained statement cannot have LLM or final indices")
        if len(matched_llm_indices) != len(set(matched_llm_indices)):
            raise ValueError("matched statement decisions must be one-to-one")
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for pair in self.tex_to_final_index
            for index in pair
        ):
            raise ValueError("TeX mapping indices must be non-negative integers")
        mapping = dict(self.tex_to_final_index)
        if len(mapping) != len(self.tex_to_final_index):
            raise ValueError("TeX mapping keys must be unique")
        if tuple(mapping) != tuple(sorted(mapping)):
            raise ValueError("TeX mapping keys must be sorted")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("TeX mapping must be one-to-one")
        expected = {
            row.tex_index: row.final_index
            for row in self.statement_decisions
            if row.final_index is not None
        }
        if mapping != expected:
            raise ValueError("TeX mapping disagrees with statement decisions")
        if any(
            index < 0 or index >= len(self.statements) for index in mapping.values()
        ):
            raise ValueError("TeX mapping contains an invalid final index")
        if len({row.proof_id for row in self.proof_decisions}) != len(
            self.proof_decisions
        ):
            raise ValueError("proof decision identities must be unique")
        location_indices = tuple(index for index, _ in self.statement_locations)
        if location_indices != tuple(sorted(set(location_indices))):
            raise ValueError("canonical statement locations must have unique indices")
        if any(
            index < 0 or index >= len(self.statements) for index in location_indices
        ):
            raise ValueError("canonical statement location index is outside the union")
        for proof in self.proof_decisions:
            if (proof.owner_tex_id is None) != (proof.owner_tex_index is None):
                raise ValueError(
                    "proof owner identity and index must be present together"
                )
            if proof.owner_tex_index is not None and not (
                0 <= proof.owner_tex_index < len(self.statement_decisions)
            ):
                raise ValueError("proof decision contains an invalid owner index")
            if proof.owner_tex_index is not None:
                owner = self.statement_decisions[proof.owner_tex_index]
                if owner.tex_id != proof.owner_tex_id:
                    raise ValueError(
                        "proof owner identity disagrees with statement decision"
                    )
                if proof.owner_final_index != mapping.get(proof.owner_tex_index):
                    raise ValueError(
                        "proof owner final index disagrees with TeX mapping"
                    )
            if proof.owner_final_index is not None and not (
                0 <= proof.owner_final_index < len(self.statements)
            ):
                raise ValueError("proof decision contains an invalid owner final index")
            if proof.accepted and proof.owner_final_index is None:
                raise ValueError("accepted proof requires a mapped owner")
            if proof.decision == "attached" and (
                proof.markdown_start_offset is None or proof.markdown_end_offset is None
            ):
                raise ValueError("attached proof requires a canonical OCR span")
        accepted_owner_indices = [
            proof.owner_final_index
            for proof in self.proof_decisions
            if proof.accepted and proof.owner_final_index is not None
        ]
        if len(accepted_owner_indices) != len(set(accepted_owner_indices)):
            raise ValueError("a final statement can accept at most one TeX proof")

    def final_index_for_tex(self, tex_index: int) -> int | None:
        return dict(self.tex_to_final_index).get(tex_index)


__all__ = [
    "ProofDecision",
    "ProofDecisionKind",
    "RECONCILIATION_POLICY_VERSION",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "ReconciliationScores",
    "StatementDecision",
    "StatementDecisionKind",
]
