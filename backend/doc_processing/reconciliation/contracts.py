"""Versioned, immutable contracts for TeX/LLM/OCR reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from doc_processing.extraction.contracts import FlattenedStatementPayload


RECONCILIATION_SCHEMA_VERSION = 1

StatementClassification = Literal[
    "matched", "recovered", "ambiguous", "unmatched", "invalid", "excluded"
]
ProofClassification = Literal[
    "attached",
    "already_complete",
    "missing",
    "ambiguous",
    "truncated",
    "before_owner",
    "owner_unreliable",
    "owner_not_represented",
]
VisibleLabelSource = Literal["ocr_heading", "aux_number", "system_number"]


@dataclass(frozen=True, slots=True)
class ReconciliationPolicy:
    """All precision-sensitive thresholds for one deterministic policy version."""

    version: str = "tex-ocr-reconciliation-v1"
    automatic_recovery_enabled: bool = True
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
    substantial_overlap_ratio: float = 0.55
    edge_ngram_sizes: tuple[int, ...] = (12, 8, 6, 4)
    max_reasons: int = 8

    def __post_init__(self) -> None:
        ratios = (
            self.duplicate_min_recall,
            self.duplicate_min_precision,
            self.duplicate_min_order,
            self.duplicate_min_char,
            self.location_min_recall,
            self.location_min_precision,
            self.location_min_order,
            self.location_min_char,
            self.proof_min_recall,
            self.proof_min_precision,
            self.proof_min_order,
            self.proof_min_char,
            self.substantial_overlap_ratio,
        )
        if any(value < 0.0 or value > 1.0 for value in ratios):
            raise ValueError("reconciliation ratios must be between zero and one")
        if not self.version.strip():
            raise ValueError("reconciliation policy version must not be empty")
        if not self.edge_ngram_sizes or any(size < 3 for size in self.edge_ngram_sizes):
            raise ValueError("edge n-gram sizes must contain values of at least three")
        if self.max_reasons <= 0:
            raise ValueError("max_reasons must be positive")


@dataclass(frozen=True, slots=True)
class ReconciliationScores:
    """Completeness and similarity evidence for a single candidate pair."""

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
class ProofReconciliation:
    proof_id: str
    owner_tex_id: str | None
    classification: ProofClassification
    ownership_method: str | None
    location_method: str | None
    best_score: float | None
    runner_up_score: float | None
    ambiguity_margin: float | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    strictly_after_owner: bool
    accepted_for_attachment: bool
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        offsets_present = (
            self.markdown_start_offset is not None
            and self.markdown_end_offset is not None
            and self.markdown_start_offset < self.markdown_end_offset
        )
        if self.accepted_for_attachment and (
            self.classification != "attached"
            or not offsets_present
            or not self.strictly_after_owner
            or self.owner_tex_id is None
        ):
            raise ValueError(
                "attached proof must have an owner, ordered offsets, and explicit eligibility"
            )


@dataclass(frozen=True, slots=True)
class TexStatementReconciliation:
    tex_index: int
    tex_id: str
    classification: StatementClassification
    matched_llm_index: int | None
    final_index: int | None
    canonical_type: str
    type_conflict: str | None
    matching_method: str | None
    scores: ReconciliationScores | None
    best_score: float | None
    runner_up_score: float | None
    ambiguity_margin: float | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    visible_label_source: VisibleLabelSource | None
    proofs: tuple[ProofReconciliation, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReconciliationTotals:
    tex_total: int
    llm_total: int
    final_total: int
    matched: int
    proposed_recovered: int
    recovered: int
    ambiguous: int
    unmatched: int
    invalid: int
    excluded: int
    proofs_attached: int
    proofs_abstained: int


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Reconciled union plus the stable sidecar consumed by TeX graph overlay."""

    schema_version: int
    policy_version: str
    identity: str
    statements: tuple[FlattenedStatementPayload, ...]
    tex_results: tuple[TexStatementReconciliation, ...]
    tex_index_to_final_index: tuple[tuple[int, int], ...]
    unowned_proofs: tuple[ProofReconciliation, ...]
    totals: ReconciliationTotals
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.schema_version != RECONCILIATION_SCHEMA_VERSION:
            raise ValueError("unsupported reconciliation schema version")
        keys = [key for key, _ in self.tex_index_to_final_index]
        values = [value for _, value in self.tex_index_to_final_index]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise ValueError("TeX reconciliation mapping must have sorted unique keys")
        if len(values) != len(set(values)):
            raise ValueError("TeX reconciliation mapping must be one-to-one")
        if any(value < 0 or value >= len(self.statements) for value in values):
            raise ValueError(
                "TeX reconciliation mapping contains an invalid final index"
            )

    def final_index_for_tex(self, tex_index: int) -> int | None:
        for candidate_index, final_index in self.tex_index_to_final_index:
            if candidate_index == tex_index:
                return final_index
            if candidate_index > tex_index:
                break
        return None


__all__ = [
    "ProofReconciliation",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "ReconciliationScores",
    "ReconciliationTotals",
    "StatementClassification",
    "TexStatementReconciliation",
    "VisibleLabelSource",
]
