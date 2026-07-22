"""Versioned, immutable contracts for TeX/LLM/OCR reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from doc_processing.extraction.contracts import FlattenedStatementPayload


RECONCILIATION_SCHEMA_VERSION = 2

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
    "overlapping_owner",
    "statement_overlap",
    "attachment_conflict",
    "owner_unreliable",
    "owner_not_represented",
]
VisibleLabelSource = Literal["ocr_heading", "aux_number", "system_number"]


@dataclass(frozen=True, slots=True)
class ReconciliationPolicy:
    """All precision-sensitive thresholds for one deterministic policy version."""

    version: str = "tex-ocr-reconciliation-v1"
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
    proposed_final_index: int | None
    admitted: bool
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
    proofs_total: int
    proofs_proposed_attached: int
    proofs_attached: int
    proofs_already_complete: int
    proofs_abstained: int


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Reconciled union plus the stable sidecar consumed by TeX graph overlay."""

    schema_version: int
    policy_version: str
    identity: str
    statements: tuple[FlattenedStatementPayload, ...]
    proposed_statements: tuple[FlattenedStatementPayload, ...]
    tex_results: tuple[TexStatementReconciliation, ...]
    tex_index_to_final_index: tuple[tuple[int, int], ...]
    proposed_tex_index_to_final_index: tuple[tuple[int, int], ...]
    plan_identity: str
    unowned_proofs: tuple[ProofReconciliation, ...]
    totals: ReconciliationTotals
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.schema_version != RECONCILIATION_SCHEMA_VERSION:
            raise ValueError("unsupported reconciliation schema version")
        self._validate_mapping(
            self.tex_index_to_final_index,
            key_upper_bound=len(self.tex_results),
            upper_bound=len(self.statements),
            description="TeX reconciliation mapping",
        )
        self._validate_mapping(
            self.proposed_tex_index_to_final_index,
            key_upper_bound=len(self.tex_results),
            upper_bound=len(self.proposed_statements),
            description="proposed TeX reconciliation mapping",
        )
        self._validate_union(self.statements, description="final statement union")
        self._validate_union(
            self.proposed_statements,
            description="proposed statement union",
        )
        if not self.plan_identity:
            raise ValueError("reconciliation plan identity must not be empty")
        self._validate_result_consistency()

    def _validate_result_consistency(self) -> None:
        actual_mapping = dict(self.tex_index_to_final_index)
        proposed_mapping = dict(self.proposed_tex_index_to_final_index)
        expected_actual: dict[int, int] = {}
        expected_proposed: dict[int, int] = {}
        classification_counts = {
            "matched": 0,
            "recovered": 0,
            "ambiguous": 0,
            "unmatched": 0,
            "invalid": 0,
            "excluded": 0,
        }
        proofs: list[tuple[ProofReconciliation, bool]] = []
        for expected_tex_index, row in enumerate(self.tex_results):
            if row.tex_index != expected_tex_index:
                raise ValueError("TeX reconciliation rows must use contiguous indices")
            classification_counts[row.classification] += 1
            if row.admitted != (row.final_index is not None):
                raise ValueError(
                    "TeX reconciliation admission disagrees with final index"
                )
            if row.final_index is not None:
                expected_actual[row.tex_index] = row.final_index
                if row.proposed_final_index is None:
                    raise ValueError("admitted TeX row is absent from proposed union")
            if row.proposed_final_index is not None:
                expected_proposed[row.tex_index] = row.proposed_final_index
            proofs.extend((proof, row.admitted) for proof in row.proofs)
        proofs.extend((proof, False) for proof in self.unowned_proofs)
        if actual_mapping != expected_actual:
            raise ValueError("TeX reconciliation mapping disagrees with result rows")
        if proposed_mapping != expected_proposed:
            raise ValueError("proposed TeX mapping disagrees with result rows")

        total_values = tuple(
            getattr(self.totals, name) for name in self.totals.__slots__
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in total_values
        ):
            raise ValueError("reconciliation totals must be non-negative integers")
        expected_totals = {
            "tex_total": len(self.tex_results),
            "final_total": len(self.statements),
            "matched": classification_counts["matched"],
            "proposed_recovered": classification_counts["recovered"],
            "recovered": sum(
                row.classification == "recovered" and row.admitted
                for row in self.tex_results
            ),
            "ambiguous": classification_counts["ambiguous"],
            "unmatched": classification_counts["unmatched"],
            "invalid": classification_counts["invalid"],
            "excluded": classification_counts["excluded"],
            "proofs_total": len(proofs),
            "proofs_proposed_attached": sum(
                proof.accepted_for_attachment for proof, _ in proofs
            ),
            "proofs_attached": sum(
                proof.accepted_for_attachment and owner_admitted
                for proof, owner_admitted in proofs
            ),
            "proofs_already_complete": sum(
                proof.classification == "already_complete" for proof, _ in proofs
            ),
            "proofs_abstained": sum(
                not proof.accepted_for_attachment
                and proof.classification != "already_complete"
                for proof, _ in proofs
            ),
        }
        for field_name, expected in expected_totals.items():
            if getattr(self.totals, field_name) != expected:
                raise ValueError(f"reconciliation total {field_name} is inconsistent")
        if len(self.statements) != self.totals.llm_total + self.totals.recovered:
            raise ValueError("final statement total disagrees with LLM/recovery totals")
        if (
            len(self.proposed_statements)
            != self.totals.llm_total + self.totals.proposed_recovered
        ):
            raise ValueError(
                "proposed statement total disagrees with LLM/recovery totals"
            )

    @staticmethod
    def _validate_union(
        statements: tuple[FlattenedStatementPayload, ...],
        *,
        description: str,
    ) -> None:
        for index, statement in enumerate(statements):
            if statement.get("index") != index:
                raise ValueError(f"{description} has a non-contiguous index")
            if (
                not isinstance(statement.get("statement"), str)
                or not statement["statement"].strip()
            ):
                raise ValueError(f"{description} contains invalid statement text")

    @staticmethod
    def _validate_mapping(
        mapping: tuple[tuple[int, int], ...],
        *,
        key_upper_bound: int,
        upper_bound: int,
        description: str,
    ) -> None:
        keys = [key for key, _ in mapping]
        values = [value for _, value in mapping]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise ValueError(f"{description} must have sorted unique keys")
        if any(key < 0 or key >= key_upper_bound for key in keys):
            raise ValueError(f"{description} contains an invalid TeX index")
        if len(values) != len(set(values)):
            raise ValueError(f"{description} must be one-to-one")
        if any(value < 0 or value >= upper_bound for value in values):
            raise ValueError(f"{description} contains an invalid final index")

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
