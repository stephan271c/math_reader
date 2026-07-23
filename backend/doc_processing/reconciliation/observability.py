"""Bounded typed observability derived from reconciliation decisions once."""

from __future__ import annotations

from dataclasses import dataclass, fields

from doc_processing.references.tex_overlay import (
    TexReferenceProjectionResult,
    TexReferenceProjectionTotals,
)

from .contracts import (
    RECONCILIATION_POLICY_VERSION,
    ReconciliationResult,
)


def _validate_counts(value: object, *, context: str) -> None:
    for field in fields(value):  # type: ignore[arg-type]
        count = getattr(value, field.name)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{context} {field.name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class StatementDecisionCounts:
    matched: int
    recovered: int
    ambiguous: int
    unmatched: int
    invalid: int

    def __post_init__(self) -> None:
        _validate_counts(self, context="statement count")

    def to_payload(self) -> dict[str, int]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


@dataclass(frozen=True, slots=True)
class ProofDecisionCounts:
    owned: int
    located: int
    attached: int
    already_complete: int
    abstained: int
    ambiguous: int
    unowned: int
    before_owner: int

    def __post_init__(self) -> None:
        _validate_counts(self, context="proof count")

    def to_payload(self) -> dict[str, int]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


@dataclass(frozen=True, slots=True)
class ReconciliationObservabilitySummary:
    """Safe reconciliation/projection counts carried to the app as typed data."""

    policy_version: str
    statement_counts: StatementDecisionCounts
    proof_counts: ProofDecisionCounts
    reference_projection_totals: TexReferenceProjectionTotals | None = None

    def __post_init__(self) -> None:
        if self.policy_version != RECONCILIATION_POLICY_VERSION:
            raise ValueError("unsupported reconciliation policy version")
        if not isinstance(self.statement_counts, StatementDecisionCounts):
            raise ValueError("statement counts must use the typed count contract")
        if not isinstance(self.proof_counts, ProofDecisionCounts):
            raise ValueError("proof counts must use the typed count contract")
        totals = self.reference_projection_totals
        if totals is not None and not isinstance(totals, TexReferenceProjectionTotals):
            raise ValueError("reference projection totals use an invalid contract")

    @classmethod
    def from_results(
        cls,
        reconciliation: ReconciliationResult,
        *,
        projection: TexReferenceProjectionResult | None,
    ) -> ReconciliationObservabilitySummary:
        decisions = reconciliation.statement_decisions
        proofs = reconciliation.proof_decisions
        return cls(
            policy_version=reconciliation.policy_version,
            statement_counts=StatementDecisionCounts(
                matched=sum(row.decision == "matched" for row in decisions),
                recovered=sum(
                    row.decision == "recovered" and row.final_index is not None
                    for row in decisions
                ),
                ambiguous=sum(row.decision == "ambiguous" for row in decisions),
                unmatched=sum(row.decision == "unmatched" for row in decisions),
                invalid=sum(row.decision == "invalid" for row in decisions),
            ),
            proof_counts=ProofDecisionCounts(
                owned=sum(proof.owner_tex_id is not None for proof in proofs),
                located=sum(
                    proof.markdown_start_offset is not None
                    and proof.markdown_end_offset is not None
                    for proof in proofs
                ),
                attached=sum(proof.decision == "attached" for proof in proofs),
                already_complete=sum(
                    proof.decision == "already_complete" for proof in proofs
                ),
                abstained=sum(not proof.accepted for proof in proofs),
                ambiguous=sum(proof.decision == "ambiguous" for proof in proofs),
                unowned=sum(proof.owner_tex_id is None for proof in proofs),
                before_owner=sum(proof.decision == "before_owner" for proof in proofs),
            ),
            reference_projection_totals=(
                projection.totals if projection is not None else None
            ),
        )

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "policy_version": self.policy_version,
            "statement_counts": self.statement_counts.to_payload(),
            "proof_counts": self.proof_counts.to_payload(),
        }
        if self.reference_projection_totals is not None:
            payload["reference_projection_totals"] = (
                self.reference_projection_totals.to_payload()
            )
        return payload

    def reconciliation_event_payload(self) -> dict[str, object]:
        statements = self.statement_counts
        proofs = self.proof_counts
        return {
            "matcher_version": self.policy_version,
            "matched_statement_count": statements.matched,
            "recovered_statement_count": statements.recovered,
            "ambiguous_statement_count": statements.ambiguous,
            "unmatched_statement_count": statements.unmatched,
            "invalid_statement_count": statements.invalid,
            "proof_owned_count": proofs.owned,
            "proof_located_count": proofs.located,
            "proof_attached_count": proofs.attached,
            "proof_already_complete_count": proofs.already_complete,
            "proof_abstained_count": proofs.abstained,
            "proof_ambiguous_count": proofs.ambiguous,
            "proof_unowned_count": proofs.unowned,
            "proof_before_owner_rejection_count": proofs.before_owner,
        }

    def reference_projection_event_payload(self) -> dict[str, object]:
        totals = self.reference_projection_totals
        if totals is None:
            raise ValueError(
                "reconciliation summary has no reference projection totals"
            )
        return {
            "reference_mention_count": totals.mentions_considered,
            "reference_eligible_count": totals.eligible_statement_edges,
            "reference_corroborated_count": totals.corroborated_existing_edges,
            "reference_projected_count": totals.newly_projected_edges,
            "reference_conflict_count": totals.conflicts,
            "reference_self_target_count": totals.self_targets_dropped,
            "non_statement_target_count": totals.non_statement_targets_dropped,
            "missing_or_excluded_target_count": totals.missing_or_excluded_targets,
        }


__all__ = [
    "ProofDecisionCounts",
    "ReconciliationObservabilitySummary",
    "StatementDecisionCounts",
]
