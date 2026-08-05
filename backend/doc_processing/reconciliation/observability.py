"""Bounded typed observability derived from reconciliation decisions once."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, fields

from app.observability.contracts import (
    JsonValue,
    snapshot_diagnostic_fields,
)

from doc_processing.references.tex_overlay import (
    TEX_REFERENCE_PROJECTION_OUTCOMES,
    TexReferenceProjectionConflictExample,
    TexReferenceProjectionOutcome,
    TexReferenceProjectionResult,
    TexReferenceProjectionTotals,
    classify_tex_reference_projection_outcome,
)
from doc_processing.matching.content import STATEMENT_PREPARATION_VERSION
from doc_processing.matching.statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
)

from .contracts import (
    RECONCILIATION_POLICY_VERSION,
    MergedRowRecoveryDecision,
    ReconciliationResult,
)
from .statement_linker import (
    STATEMENT_LINKER_VERSION,
    StatementLinkDiagnostics,
    StatementLinkIdentityConflict,
)


def _identity_conflict_diagnostic_fields(
    row: StatementLinkIdentityConflict,
) -> dict[str, JsonValue]:
    scores = row.scores
    return {
        "evidence": row.evidence,
        "tex_id": row.tex_id,
        "llm_stable_id": row.llm_stable_id,
        "tex_type": row.tex_type,
        "llm_type": row.llm_type,
        "llm_start_offset": row.llm_start_offset,
        "llm_end_offset": row.llm_end_offset,
        "exact_safe": row.exact_safe,
        "scores": {
            "overlap_count": scores.overlap_count,
            "tex_recall": scores.multiset_recall,
            "llm_precision": scores.multiset_precision,
            "ordered_similarity": scores.ordered_similarity,
        },
        "command_evidence_category": row.command_evidence_category,
    }


def _merged_row_diagnostic_fields(
    row: MergedRowRecoveryDecision,
) -> dict[str, JsonValue]:
    segments: list[JsonValue] = [
        {
            "tex_id": segment.tex_id,
            "tex_type": segment.tex_type,
            "start_offset": segment.start_offset,
            "end_offset": segment.end_offset,
            "role": segment.role,
        }
        for segment in row.segments
    ]
    return {
        "llm_stable_id": row.llm_stable_id,
        "llm_type": row.llm_type,
        "llm_start_offset": row.llm_start_offset,
        "llm_end_offset": row.llm_end_offset,
        "owner_start_offset": row.owner_start_offset,
        "owner_end_offset": row.owner_end_offset,
        "action": row.action,
        "evidence": row.evidence,
        "reason": row.reason,
        "segments": segments,
    }


def _projection_conflict_diagnostic_fields(
    row: TexReferenceProjectionConflictExample,
) -> dict[str, JsonValue]:
    return {
        "reason_code": row.reason_code,
        "conflict_fields": list(row.conflict_fields),
        "source_final_index": row.source_final_index,
        "target_final_index": row.target_final_index,
    }


def _validate_counts(value: object, *, context: str) -> None:
    for item in fields(value):  # type: ignore[arg-type]
        count = getattr(value, item.name)
        if isinstance(count, tuple):
            continue
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{context} {item.name} must be a non-negative integer")


def _validate_named_counts(
    counts: tuple[tuple[str, int], ...], *, context: str
) -> None:
    if tuple(sorted(counts)) != counts or len({name for name, _ in counts}) != len(
        counts
    ):
        raise ValueError(f"{context} keys must be unique and sorted")
    if any(
        not name or isinstance(count, bool) or not isinstance(count, int) or count < 0
        for name, count in counts
    ):
        raise ValueError(f"{context} values are invalid")


@dataclass(frozen=True, slots=True)
class StatementLinkCounts:
    total: int = 0
    linked: int = 0
    unlinked: int = 0
    command_conflicted: int = 0
    identity_conflicted: int = 0
    by_no_link_reason: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_counts(self, context="statement link count")
        if self.linked + self.unlinked != self.total:
            raise ValueError("statement link outcomes must reconcile to total")
        _validate_named_counts(
            self.by_no_link_reason, context="statement no-link reason counts"
        )
        if sum(count for _, count in self.by_no_link_reason) != self.unlinked:
            raise ValueError("statement no-link reasons must reconcile to unlinked")

    def to_payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "linked": self.linked,
            "unlinked": self.unlinked,
            "command_conflicted": self.command_conflicted,
            "identity_conflicted": self.identity_conflicted,
            "by_no_link_reason": dict(self.by_no_link_reason),
        }


@dataclass(frozen=True, slots=True)
class StatementLinkProvenance:
    """Safe version-only provenance for the production identity matcher."""

    linker_version: str = STATEMENT_LINKER_VERSION
    preparation_version: str = STATEMENT_PREPARATION_VERSION
    evidence_version: str = STATEMENT_PAIR_EVIDENCE_VERSION

    def to_payload(self) -> dict[str, str]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True, slots=True)
class StatementBodyRepairCounts:
    total: int = 0
    kept: int = 0
    replaced_from_ocr: int = 0
    replaced_from_tex: int = 0

    def __post_init__(self) -> None:
        _validate_counts(self, context="statement body repair count")
        if self.kept + self.replaced_from_ocr + self.replaced_from_tex != self.total:
            raise ValueError("statement body repair actions must reconcile to total")

    def to_payload(self) -> dict[str, int]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True, slots=True)
class StatementIdentityCounts:
    total: int = 0
    unchanged: int = 0
    corrected_type: int = 0
    corrected_label: int = 0
    corrected_type_and_label: int = 0
    recovered: int = 0
    untrusted_aux: int = 0
    non_primary_label: int = 0
    duplicate_label: int = 0
    ocr_contradiction: int = 0
    ambiguous_conflict: int = 0

    def __post_init__(self) -> None:
        _validate_counts(self, context="statement identity count")
        if (
            self.unchanged
            + self.corrected_type
            + self.corrected_label
            + self.corrected_type_and_label
            + self.recovered
            != self.total
        ):
            raise ValueError("statement identity actions must reconcile to total")

    def to_payload(self) -> dict[str, int]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True, slots=True)
class MergedRowRecoveryCounts:
    detected: int = 0
    split_recovered: int = 0
    abstained: int = 0

    def __post_init__(self) -> None:
        _validate_counts(self, context="merged-row recovery count")
        if self.split_recovered + self.abstained != self.detected:
            raise ValueError("merged-row recovery outcomes must reconcile to detected")

    def to_payload(self) -> dict[str, int]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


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
    structural_owned: int = 0
    exact_label_owned: int = 0
    ocr_text: int = 0
    tex_text: int = 0
    llm_text: int = 0
    location_abstained: int = 0

    def __post_init__(self) -> None:
        _validate_counts(self, context="proof count")

    def to_payload(self) -> dict[str, int]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True, slots=True)
class ReconciliationObservabilitySummary:
    """Safe reconciliation/projection counts carried to the app as typed data."""

    policy_version: str
    link_counts: StatementLinkCounts
    proof_counts: ProofDecisionCounts
    body_repair_counts: StatementBodyRepairCounts = field(
        default_factory=StatementBodyRepairCounts
    )
    identity_counts: StatementIdentityCounts = field(
        default_factory=StatementIdentityCounts
    )
    merged_row_recovery_counts: MergedRowRecoveryCounts = field(
        default_factory=MergedRowRecoveryCounts
    )
    label_identity_conflict_examples: tuple[StatementLinkIdentityConflict, ...] = ()
    merged_row_recovery_examples: tuple[MergedRowRecoveryDecision, ...] = ()
    reference_projection_totals: TexReferenceProjectionTotals | None = None
    reference_projection_conflict_examples: tuple[
        TexReferenceProjectionConflictExample, ...
    ] = ()
    reference_projection_outcome: TexReferenceProjectionOutcome = "no_tex"
    statement_link_provenance: StatementLinkProvenance = field(
        default_factory=StatementLinkProvenance
    )
    statement_link_diagnostics: StatementLinkDiagnostics | None = None

    def __post_init__(self) -> None:
        if self.policy_version != RECONCILIATION_POLICY_VERSION:
            raise ValueError("unsupported reconciliation policy version")
        if not isinstance(self.link_counts, StatementLinkCounts):
            raise ValueError("link counts must use the typed count contract")
        if not isinstance(self.proof_counts, ProofDecisionCounts):
            raise ValueError("proof counts must use the typed count contract")
        if not isinstance(self.body_repair_counts, StatementBodyRepairCounts):
            raise ValueError("body repair counts must use the typed count contract")
        if not isinstance(self.identity_counts, StatementIdentityCounts):
            raise ValueError("identity counts must use the typed count contract")
        if not isinstance(self.merged_row_recovery_counts, MergedRowRecoveryCounts):
            raise ValueError("merged-row counts must use the typed count contract")
        if len(self.label_identity_conflict_examples) > 5 or any(
            not isinstance(row, StatementLinkIdentityConflict)
            for row in self.label_identity_conflict_examples
        ):
            raise ValueError("statement identity conflict examples are invalid")
        if len(self.merged_row_recovery_examples) > 5 or any(
            not isinstance(row, MergedRowRecoveryDecision)
            for row in self.merged_row_recovery_examples
        ):
            raise ValueError("merged-row recovery examples are invalid")
        if not isinstance(self.statement_link_provenance, StatementLinkProvenance):
            raise ValueError("statement linking must use typed version provenance")
        totals = self.reference_projection_totals
        if totals is not None and not isinstance(totals, TexReferenceProjectionTotals):
            raise ValueError("reference projection totals use an invalid contract")
        examples = self.reference_projection_conflict_examples
        if len(examples) > 5 or any(
            not isinstance(example, TexReferenceProjectionConflictExample)
            for example in examples
        ):
            raise ValueError("reference projection conflict examples are invalid")
        if examples and (totals is None or totals.skipped_conflicts == 0):
            raise ValueError("reference projection conflict examples require conflicts")
        if self.reference_projection_outcome not in TEX_REFERENCE_PROJECTION_OUTCOMES:
            raise ValueError("reference projection outcome is invalid")
        if (totals is None) != (self.reference_projection_outcome == "no_tex"):
            raise ValueError("reference projection outcome disagrees with totals")

    @classmethod
    def from_results(
        cls,
        reconciliation: ReconciliationResult,
        *,
        projection: TexReferenceProjectionResult | None,
        include_details: bool = True,
    ) -> ReconciliationObservabilitySummary:
        links = reconciliation.link_decisions
        repairs = reconciliation.body_repair_decisions
        proofs = reconciliation.proof_decisions
        return cls(
            policy_version=reconciliation.policy_version,
            link_counts=StatementLinkCounts(
                total=len(links),
                linked=sum(row.outcome == "linked" for row in links),
                unlinked=sum(row.outcome == "unlinked" for row in links),
                command_conflicted=sum(
                    row.command_evidence is not None
                    and row.command_evidence.conflicting
                    for row in links
                ),
                identity_conflicted=len(
                    reconciliation.statement_link_identity_conflicts
                ),
                by_no_link_reason=tuple(
                    sorted(
                        Counter(
                            row.reason
                            for row in links
                            if row.outcome == "unlinked" and row.reason is not None
                        ).items()
                    )
                ),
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
                structural_owned=sum(
                    proof.ownership_method == "structural" for proof in proofs
                ),
                exact_label_owned=sum(
                    proof.ownership_method == "exact_source_label" for proof in proofs
                ),
                ocr_text=sum(proof.proof_text_origin == "ocr" for proof in proofs),
                tex_text=sum(proof.proof_text_origin == "tex" for proof in proofs),
                llm_text=sum(proof.proof_text_origin == "llm" for proof in proofs),
                location_abstained=sum(
                    proof.markdown_start_offset is None
                    and proof.markdown_end_offset is None
                    for proof in proofs
                ),
            ),
            body_repair_counts=StatementBodyRepairCounts(
                total=len(repairs),
                kept=sum(row.action == "keep" for row in repairs),
                replaced_from_ocr=sum(
                    row.action == "replace_from_ocr" for row in repairs
                ),
                replaced_from_tex=sum(
                    row.action == "replace_from_tex" for row in repairs
                ),
            ),
            identity_counts=StatementIdentityCounts(
                total=len(reconciliation.statement_identity_decisions),
                unchanged=sum(
                    row.action == "unchanged"
                    for row in reconciliation.statement_identity_decisions
                ),
                corrected_type=sum(
                    row.action == "corrected_type"
                    for row in reconciliation.statement_identity_decisions
                ),
                corrected_label=sum(
                    row.action == "corrected_label"
                    for row in reconciliation.statement_identity_decisions
                ),
                corrected_type_and_label=sum(
                    row.action == "corrected_type_and_label"
                    for row in reconciliation.statement_identity_decisions
                ),
                recovered=sum(
                    row.action == "recovered"
                    for row in reconciliation.statement_identity_decisions
                ),
                untrusted_aux=sum(
                    row.reason == "untrusted_aux"
                    for row in reconciliation.statement_identity_decisions
                ),
                non_primary_label=sum(
                    row.reason == "non_primary_label"
                    for row in reconciliation.statement_identity_decisions
                ),
                duplicate_label=sum(
                    row.reason == "duplicate_label"
                    for row in reconciliation.statement_identity_decisions
                ),
                ocr_contradiction=sum(
                    row.reason == "ocr_contradiction"
                    for row in reconciliation.statement_identity_decisions
                ),
                ambiguous_conflict=sum(
                    row.reason == "ambiguous_conflict"
                    for row in reconciliation.statement_identity_decisions
                ),
            ),
            merged_row_recovery_counts=MergedRowRecoveryCounts(
                detected=len(reconciliation.merged_row_recovery_decisions),
                split_recovered=sum(
                    row.action == "split_recovered"
                    for row in reconciliation.merged_row_recovery_decisions
                ),
                abstained=sum(
                    row.action == "abstained"
                    for row in reconciliation.merged_row_recovery_decisions
                ),
            ),
            label_identity_conflict_examples=(
                reconciliation.statement_link_identity_conflicts[:5]
                if include_details
                else ()
            ),
            merged_row_recovery_examples=(
                reconciliation.merged_row_recovery_decisions[:5]
                if include_details
                else ()
            ),
            reference_projection_totals=(
                projection.totals if projection is not None else None
            ),
            reference_projection_outcome=classify_tex_reference_projection_outcome(
                projection.decisions if projection is not None else None
            ),
            reference_projection_conflict_examples=(
                tuple(
                    TexReferenceProjectionConflictExample.from_decision(decision)
                    for decision in projection.decisions
                    if decision.decision
                    in {"target_identity_conflict", "target_absent"}
                )[:5]
                if include_details and projection is not None
                else ()
            ),
            statement_link_diagnostics=(
                reconciliation.statement_link_diagnostics if include_details else None
            ),
        )

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "policy_version": self.policy_version,
            "statement_link_provenance": self.statement_link_provenance.to_payload(),
            "link_counts": self.link_counts.to_payload(),
            "proof_counts": self.proof_counts.to_payload(),
            "body_repair_counts": self.body_repair_counts.to_payload(),
            "identity_counts": self.identity_counts.to_payload(),
            "merged_row_recovery_counts": (
                self.merged_row_recovery_counts.to_payload()
            ),
        }
        if self.reference_projection_totals is not None:
            payload["reference_projection_totals"] = (
                self.reference_projection_totals.to_payload()
            )
        if self.reference_projection_conflict_examples:
            payload["reference_projection_conflict_examples"] = [
                example.to_payload()
                for example in self.reference_projection_conflict_examples
            ]
        if self.label_identity_conflict_examples:
            payload["label_identity_conflict_examples"] = [
                row.to_payload() for row in self.label_identity_conflict_examples
            ]
        if self.merged_row_recovery_examples:
            payload["merged_row_recovery_examples"] = [
                row.to_payload() for row in self.merged_row_recovery_examples
            ]
        payload["reference_projection_outcome"] = self.reference_projection_outcome
        if self.statement_link_diagnostics is not None:
            payload["statement_link_diagnostics"] = (
                self.statement_link_diagnostics.to_payload()
            )
        return payload

    def reconciliation_diagnostic_fields(
        self,
        *,
        include_details: bool = True,
    ) -> dict[str, JsonValue]:
        links = self.link_counts
        repairs = self.body_repair_counts
        proofs = self.proof_counts
        merged = self.merged_row_recovery_counts
        identities = self.identity_counts
        payload: dict[str, JsonValue] = {
            "reconciliation_version": self.policy_version,
            "statement_linker_version": self.statement_link_provenance.linker_version,
            "statement_preparation_version": (
                self.statement_link_provenance.preparation_version
            ),
            "statement_pair_evidence_version": (
                self.statement_link_provenance.evidence_version
            ),
            "statement_link_count": links.total,
            "linked_statement_count": links.linked,
            "unlinked_statement_count": links.unlinked,
            "link_command_conflict_count": links.command_conflicted,
            "statement_no_link_reason_counts": dict(links.by_no_link_reason),
            "label_identity_conflict_count": links.identity_conflicted,
            "merged_row_detected_count": merged.detected,
            "merged_row_split_recovered_count": merged.split_recovered,
            "merged_row_abstained_count": merged.abstained,
            "statement_body_repair_count": repairs.total,
            "statement_identity_counts": identities.to_payload(),
            "statement_body_kept_count": repairs.kept,
            "statement_body_ocr_replacement_count": repairs.replaced_from_ocr,
            "proof_owned_count": proofs.owned,
            "proof_located_count": proofs.located,
            "proof_attached_count": proofs.attached,
            "proof_already_complete_count": proofs.already_complete,
            "proof_abstained_count": proofs.abstained,
            "proof_ambiguous_count": proofs.ambiguous,
            "proof_unowned_count": proofs.unowned,
            "proof_before_owner_rejection_count": proofs.before_owner,
        }
        if include_details:
            payload["label_identity_conflict_examples"] = [
                _identity_conflict_diagnostic_fields(row)
                for row in self.label_identity_conflict_examples
            ]
            payload["merged_row_recovery_examples"] = [
                _merged_row_diagnostic_fields(row)
                for row in self.merged_row_recovery_examples
            ]
            diagnostics = self.statement_link_diagnostics
            if diagnostics is not None:
                payload["statement_matcher_diagnostics"] = diagnostics.to_payload()
        # Every nested value above comes from a typed, body-free reconciliation
        # summary. Validate and detach it at this owning diagnostic boundary.
        return snapshot_diagnostic_fields(payload)

    def reference_projection_diagnostic_fields(
        self,
        *,
        include_details: bool = True,
    ) -> dict[str, JsonValue]:
        totals = self.reference_projection_totals
        if totals is None:
            raise ValueError(
                "reconciliation summary has no reference projection totals"
            )
        payload: dict[str, JsonValue] = {
            "projection_outcome": self.reference_projection_outcome,
            "reference_mention_count": totals.mentions_considered,
            "reference_eligible_count": totals.eligible_statement_edges,
            "reference_valid_count": totals.valid_statement_edges,
            "reference_corroborated_count": totals.corroborated_existing_edges,
            "reference_corrected_count": totals.corrected_existing_edges,
            "reference_projected_count": totals.newly_projected_edges,
            "reference_conflict_count": totals.conflicts,
            "reference_skipped_conflict_count": totals.skipped_conflicts,
            "reference_self_target_count": totals.self_targets_dropped,
            "non_statement_target_count": totals.non_statement_targets_dropped,
            "missing_or_excluded_target_count": totals.missing_or_excluded_targets,
            "custom_reference_retained_count": totals.custom_references_retained,
            "custom_reference_skipped_count": totals.custom_references_skipped,
            "represented_custom_target_count": totals.represented_custom_targets,
            "unrepresented_custom_target_count": totals.unrepresented_custom_targets,
            "neutral_type_projection_count": totals.neutral_type_projections,
            "genuine_non_statement_target_count": (
                totals.genuine_non_statement_targets
            ),
            "bibliography_target_count": totals.bibliography_targets,
            "section_target_count": totals.section_targets,
            "figure_target_count": totals.figure_targets,
            "table_target_count": totals.table_targets,
            "item_target_count": totals.item_targets,
            "label_target_count": totals.label_targets,
            "non_math_target_count": totals.non_math_targets,
        }
        if include_details:
            payload["reference_conflict_examples"] = [
                _projection_conflict_diagnostic_fields(example)
                for example in self.reference_projection_conflict_examples
            ]
        return snapshot_diagnostic_fields(payload)


__all__ = [
    "MergedRowRecoveryCounts",
    "ProofDecisionCounts",
    "ReconciliationObservabilitySummary",
    "StatementBodyRepairCounts",
    "StatementLinkCounts",
    "StatementLinkProvenance",
]
