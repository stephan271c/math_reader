"""Research reporting adapter for the shared production statement core.

Modern research assignment is deliberately boring: prepare ordered rows, run
the pinned production alignment policy once, and interpret the result.  The
selected/confirmed/retained vocabulary in this module is research-only and is
never written into the production statement-link payload.

Historical legacy and legacy-assisted V2 policies are represented below only
as frozen checkpoint metadata.  They are not runnable profiles and this module
does not import the historical matcher.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace
import hashlib
import json
from typing import Any, Literal

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
    InputOrderContract,
    NoLinkReason,
    OrderedStatementRow,
    SelectedStatementEdge,
    StatementAlignmentResult,
    align_statements,
)
from doc_processing.matching.statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
    StatementPairEvidence as SharedStatementPairEvidence,
    collect_statement_pair_evidence,
)

from .report import clip_text
from .types import (
    Candidate,
    CandidateReport,
    GoldStatement,
    MatchResult,
    ReferenceStatementDiff,
    TypeAgreementAxis,
    classify_statement_type_agreement,
)


LEGACY_POLICY_ID = "legacy-2026"
EVIDENCE_V2_POLICY_ID = "evidence-v2"
PRODUCTION_BASELINE_POLICY_ID = "production-baseline-v2"
RECALL_FIRST_2026_POLICY_ID = "evidence-v2-recall-first-2026"
STRONG_FIRST_2026_POLICY_ID = "evidence-v2-strong-first-2026"

EVIDENCE_V2_ALGORITHM_VERSION = STATEMENT_ALIGNMENT_ALGORITHM_VERSION
EVIDENCE_V2_SCHEMA_VERSION = "statement-verifier-report-v6"
EVIDENCE_V2_REPORT_NAME = "verification_report.production-baseline-v2.json"
EVIDENCE_V2_MARKDOWN_REPORT_NAME = "verification_report.production-baseline-v2.md"
EVIDENCE_V2_NORMALIZATION_PROFILE_ID = "statement-identity-preparation-v1"
DEFAULT_DIAGNOSTIC_ALTERNATIVE_LIMIT = 5

EvidenceTier = Literal["exact", "full_body", "contained", "weak", "none"]
IdentityAxis = Literal[
    "exact", "full_body_equivalent", "contained_or_truncated", "weak", "none"
]
CompletenessAxis = Literal[
    "complete", "source_truncated", "candidate_truncated", "uncertain"
]
DecisionStatus = Literal[
    "normalized_exact",
    "full_body_equivalent",
    "contained_or_truncated",
    "ambiguous",
    "unmatched",
]
ConfirmationDisposition = Literal[
    "confirmed", "not_selected", "tier_not_confirmable", "command_conflict"
]


@dataclass(frozen=True, slots=True)
class EvidenceV2Settings:
    """Research-only evidence classification settings.

    These thresholds do not control assignment.  Assignment always uses
    ``DEFINITIVE_STATEMENT_ALIGNMENT_POLICY``.  They classify selected or diagnostic
    pair evidence after the core has returned.
    """

    min_full_overlap_tokens: int = 3
    min_full_source_recall: float = 0.80
    min_full_candidate_precision: float = 0.70
    min_full_order_similarity: float = 0.70
    min_containment_overlap_tokens: int = 6
    min_containment_shorter_coverage: float = 0.82
    min_containment_order_similarity: float = 0.55

    def __post_init__(self) -> None:
        for name in (
            "min_full_overlap_tokens",
            "min_containment_overlap_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "min_full_source_recall",
            "min_full_candidate_precision",
            "min_full_order_similarity",
            "min_containment_shorter_coverage",
            "min_containment_order_similarity",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"{name} must be a number between 0 and 1")

    def to_dict(self) -> dict[str, int | float]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceV2Settings:
        expected = {field.name for field in fields(cls)}
        missing = expected - set(payload)
        unknown = set(payload) - expected
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing: {', '.join(sorted(missing))}")
            if unknown:
                details.append(f"unknown: {', '.join(sorted(unknown))}")
            raise ValueError(
                "Invalid EvidenceV2Settings payload (" + "; ".join(details) + ")"
            )
        return cls(**payload)

    @property
    def settings_hash(self) -> str:
        return _canonical_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class EvidenceV2PolicyProfile:
    """One versioned research interpretation of the pinned production result."""

    profile_id: str
    settings: EvidenceV2Settings = EvidenceV2Settings()

    def __post_init__(self) -> None:
        if not self.profile_id or self.profile_id.strip() != self.profile_id:
            raise ValueError("profile_id must be a non-empty stable identifier")
        if not isinstance(self.settings, EvidenceV2Settings):
            raise TypeError("profile settings must be EvidenceV2Settings")

    @property
    def settings_hash(self) -> str:
        return self.settings.settings_hash

    @property
    def semantic_hash(self) -> str:
        return _canonical_hash(self.to_dict(include_hashes=False))

    def to_dict(self, *, include_hashes: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "profile_id": self.profile_id,
            "algorithm_version": STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
            "normalization_profile_id": EVIDENCE_V2_NORMALIZATION_PROFILE_ID,
            "shared_evidence_version": STATEMENT_PAIR_EVIDENCE_VERSION,
            "shared_core_policy": DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.to_payload(),
            "primary_assignment": {
                "method": "canonical_definitive_production_matcher",
                "one_to_one": True,
                "trusted_order_monotonic": True,
                "crossing_or_untrusted_order_independent": True,
            },
            "research_adapter": {
                "selected": "shared_core_selected_edge",
                "confirmed": "selected_edge_passing_conservative_command_gate",
                "retained": "selected_edge_available_to_downstream_analysis",
            },
            "settings": self.settings.to_dict(),
        }
        if include_hashes:
            payload["settings_sha256"] = self.settings_hash
            payload["semantic_sha256"] = self.semantic_hash
        return payload


EVIDENCE_V2_BASELINE_PROFILE = EvidenceV2PolicyProfile(
    profile_id=PRODUCTION_BASELINE_POLICY_ID,
)


@dataclass(frozen=True, slots=True)
class HistoricalCheckpoint:
    """Immutable metadata for a persisted comparison; never a live profile."""

    policy_id: str
    kind: Literal["legacy", "legacy_assisted_v2"]
    semantic_sha256: str | None
    execution: Literal["persisted_reports_only"] = "persisted_reports_only"

    def to_dict(self) -> dict[str, str | None]:
        return {
            "policy_id": self.policy_id,
            "kind": self.kind,
            "semantic_sha256": self.semantic_sha256,
            "execution": self.execution,
        }


HISTORICAL_CHECKPOINTS = (
    HistoricalCheckpoint(LEGACY_POLICY_ID, "legacy", None),
    HistoricalCheckpoint(
        RECALL_FIRST_2026_POLICY_ID,
        "legacy_assisted_v2",
        "c4fc53f270ce0f778f29e9720c80fe775cc1a72e87817186a17bf22c10511725",
    ),
    HistoricalCheckpoint(
        STRONG_FIRST_2026_POLICY_ID,
        "legacy_assisted_v2",
        "e4c09b2ae1c7f38bc03fd0aa341ce934a62eb452c01d41f3d0600625335155a0",
    ),
)


def historical_checkpoint_by_id(policy_id: str) -> HistoricalCheckpoint:
    for checkpoint in HISTORICAL_CHECKPOINTS:
        if checkpoint.policy_id == policy_id:
            return checkpoint
    raise ValueError(f"Unknown historical checkpoint: {policy_id}")


def recall_policy_profiles() -> tuple[EvidenceV2PolicyProfile, ...]:
    """Return only live shared-core profiles; historical matchers are excluded."""

    return (EVIDENCE_V2_BASELINE_PROFILE,)


def policy_profile_by_id(profile_id: str) -> EvidenceV2PolicyProfile:
    for profile in recall_policy_profiles():
        if profile.profile_id == profile_id:
            return profile
    if profile_id == EVIDENCE_V2_POLICY_ID:
        return EVIDENCE_V2_BASELINE_PROFILE
    if profile_id in {item.policy_id for item in HISTORICAL_CHECKPOINTS}:
        raise ValueError(
            f"{profile_id!r} is a frozen historical checkpoint, not a live profile"
        )
    available = ", ".join(profile.profile_id for profile in recall_policy_profiles())
    raise ValueError(f"Unknown evidence profile {profile_id!r}; available: {available}")


@dataclass(frozen=True, slots=True)
class ResearchPairClassification:
    """Research classification derived from one shared pair-evidence value."""

    shared: SharedStatementPairEvidence
    type_agreement: TypeAgreementAxis
    failed_gates: tuple[str, ...]
    tier: EvidenceTier
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shared_evidence": self.shared.to_payload(),
            "type_agreement": self.type_agreement,
            "failed_gates": list(self.failed_gates),
            "tier": self.tier,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class V2CandidateReport:
    global_index: int
    part_file: str
    part_number: int
    index_in_part: int
    type: str
    excerpt: str
    evidence: ResearchPairClassification
    consumed_by_gold_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_index": self.global_index,
            "part_file": self.part_file,
            "part_number": self.part_number,
            "index_in_part": self.index_in_part,
            "type": self.type,
            "excerpt": self.excerpt,
            "consumed_by_gold_index": self.consumed_by_gold_index,
            "evidence": self.evidence.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class AssignmentDiagnostic:
    """Analysis-only observation that can never alter shared-core selection."""

    reason: NoLinkReason
    candidate_global_index: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "candidate_global_index": self.candidate_global_index,
        }


@dataclass(frozen=True, slots=True)
class V2MatchResult:
    gold_index: int
    gold_type: str
    gold_label: str | None
    gold_line_number: int | None
    gold_excerpt: str
    decision_status: DecisionStatus
    index_eligible: bool
    identity_selected: bool
    identity_confirmed: bool
    confirmation_disposition: ConfirmationDisposition
    identity: IdentityAxis
    completeness: CompletenessAxis
    type_agreement: TypeAgreementAxis
    acceptance_reason: str
    best_candidate: V2CandidateReport | None
    alternatives: tuple[V2CandidateReport, ...]
    assignment_diagnostics: tuple[AssignmentDiagnostic, ...] = ()
    reference_comparison: ReferenceStatementDiff | None = None

    def __post_init__(self) -> None:
        if self.identity_confirmed and not self.identity_selected:
            raise ValueError("a confirmed identity must also be selected")
        if self.identity_confirmed and not self.index_eligible:
            raise ValueError("a confirmed identity must also be retained")
        if (
            self.identity_selected or self.index_eligible
        ) and self.best_candidate is None:
            raise ValueError("selected or retained evidence requires a best candidate")
        ids = [
            item.global_index
            for item in (self.best_candidate, *self.alternatives)
            if item is not None
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("best candidate and alternatives must be unique")
        if self.identity_confirmed != (self.confirmation_disposition == "confirmed"):
            raise ValueError("confirmation disposition contradicts confirmation")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gold_index": self.gold_index,
            "gold_type": self.gold_type,
            "gold_label": self.gold_label,
            "gold_line_number": self.gold_line_number,
            "gold_excerpt": self.gold_excerpt,
            "decision_status": self.decision_status,
            "index_eligible": self.index_eligible,
            "identity_selected": self.identity_selected,
            "identity_confirmed": self.identity_confirmed,
            "confirmation_disposition": self.confirmation_disposition,
            "identity": self.identity,
            "completeness": self.completeness,
            "type_agreement": self.type_agreement,
            "acceptance_reason": self.acceptance_reason,
            "best_candidate": (
                self.best_candidate.to_dict() if self.best_candidate else None
            ),
            "alternatives": [item.to_dict() for item in self.alternatives],
            "assignment_diagnostics": [
                item.to_dict() for item in self.assignment_diagnostics
            ],
            "reference_comparison": (
                self.reference_comparison.to_dict()
                if self.reference_comparison is not None
                else None
            ),
        }


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _gold_id(gold: GoldStatement) -> str:
    return f"gold:{gold.index}"


def _candidate_id(candidate: Candidate) -> str:
    return f"candidate:{candidate.global_index}"


def _ordered_gold(gold: list[GoldStatement]) -> list[GoldStatement]:
    ordered = sorted(gold, key=lambda row: row.index)
    if len({row.index for row in ordered}) != len(ordered):
        raise ValueError("research baseline requires unique gold indices")
    return ordered


def _ordered_candidates(candidates: list[Candidate]) -> list[Candidate]:
    ordered = sorted(
        candidates,
        key=lambda row: (
            row.part_number,
            row.part_file,
            row.index_in_part,
            row.global_index,
        ),
    )
    if len({row.global_index for row in ordered}) != len(ordered):
        raise ValueError("research baseline requires unique candidate indices")
    return ordered


def prepare_research_rows(
    gold: list[GoldStatement], candidates: list[Candidate]
) -> tuple[tuple[OrderedStatementRow, ...], tuple[OrderedStatementRow, ...]]:
    """Adapt historical verifier DTOs without copying production preparation."""

    sources = tuple(
        OrderedStatementRow(
            stable_id=_gold_id(row),
            sequence_index=position,
            content=(prepared := PreparedStatementContent.from_text(row.content_raw)),
            command_content=prepared,
            raw_command_content=prepared,
        )
        for position, row in enumerate(_ordered_gold(gold))
    )
    candidate_rows = tuple(
        OrderedStatementRow(
            stable_id=_candidate_id(row),
            sequence_index=position,
            content=PreparedStatementContent.from_text(row.statement_raw),
        )
        for position, row in enumerate(_ordered_candidates(candidates))
    )
    return sources, candidate_rows


def run_production_baseline(
    source_rows: tuple[OrderedStatementRow, ...],
    candidate_rows: tuple[OrderedStatementRow, ...],
    *,
    order_contract: InputOrderContract,
    evidence_by_pair: dict[tuple[str, str], SharedStatementPairEvidence] | None = None,
) -> StatementAlignmentResult:
    """Run the definitive production matcher on prepared rows."""

    return align_statements(
        source_rows,
        candidate_rows,
        order_contract=order_contract,
        evidence_by_pair=evidence_by_pair,
    )


def _collect_diagnostic_evidence(
    source_rows: tuple[OrderedStatementRow, ...],
    candidate_rows: tuple[OrderedStatementRow, ...],
) -> dict[tuple[str, str], SharedStatementPairEvidence]:
    """Collect each requested pair once from already prepared research rows."""

    return {
        (source.stable_id, candidate.stable_id): collect_statement_pair_evidence(
            source.content,
            candidate.content,
            command_source=source.command_content,
            raw_command_source=source.raw_command_content,
        )
        for source in source_rows
        for candidate in candidate_rows
    }


def classify_research_pair(
    shared: SharedStatementPairEvidence,
    *,
    type_agreement: TypeAgreementAxis,
    settings: EvidenceV2Settings,
) -> ResearchPairClassification:
    scores = shared.scores
    failed: list[str] = []
    if scores.overlap_count < settings.min_full_overlap_tokens:
        failed.append("full_overlap")
    if scores.multiset_recall < settings.min_full_source_recall:
        failed.append("full_source_recall")
    if scores.multiset_precision < settings.min_full_candidate_precision:
        failed.append("full_candidate_precision")
    if scores.ordered_similarity < settings.min_full_order_similarity:
        failed.append("full_order_similarity")
    if shared.command_evidence.conflicting:
        failed.append("command_conflict")

    full = (
        scores.overlap_count >= settings.min_full_overlap_tokens
        and scores.multiset_recall >= settings.min_full_source_recall
        and scores.multiset_precision >= settings.min_full_candidate_precision
        and scores.ordered_similarity >= settings.min_full_order_similarity
    )
    shorter_coverage = max(scores.multiset_recall, scores.multiset_precision)
    contained = (
        scores.overlap_count >= settings.min_containment_overlap_tokens
        and shorter_coverage >= settings.min_containment_shorter_coverage
        and scores.ordered_similarity >= settings.min_containment_order_similarity
    )
    if shared.exact_safe_equal:
        tier: EvidenceTier = "exact"
        reason = "shared_exact_safe_equality"
    elif full:
        tier = "full_body"
        reason = "shared_full_body_gate"
    elif contained:
        tier = "contained"
        reason = "shared_partial_production_gate"
    elif scores.overlap_count:
        tier = "weak"
        reason = "below_research_identity_gate"
    else:
        tier = "none"
        reason = "no_shared_normalized_tokens"
    return ResearchPairClassification(
        shared=shared,
        type_agreement=type_agreement,
        failed_gates=tuple(failed),
        tier=tier,
        reason=reason,
    )


def compare_statement_pair_v2(
    source: GoldStatement,
    candidate: Candidate,
    settings: EvidenceV2Settings = EvidenceV2Settings(),
) -> ResearchPairClassification:
    source_content = PreparedStatementContent.from_text(source.content_raw)
    candidate_content = PreparedStatementContent.from_text(candidate.statement_raw)
    shared = collect_statement_pair_evidence(
        source_content,
        candidate_content,
        command_source=source_content,
        raw_command_source=source_content,
    )
    return classify_research_pair(
        shared,
        type_agreement=classify_statement_type_agreement(
            source.raw_statement_type, candidate.raw_statement_type
        ),
        settings=settings,
    )


def _assessment_for_edge(
    edge: SelectedStatementEdge,
    source: GoldStatement,
    candidate: Candidate,
    settings: EvidenceV2Settings,
) -> ResearchPairClassification:
    return classify_research_pair(
        edge.evidence,
        type_agreement=classify_statement_type_agreement(
            source.raw_statement_type, candidate.raw_statement_type
        ),
        settings=settings,
    )


def _candidate_report(
    candidate: Candidate,
    evidence: ResearchPairClassification,
    *,
    consumed_by_gold_index: int | None = None,
) -> V2CandidateReport:
    return V2CandidateReport(
        global_index=candidate.global_index,
        part_file=candidate.part_file,
        part_number=candidate.part_number,
        index_in_part=candidate.index_in_part,
        type=candidate.statement_type,
        excerpt=clip_text(candidate.statement_raw),
        evidence=evidence,
        consumed_by_gold_index=consumed_by_gold_index,
    )


def _assessment_rank(
    assessment: ResearchPairClassification, candidate: Candidate
) -> tuple[Any, ...]:
    tier_rank = {"exact": 4, "full_body": 3, "contained": 2, "weak": 1, "none": 0}
    return (
        tier_rank[assessment.tier],
        assessment.shared.source_recall,
        assessment.shared.candidate_precision,
        assessment.shared.ordered_similarity,
        assessment.shared.multiset_overlap_count,
        -candidate.part_number,
        candidate.part_file,
        -candidate.index_in_part,
        -candidate.global_index,
    )


def _identity(assessment: ResearchPairClassification | None) -> IdentityAxis:
    if assessment is None:
        return "none"
    return {
        "exact": "exact",
        "full_body": "full_body_equivalent",
        "contained": "contained_or_truncated",
        "weak": "weak",
        "none": "none",
    }[assessment.tier]  # type: ignore[return-value]


def _completeness(assessment: ResearchPairClassification | None) -> CompletenessAxis:
    if assessment is None:
        return "uncertain"
    if assessment.tier in {"exact", "full_body"}:
        return "complete"
    if assessment.shared.source_recall < assessment.shared.candidate_precision:
        return "candidate_truncated"
    if assessment.shared.candidate_precision < assessment.shared.source_recall:
        return "source_truncated"
    return "uncertain"


def _status(
    assessment: ResearchPairClassification | None, selected: bool
) -> DecisionStatus:
    if assessment is None:
        return "unmatched"
    if selected:
        return {
            "exact": "normalized_exact",
            "full_body": "full_body_equivalent",
            "contained": "contained_or_truncated",
            "weak": "full_body_equivalent",
            "none": "full_body_equivalent",
        }[assessment.tier]  # type: ignore[return-value]
    if assessment.tier == "contained":
        return "contained_or_truncated"
    if assessment.tier in {"exact", "full_body"}:
        return "ambiguous"
    return "unmatched"


def compare_paper_v2(
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    *,
    settings: EvidenceV2Settings | None = None,
    profile: EvidenceV2PolicyProfile | None = None,
    collect_diagnostics: bool = False,
) -> list[V2MatchResult]:
    """Run the shared production core once, then derive research semantics."""

    active = profile or EVIDENCE_V2_BASELINE_PROFILE
    if settings is not None:
        if profile is not None and settings != profile.settings:
            raise ValueError("settings must match the supplied policy profile")
        active = replace(active, settings=settings)
    if not isinstance(collect_diagnostics, bool):
        raise TypeError("diagnostic collection must be boolean")
    ordered_gold = _ordered_gold(gold_statements)
    ordered_candidates = _ordered_candidates(candidates)
    source_rows, candidate_rows = prepare_research_rows(
        ordered_gold, ordered_candidates
    )
    diagnostic_evidence = (
        _collect_diagnostic_evidence(source_rows, candidate_rows)
        if collect_diagnostics
        else None
    )
    core = run_production_baseline(
        source_rows,
        candidate_rows,
        order_contract="untrusted",
        evidence_by_pair=diagnostic_evidence,
    )
    source_by_id = {_gold_id(row): row for row in ordered_gold}
    candidate_by_id = {_candidate_id(row): row for row in ordered_candidates}
    edge_by_source = {edge.source_id: edge for edge in core.selected_edges}
    selected_candidate_owner = {
        edge.candidate_id: source_by_id[edge.source_id].index
        for edge in core.selected_edges
    }
    unlinked_by_source = {
        row.stable_id: row for row in core.unlinked_rows if row.side == "source"
    }

    results: list[V2MatchResult] = []
    for source in ordered_gold:
        source_id = _gold_id(source)
        edge = edge_by_source.get(source_id)
        chosen_candidate = candidate_by_id.get(edge.candidate_id) if edge else None
        chosen_assessment = (
            _assessment_for_edge(edge, source, chosen_candidate, active.settings)
            if edge is not None and chosen_candidate is not None
            else None
        )

        ranked: list[tuple[Candidate, ResearchPairClassification]] = []
        if collect_diagnostics:
            assert diagnostic_evidence is not None
            ranked = [
                (
                    candidate,
                    classify_research_pair(
                        diagnostic_evidence[(source_id, _candidate_id(candidate))],
                        type_agreement=classify_statement_type_agreement(
                            source.raw_statement_type,
                            candidate.raw_statement_type,
                        ),
                        settings=active.settings,
                    ),
                )
                for candidate in ordered_candidates
            ]
            ranked.sort(
                key=lambda item: _assessment_rank(item[1], item[0]), reverse=True
            )
        diagnostic_best = ranked[0] if ranked else None
        best_candidate = chosen_candidate
        best_assessment = chosen_assessment
        if best_candidate is None and diagnostic_best is not None:
            best_candidate, best_assessment = diagnostic_best

        selected = edge is not None
        confirmed = bool(
            selected
            and chosen_assessment is not None
            and chosen_assessment.tier in {"exact", "full_body"}
            and not chosen_assessment.shared.command_evidence.conflicting
        )
        retained = selected
        if confirmed:
            confirmation: ConfirmationDisposition = "confirmed"
        elif not selected or chosen_assessment is None:
            confirmation = "not_selected"
        elif chosen_assessment.tier not in {"exact", "full_body"}:
            confirmation = "tier_not_confirmable"
        else:
            confirmation = "command_conflict"

        candidate_report = (
            _candidate_report(
                best_candidate,
                best_assessment,
                consumed_by_gold_index=(
                    selected_candidate_owner.get(_candidate_id(best_candidate))
                    if selected_candidate_owner.get(_candidate_id(best_candidate))
                    != source.index
                    else None
                ),
            )
            if best_candidate is not None and best_assessment is not None
            else None
        )
        alternatives = tuple(
            _candidate_report(
                candidate,
                assessment,
                consumed_by_gold_index=(
                    selected_candidate_owner.get(_candidate_id(candidate))
                    if selected_candidate_owner.get(_candidate_id(candidate))
                    != source.index
                    else None
                ),
            )
            for candidate, assessment in ranked
            if best_candidate is None
            or candidate.global_index != best_candidate.global_index
        )[:DEFAULT_DIAGNOSTIC_ALTERNATIVE_LIMIT]

        audit: tuple[AssignmentDiagnostic, ...] = ()
        if collect_diagnostics and edge is None:
            unlinked = unlinked_by_source[source_id]
            candidate_index = best_candidate.global_index if best_candidate else None
            if unlinked.reason != "no_admissible_pair":
                audit = (
                    AssignmentDiagnostic(
                        reason=unlinked.reason,
                        candidate_global_index=candidate_index,
                    ),
                )

        assessment_for_axes = chosen_assessment
        results.append(
            V2MatchResult(
                gold_index=source.index,
                gold_type=source.statement_type,
                gold_label=source.label,
                gold_line_number=source.line_number,
                gold_excerpt=clip_text(source.content_raw),
                decision_status=_status(assessment_for_axes, selected),
                index_eligible=retained,
                identity_selected=selected,
                identity_confirmed=confirmed,
                confirmation_disposition=confirmation,
                identity=_identity(assessment_for_axes),
                completeness=_completeness(assessment_for_axes),
                type_agreement=(
                    assessment_for_axes.type_agreement
                    if assessment_for_axes is not None
                    else "unavailable"
                ),
                acceptance_reason=(
                    assessment_for_axes.reason
                    if selected and assessment_for_axes is not None
                    else unlinked_by_source[source_id].reason
                ),
                best_candidate=candidate_report,
                alternatives=alternatives,
                assignment_diagnostics=audit,
            )
        )
    return results


def summarize_v2_matches(
    matches: list[V2MatchResult],
    *,
    output_total: int,
    output_files: int,
    skipped_candidates: int,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for match in matches:
        counts[f"identity_{match.identity}"] += 1
        counts[f"completeness_{match.completeness}"] += 1
        counts[f"type_agreement_{match.type_agreement}"] += 1
        counts[f"decision_{match.decision_status}"] += 1
        counts[f"confirmation_{match.confirmation_disposition}"] += 1
        counts[
            "index_eligible_total"
            if match.index_eligible
            else "ineligible_identity_total"
        ] += 1
        counts[
            "selected_identity_total"
            if match.identity_selected
            else "unselected_identity_total"
        ] += 1
        counts[
            "confirmed_identity_total"
            if match.identity_confirmed
            else "unconfirmed_identity_total"
        ] += 1
        counts[
            "reported_candidate_total"
            if match.best_candidate is not None
            else "unreported_candidate_total"
        ] += 1
        for diagnostic in match.assignment_diagnostics:
            counts["assignment_diagnostic_total"] += 1
            counts[f"assignment_diagnostic_reason_{diagnostic.reason}"] += 1
    counts.update(
        gold_total=len(matches),
        output_total=output_total,
        output_files=output_files,
        parse_errors=0,
        skipped_candidates=skipped_candidates,
    )
    return dict(counts)


def render_v2_markdown_report(
    *,
    paper_id: str,
    matches: list[V2MatchResult],
    summary: dict[str, int],
    json_report_path: str,
    profile: EvidenceV2PolicyProfile = EVIDENCE_V2_BASELINE_PROFILE,
) -> str:
    lines = [
        f"# Shared-core statement verification: {paper_id}",
        "",
        f"- Schema: `{EVIDENCE_V2_SCHEMA_VERSION}`",
        f"- Policy: `{profile.profile_id}`",
        f"- Policy semantic hash: `{profile.semantic_hash}`",
        f"- Shared core: `{DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.policy_id}`",
        f"- Machine report: `{json_report_path}`",
        "- Counts from older V2/legacy reports are not the same policy.",
        "- Input order: historical statements.json/source-discovery order; canonical production replay is owned by the separate evaluation lane.",
        "",
        "## Summary",
        "",
        f"- Selected: {summary.get('selected_identity_total', 0)}",
        f"- Confirmed: {summary.get('confirmed_identity_total', 0)}",
        f"- Retained: {summary.get('index_eligible_total', 0)}",
        "",
        "## Results",
        "",
        "| Gold | Decision | Selected | Confirmed | Candidate | Reason |",
        "| ---: | --- | :---: | :---: | ---: | --- |",
    ]
    for match in matches:
        candidate = match.best_candidate.global_index if match.best_candidate else "-"
        lines.append(
            f"| {match.gold_index} | {match.decision_status} | "
            f"{'yes' if match.identity_selected else 'no'} | "
            f"{'yes' if match.identity_confirmed else 'no'} | {candidate} | "
            f"{match.acceptance_reason} |"
        )
    return "\n".join(lines) + "\n"


def v2_reference_adapter(matches: list[V2MatchResult]) -> list[MatchResult]:
    """Expose only confirmed selected identities to reference analysis."""

    adapted: list[MatchResult] = []
    for match in matches:
        candidate = match.best_candidate
        candidate_report = (
            CandidateReport(
                part_file=candidate.part_file,
                part_number=candidate.part_number,
                index_in_part=candidate.index_in_part,
                global_index=candidate.global_index,
                type=candidate.type,
                excerpt=candidate.excerpt,
                metrics={
                    "token_recall": candidate.evidence.shared.source_recall,
                    "token_precision": candidate.evidence.shared.candidate_precision,
                    "ordered_similarity": candidate.evidence.shared.ordered_similarity,
                },
            )
            if candidate is not None and match.identity_confirmed
            else None
        )
        if match.identity_confirmed:
            result = "matched"
            quality = "exact"
        elif match.identity == "weak":
            result = "truncated_like"
            quality = "none"
        else:
            result = "missing"
            quality = "none"
        adapted.append(
            MatchResult(
                gold_index=match.gold_index,
                gold_type=match.gold_type,
                gold_label=match.gold_label,
                gold_line_number=match.gold_line_number,
                gold_excerpt=match.gold_excerpt,
                result=result,  # type: ignore[arg-type]
                reason=f"shared_core:{match.acceptance_reason}",
                match_quality=quality,  # type: ignore[arg-type]
                coverage_metrics=None,
                recovered_out_of_window=False,
                best_same_type_candidate=candidate_report,
                best_cross_type_candidate=None,
            )
        )
    return adapted


def attach_reference_diffs(
    matches: list[V2MatchResult],
    reference_diffs: dict[int, ReferenceStatementDiff],
) -> list[V2MatchResult]:
    return [
        replace(match, reference_comparison=reference_diffs.get(match.gold_index))
        for match in matches
    ]


__all__ = [
    "EVIDENCE_V2_ALGORITHM_VERSION",
    "EVIDENCE_V2_BASELINE_PROFILE",
    "EVIDENCE_V2_MARKDOWN_REPORT_NAME",
    "EVIDENCE_V2_NORMALIZATION_PROFILE_ID",
    "EVIDENCE_V2_POLICY_ID",
    "EVIDENCE_V2_REPORT_NAME",
    "EVIDENCE_V2_SCHEMA_VERSION",
    "HISTORICAL_CHECKPOINTS",
    "LEGACY_POLICY_ID",
    "PRODUCTION_BASELINE_POLICY_ID",
    "RECALL_FIRST_2026_POLICY_ID",
    "STRONG_FIRST_2026_POLICY_ID",
    "AssignmentDiagnostic",
    "EvidenceV2PolicyProfile",
    "EvidenceV2Settings",
    "HistoricalCheckpoint",
    "ResearchPairClassification",
    "V2MatchResult",
    "attach_reference_diffs",
    "classify_research_pair",
    "compare_paper_v2",
    "compare_statement_pair_v2",
    "historical_checkpoint_by_id",
    "policy_profile_by_id",
    "prepare_research_rows",
    "recall_policy_profiles",
    "render_v2_markdown_report",
    "run_production_baseline",
    "summarize_v2_matches",
    "v2_reference_adapter",
]
