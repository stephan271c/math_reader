"""Bounded observability for the fragment reconciliation workflow."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, fields

from app.observability.contracts import JsonValue, snapshot_diagnostic_fields
from doc_processing.references.tex_overlay import (
    TexReferenceProjectionConflictExample,
    TexReferenceProjectionOutcome,
    TexReferenceProjectionResult,
    TexReferenceProjectionTotals,
    classify_tex_reference_projection_outcome,
)

from .contracts import (
    RECONCILIATION_POLICY_VERSION,
    PageHintSearchCounts,
    ReconciliationResult,
)


def _validate_nonnegative_counts(value: object, *, context: str) -> None:
    for item in fields(value):  # type: ignore[arg-type]
        count = getattr(value, item.name)
        if isinstance(count, tuple):
            continue
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{context} {item.name} must be a non-negative integer")


def _validate_named_counts(
    counts: tuple[tuple[str, int], ...], *, context: str
) -> None:
    if counts != tuple(sorted(counts)) or len({name for name, _ in counts}) != len(
        counts
    ):
        raise ValueError(f"{context} keys must be unique and sorted")
    if any(
        not name or isinstance(count, bool) or not isinstance(count, int) or count < 0
        for name, count in counts
    ):
        raise ValueError(f"{context} contains an invalid count")


@dataclass(frozen=True, slots=True)
class TexRenderAdmissionCounts:
    total: int = 0
    usable: int = 0
    ignored: int = 0
    by_reason: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="TeX render admission")
        _validate_named_counts(self.by_reason, context="TeX admission reasons")
        if self.usable + self.ignored != self.total:
            raise ValueError("TeX render-admission outcomes must reconcile to total")
        if sum(count for _, count in self.by_reason) != self.total:
            raise ValueError("TeX render-admission reasons must reconcile to total")

    def to_payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "usable": self.usable,
            "ignored": self.ignored,
            "by_reason": dict(self.by_reason),
        }


@dataclass(frozen=True, slots=True)
class TexAuthorNumberCounts:
    total: int = 0
    known: int = 0
    unnumbered: int = 0
    unknown: int = 0

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="TeX author number")
        if self.known + self.unnumbered + self.unknown != self.total:
            raise ValueError("TeX author-number states must reconcile to total")

    def to_payload(self) -> dict[str, int]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True, slots=True)
class StatementPairCounts:
    total: int = 0
    paired: int = 0
    unpaired: int = 0
    by_relationship: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="statement pair")
        _validate_named_counts(self.by_relationship, context="pair relationships")
        if self.paired + self.unpaired != self.total:
            raise ValueError("statement pair outcomes must reconcile to total")
        if sum(count for _, count in self.by_relationship) != self.total:
            raise ValueError("pair relationships must reconcile to total")

    def to_payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "paired": self.paired,
            "unpaired": self.unpaired,
            "by_relationship": dict(self.by_relationship),
        }


@dataclass(frozen=True, slots=True)
class StatementFragmentCounts:
    total: int = 0
    located: int = 0
    unlocated: int = 0
    by_kind: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="statement fragment")
        _validate_named_counts(self.by_kind, context="fragment kinds")
        if self.located + self.unlocated != self.total:
            raise ValueError("fragment location outcomes must reconcile to total")
        if sum(count for _, count in self.by_kind) != self.total:
            raise ValueError("fragment kinds must reconcile to total")

    def to_payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "located": self.located,
            "unlocated": self.unlocated,
            "by_kind": dict(self.by_kind),
        }


@dataclass(frozen=True, slots=True)
class ProofAdmissionCounts:
    total: int = 0
    usable: int = 0
    ignored: int = 0
    by_reason: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="proof admission")
        _validate_named_counts(self.by_reason, context="proof admission reasons")
        if self.usable + self.ignored != self.total:
            raise ValueError("proof admissions must reconcile to total")
        if sum(count for _, count in self.by_reason) != self.total:
            raise ValueError("proof admission reasons must reconcile to total")

    def to_payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "usable": self.usable,
            "ignored": self.ignored,
            "by_reason": dict(self.by_reason),
        }


@dataclass(frozen=True, slots=True)
class CanonicalProofCounts:
    total: int = 0
    by_origin: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="canonical proof")
        _validate_named_counts(self.by_origin, context="canonical proof origins")
        if sum(count for _, count in self.by_origin) != self.total:
            raise ValueError("canonical proof origins must reconcile to total")

    def to_payload(self) -> dict[str, object]:
        return {"total": self.total, "by_origin": dict(self.by_origin)}


@dataclass(frozen=True, slots=True)
class SearchBoundCounts:
    total: int = 0
    bounded_failures: int = 0
    order_conflicts: int = 0
    by_kind: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonnegative_counts(self, context="source-order search")
        _validate_named_counts(self.by_kind, context="source-order bound kinds")
        if sum(count for _, count in self.by_kind) != self.total:
            raise ValueError("source-order bound kinds must reconcile to total")

    def to_payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "bounded_failures": self.bounded_failures,
            "order_conflicts": self.order_conflicts,
            "by_kind": dict(self.by_kind),
        }


def _projection_conflict_payload(
    row: TexReferenceProjectionConflictExample,
) -> dict[str, JsonValue]:
    return {
        "reason_code": row.reason_code,
        "conflict_fields": list(row.conflict_fields),
        "source_final_index": row.source_final_index,
        "target_final_index": row.target_final_index,
    }


@dataclass(frozen=True, slots=True)
class ReconciliationObservabilitySummary:
    policy_version: str
    residual_geometry_abstention_count: int = 0
    admission_counts: TexRenderAdmissionCounts = field(
        default_factory=TexRenderAdmissionCounts
    )
    author_number_counts: TexAuthorNumberCounts = field(
        default_factory=TexAuthorNumberCounts
    )
    pair_counts: StatementPairCounts = field(default_factory=StatementPairCounts)
    fragment_counts: StatementFragmentCounts = field(
        default_factory=StatementFragmentCounts
    )
    proof_admission_counts: ProofAdmissionCounts = field(
        default_factory=ProofAdmissionCounts
    )
    canonical_proof_counts: CanonicalProofCounts = field(
        default_factory=CanonicalProofCounts
    )
    search_bound_counts: SearchBoundCounts = field(default_factory=SearchBoundCounts)
    page_hint_search_counts: PageHintSearchCounts = field(
        default_factory=PageHintSearchCounts
    )
    reference_projection_outcome: TexReferenceProjectionOutcome = "no_tex"
    reference_projection_totals: TexReferenceProjectionTotals | None = None
    reference_projection_conflict_examples: tuple[
        TexReferenceProjectionConflictExample, ...
    ] = ()

    def __post_init__(self) -> None:
        if self.policy_version != RECONCILIATION_POLICY_VERSION:
            raise ValueError("unsupported reconciliation policy version")
        if self.residual_geometry_abstention_count < 0:
            raise ValueError("residual geometry abstention count must be nonnegative")
        if len(self.reference_projection_conflict_examples) > 5:
            raise ValueError("reference conflict examples must be bounded")

    @classmethod
    def from_results(
        cls,
        reconciliation: ReconciliationResult,
        *,
        projection: TexReferenceProjectionResult | None,
        include_details: bool = True,
    ) -> ReconciliationObservabilitySummary:
        admissions = reconciliation.render_admission_decisions
        admission_reasons = Counter(row.reason for row in admissions)
        number_states = Counter(row.author_number.state for row in admissions)
        pairs = reconciliation.pair_decisions
        relationships = Counter(row.relationship for row in pairs)
        fragments = reconciliation.fragment_decisions
        fragment_kinds = Counter(row.kind for row in fragments)
        proof_admissions = reconciliation.proof_admission_decisions
        proof_reasons = Counter(row.reason for row in proof_admissions)
        canonical_proofs = reconciliation.canonical_proof_decisions
        proof_origins = Counter(row.origin for row in canonical_proofs)
        searches = reconciliation.source_order_search_decisions
        bound_kinds = Counter(row.bound.kind for row in searches)
        totals = projection.totals if projection is not None else None
        return cls(
            policy_version=reconciliation.policy_version,
            residual_geometry_abstention_count=(
                reconciliation.residual_geometry_abstention_count
            ),
            admission_counts=TexRenderAdmissionCounts(
                total=len(admissions),
                usable=sum(row.status == "usable" for row in admissions),
                ignored=sum(row.status == "ignored" for row in admissions),
                by_reason=tuple(sorted(admission_reasons.items())),
            ),
            author_number_counts=TexAuthorNumberCounts(
                total=len(admissions),
                known=number_states["known"],
                unnumbered=number_states["unnumbered"],
                unknown=number_states["unknown"],
            ),
            pair_counts=StatementPairCounts(
                total=len(pairs),
                paired=sum(row.outcome == "paired" for row in pairs),
                unpaired=sum(row.outcome == "unpaired" for row in pairs),
                by_relationship=tuple(sorted(relationships.items())),
            ),
            fragment_counts=StatementFragmentCounts(
                total=len(fragments),
                located=sum(row.has_markdown for row in fragments),
                unlocated=sum(not row.has_markdown for row in fragments),
                by_kind=tuple(sorted(fragment_kinds.items())),
            ),
            proof_admission_counts=ProofAdmissionCounts(
                total=len(proof_admissions),
                usable=sum(row.status == "usable" for row in proof_admissions),
                ignored=sum(row.status == "ignored" for row in proof_admissions),
                by_reason=tuple(sorted(proof_reasons.items())),
            ),
            canonical_proof_counts=CanonicalProofCounts(
                total=len(canonical_proofs),
                by_origin=tuple(sorted(proof_origins.items())),
            ),
            search_bound_counts=SearchBoundCounts(
                total=len(searches),
                bounded_failures=sum(
                    row.bound.hard_bounded and not row.accepted for row in searches
                ),
                order_conflicts=sum(
                    row.bound.reason == "order_conflict" for row in searches
                ),
                by_kind=tuple(sorted(bound_kinds.items())),
            ),
            page_hint_search_counts=reconciliation.page_hint_search_counts,
            reference_projection_outcome=classify_tex_reference_projection_outcome(
                projection.decisions if projection is not None else None
            ),
            reference_projection_totals=totals,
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
        )

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "policy_version": self.policy_version,
            "render_admission_counts": self.admission_counts.to_payload(),
            "author_number_counts": self.author_number_counts.to_payload(),
            "statement_pair_counts": self.pair_counts.to_payload(),
            "statement_fragment_counts": self.fragment_counts.to_payload(),
            "proof_admission_counts": self.proof_admission_counts.to_payload(),
            "canonical_proof_counts": self.canonical_proof_counts.to_payload(),
            "search_bound_counts": self.search_bound_counts.to_payload(),
            "page_hint_search_counts": {
                item.name: getattr(self.page_hint_search_counts, item.name)
                for item in fields(self.page_hint_search_counts)
            },
            "residual_geometry_abstention_count": (
                self.residual_geometry_abstention_count
            ),
            "reference_projection_outcome": self.reference_projection_outcome,
        }
        if self.reference_projection_totals is not None:
            payload["reference_projection_totals"] = (
                self.reference_projection_totals.to_payload()
            )
        return payload

    def reconciliation_diagnostic_fields(
        self, *, include_details: bool = True
    ) -> dict[str, JsonValue]:
        del include_details
        payload: dict[str, JsonValue] = {
            "reconciliation_policy_version": self.policy_version,
            "tex_statement_count": self.admission_counts.total,
            "tex_render_usable_count": self.admission_counts.usable,
            "tex_render_ignored_count": self.admission_counts.ignored,
            "tex_admission_reason_counts": dict(self.admission_counts.by_reason),
            "tex_number_known_count": self.author_number_counts.known,
            "tex_number_unnumbered_count": self.author_number_counts.unnumbered,
            "tex_number_unknown_count": self.author_number_counts.unknown,
            "statement_pair_count": self.pair_counts.paired,
            "standalone_tex_count": self.pair_counts.unpaired,
            "statement_fragment_count": self.fragment_counts.total,
            "statement_fragment_located_count": self.fragment_counts.located,
            "statement_fragment_unlocated_count": self.fragment_counts.unlocated,
            "statement_fragment_kind_counts": dict(self.fragment_counts.by_kind),
            "tex_proof_usable_count": self.proof_admission_counts.usable,
            "tex_proof_ignored_count": self.proof_admission_counts.ignored,
            "tex_proof_admission_reason_counts": dict(
                self.proof_admission_counts.by_reason
            ),
            "canonical_proof_origin_counts": dict(
                self.canonical_proof_counts.by_origin
            ),
            "search_bound_kind_counts": dict(self.search_bound_counts.by_kind),
            "bounded_search_failure_count": self.search_bound_counts.bounded_failures,
            "order_conflicting_anchor_count": self.search_bound_counts.order_conflicts,
            "synctex_hinted_search_count": (
                self.page_hint_search_counts.hinted_searches
            ),
            "synctex_page_window_match_count": (
                self.page_hint_search_counts.page_window_matches
            ),
            "synctex_widened_window_match_count": (
                self.page_hint_search_counts.widened_window_matches
            ),
            "synctex_monotonic_fallback_count": (
                self.page_hint_search_counts.monotonic_fallbacks
            ),
            "synctex_bound_conflict_count": (
                self.page_hint_search_counts.bound_conflicts
            ),
            "residual_geometry_abstention_count": (
                self.residual_geometry_abstention_count
            ),
        }
        return snapshot_diagnostic_fields(payload)

    def reference_projection_diagnostic_fields(
        self, *, include_details: bool = True
    ) -> dict[str, JsonValue]:
        totals = self.reference_projection_totals
        if totals is None:
            raise ValueError(
                "reconciliation summary has no reference projection totals"
            )
        payload: dict[str, JsonValue] = {
            "projection_outcome": self.reference_projection_outcome,
            **{
                f"reference_{name}_count": value
                for name, value in totals.to_payload().items()
                if isinstance(value, int)
            },
        }
        if include_details:
            payload["reference_conflict_examples"] = [
                _projection_conflict_payload(row)
                for row in self.reference_projection_conflict_examples
            ]
        return snapshot_diagnostic_fields(payload)


__all__ = [
    "CanonicalProofCounts",
    "ProofAdmissionCounts",
    "ReconciliationObservabilitySummary",
    "StatementFragmentCounts",
    "StatementPairCounts",
    "SearchBoundCounts",
    "TexAuthorNumberCounts",
    "TexRenderAdmissionCounts",
]
