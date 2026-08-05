"""Build exact TeX theorem edges, then merge them into resolved references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
)

from .contracts import (
    InternalReferenceResolverStatementPayload,
)
from .resolved_graph import (
    CanonicalStatementTarget,
    ResolvedReferenceEntry,
    ResolvedReferenceGraph,
    StatementTargetIdentity,
    StatementTargetIdentityConflictError,
    TargetIdentityConflictField,
)
from .prepared_tex_references import (
    PreparedTexMentionFacts,
    PreparedTexReferenceView,
    PreparedTexStatementFacts,
    PreparedTexTargetFacts,
    prepare_tex_reference_view,
)


TexEdgeDecisionKind = Literal[
    "corroborated",
    "corrected",
    "projected",
    "ambiguous_locator_appended",
    "self_target",
    "custom_target_unrepresented",
    "non_statement_target",
    "equation_target_retained",
    "source_absent",
    "target_absent",
    "orphaned",
    "ambiguous",
    "proof_not_accepted",
    "target_identity_conflict",
]
TexReferenceProjectionOutcome = Literal[
    "full_tex_projection",
    "degraded_tex_projection",
    "base_graph_fallback",
    "no_tex",
]
TEX_REFERENCE_PROJECTION_OUTCOMES = {
    "full_tex_projection",
    "degraded_tex_projection",
    "base_graph_fallback",
    "no_tex",
}

_TEX_EDGE_DECISION_KINDS = frozenset(get_args(TexEdgeDecisionKind))
_REFERENCE_OWNER_KINDS = {"statement", "proof"}
_REFERENCE_TARGET_KINDS = {
    "statement",
    "equation",
    "bibliography",
    "label",
    "non_math",
    "figure",
    "table",
    "section",
    "item",
}
_TARGET_IDENTITY_CONFLICT_FIELDS = {
    "statement_type",
    "source_label",
    "display_number",
    "target_presence",
}
_APPLICATION_TEX_EDGE_DECISIONS: frozenset[TexEdgeDecisionKind] = frozenset(
    {
        "corroborated",
        "corrected",
        "projected",
        "ambiguous_locator_appended",
    }
)
_BOUNDED_TEX_CONFLICT_DECISIONS = {
    "target_identity_conflict",
    "target_absent",
    "custom_target_unrepresented",
}


def _require_non_empty_string(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_optional_index(value: object, *, field: str) -> int | None:
    if value is None:
        return None
    return _require_index(value, field=field)


@dataclass(frozen=True, slots=True)
class TexReferenceEdge:
    """One mapped theorem edge ready for payload-independent merging."""

    mention_id: str
    owner_kind: str
    source_tex_index: int
    target_tex_index: int
    source_final_index: int
    target_final_index: int
    raw_tex: str
    target_type: str
    target_label: str | None
    target_display_number: str | None
    target_source_environment: str | None = None
    target_source_title: str | None = None
    target_display_type: str | None = None
    target_type_mapping: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.mention_id, field="TeX edge mention_id")
        if (
            not isinstance(self.owner_kind, str)
            or self.owner_kind not in _REFERENCE_OWNER_KINDS
        ):
            raise ValueError("TeX edge owner_kind is unknown")
        for field_name in (
            "source_tex_index",
            "target_tex_index",
            "source_final_index",
            "target_final_index",
        ):
            _require_index(
                getattr(self, field_name),
                field=f"TeX edge {field_name}",
            )
        _require_non_empty_string(self.raw_tex, field="TeX edge raw_tex")
        if not isinstance(self.target_type, str):
            raise ValueError("TeX reference edge target type must be a string")
        canonical_type = normalize_type(self.target_type)
        if canonical_type is None:
            raise ValueError("TeX reference edge has unknown target statement type")
        if self.target_type != canonical_type:
            raise ValueError("TeX reference edge target type must be canonical")
        for field_name, value in (
            ("target_label", self.target_label),
            ("target_display_number", self.target_display_number),
        ):
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"TeX reference edge {field_name} must be a string or null"
                )
        if not (
            normalize_reference_label_canonical(self.target_label)
            or normalize_reference_label_canonical(self.target_display_number)
        ):
            raise ValueError("TeX reference edge target requires a usable locator")
        if self.target_type_mapping not in {
            None,
            "exact",
            "alias",
            "neutral",
            "legacy_unknown",
        }:
            raise ValueError("TeX reference edge has unknown source-type mapping")
        for field_name, value in (
            ("target_source_environment", self.target_source_environment),
            ("target_source_title", self.target_source_title),
            ("target_display_type", self.target_display_type),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"TeX reference edge {field_name} must be non-empty")


@dataclass(frozen=True, slots=True)
class TexEdgeDecision:
    """One final decision for a typed TeX reference mention."""

    mention_id: str
    owner_kind: str
    decision: TexEdgeDecisionKind
    source_tex_index: int | None = None
    target_tex_index: int | None = None
    source_final_index: int | None = None
    target_final_index: int | None = None
    target_kind: str | None = None
    reason: str | None = None
    identity_conflict_fields: tuple[TargetIdentityConflictField, ...] = ()
    expected_identity: StatementTargetIdentity | None = None
    observed_identity: StatementTargetIdentity | None = None
    target_source_environment: str | None = None
    target_source_title: str | None = None
    target_display_type: str | None = None
    target_canonical_type: str | None = None
    target_type_mapping: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.mention_id, field="TeX decision mention_id")
        if (
            not isinstance(self.owner_kind, str)
            or self.owner_kind not in _REFERENCE_OWNER_KINDS
        ):
            raise ValueError("TeX decision owner_kind is unknown")
        if (
            not isinstance(self.decision, str)
            or self.decision not in _TEX_EDGE_DECISION_KINDS
        ):
            raise ValueError("TeX edge decision kind is unknown")
        for field_name in (
            "source_tex_index",
            "target_tex_index",
            "source_final_index",
            "target_final_index",
        ):
            _require_optional_index(
                getattr(self, field_name),
                field=f"TeX decision {field_name}",
            )
        if self.target_kind is not None and (
            not isinstance(self.target_kind, str)
            or self.target_kind not in _REFERENCE_TARGET_KINDS
        ):
            raise ValueError("TeX decision target_kind is unknown")
        if self.reason is not None:
            _require_non_empty_string(self.reason, field="TeX decision reason")
        if not isinstance(self.identity_conflict_fields, tuple):
            raise ValueError("target identity conflict fields must be a tuple")
        invalid_conflict_field = any(
            not isinstance(field, str) or field not in _TARGET_IDENTITY_CONFLICT_FIELDS
            for field in self.identity_conflict_fields
        )
        if invalid_conflict_field or len(self.identity_conflict_fields) != len(
            set(self.identity_conflict_fields)
        ):
            raise ValueError("target identity conflict fields are invalid")
        for field_name, identity in (
            ("expected_identity", self.expected_identity),
            ("observed_identity", self.observed_identity),
        ):
            if identity is not None and not isinstance(
                identity, StatementTargetIdentity
            ):
                raise ValueError(f"TeX decision {field_name} has an invalid type")
        has_identity_conflict = self.decision == "target_identity_conflict"
        target_absent = self.decision == "target_absent"
        has_projection_conflict = has_identity_conflict or target_absent
        if has_projection_conflict != bool(self.identity_conflict_fields):
            raise ValueError(
                "projection conflict decisions require typed conflict fields"
            )
        has_both_identities = (
            self.expected_identity is not None and self.observed_identity is not None
        )
        has_any_identity = (
            self.expected_identity is not None or self.observed_identity is not None
        )
        if (has_projection_conflict and not has_both_identities) or (
            not has_projection_conflict and has_any_identity
        ):
            raise ValueError(
                "projection conflict decisions require expected and observed identity"
            )
        if target_absent and self.identity_conflict_fields != ("target_presence",):
            raise ValueError("target-absent decisions require target_presence conflict")
        if self.target_canonical_type is not None and (
            normalize_type(self.target_canonical_type) != self.target_canonical_type
        ):
            raise ValueError("TeX decision canonical target type is invalid")
        if self.target_type_mapping not in {
            None,
            "exact",
            "alias",
            "neutral",
            "legacy_unknown",
        }:
            raise ValueError("TeX decision source-type mapping is invalid")
        for field_name in (
            "target_source_environment",
            "target_source_title",
            "target_display_type",
        ):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"TeX decision {field_name} must be non-empty")


TexEdgeBuildItem = TexReferenceEdge | TexEdgeDecision


def classify_tex_reference_projection_outcome(
    decisions: Sequence[TexEdgeDecision] | None,
) -> TexReferenceProjectionOutcome:
    """Classify publication mode from final per-mention decisions once."""

    if decisions is None:
        return "no_tex"
    accepted = any(
        decision.decision in _APPLICATION_TEX_EDGE_DECISIONS for decision in decisions
    )
    bounded_conflict = any(
        decision.decision in _BOUNDED_TEX_CONFLICT_DECISIONS for decision in decisions
    )
    if bounded_conflict and accepted:
        return "degraded_tex_projection"
    if bounded_conflict:
        return "base_graph_fallback"
    return "full_tex_projection"


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionConflictExample:
    """One bounded conflict example with no source or statement body text."""

    mention_id: str
    conflict_fields: tuple[TargetIdentityConflictField, ...]
    source_final_index: int | None
    target_final_index: int | None
    expected_identity: StatementTargetIdentity
    observed_identity: StatementTargetIdentity
    reason_code: str = "target_identity_conflict"

    @classmethod
    def from_decision(
        cls,
        decision: TexEdgeDecision,
    ) -> TexReferenceProjectionConflictExample:
        if (
            decision.decision not in {"target_identity_conflict", "target_absent"}
            or decision.expected_identity is None
            or decision.observed_identity is None
        ):
            raise ValueError("projection conflict example requires a conflict decision")
        mention_id = decision.mention_id
        if len(mention_id) > 128:
            mention_id = mention_id[:127] + "…"
        return cls(
            mention_id=mention_id,
            conflict_fields=decision.identity_conflict_fields,
            source_final_index=decision.source_final_index,
            target_final_index=decision.target_final_index,
            expected_identity=decision.expected_identity,
            observed_identity=decision.observed_identity,
            reason_code=decision.decision,
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "mention_id": self.mention_id,
            "reason_code": self.reason_code,
            "conflict_fields": list(self.conflict_fields),
            "source_final_index": self.source_final_index,
            "target_final_index": self.target_final_index,
            "expected_identity": self.expected_identity.to_payload(),
            "observed_identity": self.observed_identity.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionTotals:
    mentions_considered: int
    eligible_statement_edges: int
    corroborated_existing_edges: int
    newly_projected_edges: int
    conflicts: int
    self_targets_dropped: int
    non_statement_targets_dropped: int
    missing_or_excluded_targets: int
    equation_targets_retained: int = 0
    valid_statement_edges: int = 0
    corrected_existing_edges: int = 0
    skipped_conflicts: int = 0
    custom_references_retained: int = 0
    custom_references_skipped: int = 0
    represented_custom_targets: int = 0
    unrepresented_custom_targets: int = 0
    neutral_type_projections: int = 0
    genuine_non_statement_targets: int = 0
    bibliography_targets: int = 0
    section_targets: int = 0
    figure_targets: int = 0
    table_targets: int = 0
    item_targets: int = 0
    label_targets: int = 0
    non_math_targets: int = 0

    def __post_init__(self) -> None:
        for field_name, value in self.to_payload().items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"reference projection total {field_name} "
                    "must be a non-negative integer"
                )

    def to_payload(self) -> dict[str, int]:
        return {
            "mentions_considered": self.mentions_considered,
            "eligible_statement_edges": self.eligible_statement_edges,
            "corroborated_existing_edges": self.corroborated_existing_edges,
            "newly_projected_edges": self.newly_projected_edges,
            "conflicts": self.conflicts,
            "self_targets_dropped": self.self_targets_dropped,
            "non_statement_targets_dropped": self.non_statement_targets_dropped,
            "missing_or_excluded_targets": self.missing_or_excluded_targets,
            "equation_targets_retained": self.equation_targets_retained,
            "valid_statement_edges": self.valid_statement_edges,
            "corrected_existing_edges": self.corrected_existing_edges,
            "skipped_conflicts": self.skipped_conflicts,
            "custom_references_retained": self.custom_references_retained,
            "custom_references_skipped": self.custom_references_skipped,
            "represented_custom_targets": self.represented_custom_targets,
            "unrepresented_custom_targets": self.unrepresented_custom_targets,
            "neutral_type_projections": self.neutral_type_projections,
            "genuine_non_statement_targets": self.genuine_non_statement_targets,
            "bibliography_targets": self.bibliography_targets,
            "section_targets": self.section_targets,
            "figure_targets": self.figure_targets,
            "table_targets": self.table_targets,
            "item_targets": self.item_targets,
            "label_targets": self.label_targets,
            "non_math_targets": self.non_math_targets,
        }

    @classmethod
    def from_decisions(
        cls, decisions: Sequence[TexEdgeDecision]
    ) -> "TexReferenceProjectionTotals":
        counts = Counter(decision.decision for decision in decisions)
        skipped_conflicts = {
            "target_identity_conflict",
            "target_absent",
            "custom_target_unrepresented",
        }
        valid_count = sum(counts[kind] for kind in _APPLICATION_TEX_EDGE_DECISIONS)
        skipped_count = sum(counts[kind] for kind in skipped_conflicts)
        custom = [
            decision
            for decision in decisions
            if decision.target_type_mapping == "neutral"
        ]
        retained_custom = sum(
            decision.decision in _APPLICATION_TEX_EDGE_DECISIONS for decision in custom
        )
        represented_custom_target_indices = {
            decision.target_tex_index
            for decision in custom
            if decision.target_tex_index is not None
            and decision.target_final_index is not None
        }
        unrepresented_custom_target_indices = {
            decision.target_tex_index
            for decision in custom
            if decision.target_tex_index is not None
            and decision.decision == "custom_target_unrepresented"
        } - represented_custom_target_indices
        non_statement = [
            decision
            for decision in decisions
            if decision.decision == "non_statement_target"
        ]
        return cls(
            mentions_considered=len(decisions),
            eligible_statement_edges=valid_count + skipped_count,
            corroborated_existing_edges=counts["corroborated"],
            newly_projected_edges=(
                counts["projected"] + counts["ambiguous_locator_appended"]
            ),
            conflicts=skipped_count,
            self_targets_dropped=counts["self_target"],
            non_statement_targets_dropped=counts["non_statement_target"],
            missing_or_excluded_targets=(
                counts["source_absent"] + counts["target_absent"]
            ),
            equation_targets_retained=counts["equation_target_retained"],
            valid_statement_edges=valid_count,
            corrected_existing_edges=counts["corrected"],
            skipped_conflicts=skipped_count,
            custom_references_retained=retained_custom,
            custom_references_skipped=len(custom) - retained_custom,
            represented_custom_targets=len(represented_custom_target_indices),
            unrepresented_custom_targets=len(unrepresented_custom_target_indices),
            neutral_type_projections=retained_custom,
            genuine_non_statement_targets=len(non_statement),
            bibliography_targets=sum(
                decision.target_kind == "bibliography" for decision in non_statement
            ),
            section_targets=sum(
                decision.target_kind == "section" for decision in non_statement
            ),
            figure_targets=sum(
                decision.target_kind == "figure" for decision in non_statement
            ),
            table_targets=sum(
                decision.target_kind == "table" for decision in non_statement
            ),
            item_targets=sum(
                decision.target_kind == "item" for decision in non_statement
            ),
            label_targets=sum(
                decision.target_kind == "label" for decision in non_statement
            ),
            non_math_targets=sum(
                decision.target_kind == "non_math" for decision in non_statement
            ),
        )


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionResult:
    statements: tuple[InternalReferenceResolverStatementPayload, ...]
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals


@dataclass(frozen=True, slots=True)
class _TexReferenceGraphProjection:
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals


_ReferenceEntry = ResolvedReferenceEntry
_CanonicalStatementTarget = CanonicalStatementTarget


def _source_type_decision_fields(
    facts: PreparedTexStatementFacts,
) -> dict[str, Any]:
    return {
        "target_source_environment": facts.source_environment,
        "target_source_title": facts.source_title,
        "target_display_type": facts.display_type,
        "target_canonical_type": facts.canonical_type,
        "target_type_mapping": facts.type_mapping,
    }


def _require_index(
    value: object,
    *,
    field: str,
    upper_bound: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < 0 or (upper_bound is not None and value >= upper_bound):
        raise ValueError(f"{field} is outside its valid range")
    return value


def _tex_equation_target_payload(
    *,
    mention_id: str,
    target_facts: PreparedTexTargetFacts,
    owner_final_index: int | None,
) -> dict[str, Any]:
    target = target_facts.target
    return {
        "mention_id": mention_id,
        "target_id": target.target_id,
        "semantic_id": target.semantic_id,
        "source_label": target_facts.source_label,
        "display_label": target_facts.equation_label,
        "owner_statement_id": target.statement_id,
        "owner_statement_index": owner_final_index,
        "provenance": target.provenance or "tex_source",
        "raw_tex": target.raw_tex,
        "content_excerpt": target.content_excerpt,
    }


def project_reconciled_tex_equation_evidence(
    statements: Sequence[dict[str, Any]],
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
    prepared_view: PreparedTexReferenceView | None = None,
) -> tuple[TexEdgeDecision, ...]:
    """Retain linked TeX equation identity/owner evidence before OCR resolution.

    Equation targets are projected onto the matching equation reference for their
    reconciled source statement. When extraction omitted the mention, a typed
    equation reference is appended so an exact TeX target is never discarded.
    This pass intentionally does not create theorem edges.
    """

    view = prepared_view or prepare_tex_reference_view(
        tex_result=tex_result,
        reconciliation=reconciliation,
    )
    view.require_context(tex_result=tex_result, reconciliation=reconciliation)
    statement_index_by_id = view.statement_index_by_id
    proof_decisions = view.proof_decision_by_id
    mapping = view.final_index_by_tex_index
    decisions: list[TexEdgeDecision] = []
    projected_mentions: list[
        tuple[
            PreparedTexMentionFacts,
            int,
            int,
            int | None,
            PreparedTexTargetFacts,
        ]
    ] = []
    for mention_facts in view.mentions:
        mention = mention_facts.mention
        if mention.resolution_status != "linked" or not mention.target_ids:
            continue
        target_facts = view.target_by_id[mention.target_ids[0]]
        target = target_facts.target
        if target.target_kind != "equation":
            continue

        if mention.owner_kind == "statement":
            source_tex_index = statement_index_by_id[mention.owner_id]
        else:
            proof = proof_decisions.get(mention.owner_id)
            if proof is None or not proof.semantic_owner_resolved:
                continue
            assert proof.owner_tex_index is not None
            source_tex_index = proof.owner_tex_index
        source_final_index = mapping.get(source_tex_index)
        if source_final_index is None or not 0 <= source_final_index < len(statements):
            continue

        owner_final_index: int | None = None
        if target.statement_id is not None:
            owner_tex_index = statement_index_by_id.get(target.statement_id)
            if owner_tex_index is not None:
                owner_final_index = mapping.get(owner_tex_index)
        projected_mentions.append(
            (
                mention_facts,
                source_tex_index,
                source_final_index,
                owner_final_index,
                target_facts,
            )
        )

    view.prepare_equation_reference_sources(
        statements,
        {source_final_index for _, _, source_final_index, _, _ in projected_mentions},
    )
    for (
        mention_facts,
        source_tex_index,
        source_final_index,
        owner_final_index,
        target_facts,
    ) in projected_mentions:
        mention = mention_facts.mention
        target = target_facts.target

        target_payload = _tex_equation_target_payload(
            mention_id=mention.mention_id,
            target_facts=target_facts,
            owner_final_index=owner_final_index,
        )
        mention_labels = set(mention_facts.equation_labels)

        references = statements[source_final_index].get("references")
        if not isinstance(references, list):
            raise ValueError("reconciled statement references must be a list")
        candidates = view.matching_equation_references(
            source_final_index,
            mention_labels,
        )
        if len(candidates) == 1:
            reference = candidates[0]
        else:
            labels = sorted(mention_labels)
            reference = {
                "raw": mention.raw_tex,
                "kind": "absolute",
                "citation": None,
                "target": labels[0] if labels else target.latex_label,
                "equation_reference": True,
                "equation_labels": labels,
                "tex_mention_id": mention.mention_id,
            }
            references.append(reference)
        reference["equation_reference"] = True
        if mention_labels:
            cached_reference_labels = view.equation_labels_for_reference(
                source_final_index,
                reference,
                corroborating_labels=mention_labels,
            )
            reference["equation_labels"] = sorted(
                cached_reference_labels | mention_labels
            )
            view.register_equation_reference_labels(
                source_final_index,
                reference,
                cached_reference_labels | mention_labels,
            )
        reference["_tex_equation_target"] = target_payload
        decisions.append(
            TexEdgeDecision(
                mention_id=mention.mention_id,
                owner_kind=mention.owner_kind,
                decision="equation_target_retained",
                source_tex_index=source_tex_index,
                source_final_index=source_final_index,
                target_final_index=owner_final_index,
                target_kind="equation",
                reason="typed TeX equation identity retained for equation resolver",
            )
        )
    return tuple(decisions)


def _authoritative_edge_locators(
    *,
    target_label: object,
    target_display_number: object,
    statement_label: object,
    statement_display_number: object,
    target_source_label_key: str | None,
    target_display_canonical: str | None,
    statement_source_label_key: str | None,
    statement_display_canonical: str | None,
) -> tuple[str | None, str | None]:
    """Project one deliberate locator pair from target and statement facts.

    Source labels use exact TeX/AUX key equality. Display numbers use the
    general display-label contract, which tolerates case, whitespace, and
    balanced outer-delimiter spelling while retaining subitems.
    """

    typed_locators: dict[str, str | None] = {}
    for field_name, value in (
        ("target label", target_label),
        ("target display number", target_display_number),
        ("linked statement label", statement_label),
        ("linked statement display number", statement_display_number),
    ):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"TeX reference {field_name} must be a string or null")
        typed_locators[field_name] = value

    target_label = typed_locators["target label"]
    target_display_number = typed_locators["target display number"]
    statement_label = typed_locators["linked statement label"]
    statement_display_number = typed_locators["linked statement display number"]
    projected_label = target_source_label_key
    authoritative_label = statement_source_label_key
    conflict_fields: list[TargetIdentityConflictField] = []
    if (
        projected_label is not None
        and authoritative_label is not None
        and projected_label != authoritative_label
    ):
        conflict_fields.append("source_label")

    projected_display = target_display_canonical
    authoritative_display = statement_display_canonical
    if (
        projected_display is not None
        and authoritative_display is not None
        and projected_display != authoritative_display
    ):
        conflict_fields.append("display_number")
    if conflict_fields:
        raise StatementTargetIdentityConflictError(
            fields=tuple(conflict_fields),
            expected=StatementTargetIdentity(
                source_label=authoritative_label,
                display_number=authoritative_display,
            ),
            observed=StatementTargetIdentity(
                source_label=projected_label,
                display_number=projected_display,
            ),
        )

    return (
        (
            target_label
            if projected_label is not None
            else statement_label
            if authoritative_label is not None
            else None
        ),
        (
            target_display_number
            if projected_display is not None
            else statement_display_number
            if authoritative_display is not None
            else None
        ),
    )


def build_tex_edges(
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
    prepared_view: PreparedTexReferenceView | None = None,
) -> tuple[TexEdgeBuildItem, ...]:
    """Map typed TeX mentions through the authoritative reconciliation result."""

    view = prepared_view or prepare_tex_reference_view(
        tex_result=tex_result,
        reconciliation=reconciliation,
    )
    view.require_context(tex_result=tex_result, reconciliation=reconciliation)
    statement_index_by_id = view.statement_index_by_id
    proof_decisions = view.proof_decision_by_id
    mapping = view.final_index_by_tex_index
    items: list[TexEdgeBuildItem] = []
    for mention_facts in view.mentions:
        mention = mention_facts.mention
        if mention.owner_kind == "statement":
            source_tex_index = statement_index_by_id[mention.owner_id]
        else:
            proof_decision = proof_decisions.get(mention.owner_id)
            if proof_decision is None:
                raise ValueError(
                    f"reconciliation is missing proof decision {mention.owner_id!r}"
                )
            source_tex_index = proof_decision.owner_tex_index
            if not proof_decision.semantic_owner_resolved:
                items.append(
                    TexEdgeDecision(
                        mention_id=mention.mention_id,
                        owner_kind=mention.owner_kind,
                        decision="proof_not_accepted",
                        source_tex_index=source_tex_index,
                        source_final_index=proof_decision.owner_final_index,
                        reason="proof ownership was not resolved by reconciliation",
                    )
                )
                continue
            assert source_tex_index is not None

        source_final_index = mapping.get(source_tex_index)
        if source_final_index is None:
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="source_absent",
                    source_tex_index=source_tex_index,
                    reason="source statement is absent from the final union",
                )
            )
            continue
        if mention.resolution_status == "ambiguous":
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="ambiguous",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    reason="TeX mention has ambiguous target evidence",
                )
            )
            continue
        if mention.resolution_status != "linked":
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="orphaned",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    reason="TeX mention has no linked target",
                )
            )
            continue
        target_facts = view.target_by_id[mention.target_ids[0]]
        target = target_facts.target
        if target.target_kind == "equation":
            owner_final_index: int | None = None
            if target.statement_id is not None:
                owner_tex_index = statement_index_by_id.get(target.statement_id)
                if owner_tex_index is not None:
                    owner_final_index = mapping.get(owner_tex_index)
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="equation_target_retained",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=owner_final_index,
                    target_kind="equation",
                    reason="typed equation target is handled by equation resolution",
                )
            )
            continue
        if target.target_kind != "statement":
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="non_statement_target",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    target_kind=target.target_kind,
                    reason="typed TeX target is not a theorem-like statement",
                )
            )
            continue
        target_tex_index = statement_index_by_id[cast(str, target.statement_id)]
        target_statement_facts = view.statement_facts[target_tex_index]
        target_final_index = mapping.get(target_tex_index)
        if target_final_index is None:
            if target_statement_facts.type_mapping == "neutral":
                items.append(
                    TexEdgeDecision(
                        mention_id=mention.mention_id,
                        owner_kind=mention.owner_kind,
                        decision="custom_target_unrepresented",
                        source_tex_index=source_tex_index,
                        target_tex_index=target_tex_index,
                        source_final_index=source_final_index,
                        target_kind="statement",
                        reason="custom statement target is absent from the final union",
                        **_source_type_decision_fields(target_statement_facts),
                    )
                )
                continue
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="target_absent",
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_kind=target.target_kind,
                    reason="target_absent",
                    identity_conflict_fields=("target_presence",),
                    expected_identity=StatementTargetIdentity(
                        statement_type=target_statement_facts.canonical_type,
                        source_label=target_statement_facts.source_label,
                        display_number=target_statement_facts.display_number,
                    ),
                    observed_identity=StatementTargetIdentity(),
                    **_source_type_decision_fields(target_statement_facts),
                )
            )
            continue
        final_identity = view.identity_by_final_index.get(target_final_index)
        if (
            target_statement_facts.type_mapping == "neutral"
            and final_identity is not None
            and final_identity.canonical_type != target_statement_facts.canonical_type
        ):
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="custom_target_unrepresented",
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    target_kind="statement",
                    reason=(
                        "custom target mapping does not own the reconciled final "
                        "identity"
                    ),
                    **_source_type_decision_fields(target_statement_facts),
                )
            )
            continue
        if source_final_index == target_final_index:
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="self_target",
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    target_kind=target.target_kind,
                    reason="source and target map to the same final statement",
                    **_source_type_decision_fields(target_statement_facts),
                )
            )
            continue

        target_statement = target_statement_facts.statement
        target_type = target_statement_facts.canonical_type
        try:
            target_label, target_display_number = _authoritative_edge_locators(
                target_label=target.latex_label,
                target_display_number=target.display_number,
                statement_label=target_statement.latex_label,
                statement_display_number=target_statement.display_number,
                target_source_label_key=target_facts.source_label,
                target_display_canonical=target_facts.display_number,
                statement_source_label_key=target_statement_facts.source_label,
                statement_display_canonical=target_statement_facts.display_number,
            )
        except StatementTargetIdentityConflictError as exc:
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="target_identity_conflict",
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    target_kind="statement",
                    reason="target_identity_conflict",
                    identity_conflict_fields=exc.fields,
                    expected_identity=exc.expected,
                    observed_identity=exc.observed,
                    **_source_type_decision_fields(target_statement_facts),
                )
            )
            continue
        items.append(
            TexReferenceEdge(
                mention_id=mention.mention_id,
                owner_kind=mention.owner_kind,
                source_tex_index=source_tex_index,
                target_tex_index=target_tex_index,
                source_final_index=source_final_index,
                target_final_index=target_final_index,
                raw_tex=mention.raw_tex,
                target_type=target_type,
                target_label=target_label,
                target_display_number=target_display_number,
                target_source_environment=target_statement_facts.source_environment,
                target_source_title=target_statement_facts.source_title,
                target_display_type=target_statement_facts.display_type,
                target_type_mapping=target_statement_facts.type_mapping,
            )
        )
    return tuple(items)


def _edge_decision(
    edge: TexReferenceEdge,
    decision: TexEdgeDecisionKind,
    *,
    reason: str | None = None,
) -> TexEdgeDecision:
    return TexEdgeDecision(
        mention_id=edge.mention_id,
        owner_kind=edge.owner_kind,
        decision=decision,
        source_tex_index=edge.source_tex_index,
        target_tex_index=edge.target_tex_index,
        source_final_index=edge.source_final_index,
        target_final_index=edge.target_final_index,
        target_kind="statement",
        reason=reason,
        target_source_environment=edge.target_source_environment,
        target_source_title=edge.target_source_title,
        target_display_type=edge.target_display_type,
        target_canonical_type=edge.target_type,
        target_type_mapping=edge.target_type_mapping,
    )


def _identity_conflict_decision(
    edge: TexReferenceEdge,
    conflict: StatementTargetIdentityConflictError,
) -> TexEdgeDecision:
    return TexEdgeDecision(
        mention_id=edge.mention_id,
        owner_kind=edge.owner_kind,
        decision="target_identity_conflict",
        source_tex_index=edge.source_tex_index,
        target_tex_index=edge.target_tex_index,
        source_final_index=edge.source_final_index,
        target_final_index=edge.target_final_index,
        target_kind="statement",
        reason="target_identity_conflict",
        identity_conflict_fields=conflict.fields,
        expected_identity=conflict.expected,
        observed_identity=conflict.observed,
        target_source_environment=edge.target_source_environment,
        target_source_title=edge.target_source_title,
        target_display_type=edge.target_display_type,
        target_canonical_type=edge.target_type,
        target_type_mapping=edge.target_type_mapping,
    )


@dataclass(frozen=True, slots=True)
class _PreflightTexReferenceEdge:
    edge: TexReferenceEdge
    target_fact: CanonicalStatementTarget


@dataclass(frozen=True, slots=True)
class _PreflightTexReferenceGraph:
    built: tuple[TexEdgeBuildItem, ...]
    settled_decisions: Mapping[str, TexEdgeDecision]
    edges_by_source: Mapping[int, tuple[_PreflightTexReferenceEdge, ...]]

    @property
    def has_applications(self) -> bool:
        return any(self.edges_by_source.values())


def _preflight_reference_graph_edges(
    graph: ResolvedReferenceGraph,
    built: Sequence[TexEdgeBuildItem],
) -> _PreflightTexReferenceGraph:
    """Validate a complete overlay transaction before graph mutation begins."""

    if graph.statement_indices != tuple(range(graph.statement_count)):
        raise ValueError("final statement indices must be contiguous and zero-based")

    ordered_built = tuple(built)
    mention_ids: set[str] = set()
    for item in ordered_built:
        if not isinstance(item, (TexReferenceEdge, TexEdgeDecision)):
            raise TypeError("TeX edge build items must use the typed edge contract")
        if (
            isinstance(item, TexEdgeDecision)
            and item.decision in _APPLICATION_TEX_EDGE_DECISIONS
        ):
            raise ValueError(
                f"TeX edge decision kind {item.decision!r} is invalid during "
                "the build phase"
            )
        if item.mention_id in mention_ids:
            raise ValueError(f"TeX mention identity {item.mention_id!r} appears twice")
        mention_ids.add(item.mention_id)

    decisions_by_mention: dict[str, TexEdgeDecision] = {}
    edges_by_source: dict[int, list[_PreflightTexReferenceEdge]] = {}
    for item in ordered_built:
        if isinstance(item, TexEdgeDecision):
            decisions_by_mention[item.mention_id] = item
            continue
        edge = item
        _require_index(
            edge.source_final_index,
            field="TeX edge source final index",
            upper_bound=graph.statement_count,
        )
        _require_index(
            edge.target_final_index,
            field="TeX edge target final index",
            upper_bound=graph.statement_count,
        )
        target = graph.statement(edge.target_final_index)
        try:
            target_fact = _CanonicalStatementTarget.from_edge_and_statement(
                edge,
                target,
            )
        except StatementTargetIdentityConflictError as exc:
            decisions_by_mention[edge.mention_id] = _identity_conflict_decision(
                edge,
                exc,
            )
            continue
        edges_by_source.setdefault(edge.source_final_index, []).append(
            _PreflightTexReferenceEdge(edge=edge, target_fact=target_fact)
        )

    return _PreflightTexReferenceGraph(
        built=ordered_built,
        settled_decisions=decisions_by_mention,
        edges_by_source={
            source_index: tuple(edges)
            for source_index, edges in edges_by_source.items()
        },
    )


def _projection_from_decisions(
    preflight: _PreflightTexReferenceGraph,
    decisions_by_mention: Mapping[str, TexEdgeDecision],
) -> _TexReferenceGraphProjection:
    final_decisions = tuple(
        decisions_by_mention[item.mention_id] for item in preflight.built
    )
    return _TexReferenceGraphProjection(
        decisions=final_decisions,
        totals=TexReferenceProjectionTotals.from_decisions(final_decisions),
    )


def _apply_preflight_reference_graph_edges(
    graph: ResolvedReferenceGraph,
    preflight: _PreflightTexReferenceGraph,
) -> _TexReferenceGraphProjection:
    """Apply a validated transaction to its single owned working graph."""

    decisions_by_mention = dict(preflight.settled_decisions)
    if not preflight.has_applications:
        return _projection_from_decisions(preflight, decisions_by_mention)

    for position in sorted(preflight.edges_by_source):
        source = graph.source(position)
        for prepared in preflight.edges_by_source[position]:
            edge = prepared.edge
            target_fact = prepared.target_fact
            if source.target_matches(edge.target_final_index):
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "corroborated"
                )
                continue

            mention_matches = source.mention_matches(edge.mention_id)
            if mention_matches:
                matches = mention_matches
            else:
                matches = source.identity_matches(
                    target_type=target_fact.statement_type,
                    locator_values=(target_fact.source_label,),
                )
                if not matches:
                    matches = source.identity_matches(
                        target_type=target_fact.statement_type,
                        locator_values=(
                            target_fact.display_locator,
                            target_fact.author_locator,
                            target_fact.system_locator,
                        ),
                    )
            if len(matches) == 1:
                match = matches[0]
                source.correct_to_statement(
                    match,
                    edge=edge,
                    target_fact=target_fact,
                    method="tex_source_graph_override",
                )
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "corrected"
                )
                continue

            appended_entry = _ReferenceEntry._for_canonical_statement_target(
                edge=edge,
                target_fact=target_fact,
                method="tex_source_graph",
            )
            source.append(appended_entry)
            if len(matches) > 1:
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge,
                    "ambiguous_locator_appended",
                    reason=(
                        "multiple existing references share the TeX identity or "
                        "fallback locator; none were rewritten"
                    ),
                )
            else:
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "projected"
                )

    graph.retain_unique_forward_targets(source_indices=tuple(preflight.edges_by_source))
    return _projection_from_decisions(preflight, decisions_by_mention)


def apply_reference_graph_edges(
    graph: ResolvedReferenceGraph,
    built: Sequence[TexEdgeBuildItem],
) -> _TexReferenceGraphProjection:
    """Apply TeX edges to one caller-owned working graph without copying it.

    The graph must be disposable until this call succeeds.  Pipeline projection
    keeps the untouched base graph separately for fallback and supplies exactly
    one owned copy here.
    """

    return _apply_preflight_reference_graph_edges(
        graph,
        _preflight_reference_graph_edges(graph, built),
    )


def merge_reference_graph_edges(
    graph: ResolvedReferenceGraph,
    built: Sequence[TexEdgeBuildItem],
) -> _TexReferenceGraphProjection:
    """Transactionally merge edges into a retained standalone live graph.

    Pipeline code should use :func:`apply_reference_graph_edges` on its already
    owned working graph so a TeX projection transaction never clones twice.
    """

    preflight = _preflight_reference_graph_edges(graph, built)
    if not preflight.has_applications:
        return _apply_preflight_reference_graph_edges(graph, preflight)
    working_graph = graph.owned_copy()
    projection = _apply_preflight_reference_graph_edges(working_graph, preflight)
    graph.replace_with(working_graph)
    return projection


def merge_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    built: Sequence[TexEdgeBuildItem],
) -> TexReferenceProjectionResult:
    """Admit a standalone resolved payload, merge, and publish once."""

    graph = ResolvedReferenceGraph.from_payloads(statements)
    projection = apply_reference_graph_edges(graph, built)
    return TexReferenceProjectionResult(
        statements=tuple(graph.publish()),
        decisions=projection.decisions,
        totals=projection.totals,
    )


def project_reconciled_tex_statement_reference_graph(
    graph: ResolvedReferenceGraph,
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
    prepared_view: PreparedTexReferenceView | None = None,
) -> _TexReferenceGraphProjection:
    """Build canonical TeX edges and apply them to an owned resolver graph."""

    return apply_reference_graph_edges(
        graph,
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=reconciliation,
            prepared_view=prepared_view,
        ),
    )


def project_reconciled_tex_statement_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
    prepared_view: PreparedTexReferenceView | None = None,
) -> TexReferenceProjectionResult:
    """Build canonical TeX edges and merge them into resolved LLM references."""

    return merge_reference_edges(
        statements,
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=reconciliation,
            prepared_view=prepared_view,
        ),
    )


__all__ = [
    "TexEdgeBuildItem",
    "TexEdgeDecision",
    "TexEdgeDecisionKind",
    "TexReferenceEdge",
    "TexReferenceProjectionResult",
    "TexReferenceProjectionConflictExample",
    "TexReferenceProjectionOutcome",
    "TEX_REFERENCE_PROJECTION_OUTCOMES",
    "TexReferenceProjectionTotals",
    "apply_reference_graph_edges",
    "build_tex_edges",
    "classify_tex_reference_projection_outcome",
    "merge_reference_edges",
    "merge_reference_graph_edges",
    "project_reconciled_tex_statement_reference_graph",
    "project_reconciled_tex_statement_reference_edges",
    "project_reconciled_tex_equation_evidence",
]
