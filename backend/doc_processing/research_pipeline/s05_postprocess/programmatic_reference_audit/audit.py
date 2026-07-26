"""Compare structured resolver references with references re-extracted from text.

The audit is diagnostic post-processing. It projects both sides to normalized
comparison identities and reports exact matches, likely locator/type mistakes,
ambiguous candidates, and one-sided references without changing resolution.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from .audit_config import ReferenceFuzzyConfig, ReferenceRelationConfig
from .comparable_entries import (
    ComparableReferenceEntryPayload,
    ProgrammaticReferencePayload,
    ReferenceMismatchRecordPayload,
    RelationComparableReferenceEntryPayload,
    StructuredReferenceValidationPayload,
    build_mismatch_record,
    relation_comparable_entries_from_structured_validations,
    structured_comparable_entries_from_validations,
    to_relation_programmatic_comparable_entries,
    to_programmatic_comparable_entries,
    validate_structured_references_for_audit,
)
from .locator_relations import (
    ReferenceRelationAuditPayload,
    audit_reference_locator_relations,
)
from .locator_matching import (
    LocatorCandidateEdge,
    LocatorScorePredicate,
    _build_locator_candidate_edge_views,
    _ordered_fuzzy_match,
    consume_exact_matches,
    pair_same_locator_wrong_type,
)
from .semantic_extraction import (
    extract_programmatic_references,
    extract_programmatic_references_for_relation_audit,
)


class ReferenceAuditPayload(TypedDict):
    structured_comparable_reference_total: int
    programmatic_reference_total: int
    exact_match_total: int
    same_type_wrong_locator_total: int
    same_locator_wrong_type_total: int
    ambiguous_total: int
    structured_only_total: int
    programmatic_only_total: int
    mismatches: list[ReferenceMismatchRecordPayload]


class ReferenceAuditAttachmentPayload(TypedDict):
    programmatic_references: list[ProgrammaticReferencePayload]
    reference_audit: ReferenceAuditPayload


def audit_comparable_reference_entries(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> ReferenceAuditPayload:
    """Audit already-projected comparable entries from structured and text sources."""
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    remaining_structured, remaining_programmatic, exact_matches = consume_exact_matches(
        structured_entries,
        programmatic_entries,
    )
    remaining_structured, remaining_programmatic, wrong_type = (
        pair_same_locator_wrong_type(
            remaining_structured,
            remaining_programmatic,
        )
    )
    return _build_reference_audit_from_remaining_entries(
        structured_reference_total=len(structured_entries),
        programmatic_reference_total=len(programmatic_entries),
        remaining_structured_entries=remaining_structured,
        remaining_programmatic_entries=remaining_programmatic,
        exact_match_total=exact_matches,
        same_locator_wrong_type_mismatches=wrong_type,
        fuzzy_config=fuzzy_config,
    )


def audit_comparable_reference_entries_v2(
    structured_entries: list[RelationComparableReferenceEntryPayload],
    programmatic_entries: list[RelationComparableReferenceEntryPayload],
    config: ReferenceRelationConfig | None = None,
    *,
    input_provenance: Mapping[str, object] | None = None,
    label_set_provenance: Mapping[str, object] | None = None,
) -> ReferenceRelationAuditPayload:
    """Run the named-relation policy; non-exact suggestions stay one-sided."""
    return audit_reference_locator_relations(
        structured_entries,
        programmatic_entries,
        config,
        input_provenance=input_provenance,
        label_set_provenance=label_set_provenance,
    )


def _build_reference_audit_from_remaining_entries(
    *,
    structured_reference_total: int,
    programmatic_reference_total: int,
    remaining_structured_entries: list[ComparableReferenceEntryPayload],
    remaining_programmatic_entries: list[ComparableReferenceEntryPayload],
    exact_match_total: int,
    same_locator_wrong_type_mismatches: list[ReferenceMismatchRecordPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
    candidate_edges: list[LocatorCandidateEdge] | None = None,
) -> ReferenceAuditPayload:
    """Classify non-exact leftovers after deterministic pairings are consumed."""
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    remaining_structured, remaining_programmatic, wrong_locator, ambiguities = (
        _ordered_fuzzy_match(
            remaining_structured_entries,
            remaining_programmatic_entries,
            fuzzy_config,
            candidate_edges=candidate_edges,
        )
    )

    mismatches = list(same_locator_wrong_type_mismatches) + wrong_locator + ambiguities
    mismatches.extend(
        build_mismatch_record(
            issue_type="structured_only",
            structured_entry=entry,
            programmatic_entry=None,
        )
        for entry in remaining_structured
    )
    mismatches.extend(
        build_mismatch_record(
            issue_type="programmatic_only",
            structured_entry=None,
            programmatic_entry=entry,
        )
        for entry in remaining_programmatic
    )

    return {
        "structured_comparable_reference_total": structured_reference_total,
        "programmatic_reference_total": programmatic_reference_total,
        "exact_match_total": exact_match_total,
        "same_type_wrong_locator_total": len(wrong_locator),
        "same_locator_wrong_type_total": len(same_locator_wrong_type_mismatches),
        "ambiguous_total": len(ambiguities),
        "structured_only_total": len(remaining_structured),
        "programmatic_only_total": len(remaining_programmatic),
        "mismatches": mismatches,
    }


def _audit_comparable_reference_entries_for_review(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
    *,
    review_score_is_eligible: LocatorScorePredicate,
) -> tuple[ReferenceAuditPayload, list[LocatorCandidateEdge]]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    remaining_structured, remaining_programmatic, exact_matches = consume_exact_matches(
        structured_entries,
        programmatic_entries,
    )
    remaining_structured, remaining_programmatic, wrong_type = (
        pair_same_locator_wrong_type(
            remaining_structured,
            remaining_programmatic,
        )
    )
    audit_edges, review_edges = _build_locator_candidate_edge_views(
        remaining_structured,
        remaining_programmatic,
        fuzzy_config,
        review_score_is_eligible=review_score_is_eligible,
    )
    reference_audit = _build_reference_audit_from_remaining_entries(
        structured_reference_total=len(structured_entries),
        programmatic_reference_total=len(programmatic_entries),
        remaining_structured_entries=remaining_structured,
        remaining_programmatic_entries=remaining_programmatic,
        exact_match_total=exact_matches,
        same_locator_wrong_type_mismatches=wrong_type,
        fuzzy_config=fuzzy_config,
        candidate_edges=audit_edges,
    )
    return reference_audit, review_edges


def _audit_references_for_statement_entries(
    statement: dict[str, Any],
    structured_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[ProgrammaticReferencePayload], ReferenceAuditPayload]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    programmatic_refs = extract_programmatic_references(statement)
    programmatic_entries = to_programmatic_comparable_entries(programmatic_refs)
    audit = audit_comparable_reference_entries(
        structured_entries,
        programmatic_entries,
        fuzzy_config,
    )
    return programmatic_refs, audit


def audit_references_for_statement(
    statement: dict[str, Any],
    structured_refs: list[Mapping[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[ProgrammaticReferencePayload], ReferenceAuditPayload]:
    """Extract text references and compare them to resolver structured refs."""
    validations = validate_structured_references_for_audit(
        structured_refs,
        context="structured_refs",
    )
    return _audit_references_for_statement_entries(
        statement,
        structured_comparable_entries_from_validations(validations),
        fuzzy_config,
    )


def audit_references_for_statement_v2(
    statement: dict[str, Any],
    structured_refs: list[Mapping[str, Any]],
    config: ReferenceRelationConfig | None = None,
    *,
    statement_position: int,
    input_provenance: Mapping[str, object] | None = None,
    label_set_provenance: Mapping[str, object] | None = None,
) -> tuple[list[dict[str, Any]], ReferenceRelationAuditPayload]:
    """Extract occurrence-preserving mentions and run the V2 research audit."""
    if (
        not isinstance(statement_position, int)
        or isinstance(statement_position, bool)
        or statement_position < 0
    ):
        raise ValueError("relation audit requires a non-negative statement_position")
    validations = validate_structured_references_for_audit(
        structured_refs,
        context="structured_refs",
    )
    structured_entries = relation_comparable_entries_from_structured_validations(
        validations
    )
    programmatic_refs = extract_programmatic_references_for_relation_audit(statement)
    source_texts = {
        field_name: value
        for field_name in ("statement", "proof")
        if isinstance((value := statement.get(field_name)), str)
    }
    programmatic_entries = to_relation_programmatic_comparable_entries(
        programmatic_refs,
        source_texts=source_texts,
    )
    provenance: dict[str, object] = {
        "source": "statement_structured_and_text_extraction",
        "statement_position": statement_position,
    }
    if input_provenance:
        provenance.update(input_provenance)
    audit = audit_comparable_reference_entries_v2(
        structured_entries,
        programmatic_entries,
        config,
        input_provenance=provenance,
        label_set_provenance=label_set_provenance,
    )
    return programmatic_refs, audit


def build_reference_audit_attachment(
    statement: dict[str, Any],
    structured_refs: list[Mapping[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> ReferenceAuditAttachmentPayload:
    """Build the resolver-owned payload fields attached after resolution."""
    validations = validate_structured_references_for_audit(
        structured_refs,
        context="structured_refs",
    )
    programmatic_refs, reference_audit = _audit_references_for_statement_entries(
        statement,
        structured_comparable_entries_from_validations(validations),
        fuzzy_config,
    )
    return {
        "programmatic_references": programmatic_refs,
        "reference_audit": reference_audit,
    }


AUDIT_STAT_FIELDS = (
    "programmatic_reference_total",
    "structured_comparable_reference_total",
    "exact_match_total",
    "same_type_wrong_locator_total",
    "same_locator_wrong_type_total",
    "ambiguous_total",
    "structured_only_total",
    "programmatic_only_total",
)


def new_reference_audit_totals() -> dict[str, int]:
    return {field_name: 0 for field_name in AUDIT_STAT_FIELDS}


def fold_reference_audit_totals(
    totals: dict[str, int], reference_audit: Mapping[str, Any]
) -> None:
    for field_name in AUDIT_STAT_FIELDS:
        totals[field_name] = totals.get(field_name, 0) + int(
            reference_audit.get(field_name, 0)
        )


def _validated_structured_references(
    statement: Mapping[str, Any],
    *,
    statement_position: int,
) -> list[StructuredReferenceValidationPayload]:
    if "references" not in statement:
        return []

    refs = statement["references"]
    context = f"statement[{statement_position}].references"
    if not isinstance(refs, list):
        raise ValueError(f"{context} must be a list when present")

    structured_refs: list[Mapping[str, Any]] = []
    for ref_index, ref in enumerate(refs):
        if not isinstance(ref, Mapping):
            raise ValueError(f"{context}[{ref_index}] must be a mapping")
        structured_refs.append(ref)
    return validate_structured_references_for_audit(structured_refs, context=context)


def attach_reference_audits_to_statements(
    statements: list[dict[str, Any]],
) -> dict[str, int]:
    """Mutate resolved statement payloads with audit attachments and folded totals."""
    totals = new_reference_audit_totals()
    for statement_position, statement in enumerate(statements):
        structured_refs = _validated_structured_references(
            statement,
            statement_position=statement_position,
        )
        programmatic_refs, reference_audit = _audit_references_for_statement_entries(
            statement,
            structured_comparable_entries_from_validations(structured_refs),
        )
        audit_attachment: ReferenceAuditAttachmentPayload = {
            "programmatic_references": programmatic_refs,
            "reference_audit": reference_audit,
        }
        statement.update(audit_attachment)
        fold_reference_audit_totals(totals, audit_attachment["reference_audit"])
    return totals


__all__ = [
    "AUDIT_STAT_FIELDS",
    "ReferenceAuditAttachmentPayload",
    "ReferenceAuditPayload",
    "ReferenceRelationAuditPayload",
    "attach_reference_audits_to_statements",
    "audit_comparable_reference_entries",
    "audit_comparable_reference_entries_v2",
    "audit_references_for_statement",
    "audit_references_for_statement_v2",
    "build_reference_audit_attachment",
    "fold_reference_audit_totals",
    "new_reference_audit_totals",
]
