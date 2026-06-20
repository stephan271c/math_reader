from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from .audit_config import (
    ReferenceFuzzyConfig,
)
from .comparable_entries import (
    ComparableReferenceEntryPayload,
    ProgrammaticReferencePayload,
    ReferenceMismatchRecordPayload,
    build_mismatch_record,
    to_programmatic_comparable_entries,
    to_structured_comparable_entries,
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


def audit_references_for_statement(
    statement: dict[str, Any],
    structured_refs: list[Mapping[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[ProgrammaticReferencePayload], ReferenceAuditPayload]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    programmatic_refs = extract_programmatic_references(statement)
    structured_refs_for_audit = _validated_structured_reference_list(
        structured_refs,
        context="structured_refs",
    )
    structured_entries = to_structured_comparable_entries(structured_refs_for_audit)
    programmatic_entries = to_programmatic_comparable_entries(programmatic_refs)
    audit = audit_comparable_reference_entries(
        structured_entries,
        programmatic_entries,
        fuzzy_config,
    )
    return programmatic_refs, audit


def build_reference_audit_attachment(
    statement: dict[str, Any],
    structured_refs: list[Mapping[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> ReferenceAuditAttachmentPayload:
    """Build the resolver-owned payload fields attached after resolution."""
    programmatic_refs, reference_audit = audit_references_for_statement(
        statement,
        structured_refs,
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


def _has_non_empty_string(payload: Mapping[str, Any], field_name: str) -> bool:
    value = payload.get(field_name)
    return isinstance(value, str) and bool(value.strip())


def _valid_reference_target_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_non_comparable_structured_reference(ref: Mapping[str, Any]) -> bool:
    if not _has_non_empty_string(ref, "raw"):
        return False

    status = ref.get("resolution_status")
    analysis_status = ref.get("analysis_status")
    has_no_target = (
        ref.get("target_collection") is None and ref.get("target_index") is None
    )
    if status in {"unlinked", "out_of_scope"}:
        return has_no_target

    if analysis_status == "failure":
        return has_no_target

    if status == "citation" or analysis_status == "citation":
        citation_items = ref.get("citation_items")
        return (
            has_no_target
            and ref.get("citation_reference") is True
            and isinstance(citation_items, list)
            and any(isinstance(item, str) and item.strip() for item in citation_items)
        )

    return (
        status == "linked"
        and ref.get("target_collection") == "ref_objects"
        and _valid_reference_target_index(ref.get("target_index"))
    )


def _validate_structured_reference_identity(
    ref: Mapping[str, Any],
    *,
    context: str,
) -> None:
    if to_structured_comparable_entries([ref]):
        return
    if _is_valid_non_comparable_structured_reference(ref):
        return
    raise ValueError(
        f"{context} must carry a valid structured reference identity or an "
        "explicit non-comparable resolution state"
    )


def _validated_structured_reference_list(
    refs: list[Mapping[str, Any]],
    *,
    context: str,
) -> list[dict[str, Any]]:
    structured_refs: list[dict[str, Any]] = []
    for ref_index, ref in enumerate(refs):
        _validate_structured_reference_identity(
            ref,
            context=f"{context}[{ref_index}]",
        )
        structured_refs.append(dict(ref))
    return structured_refs


def _validated_structured_references(
    statement: Mapping[str, Any],
    *,
    statement_position: int,
) -> list[dict[str, Any]]:
    if "references" not in statement:
        return []

    refs = statement["references"]
    context = f"statement[{statement_position}].references"
    if not isinstance(refs, list):
        raise ValueError(f"{context} must be a list when present")

    structured_refs: list[dict[str, Any]] = []
    for ref_index, ref in enumerate(refs):
        if not isinstance(ref, Mapping):
            raise ValueError(f"{context}[{ref_index}] must be a mapping")
        _validate_structured_reference_identity(
            ref,
            context=f"{context}[{ref_index}]",
        )
        structured_refs.append(dict(ref))
    return structured_refs


def attach_reference_audits_to_statements(
    statements: list[dict[str, Any]],
) -> dict[str, int]:
    totals = new_reference_audit_totals()
    for statement_position, statement in enumerate(statements):
        structured_refs = _validated_structured_references(
            statement,
            statement_position=statement_position,
        )
        audit_attachment = build_reference_audit_attachment(statement, structured_refs)
        statement.update(audit_attachment)
        fold_reference_audit_totals(totals, audit_attachment["reference_audit"])
    return totals


__all__ = [
    "AUDIT_STAT_FIELDS",
    "ReferenceAuditAttachmentPayload",
    "ReferenceAuditPayload",
    "attach_reference_audits_to_statements",
    "audit_comparable_reference_entries",
    "audit_references_for_statement",
    "build_reference_audit_attachment",
    "fold_reference_audit_totals",
    "new_reference_audit_totals",
]
