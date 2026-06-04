from __future__ import annotations

from typing import Any, TypedDict

from doc_processing.references.audit_config import ReferenceFuzzyConfig
from doc_processing.references.comparable_entries import (
    ReferenceMismatchRecordPayload,
    build_mismatch_record,
    to_comparable_entries,
)
from doc_processing.references.locator_matching import (
    consume_exact_matches,
    ordered_fuzzy_match,
    pair_same_locator_wrong_type,
)
from doc_processing.references.semantic_extraction import (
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


def audit_references_for_statement(
    statement: dict[str, Any],
    structured_refs: list[dict[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[dict[str, Any]], ReferenceAuditPayload]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    programmatic_refs = extract_programmatic_references(statement)
    structured_entries = to_comparable_entries(structured_refs, origin="structured")
    programmatic_entries = to_comparable_entries(
        programmatic_refs, origin="programmatic"
    )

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
    remaining_structured, remaining_programmatic, wrong_locator, ambiguities = (
        ordered_fuzzy_match(
            remaining_structured,
            remaining_programmatic,
            fuzzy_config,
        )
    )

    mismatches = wrong_type + wrong_locator + ambiguities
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

    audit: ReferenceAuditPayload = {
        "structured_comparable_reference_total": len(structured_entries),
        "programmatic_reference_total": len(programmatic_entries),
        "exact_match_total": exact_matches,
        "same_type_wrong_locator_total": len(wrong_locator),
        "same_locator_wrong_type_total": len(wrong_type),
        "ambiguous_total": len(ambiguities),
        "structured_only_total": len(remaining_structured),
        "programmatic_only_total": len(remaining_programmatic),
        "mismatches": mismatches,
    }
    return programmatic_refs, audit


__all__ = ["ReferenceAuditPayload", "audit_references_for_statement"]
