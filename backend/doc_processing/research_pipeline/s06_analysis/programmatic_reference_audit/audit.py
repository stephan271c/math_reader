from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from doc_processing.research_pipeline.s06_analysis.programmatic_reference_audit.audit_config import (
    ReferenceFuzzyConfig,
)
from doc_processing.research_pipeline.s06_analysis.programmatic_reference_audit.comparable_entries import (
    ProgrammaticReferencePayload,
    ReferenceMismatchRecordPayload,
    build_mismatch_record,
    to_programmatic_comparable_entries,
    to_structured_comparable_entries,
)
from doc_processing.research_pipeline.s06_analysis.programmatic_reference_audit.locator_matching import (
    consume_exact_matches,
    ordered_fuzzy_match,
    pair_same_locator_wrong_type,
)
from doc_processing.research_pipeline.s06_analysis.programmatic_reference_audit.semantic_extraction import (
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


def audit_references_for_statement(
    statement: dict[str, Any],
    structured_refs: list[Mapping[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[ProgrammaticReferencePayload], ReferenceAuditPayload]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    programmatic_refs = extract_programmatic_references(statement)
    structured_entries = to_structured_comparable_entries(structured_refs)
    programmatic_entries = to_programmatic_comparable_entries(programmatic_refs)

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


def attach_reference_audits_to_statements(
    statements: list[dict[str, Any]],
) -> dict[str, int]:
    totals = new_reference_audit_totals()
    for statement in statements:
        refs = statement.get("references")
        structured_refs = (
            [ref for ref in refs if isinstance(ref, dict)]
            if isinstance(refs, list)
            else []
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
    "audit_references_for_statement",
    "build_reference_audit_attachment",
    "fold_reference_audit_totals",
    "new_reference_audit_totals",
]
