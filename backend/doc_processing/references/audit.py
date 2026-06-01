from __future__ import annotations

from typing import Any

from doc_processing.references.audit_config import (
    REF_MATCH_AMBIG_MIN_COMPOSITE,
    REF_MATCH_AMBIG_MIN_EDIT,
    REF_MATCH_EDIT_WEIGHT,
    REF_MATCH_HIGH_MIN_COMPOSITE,
    REF_MATCH_HIGH_MIN_EDIT,
    REF_MATCH_MARGIN_MIN,
    REF_MATCH_PARTIAL_WEIGHT,
    REF_MATCH_PREFIX_WEIGHT,
    ReferenceFuzzyConfig,
    ReferenceFuzzyWeights,
)
from doc_processing.references.comparable_entries import (
    _annotate_programmatic_reference_identity,
    _comparison_entry,
    _expand_comparable_entries,
    _mismatch_record,
    _ref_programmatic_identities,
    _structured_comparable_identities,
)
from doc_processing.references.locator_matching import (
    _ambiguity_record,
    _annotate_edge_confidence,
    _build_locator_edge,
    _compatible_partition_key,
    _consume_exact_matches,
    _is_wrong_type_candidate,
    _locator_segments,
    _locator_similarity,
    _ordered_fuzzy_match,
    _ordered_fuzzy_partition_match,
    _pair_same_locator_wrong_type,
    _pair_statement_mismatches,
    _run_ordered_match_dp,
    _single_segment_numeric_typo,
    _trailing_numeric_delta,
)
from doc_processing.references.semantic_extraction import (
    LEADING_SEMANTIC_CONTEXT_RE,
    PRE_BRACKET_TYPED_LOCATOR_RE,
    PROGRAMMATIC_REFERENCE_POLICY,
    TYPE_TRAILING_SEGMENT_RE,
    _build_semantic_candidate_raw,
    _citation_item_looks_local,
    _extract_programmatic_references,
    _extract_semantic_locator_references_from_text,
    _semantic_citation_items_are_valid,
    _semantic_prefix_window,
    _statement_self_equations,
    _statement_self_identity,
)


def audit_references_for_statement(
    statement: dict[str, Any],
    structured_refs: list[dict[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    programmatic_refs = _extract_programmatic_references(statement)
    structured_entries = _expand_comparable_entries(
        structured_refs, origin="structured"
    )
    programmatic_entries = _expand_comparable_entries(
        programmatic_refs, origin="programmatic"
    )

    remaining_structured, remaining_programmatic, exact_matches = (
        _consume_exact_matches(
            structured_entries,
            programmatic_entries,
        )
    )
    remaining_structured, remaining_programmatic, wrong_type = (
        _pair_same_locator_wrong_type(
            remaining_structured,
            remaining_programmatic,
        )
    )
    remaining_structured, remaining_programmatic, wrong_locator, ambiguities = (
        _ordered_fuzzy_match(
            remaining_structured,
            remaining_programmatic,
            fuzzy_config,
        )
    )

    mismatches = wrong_type + wrong_locator + ambiguities
    mismatches.extend(
        _mismatch_record(
            issue_type="structured_only",
            structured_entry=entry,
            programmatic_entry=None,
        )
        for entry in remaining_structured
    )
    mismatches.extend(
        _mismatch_record(
            issue_type="programmatic_only",
            structured_entry=None,
            programmatic_entry=entry,
        )
        for entry in remaining_programmatic
    )

    audit = {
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


__all__ = [
    "LEADING_SEMANTIC_CONTEXT_RE",
    "PRE_BRACKET_TYPED_LOCATOR_RE",
    "PROGRAMMATIC_REFERENCE_POLICY",
    "REF_MATCH_AMBIG_MIN_COMPOSITE",
    "REF_MATCH_AMBIG_MIN_EDIT",
    "REF_MATCH_EDIT_WEIGHT",
    "REF_MATCH_HIGH_MIN_COMPOSITE",
    "REF_MATCH_HIGH_MIN_EDIT",
    "REF_MATCH_MARGIN_MIN",
    "REF_MATCH_PARTIAL_WEIGHT",
    "REF_MATCH_PREFIX_WEIGHT",
    "ReferenceFuzzyConfig",
    "ReferenceFuzzyWeights",
    "TYPE_TRAILING_SEGMENT_RE",
    "_ambiguity_record",
    "_annotate_edge_confidence",
    "_annotate_programmatic_reference_identity",
    "_build_locator_edge",
    "_build_semantic_candidate_raw",
    "_citation_item_looks_local",
    "_compatible_partition_key",
    "_comparison_entry",
    "_consume_exact_matches",
    "_expand_comparable_entries",
    "_extract_programmatic_references",
    "_extract_semantic_locator_references_from_text",
    "_is_wrong_type_candidate",
    "_locator_segments",
    "_locator_similarity",
    "_mismatch_record",
    "_ordered_fuzzy_match",
    "_ordered_fuzzy_partition_match",
    "_pair_same_locator_wrong_type",
    "_pair_statement_mismatches",
    "_ref_programmatic_identities",
    "_run_ordered_match_dp",
    "_semantic_citation_items_are_valid",
    "_semantic_prefix_window",
    "_single_segment_numeric_typo",
    "_statement_self_equations",
    "_statement_self_identity",
    "_structured_comparable_identities",
    "_trailing_numeric_delta",
    "audit_references_for_statement",
]
