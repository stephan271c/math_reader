from __future__ import annotations

from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
)


def _is_success_reference(ref_copy: dict[str, object]) -> bool:
    if isinstance(ref_copy.get("resolved_index"), int):
        return True
    if (
        isinstance(ref_copy.get("resolved_indices"), list)
        and ref_copy["resolved_indices"]
    ):
        return True
    equation_link = ref_copy.get("equation_link")
    if isinstance(equation_link, dict):
        if equation_link.get("status") in {"linked_statement", "linked_bbox_only"}:
            return True
    return False


def _is_citation_reference(ref_copy: dict[str, object]) -> bool:
    if ref_copy.get("citation_reference"):
        return True
    citation_items = ref_copy.get("citation_items")
    if isinstance(citation_items, list) and citation_items:
        return True
    if isinstance(ref_copy.get("citation_statement_type"), str) and isinstance(
        ref_copy.get("citation_statement_number"), str
    ):
        return True
    return False


def assign_analysis_status(ref_copy: dict[str, object]) -> str:
    if _is_success_reference(ref_copy):
        status = "success"
    elif _is_citation_reference(ref_copy):
        status = "citation"
    else:
        status = "failure"
    ref_copy["analysis_status"] = status
    return status


__all__ = [
    "assign_analysis_status",
    "enrich_reference_classification",
    "expand_reference_variants",
]
