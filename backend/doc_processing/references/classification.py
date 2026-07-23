from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
)
from doc_processing.references.equation_link import equation_link_is_success
from doc_processing.references.resolution_state import ReferenceResolutionState


def _is_success_reference(
    ref_copy: dict[str, object],
    *,
    state: ReferenceResolutionState | None = None,
) -> bool:
    resolved_state = (
        state if state is not None else ReferenceResolutionState.from_payload(ref_copy)
    )
    if resolved_state.is_resolved:
        return True
    return equation_link_is_success(ref_copy.get("equation_link"))


def is_citation_reference(reference: Mapping[str, Any]) -> bool:
    """Return whether a reference is citation evidence, not a theorem edge."""

    if reference.get("citation_reference"):
        return True
    if isinstance(reference.get("citation"), str) and reference["citation"].strip():
        return True
    citation_items = reference.get("citation_items")
    if isinstance(citation_items, list) and citation_items:
        return True
    if isinstance(reference.get("citation_statement_type"), str) and isinstance(
        reference.get("citation_statement_number"), str
    ):
        return True
    return False


def assign_analysis_status(
    ref_copy: dict[str, object],
    *,
    state: ReferenceResolutionState | None = None,
) -> str:
    if _is_success_reference(ref_copy, state=state):
        status = "success"
    elif is_citation_reference(ref_copy):
        status = "citation"
    else:
        status = "failure"
    ref_copy["analysis_status"] = status
    return status


__all__ = [
    "assign_analysis_status",
    "enrich_reference_classification",
    "expand_reference_variants",
    "is_citation_reference",
]
