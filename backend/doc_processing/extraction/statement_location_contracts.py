"""Rich extraction and research policy for statement-location evidence.

This vocabulary explains how extraction found a span. It is deliberately kept
on the producer side of the lossy production-location boundary.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Final, Literal, get_args


StatementLocationPolicyId = Literal["statement-location-ordered-v1"]
STATEMENT_LOCATION_POLICY_ID: Final = get_args(StatementLocationPolicyId)[0]
StatementLocationSchemaVersion = Literal["statement-location-extraction-v1"]
STATEMENT_LOCATION_SCHEMA_VERSION: Final = get_args(StatementLocationSchemaVersion)[0]
MAX_LOCATION_EVIDENCE_ATOMS: Final = 16
MAX_LOCATION_ATOM_REGIONS: Final = 64

SHORT_MISMATCH_UNBOUNDED_ANOMALY: Final = "short_mismatch_without_structural_bounds"
STRUCTURAL_PAGE_GAP_ANOMALY: Final = "structural_page_gap"

StatementLocationMethod = Literal[
    "exact_raw",
    "exact_normalized",
    "aligned_two_sided",
    "bounded_one_sided",
    "weak_interval",
    "unlocated",
]
LocationAtomSourceKind = Literal["statement", "proof"]
BoundaryEvidence = Literal[
    "raw_exact",
    "case_insensitive_exact",
    "whitespace_exact",
    "normalized_token",
    "ordered_alignment",
    "prefix_anchor",
    "suffix_anchor",
    "proof_boundary",
    "next_statement",
    "previous_statement",
    "paragraph_boundary",
    "part_boundary",
    "matched_interval",
    "none",
]

STATEMENT_LOCATION_METHODS: Final = frozenset(get_args(StatementLocationMethod))
BOUNDARY_EVIDENCE_VALUES: Final = frozenset(get_args(BoundaryEvidence))
BEST_EFFORT_HIGHLIGHT_BLOCKING_ANOMALIES: Final = frozenset(
    {STRUCTURAL_PAGE_GAP_ANOMALY, SHORT_MISMATCH_UNBOUNDED_ANOMALY}
)
_LOCATION_ATOM_SOURCE_KIND_ORDER: Final[dict[LocationAtomSourceKind, int]] = {
    "statement": 0,
    "proof": 1,
}
_LOCATION_METHOD_STRENGTH: Final[dict[StatementLocationMethod, int]] = {
    "exact_raw": 0,
    "exact_normalized": 1,
    "aligned_two_sided": 2,
    "bounded_one_sided": 3,
    "weak_interval": 4,
    "unlocated": 5,
}


def location_atom_strength_key(
    *,
    canonical: bool,
    method: StatementLocationMethod,
) -> tuple[int, int]:
    """Return the extraction strongest-first key for one rich atom."""

    return 0 if canonical else 1, _LOCATION_METHOD_STRENGTH[method]


def location_atom_dedup_key(
    *,
    source_kind: LocationAtomSourceKind,
    start: int,
    end: int,
) -> tuple[LocationAtomSourceKind, int, int]:
    """Identify duplicate rich atoms before the production projection."""

    return source_kind, start, end


def location_atom_document_order_key(
    *,
    source_kind: LocationAtomSourceKind,
    start: int,
    end: int,
) -> tuple[int, int, int]:
    """Return the extraction statement-first, document-order atom key."""

    return _LOCATION_ATOM_SOURCE_KIND_ORDER[source_kind], start, end


def is_best_effort_highlight_eligible(
    *,
    span_present: bool,
    method: StatementLocationMethod,
    anomalies: Collection[str],
) -> bool:
    """Return whether rich uncertain evidence is safe to highlight."""

    return (
        span_present
        and method != "unlocated"
        and BEST_EFFORT_HIGHLIGHT_BLOCKING_ANOMALIES.isdisjoint(anomalies)
    )


def is_atomic_chunk_protection_eligible(
    *,
    span_present: bool,
    method: StatementLocationMethod,
    anomalies: Collection[str],
    tie_count: int,
    candidate_truncated: bool,
) -> bool:
    """Return whether final rich evidence may protect one RAG atom."""

    return (
        is_best_effort_highlight_eligible(
            span_present=span_present,
            method=method,
            anomalies=anomalies,
        )
        and tie_count <= 1
        and not candidate_truncated
    )


__all__ = [
    "BEST_EFFORT_HIGHLIGHT_BLOCKING_ANOMALIES",
    "BOUNDARY_EVIDENCE_VALUES",
    "MAX_LOCATION_ATOM_REGIONS",
    "MAX_LOCATION_EVIDENCE_ATOMS",
    "LocationAtomSourceKind",
    "SHORT_MISMATCH_UNBOUNDED_ANOMALY",
    "STATEMENT_LOCATION_METHODS",
    "STATEMENT_LOCATION_POLICY_ID",
    "STATEMENT_LOCATION_SCHEMA_VERSION",
    "STRUCTURAL_PAGE_GAP_ANOMALY",
    "BoundaryEvidence",
    "StatementLocationMethod",
    "StatementLocationPolicyId",
    "StatementLocationSchemaVersion",
    "is_atomic_chunk_protection_eligible",
    "is_best_effort_highlight_eligible",
    "location_atom_dedup_key",
    "location_atom_document_order_key",
    "location_atom_strength_key",
]
