"""Named, non-consuming locator relations for the research reference audit.

V1 confirms only exact identities and unambiguous exact-locator/wrong-type pairs.
Every other relation is review evidence: it proposes a partner while both source
occurrences remain visible as one-sided entries.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal, TypeAlias, TypedDict

from rapidfuzz import fuzz

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)

from .audit_config import (
    RELATION_REFERENCE_AUDIT_POLICY_ID,
    RELATION_REFERENCE_AUDIT_SCHEMA_VERSION,
    RELATION_REFERENCE_NORMALIZATION_PROFILE_ID,
    ReferenceRelationConfig,
)
from .comparable_entries import RelationComparableReferenceEntryPayload


NamedLocatorRelation = Literal[
    "exact_identity",
    "same_locator_wrong_type",
    "same_parent_terminal_number_changed",
    "one_segment_inserted_or_removed",
    "representation_prefix_removed",
    "generic_edit_nearby",
]
SuggestionDisposition = Literal["suggested", "ambiguous", "unpaired"]
RelationEvidence: TypeAlias = dict[str, object]


class LocatorRelationCandidate(TypedDict):
    structured_index: int
    programmatic_index: int
    relation: NamedLocatorRelation
    evidence: RelationEvidence
    proposal_score: float
    reciprocal_best: bool
    order_supported: bool


class ReferenceRelationAuditPayload(TypedDict):
    schema_version: str
    policy: dict[str, object]
    normalization: dict[str, object]
    input_provenance: dict[str, object]
    label_set_provenance: dict[str, object]
    totals: dict[str, int]
    confirmed: list[dict[str, object]]
    structured_only: list[dict[str, object]]
    programmatic_only: list[dict[str, object]]
    suggestions: list[dict[str, object]]
    relation_prevalence: dict[str, int]


_RELATION_PRIORITY: dict[NamedLocatorRelation, int] = {
    "exact_identity": 6,
    "same_locator_wrong_type": 5,
    "representation_prefix_removed": 4,
    "one_segment_inserted_or_removed": 3,
    "same_parent_terminal_number_changed": 2,
    "generic_edit_nearby": 1,
}
RELATION_PREDICATES: dict[NamedLocatorRelation, str] = {
    "exact_identity": "canonical category-specific signatures are equal",
    "same_locator_wrong_type": (
        "statement locators are equal while canonical statement types differ"
    ),
    "representation_prefix_removed": (
        "one leading locator segment normalizes to the preserved statement type "
        "and all remaining segments are equal"
    ),
    "one_segment_inserted_or_removed": (
        "removing exactly one locator segment from the longer sequence makes the "
        "segment sequences equal"
    ),
    "same_parent_terminal_number_changed": (
        "segment counts and all parent segments agree while numeric terminal "
        "segments differ; an empty parent is reported explicitly"
    ),
    "generic_edit_nearby": (
        "compatible locators meet the proposal-only RapidFuzz edit threshold after "
        "no stronger named relation applies"
    ),
}
_SEGMENT_SPLIT_RE = re.compile(r"[.:/]+")


def _entry_order_key(
    entry: RelationComparableReferenceEntryPayload,
) -> tuple[int, int]:
    source_field_rank = {"statement": 0, "proof": 1}.get(
        str(entry.get("source_field") or ""), 0
    )
    return source_field_rank, entry["occurrence_index"]


def _canonical_locator(entry: Mapping[str, Any]) -> str | None:
    return normalize_reference_label(entry.get("locator"))


def _raw_locator(entry: Mapping[str, Any]) -> str | None:
    candidate = entry.get("raw_locator")
    if isinstance(candidate, str) and candidate.strip():
        return candidate
    locator = entry.get("locator")
    return locator if isinstance(locator, str) and locator.strip() else None


def _locator_segments(locator: str) -> tuple[str, ...]:
    return tuple(segment for segment in locator.split(".") if segment)


def _representation_segments(locator: str) -> tuple[str, ...]:
    normalized = str(locator).strip().lower().strip("()[]{}")
    return tuple(
        segment.strip()
        for segment in _SEGMENT_SPLIT_RE.split(normalized)
        if segment.strip()
    )


def _entry_summary(
    entry: RelationComparableReferenceEntryPayload,
) -> dict[str, object]:
    origin = str(entry.get("origin") or "")
    occurrence_index = entry["occurrence_index"]
    source_field = str(entry.get("source_field") or "none")
    payload: dict[str, object] = {
        "entry_id": f"{origin}:{source_field}:{occurrence_index}",
        "origin": origin,
        "raw": str(entry.get("raw") or ""),
        "raw_locator": _raw_locator(entry),
        "locator": _canonical_locator(entry),
        "category": str(entry.get("category") or ""),
        "statement_type": entry.get("statement_type"),
        "signature": str(entry.get("signature") or ""),
        "citation_items": list(entry.get("citation_items") or []),
        "source_field": entry.get("source_field"),
        "occurrence_index": occurrence_index,
    }
    if payload["raw_locator"] == payload["locator"]:
        payload.pop("raw_locator")
    return payload


_RELATION_ENTRY_FIELDS = frozenset(
    {
        "origin",
        "raw",
        "raw_locator",
        "category",
        "signature",
        "normalized_identity",
        "source_field",
        "occurrence_index",
        "statement_type",
        "locator",
        "citation_items",
    }
)


def _validate_relation_entries(
    entries: list[RelationComparableReferenceEntryPayload],
    *,
    expected_origin: Literal["structured", "programmatic"],
) -> None:
    seen_occurrences: set[tuple[str, int]] = set()
    for index, entry in enumerate(entries):
        context = f"{expected_origin} relation entry {index}"
        undeclared = set(entry) - _RELATION_ENTRY_FIELDS
        if undeclared:
            raise ValueError(f"{context} has undeclared fields: {sorted(undeclared)}")
        if entry.get("origin") != expected_origin:
            raise ValueError(f"{context} has the wrong origin")
        for field_name in ("raw", "category", "signature", "normalized_identity"):
            value = entry.get(field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{context} requires non-empty {field_name}")
        if "raw_locator" not in entry or (
            entry["raw_locator"] is not None
            and (
                not isinstance(entry["raw_locator"], str)
                or not entry["raw_locator"].strip()
            )
        ):
            raise ValueError(f"{context} requires non-empty raw_locator string|null")
        source_field = entry.get("source_field")
        expected_fields = (
            {"structured"}
            if expected_origin == "structured"
            else {"statement", "proof"}
        )
        if source_field not in expected_fields:
            raise ValueError(f"{context} has invalid source_field")
        occurrence = entry.get("occurrence_index")
        if (
            not isinstance(occurrence, int)
            or isinstance(occurrence, bool)
            or occurrence < 0
        ):
            raise ValueError(f"{context} requires a non-negative occurrence_index")
        occurrence_key = str(source_field), occurrence
        if occurrence_key in seen_occurrences:
            raise ValueError(f"{context} duplicates occurrence provenance")
        seen_occurrences.add(occurrence_key)


def _compatible_partition_key(
    entry: Mapping[str, Any],
) -> tuple[object, ...] | None:
    category = entry.get("category")
    if category == "statement":
        statement_type = entry.get("statement_type")
        return ("statement", statement_type) if statement_type else None
    if category == "semantic_locator":
        statement_type = entry.get("statement_type")
        citation_items = tuple(entry.get("citation_items") or [])
        return (
            ("semantic_locator", statement_type, citation_items)
            if statement_type and citation_items
            else None
        )
    if category == "equation":
        return ("equation",)
    return None


def _same_locator_wrong_type(
    structured: Mapping[str, Any], programmatic: Mapping[str, Any]
) -> bool:
    return (
        structured.get("category") == "statement"
        and programmatic.get("category") == "statement"
        and _canonical_locator(structured) is not None
        and _canonical_locator(structured) == _canonical_locator(programmatic)
        and structured.get("statement_type") != programmatic.get("statement_type")
    )


def _representation_prefix_evidence(
    structured: Mapping[str, Any], programmatic: Mapping[str, Any]
) -> RelationEvidence | None:
    structured_locator = _raw_locator(structured) or _canonical_locator(structured)
    programmatic_locator = _raw_locator(programmatic) or _canonical_locator(
        programmatic
    )
    if structured_locator is None or programmatic_locator is None:
        return None
    structured_segments = _representation_segments(structured_locator)
    programmatic_segments = _representation_segments(programmatic_locator)
    statement_type = normalize_type(structured.get("statement_type"))
    if statement_type is None:
        return None

    if (
        len(structured_segments) == len(programmatic_segments) + 1
        and normalize_type(structured_segments[0]) == statement_type
        and structured_segments[1:] == programmatic_segments
    ):
        return {
            "prefixed_side": "structured",
            "removed_prefix": structured_segments[0],
            "surviving_segments": list(programmatic_segments),
        }
    if (
        len(programmatic_segments) == len(structured_segments) + 1
        and normalize_type(programmatic_segments[0]) == statement_type
        and programmatic_segments[1:] == structured_segments
    ):
        return {
            "prefixed_side": "programmatic",
            "removed_prefix": programmatic_segments[0],
            "surviving_segments": list(structured_segments),
        }
    return None


def _one_segment_change_evidence(
    structured_segments: tuple[str, ...],
    programmatic_segments: tuple[str, ...],
) -> RelationEvidence | None:
    if abs(len(structured_segments) - len(programmatic_segments)) != 1:
        return None
    longer_side = "structured"
    longer = structured_segments
    shorter = programmatic_segments
    if len(programmatic_segments) > len(structured_segments):
        longer_side = "programmatic"
        longer = programmatic_segments
        shorter = structured_segments
    for index in range(len(longer)):
        if longer[:index] + longer[index + 1 :] == shorter:
            return {
                "longer_side": longer_side,
                "segment_index": index,
                "segment": longer[index],
                "shorter_segments": list(shorter),
            }
    return None


def classify_locator_relation(
    structured: RelationComparableReferenceEntryPayload,
    programmatic: RelationComparableReferenceEntryPayload,
    config: ReferenceRelationConfig | None = None,
) -> tuple[NamedLocatorRelation, RelationEvidence, float] | None:
    """Return the strongest understandable relation for one candidate pair."""
    config = config or ReferenceRelationConfig()
    structured_locator = _canonical_locator(structured)
    programmatic_locator = _canonical_locator(programmatic)
    if _same_locator_wrong_type(structured, programmatic):
        return (
            "same_locator_wrong_type",
            {
                "locator_identity_preserved": True,
                "structured_type": structured.get("statement_type"),
                "programmatic_type": programmatic.get("statement_type"),
            },
            100.0,
        )
    if _compatible_partition_key(structured) != _compatible_partition_key(programmatic):
        return None
    if _compatible_partition_key(structured) is None:
        return None
    if structured_locator is None or programmatic_locator is None:
        return None
    if structured.get("signature") == programmatic.get("signature"):
        return (
            "exact_identity",
            {"canonical_identity_equal": True},
            100.0,
        )

    representation_evidence = _representation_prefix_evidence(structured, programmatic)
    if representation_evidence is not None:
        return "representation_prefix_removed", representation_evidence, 100.0

    structured_segments = _locator_segments(structured_locator)
    programmatic_segments = _locator_segments(programmatic_locator)
    if (
        len(structured_segments) == len(programmatic_segments)
        and structured_segments
        and structured_segments[:-1] == programmatic_segments[:-1]
        and structured_segments[-1] != programmatic_segments[-1]
        and structured_segments[-1].isdigit()
        and programmatic_segments[-1].isdigit()
    ):
        delta = abs(int(structured_segments[-1]) - int(programmatic_segments[-1]))
        ratio = float(fuzz.ratio(structured_locator, programmatic_locator))
        return (
            "same_parent_terminal_number_changed",
            {
                "parent_segments": list(structured_segments[:-1]),
                "same_parent": bool(structured_segments[:-1]),
                "structured_terminal": structured_segments[-1],
                "programmatic_terminal": programmatic_segments[-1],
                "numeric_delta": delta,
                "off_by_one": delta == 1,
                "semantic_interpretation": "nearby_different_locator",
            },
            ratio,
        )

    segment_change = _one_segment_change_evidence(
        structured_segments, programmatic_segments
    )
    if segment_change is not None:
        return (
            "one_segment_inserted_or_removed",
            segment_change,
            float(fuzz.ratio(structured_locator, programmatic_locator)),
        )

    edit_ratio = float(fuzz.ratio(structured_locator, programmatic_locator))
    if edit_ratio >= config.generic_edit_candidate_min:
        return (
            "generic_edit_nearby",
            {
                "edit_ratio": round(edit_ratio, 4),
                "candidate_threshold": config.generic_edit_candidate_min,
                "proposal_only": True,
            },
            edit_ratio,
        )
    return None


def _confirmation_record(
    relation: NamedLocatorRelation,
    structured: RelationComparableReferenceEntryPayload,
    programmatic: RelationComparableReferenceEntryPayload,
    evidence: RelationEvidence,
) -> dict[str, object]:
    return {
        "relation": relation,
        "confirmation_state": "confirmed",
        "structured": _entry_summary(structured),
        "programmatic": _entry_summary(programmatic),
        "evidence": evidence,
    }


def _consume_exact_identities(
    structured: list[RelationComparableReferenceEntryPayload],
    programmatic: list[RelationComparableReferenceEntryPayload],
) -> tuple[
    list[RelationComparableReferenceEntryPayload],
    list[RelationComparableReferenceEntryPayload],
    list[dict[str, object]],
]:
    programmatic_by_signature: dict[
        str, list[tuple[int, RelationComparableReferenceEntryPayload]]
    ] = defaultdict(list)
    for index, entry in enumerate(programmatic):
        programmatic_by_signature[str(entry.get("signature") or "")].append(
            (index, entry)
        )

    consumed_programmatic: set[int] = set()
    remaining_structured: list[RelationComparableReferenceEntryPayload] = []
    confirmed: list[dict[str, object]] = []
    for structured_entry in structured:
        signature = str(structured_entry.get("signature") or "")
        candidates = programmatic_by_signature.get(signature, [])
        match = next(
            (
                (index, entry)
                for index, entry in candidates
                if index not in consumed_programmatic and signature
            ),
            None,
        )
        if match is None:
            remaining_structured.append(structured_entry)
            continue
        programmatic_index, programmatic_entry = match
        consumed_programmatic.add(programmatic_index)
        confirmed.append(
            _confirmation_record(
                "exact_identity",
                structured_entry,
                programmatic_entry,
                {
                    "canonical_identity_equal": True,
                    "occurrence_pairing": "source_order",
                },
            )
        )
    remaining_programmatic = [
        entry
        for index, entry in enumerate(programmatic)
        if index not in consumed_programmatic
    ]
    return remaining_structured, remaining_programmatic, confirmed


def _consume_unambiguous_wrong_types(
    structured: list[RelationComparableReferenceEntryPayload],
    programmatic: list[RelationComparableReferenceEntryPayload],
) -> tuple[
    list[RelationComparableReferenceEntryPayload],
    list[RelationComparableReferenceEntryPayload],
    list[dict[str, object]],
]:
    structured_candidates: dict[int, list[int]] = defaultdict(list)
    programmatic_candidates: dict[int, list[int]] = defaultdict(list)
    for structured_index, structured_entry in enumerate(structured):
        for programmatic_index, programmatic_entry in enumerate(programmatic):
            if _same_locator_wrong_type(structured_entry, programmatic_entry):
                structured_candidates[structured_index].append(programmatic_index)
                programmatic_candidates[programmatic_index].append(structured_index)

    pairs = [
        (structured_index, programmatic_indices[0])
        for structured_index, programmatic_indices in structured_candidates.items()
        if len(programmatic_indices) == 1
        and len(programmatic_candidates[programmatic_indices[0]]) == 1
    ]
    pairs.sort(
        key=lambda pair: (
            _entry_order_key(structured[pair[0]]),
            _entry_order_key(programmatic[pair[1]]),
        )
    )
    consumed_structured = {pair[0] for pair in pairs}
    consumed_programmatic = {pair[1] for pair in pairs}
    confirmed = [
        _confirmation_record(
            "same_locator_wrong_type",
            structured[structured_index],
            programmatic[programmatic_index],
            {
                "locator_identity_preserved": True,
                "occurrence_pairing": "unique_bipartite_candidate",
                "structured_type": structured[structured_index].get("statement_type"),
                "programmatic_type": programmatic[programmatic_index].get(
                    "statement_type"
                ),
            },
        )
        for structured_index, programmatic_index in pairs
    ]
    return (
        [
            entry
            for index, entry in enumerate(structured)
            if index not in consumed_structured
        ],
        [
            entry
            for index, entry in enumerate(programmatic)
            if index not in consumed_programmatic
        ],
        confirmed,
    )


def _build_candidates(
    structured: list[RelationComparableReferenceEntryPayload],
    programmatic: list[RelationComparableReferenceEntryPayload],
    config: ReferenceRelationConfig,
) -> list[LocatorRelationCandidate]:
    candidates: list[LocatorRelationCandidate] = []
    for structured_index, structured_entry in enumerate(structured):
        for programmatic_index, programmatic_entry in enumerate(programmatic):
            classified = classify_locator_relation(
                structured_entry, programmatic_entry, config
            )
            if classified is None:
                continue
            relation, evidence, proposal_score = classified
            if relation == "exact_identity":
                continue
            candidates.append(
                {
                    "structured_index": structured_index,
                    "programmatic_index": programmatic_index,
                    "relation": relation,
                    "evidence": {
                        **evidence,
                    },
                    "proposal_score": round(proposal_score, 4),
                    "reciprocal_best": False,
                    "order_supported": False,
                }
            )
    candidates.sort(
        key=lambda edge: (
            _entry_order_key(structured[edge["structured_index"]]),
            _entry_order_key(programmatic[edge["programmatic_index"]]),
            -_RELATION_PRIORITY[edge["relation"]],
            -edge["proposal_score"],
        )
    )
    return candidates


def _candidate_rank(edge: LocatorRelationCandidate) -> tuple[int, float]:
    return _RELATION_PRIORITY[edge["relation"]], edge["proposal_score"]


def _annotate_reciprocal_best(candidates: list[LocatorRelationCandidate]) -> None:
    by_structured: dict[int, list[int]] = defaultdict(list)
    by_programmatic: dict[int, list[int]] = defaultdict(list)
    for edge_index, edge in enumerate(candidates):
        by_structured[edge["structured_index"]].append(edge_index)
        by_programmatic[edge["programmatic_index"]].append(edge_index)

    def unique_best(indices: list[int]) -> int | None:
        best_rank = max(_candidate_rank(candidates[index]) for index in indices)
        best = [
            index
            for index in indices
            if _candidate_rank(candidates[index]) == best_rank
        ]
        return best[0] if len(best) == 1 else None

    structured_best = {
        structured_index: unique_best(indices)
        for structured_index, indices in by_structured.items()
    }
    programmatic_best = {
        programmatic_index: unique_best(indices)
        for programmatic_index, indices in by_programmatic.items()
    }
    for edge_index, edge in enumerate(candidates):
        edge["reciprocal_best"] = (
            structured_best.get(edge["structured_index"]) == edge_index
            and programmatic_best.get(edge["programmatic_index"]) == edge_index
        )


def _annotate_non_crossing_order_support(
    candidates: list[LocatorRelationCandidate],
    structured_total: int,
    programmatic_total: int,
) -> None:
    by_pair = {
        (edge["structured_index"], edge["programmatic_index"]): edge_index
        for edge_index, edge in enumerate(candidates)
    }

    def add_score(
        score: tuple[int, ...], edge: LocatorRelationCandidate
    ) -> tuple[int, ...]:
        values = list(score)
        priority_position = 5 - _RELATION_PRIORITY[edge["relation"]]
        values[priority_position] += 1
        values[6] += int(edge["reciprocal_best"])
        values[7] += 1
        return tuple(values)

    def better(
        left: tuple[tuple[int, ...], tuple[int, ...]],
        right: tuple[tuple[int, ...], tuple[int, ...]],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if left[0] != right[0]:
            return left if left[0] > right[0] else right
        return left if left[1] < right[1] else right

    @lru_cache(maxsize=None)
    def solve(
        structured_index: int, programmatic_index: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if (
            structured_index >= structured_total
            or programmatic_index >= programmatic_total
        ):
            return (0, 0, 0, 0, 0, 0, 0, 0), ()
        best = better(
            solve(structured_index + 1, programmatic_index),
            solve(structured_index, programmatic_index + 1),
        )
        edge_index = by_pair.get((structured_index, programmatic_index))
        if edge_index is not None:
            tail_score, tail_path = solve(structured_index + 1, programmatic_index + 1)
            matched = (
                add_score(tail_score, candidates[edge_index]),
                (edge_index,) + tail_path,
            )
            best = better(best, matched)
        return best

    _score, supported_path = solve(0, 0)
    for edge_index in supported_path:
        candidates[edge_index]["order_supported"] = True


def _alternative_record(
    edge: LocatorRelationCandidate,
    *,
    partner: RelationComparableReferenceEntryPayload,
) -> dict[str, object]:
    return {
        "partner": _entry_summary(partner),
        "relation": edge["relation"],
        "evidence": edge["evidence"],
        "proposal_score": edge["proposal_score"],
        "reciprocal_best": edge["reciprocal_best"],
        "order_supported": edge["order_supported"],
        "confirmation_state": "unconfirmed",
    }


def _suggestion_records(
    structured: list[RelationComparableReferenceEntryPayload],
    programmatic: list[RelationComparableReferenceEntryPayload],
    candidates: list[LocatorRelationCandidate],
    config: ReferenceRelationConfig,
) -> list[dict[str, object]]:
    by_structured: dict[int, list[LocatorRelationCandidate]] = defaultdict(list)
    by_programmatic: dict[int, list[LocatorRelationCandidate]] = defaultdict(list)
    for edge in candidates:
        by_structured[edge["structured_index"]].append(edge)
        by_programmatic[edge["programmatic_index"]].append(edge)

    def ranked(
        edges: list[LocatorRelationCandidate], *, side: str
    ) -> list[LocatorRelationCandidate]:
        partner_entries = programmatic if side == "structured" else structured
        partner_index_key = (
            "programmatic_index" if side == "structured" else "structured_index"
        )
        return sorted(
            edges,
            key=lambda edge: (
                -_RELATION_PRIORITY[edge["relation"]],
                -edge["proposal_score"],
                _entry_order_key(partner_entries[edge[partner_index_key]]),
            ),
        )

    records: list[dict[str, object]] = []
    for side, entries, incident, partners, partner_index_key in (
        (
            "structured",
            structured,
            by_structured,
            programmatic,
            "programmatic_index",
        ),
        (
            "programmatic",
            programmatic,
            by_programmatic,
            structured,
            "structured_index",
        ),
    ):
        for entry_index, entry in enumerate(entries):
            alternatives = ranked(incident.get(entry_index, []), side=side)
            if not alternatives:
                records.append(
                    {
                        "side": side,
                        "entry": _entry_summary(entry),
                        "partner": None,
                        "relation": None,
                        "evidence": {
                            "reason": "no_compatible_named_relation_candidate"
                        },
                        "reciprocal_best": False,
                        "order_supported": False,
                        "alternatives": [],
                        "disposition": "unpaired",
                        "confirmation_state": "unconfirmed",
                    }
                )
                continue
            top = alternatives[0]
            disposition: SuggestionDisposition = (
                "suggested"
                if top["reciprocal_best"] and top["order_supported"]
                else "ambiguous"
            )
            records.append(
                {
                    "side": side,
                    "entry": _entry_summary(entry),
                    "partner": _entry_summary(partners[top[partner_index_key]]),
                    "relation": top["relation"],
                    "evidence": top["evidence"],
                    "proposal_score": top["proposal_score"],
                    "reciprocal_best": top["reciprocal_best"],
                    "order_supported": top["order_supported"],
                    "alternatives": [
                        _alternative_record(
                            edge,
                            partner=partners[edge[partner_index_key]],
                        )
                        for edge in alternatives[1 : config.max_alternatives + 1]
                    ],
                    "disposition": disposition,
                    "confirmation_state": "unconfirmed",
                }
            )
    return records


def audit_reference_locator_relations(
    structured_entries: list[RelationComparableReferenceEntryPayload],
    programmatic_entries: list[RelationComparableReferenceEntryPayload],
    config: ReferenceRelationConfig | None = None,
    *,
    input_provenance: Mapping[str, object] | None = None,
    label_set_provenance: Mapping[str, object] | None = None,
) -> ReferenceRelationAuditPayload:
    """Run the V1 policy without consuming any non-exact locator suggestion."""
    config = config or ReferenceRelationConfig()
    _validate_relation_entries(structured_entries, expected_origin="structured")
    _validate_relation_entries(programmatic_entries, expected_origin="programmatic")
    structured = sorted(structured_entries, key=_entry_order_key)
    programmatic = sorted(programmatic_entries, key=_entry_order_key)
    structured, programmatic, exact_confirmed = _consume_exact_identities(
        structured, programmatic
    )
    structured, programmatic, wrong_type_confirmed = _consume_unambiguous_wrong_types(
        structured, programmatic
    )
    confirmed = exact_confirmed + wrong_type_confirmed

    candidates = _build_candidates(structured, programmatic, config)
    _annotate_reciprocal_best(candidates)
    _annotate_non_crossing_order_support(candidates, len(structured), len(programmatic))
    suggestions = _suggestion_records(structured, programmatic, candidates, config)
    relation_prevalence = Counter(
        str(record["relation"])
        for record in suggestions
        if record["side"] == "structured" and record.get("relation") is not None
    )
    structured_suggestions = [
        record for record in suggestions if record["side"] == "structured"
    ]
    programmatic_suggestions = [
        record for record in suggestions if record["side"] == "programmatic"
    ]

    def disposition_total(
        records: list[dict[str, object]], disposition: SuggestionDisposition
    ) -> int:
        return sum(record["disposition"] == disposition for record in records)

    default_input_provenance: dict[str, object] = {
        "source": "runtime_comparable_entries",
        "structured_entry_total": len(structured_entries),
        "programmatic_entry_total": len(programmatic_entries),
    }
    if input_provenance:
        default_input_provenance.update(input_provenance)
    default_label_provenance: dict[str, object] = {
        "label_set_id": "unlabeled",
        "labeled": False,
    }
    if label_set_provenance:
        default_label_provenance.update(label_set_provenance)

    return {
        "schema_version": RELATION_REFERENCE_AUDIT_SCHEMA_VERSION,
        "policy": {
            "policy_id": RELATION_REFERENCE_AUDIT_POLICY_ID,
            "configuration": {
                "generic_edit_candidate_min": config.generic_edit_candidate_min,
                "max_alternatives": config.max_alternatives,
            },
            "confirmation_rule": (
                "exact identity or unique exact-locator/wrong-type occurrence only"
            ),
            "non_exact_suggestions_consume_entries": False,
            "relation_predicates": dict(RELATION_PREDICATES),
        },
        "normalization": {
            "profile_id": RELATION_REFERENCE_NORMALIZATION_PROFILE_ID,
            "rules": [
                "lowercase and strip balanced outer delimiters",
                "preserve statement type identity",
                "preserve locator segment identity",
                "classify presentation prefixes separately",
            ],
        },
        "input_provenance": default_input_provenance,
        "label_set_provenance": default_label_provenance,
        "totals": {
            "structured_entry_total": len(structured_entries),
            "programmatic_entry_total": len(programmatic_entries),
            "exact_confirmed_total": len(exact_confirmed),
            "same_locator_wrong_type_confirmed_total": len(wrong_type_confirmed),
            "structured_one_sided_total": len(structured),
            "programmatic_one_sided_total": len(programmatic),
            "structured_suggested_total": disposition_total(
                structured_suggestions, "suggested"
            ),
            "structured_ambiguous_total": disposition_total(
                structured_suggestions, "ambiguous"
            ),
            "structured_unpaired_total": disposition_total(
                structured_suggestions, "unpaired"
            ),
            "programmatic_suggested_total": disposition_total(
                programmatic_suggestions, "suggested"
            ),
            "programmatic_ambiguous_total": disposition_total(
                programmatic_suggestions, "ambiguous"
            ),
            "programmatic_unpaired_total": disposition_total(
                programmatic_suggestions, "unpaired"
            ),
            "structured_review_queue_total": sum(
                record["disposition"] != "unpaired" for record in structured_suggestions
            ),
            "programmatic_review_queue_total": sum(
                record["disposition"] != "unpaired"
                for record in programmatic_suggestions
            ),
            "combined_suggested_total": disposition_total(suggestions, "suggested"),
            "combined_ambiguous_total": disposition_total(suggestions, "ambiguous"),
            "combined_unpaired_total": disposition_total(suggestions, "unpaired"),
            "combined_review_queue_total": sum(
                record["disposition"] != "unpaired" for record in suggestions
            ),
        },
        "confirmed": confirmed,
        "structured_only": [_entry_summary(entry) for entry in structured],
        "programmatic_only": [_entry_summary(entry) for entry in programmatic],
        "suggestions": suggestions,
        "relation_prevalence": dict(sorted(relation_prevalence.items())),
    }


__all__ = [
    "NamedLocatorRelation",
    "ReferenceRelationAuditPayload",
    "RELATION_PREDICATES",
    "SuggestionDisposition",
    "audit_reference_locator_relations",
    "classify_locator_relation",
]
