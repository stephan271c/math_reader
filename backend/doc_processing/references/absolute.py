from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    parse_assumption_labels,
    parse_sub_locator,
)
from doc_processing.references.identity import AbsoluteReferenceIdentity

from .context import ResolutionContext
from .contracts import InternalReferenceResolverStatementPayload
from .equations import _link_equation_reference
from .stats import ResolutionStats

RESOLUTION_MARGIN_MIN = 15.0
RESOLUTION_HIGH_CONFIDENCE_SCORE = 135.0
RESOLUTION_HIGH_CONFIDENCE_MARGIN = 25.0


@dataclass(slots=True)
class CandidateResolutionDecision:
    chosen_index: int | None
    reason: str
    confidence: str
    candidate_resolutions: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class CandidateLocality:
    field: str
    distance: int
    distance_units: float


def choose_nearest_candidate(source_index: int, candidates: list[int]) -> int | None:
    if not candidates:
        return None
    return min(
        candidates, key=lambda candidate: (abs(candidate - source_index), candidate)
    )


def _statement_label_keys(
    statement: InternalReferenceResolverStatementPayload,
) -> set[str]:
    keys: set[str] = set()
    for label_field in ("author_label", "system_number"):
        normalized = normalize_label(statement.get(label_field))
        if normalized:
            keys.add(normalized)
    return keys


def _typed_label_suffix_match(
    statement: InternalReferenceResolverStatementPayload,
    parsed_type: str | None,
    parsed_label: str | None,
) -> bool:
    if not parsed_type or not parsed_label:
        return False

    for raw_label in _statement_label_keys(statement):
        typed_suffix = parse_typed_label_suffix(raw_label)
        if typed_suffix == (parsed_type, parsed_label):
            return True
    return False


def _strict_int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _candidate_locality(
    source_statement: InternalReferenceResolverStatementPayload,
    candidate_statement: InternalReferenceResolverStatementPayload,
) -> CandidateLocality:
    source_offset = _strict_int_or_none(source_statement.get("markdown_start_offset"))
    candidate_offset = _strict_int_or_none(
        candidate_statement.get("markdown_start_offset")
    )
    if source_offset is not None and candidate_offset is not None:
        distance = abs(candidate_offset - source_offset)
        return CandidateLocality(
            field="markdown_start_offset",
            distance=distance,
            distance_units=distance / 100.0,
        )

    source_line = _strict_int_or_none(source_statement.get("markdown_start_line"))
    candidate_line = _strict_int_or_none(candidate_statement.get("markdown_start_line"))
    if source_line is not None and candidate_line is not None:
        distance = abs(candidate_line - source_line)
        return CandidateLocality(
            field="markdown_start_line",
            distance=distance,
            distance_units=float(distance),
        )

    distance = abs(candidate_statement["index"] - source_statement["index"])
    return CandidateLocality(
        field="index",
        distance=distance,
        distance_units=float(distance),
    )


def _candidate_resolution_score(
    *,
    source_statement: InternalReferenceResolverStatementPayload,
    candidate_statement: InternalReferenceResolverStatementPayload,
    requested_label: str | None,
    parsed_label: str | None,
    parsed_type: str | None,
) -> dict[str, Any]:
    candidate_labels = _statement_label_keys(candidate_statement)
    locality = _candidate_locality(source_statement, candidate_statement)
    index_distance = abs(candidate_statement["index"] - source_statement["index"])
    self_link = candidate_statement["index"] == source_statement["index"]
    label_match_target = bool(requested_label and requested_label in candidate_labels)
    label_match_raw = bool(parsed_label and parsed_label in candidate_labels)
    typed_suffix_match = _typed_label_suffix_match(
        candidate_statement, parsed_type, requested_label or parsed_label
    )

    score = 0.0
    if label_match_target:
        score += 120.0
    if label_match_raw:
        score += 95.0 if parsed_label != requested_label else 20.0
    if typed_suffix_match:
        score += 30.0
    score += max(16.0 - locality.distance_units, 0.0)
    score -= min(locality.distance_units, 80.0) * 8.0
    if self_link:
        score -= 160.0

    return {
        "index": candidate_statement["index"],
        "type": candidate_statement.get("type"),
        "labels": sorted(candidate_labels),
        "index_distance": index_distance,
        "locality_field": locality.field,
        "locality_distance": locality.distance,
        "locality_distance_units": round(locality.distance_units, 3),
        "self_link": self_link,
        "label_match_target": label_match_target,
        "label_match_raw": label_match_raw,
        "typed_suffix_match": typed_suffix_match,
        "score": round(score, 3),
    }


def _has_strict_locality_preference(
    top: dict[str, Any], runner_up: dict[str, Any]
) -> bool:
    return (
        top["locality_field"] == runner_up["locality_field"]
        and top["locality_distance_units"] < runner_up["locality_distance_units"]
    )


def _resolve_candidate_choice(
    *,
    source_statement: InternalReferenceResolverStatementPayload,
    statement_by_index: dict[int, InternalReferenceResolverStatementPayload],
    candidate_indices: list[int],
    requested_label: str | None,
    parsed_label: str | None,
    parsed_type: str | None,
) -> CandidateResolutionDecision:
    if not candidate_indices:
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="not_found",
            confidence="low",
            candidate_resolutions=[],
        )

    ranked = sorted(
        (
            _candidate_resolution_score(
                source_statement=source_statement,
                candidate_statement=statement_by_index[idx],
                requested_label=requested_label,
                parsed_label=parsed_label,
                parsed_type=parsed_type,
            )
            for idx in candidate_indices
        ),
        key=lambda item: (
            -item["score"],
            item["locality_distance_units"],
            item["index_distance"],
            item["index"],
        ),
    )

    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = top["score"] - runner_up["score"] if runner_up is not None else None

    if top["self_link"]:
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="self_link_conflict",
            confidence="low",
            candidate_resolutions=ranked[:3],
        )

    if (
        runner_up is not None
        and margin is not None
        and margin < RESOLUTION_MARGIN_MIN
        and not _has_strict_locality_preference(top, runner_up)
    ):
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="ambiguous_candidates",
            confidence="low",
            candidate_resolutions=ranked[:3],
        )

    confidence = "medium"
    if top["score"] >= RESOLUTION_HIGH_CONFIDENCE_SCORE and (
        runner_up is None
        or margin is None
        or margin >= RESOLUTION_HIGH_CONFIDENCE_MARGIN
    ):
        confidence = "high"

    return CandidateResolutionDecision(
        chosen_index=top["index"],
        reason="resolved",
        confidence=confidence,
        candidate_resolutions=ranked[:3],
    )


def _set_resolution_metadata(
    ref_copy: dict[str, Any],
    *,
    method: str,
    confidence: str,
    candidate_resolutions: list[dict[str, Any]] | None = None,
    sub_locator: str | None = None,
) -> None:
    ref_copy["resolution_method"] = method
    ref_copy["resolution_confidence"] = confidence
    if candidate_resolutions:
        ref_copy["candidate_resolutions"] = candidate_resolutions
    else:
        ref_copy.pop("candidate_resolutions", None)
    if sub_locator:
        ref_copy["sub_locator"] = sub_locator
    else:
        ref_copy.pop("sub_locator", None)


def normalize_resolved_indices(ref_copy: dict[str, Any]) -> list[int]:
    indices: list[int] = []
    resolved_index = ref_copy.get("resolved_index")
    if isinstance(resolved_index, bool):
        raise ValueError(
            f"resolved_index must be an integer statement index, not bool: {resolved_index}"
        )
    if isinstance(resolved_index, int):
        indices.append(resolved_index)

    return sorted(set(indices))


def _set_resolved_from_indices(
    ref_copy: dict[str, Any],
    indices: list[int],
    *,
    statement_index: int,
    statement_by_index: dict[int, InternalReferenceResolverStatementPayload],
    preferred_primary: int | None = None,
) -> None:
    if not indices:
        ref_copy["resolved_index"] = None
        ref_copy["resolved_type"] = None
        return

    if preferred_primary is not None and preferred_primary in indices:
        primary = preferred_primary
    else:
        primary = choose_nearest_candidate(statement_index, indices)
    if primary is None:
        ref_copy["resolved_index"] = None
        ref_copy["resolved_type"] = None
        return

    ref_copy["resolved_index"] = primary
    primary_type = statement_by_index[primary].get("type")
    ref_copy["resolved_type"] = primary_type if isinstance(primary_type, str) else None


def _resolve_primary_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
) -> None:
    reference_identity = AbsoluteReferenceIdentity.from_reference_payload(ref_copy)
    parsed_type = reference_identity.statement_type
    parsed_label_from_raw = reference_identity.parsed_label
    target_label = reference_identity.target_label
    sub_locator = parse_sub_locator(ref_copy.get("raw"))

    selected_labels: list[str] = []
    method = "absolute_parse_failure"
    if target_label:
        selected_labels = [target_label]
        method = "absolute_target_registry"
    elif parsed_type == "assumption":
        assumption_labels = [
            normalize_label(lbl) for lbl in parse_assumption_labels(ref_copy.get("raw"))
        ]
        selected_labels = [lbl for lbl in assumption_labels if lbl]
        method = "absolute_assumption_registry"
    elif parsed_label_from_raw:
        selected_labels = [parsed_label_from_raw]
        method = "absolute_raw_registry"

    resolved_indices: list[int] = []
    seen_indices: set[int] = set()
    candidate_resolutions: list[dict[str, Any]] = []
    failure_reason = "not_found"
    confidence = "low"
    if parsed_type and selected_labels:
        for label in selected_labels:
            key = (parsed_type, label)
            candidates = context.registry.get(key, [])
            decision = _resolve_candidate_choice(
                source_statement=statement,
                statement_by_index=context.statement_by_index,
                candidate_indices=candidates,
                requested_label=label,
                parsed_label=parsed_label_from_raw,
                parsed_type=parsed_type,
            )
            if (
                decision.chosen_index is not None
                and decision.chosen_index not in seen_indices
            ):
                seen_indices.add(decision.chosen_index)
                resolved_indices.append(decision.chosen_index)
                confidence = (
                    "high"
                    if decision.confidence == "high" and confidence != "medium"
                    else "medium"
                )
                continue

            failure_reason = decision.reason
            for candidate in decision.candidate_resolutions:
                enriched = dict(candidate)
                enriched["requested_label"] = label
                candidate_resolutions.append(enriched)

    preferred_primary: int | None = None
    if parsed_type == "assumption" and len(selected_labels) > 1 and resolved_indices:
        preferred_primary = resolved_indices[0]

    _set_resolved_from_indices(
        ref_copy,
        resolved_indices,
        statement_index=statement["index"],
        statement_by_index=context.statement_by_index,
        preferred_primary=preferred_primary,
    )

    if resolved_indices:
        final_confidence = (
            "high"
            if confidence == "high" and len(resolved_indices) == len(selected_labels)
            else "medium"
        )
        _set_resolution_metadata(
            ref_copy,
            method=method,
            confidence=final_confidence,
            sub_locator=sub_locator,
        )
        return

    unresolved_method = method
    if method == "absolute_parse_failure":
        unresolved_method = "absolute_parse_failure"
    elif failure_reason == "ambiguous_candidates":
        unresolved_method = "absolute_ambiguous_candidates"
    elif failure_reason == "self_link_conflict":
        unresolved_method = "absolute_self_link_conflict"
    else:
        unresolved_method = "absolute_not_found"

    _set_resolution_metadata(
        ref_copy,
        method=unresolved_method,
        confidence="low",
        candidate_resolutions=candidate_resolutions,
        sub_locator=sub_locator,
    )


def resolve_single_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    stats: ResolutionStats,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> None:
    _resolve_primary_absolute_reference(
        ref_copy,
        statement=statement,
        context=context,
    )

    if ref_copy.get("equation_reference") and link_equation_bboxes:
        reference_identity = AbsoluteReferenceIdentity.from_reference_payload(ref_copy)
        parsed_type = reference_identity.statement_type or normalize_type(
            ref_copy.get("_parsed_type")
        )
        prefer_statement_target = bool(
            parsed_type
            or (
                reference_identity.target_label
                and not ref_copy.get("equation_reference")
            )
        )
        linked_indices = _link_equation_reference(
            ref_copy,
            statement=statement,
            context=context,
            stats=stats,
            bbox_near_window=bbox_near_window,
            bbox_global_fallback=bbox_global_fallback,
            bbox_anchor_topk=bbox_anchor_topk,
            allow_statement_links=not prefer_statement_target,
        )

        combined = set(normalize_resolved_indices(ref_copy))
        if not prefer_statement_target:
            combined.update(linked_indices)
        _set_resolved_from_indices(
            ref_copy,
            sorted(combined),
            statement_index=statement["index"],
            statement_by_index=context.statement_by_index,
        )

        equation_link = ref_copy.get("equation_link")
        if (
            prefer_statement_target
            and not combined
            and isinstance(equation_link, dict)
            and equation_link.get("status") == "linked_bbox_only"
        ):
            _set_resolution_metadata(
                ref_copy,
                method="equation_fallback_rejected_statement_preferred",
                confidence="low",
                candidate_resolutions=ref_copy.get("candidate_resolutions"),
                sub_locator=ref_copy.get("sub_locator"),
            )
