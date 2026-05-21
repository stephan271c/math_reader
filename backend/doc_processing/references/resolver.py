from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from doc_processing.extraction.parts import flatten_statement_payloads
from doc_processing.latex_utils.references.expansion import expand_grouped_reference
from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    parse_absolute_reference,
    parse_sub_locator,
)
from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
)
from doc_processing.statement_verifier.normalize import normalize_statement_text

from .audit import audit_references_for_statement
from .classification import assign_analysis_status
from .equations import _link_equation_reference, load_bbox_index

logger = logging.getLogger(__name__)

RESOLVABLE_TYPE_CANONICAL = {
    "definition",
    "notation",
    "assumption",
    "algorithm",
    "example",
    "exercise",
    "problem",
    "remark",
    "observation",
    "lemma",
    "proposition",
    "theorem",
    "corollary",
    "conjecture",
    "claim",
}

PART_PATTERN = "*_part_*.json"
RESOLUTION_MARGIN_MIN = 15.0
RESOLUTION_HIGH_CONFIDENCE_SCORE = 135.0
RESOLUTION_HIGH_CONFIDENCE_MARGIN = 25.0
_AUDIT_STAT_FIELDS = (
    "programmatic_reference_total",
    "structured_comparable_reference_total",
    "exact_match_total",
    "same_type_wrong_locator_total",
    "same_locator_wrong_type_total",
    "ambiguous_total",
    "structured_only_total",
    "programmatic_only_total",
)


@dataclass(slots=True)
class CandidateResolutionDecision:
    chosen_index: int | None
    reason: str
    confidence: str
    candidate_resolutions: list[dict[str, Any]]


@dataclass(slots=True)
class ResolutionContext:
    statements: list[dict[str, Any]]
    registry: dict[tuple[str, str], list[int]]
    equation_statement_registry: dict[str, list[int]]
    bbox_index: dict[str, Any] | None
    statement_norms: dict[int, str]
    anchor_cache: dict[int, list[dict[str, Any]]] = field(default_factory=dict)


def discover_part_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob(PART_PATTERN) if path.is_file())


def load_flattened_statements(
    part_files: list[Path],
) -> tuple[list[dict[str, Any]], int, int, list[str]]:
    skipped = 0
    payloads: list[tuple[str, dict[str, Any]]] = []

    for part_file in part_files:
        try:
            payload = json.loads(part_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable JSON file %s: %s", part_file, exc)
            skipped += 1
            continue
        if not isinstance(payload, dict):
            logger.warning("Skipping %s: JSON payload is not an object", part_file)
            skipped += 1
            continue

        payloads.append((part_file.name, payload))

    flattened = flatten_statement_payloads(payloads)
    return (
        flattened.statements,
        flattened.processed,
        skipped + flattened.skipped,
        flattened.source_files,
    )


def build_statement_registry(
    statements: list[dict[str, Any]],
) -> dict[tuple[str, str], list[int]]:
    registry: dict[tuple[str, str], list[int]] = defaultdict(list)

    for statement in statements:
        statement_type = normalize_type(statement.get("type"))
        if statement_type not in RESOLVABLE_TYPE_CANONICAL:
            continue

        label_candidates = {
            normalize_label(statement.get("author_label")),
            normalize_label(statement.get("system_number")),
        }
        for label in label_candidates:
            if label:
                registry[(statement_type, label)].append(statement["index"])

    return registry


def build_equation_statement_registry(
    statements: list[dict[str, Any]],
) -> dict[str, list[int]]:
    eq_registry: dict[str, list[int]] = defaultdict(list)
    for statement in statements:
        statement_index = statement["index"]
        equations = statement.get("equations")
        if not isinstance(equations, list):
            continue
        for raw_eq in equations:
            normalized = normalize_label(raw_eq)
            if normalized:
                eq_registry[normalized].append(statement_index)
    return eq_registry


def choose_nearest_candidate(source_index: int, candidates: list[int]) -> int | None:
    if not candidates:
        return None
    return min(
        candidates, key=lambda candidate: (abs(candidate - source_index), candidate)
    )


def _statement_label_keys(statement: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for label_field in ("author_label", "system_number"):
        normalized = normalize_label(statement.get(label_field))
        if normalized:
            keys.add(normalized)
    return keys


def _typed_label_suffix_match(
    statement: dict[str, Any], parsed_type: str | None, parsed_label: str | None
) -> bool:
    if not parsed_type or not parsed_label:
        return False

    for raw_label in _statement_label_keys(statement):
        typed_suffix = parse_typed_label_suffix(raw_label)
        if typed_suffix == (parsed_type, parsed_label):
            return True
    return False


def _candidate_resolution_score(
    *,
    source_statement: dict[str, Any],
    candidate_statement: dict[str, Any],
    requested_label: str | None,
    parsed_label: str | None,
    parsed_type: str | None,
) -> dict[str, Any]:
    candidate_labels = _statement_label_keys(candidate_statement)
    same_part = source_statement.get("part_file") == candidate_statement.get(
        "part_file"
    )
    distance = abs(candidate_statement["index"] - source_statement["index"])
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
    if same_part:
        score += 16.0
    score -= min(distance, 80) * 8.0
    if self_link:
        score -= 160.0

    return {
        "index": candidate_statement["index"],
        "type": candidate_statement.get("type"),
        "part_file": candidate_statement.get("part_file"),
        "labels": sorted(candidate_labels),
        "distance": distance,
        "same_part": same_part,
        "self_link": self_link,
        "label_match_target": label_match_target,
        "label_match_raw": label_match_raw,
        "typed_suffix_match": typed_suffix_match,
        "score": round(score, 3),
    }


def _resolve_candidate_choice(
    *,
    source_statement: dict[str, Any],
    statements: list[dict[str, Any]],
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
                candidate_statement=statements[idx],
                requested_label=requested_label,
                parsed_label=parsed_label,
                parsed_type=parsed_type,
            )
            for idx in candidate_indices
        ),
        key=lambda item: (-item["score"], item["distance"], item["index"]),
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

    if runner_up is not None and margin is not None and margin < RESOLUTION_MARGIN_MIN:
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


def _normalize_resolved_indices(ref_copy: dict[str, Any]) -> list[int]:
    indices: list[int] = []
    resolved_index = ref_copy.get("resolved_index")
    if isinstance(resolved_index, int):
        indices.append(resolved_index)

    return sorted(set(indices))


def _set_resolved_from_indices(
    ref_copy: dict[str, Any],
    indices: list[int],
    *,
    statement_index: int,
    statements: list[dict[str, Any]],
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
    primary_type = statements[primary].get("type")
    ref_copy["resolved_type"] = primary_type if isinstance(primary_type, str) else None


def _resolve_primary_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    context: ResolutionContext,
) -> None:
    parsed_type = normalize_type(ref_copy.get("_parsed_type"))
    parsed_label_from_raw = normalize_reference_label(ref_copy.get("_parsed_label"))
    if not parsed_type or not parsed_label_from_raw:
        parsed_type, parsed_label_from_raw = parse_absolute_reference(
            ref_copy.get("raw"),
            normalize_type_fn=normalize_type,
            normalize_reference_label_fn=normalize_reference_label,
        )
    target_label = normalize_reference_label(ref_copy.get("target"))
    sub_locator = parse_sub_locator(ref_copy.get("raw"))

    selected_labels: list[str] = []
    method = "absolute_parse_failure"
    if target_label:
        selected_labels = [target_label]
        method = "absolute_target_registry"
    elif parsed_type == "assumption":
        from doc_processing.latex_utils.references.parsing import (
            parse_assumption_labels,
        )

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
                statements=context.statements,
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
        statements=context.statements,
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


def _resolve_single_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    context: ResolutionContext,
    stats: dict[str, Any],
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
        parsed_type = normalize_type(ref_copy.get("_parsed_type"))
        if not parsed_type:
            parsed_type, _ = parse_absolute_reference(
                ref_copy.get("raw"),
                normalize_type_fn=normalize_type,
                normalize_reference_label_fn=normalize_reference_label,
            )
        prefer_statement_target = bool(
            parsed_type
            or (
                normalize_reference_label(ref_copy.get("target"))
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

        combined = set(_normalize_resolved_indices(ref_copy))
        if not prefer_statement_target:
            combined.update(linked_indices)
        _set_resolved_from_indices(
            ref_copy,
            sorted(combined),
            statement_index=statement["index"],
            statements=context.statements,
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


def _resolve_semantic_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    context: ResolutionContext,
) -> None:
    _ = (statement, context)
    parsed_type = normalize_type(ref_copy.get("citation_statement_type"))
    parsed_label = normalize_reference_label(
        ref_copy.get("citation_statement_number") or ref_copy.get("citation_locator")
    )
    sub_locator = parse_sub_locator(ref_copy.get("raw"))

    if not parsed_type or not parsed_label:
        _set_resolution_metadata(
            ref_copy,
            method="semantic_locator_unavailable",
            confidence="low",
            sub_locator=sub_locator,
        )
        return

    _set_resolution_metadata(
        ref_copy,
        method="semantic_locator_deferred",
        confidence="high" if ref_copy.get("citation_items") else "medium",
        sub_locator=sub_locator,
    )


def _compact_used_by_reference(ref: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for field_name in (
        "raw",
        "kind",
        "resolved_type",
        "resolution_method",
        "resolution_confidence",
    ):
        value = ref.get(field_name)
        if value is not None:
            compact[field_name] = value
    return compact


def attach_used_by_links(statements: list[dict[str, Any]]) -> None:
    """Attach reverse statement-use links derived from resolved references."""
    for statement in statements:
        statement["used_by"] = []

    pending_by_target: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for fallback_index, source_statement in enumerate(statements):
        source_index = source_statement.get("index")
        if not isinstance(source_index, int):
            source_index = fallback_index

        references = source_statement.get("references")
        if not isinstance(references, list):
            continue

        for ref in references:
            if not isinstance(ref, dict):
                continue

            target_index = ref.get("resolved_index")
            if not isinstance(target_index, int):
                continue
            if target_index == source_index:
                continue
            if target_index < 0 or target_index >= len(statements):
                continue
            if ref.get("citation") is not None:
                continue

            target_links = pending_by_target[target_index]
            source_entry = target_links.get(source_index)
            if source_entry is None:
                source_entry = {
                    "statement_index": source_index,
                    "part_file": source_statement.get("part_file"),
                    "part_statement_index": source_statement.get(
                        "part_statement_index"
                    ),
                    "references": [],
                }
                target_links[source_index] = source_entry
            source_entry["references"].append(_compact_used_by_reference(ref))

    for target_index, source_entries in pending_by_target.items():
        statements[target_index]["used_by"] = sorted(
            source_entries.values(),
            key=lambda entry: entry["statement_index"],
        )


def _new_resolution_stats() -> dict[str, Any]:
    return {
        "references_total": 0,
        "absolute_references_total": 0,
        "absolute_references_resolved": 0,
        "absolute_references_unresolved": 0,
        "equation_references_total": 0,
        "equation_references_linked_statement": 0,
        "equation_references_linked_bbox_only": 0,
        "equation_references_unresolved": 0,
        "equation_labels_total": 0,
        "equation_labels_matched_near_bbox": 0,
        "equation_labels_matched_global_bbox": 0,
        "equation_labels_matched_statement_fallback": 0,
        "equation_labels_unmatched": 0,
        "analysis_success_total": 0,
        "analysis_citation_total": 0,
        "analysis_failure_total": 0,
        "resolution_method_counts": defaultdict(int),
        "unresolved_resolution_method_counts": defaultdict(int),
        "programmatic_reference_total": 0,
        "structured_comparable_reference_total": 0,
        "exact_match_total": 0,
        "same_type_wrong_locator_total": 0,
        "same_locator_wrong_type_total": 0,
        "ambiguous_total": 0,
        "structured_only_total": 0,
        "programmatic_only_total": 0,
    }


def _new_analysis_by_kind() -> dict[str, dict[str, int]]:
    return defaultdict(lambda: {"success": 0, "citation": 0, "failure": 0})


def _reference_kind_key(ref_copy: dict[str, Any]) -> str:
    kind = ref_copy.get("kind")
    if isinstance(kind, str):
        return kind.lower().strip()
    return "unknown"


def _iter_materialized_references(ref: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for variant in expand_reference_variants(ref):
        yield from expand_grouped_reference(variant)


def _classify_materialized_reference(
    materialized_ref: dict[str, Any],
) -> dict[str, Any]:
    ref_copy = dict(materialized_ref)
    enrich_reference_classification(ref_copy)
    return ref_copy


def _record_resolution_method(
    stats: dict[str, Any],
    ref_copy: dict[str, Any],
    *,
    unresolved: bool,
) -> None:
    method = ref_copy.get("resolution_method")
    if not isinstance(method, str) or not method:
        return

    stats["resolution_method_counts"][method] += 1
    if unresolved:
        stats["unresolved_resolution_method_counts"][method] += 1


def _record_resolution_analysis(
    stats: dict[str, Any],
    analysis_by_kind: dict[str, dict[str, int]],
    ref_copy: dict[str, Any],
    *,
    kind_key: str,
) -> None:
    status = assign_analysis_status(ref_copy)
    stats[f"analysis_{status}_total"] += 1
    if kind_key in {"absolute", "semantic", "relative"}:
        analysis_by_kind[kind_key][status] += 1


def _fold_reference_audit_stats(
    stats: dict[str, Any], reference_audit: dict[str, Any]
) -> None:
    for field_name in _AUDIT_STAT_FIELDS:
        stats[field_name] += int(reference_audit.get(field_name, 0))


def _unresolved_reference_record(
    statement: dict[str, Any], ref_copy: dict[str, Any]
) -> dict[str, Any]:
    return {
        "part_file": statement.get("part_file"),
        "part_statement_index": statement.get("part_statement_index"),
        "index": statement.get("index"),
        "raw": ref_copy.get("raw"),
        "target": ref_copy.get("target"),
        "resolution_method": ref_copy.get("resolution_method"),
        "resolution_confidence": ref_copy.get("resolution_confidence"),
        "candidate_resolutions": ref_copy.get("candidate_resolutions"),
    }


def _resolve_non_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    context: ResolutionContext,
    kind_key: str,
) -> None:
    if kind_key == "semantic":
        _resolve_semantic_reference(
            ref_copy,
            statement=statement,
            context=context,
        )
        return

    ref_copy.setdefault("resolution_method", "non_absolute_unresolved")
    ref_copy.setdefault("resolution_confidence", "low")


def _resolve_absolute_reference_and_record(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    context: ResolutionContext,
    stats: dict[str, Any],
    unresolved: list[dict[str, Any]],
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> None:
    stats["absolute_references_total"] += 1
    if ref_copy.get("grouped_atomic"):
        ref_copy["resolution_method"] = "grouped_atomic_member"

    _resolve_single_absolute_reference(
        ref_copy,
        statement=statement,
        context=context,
        stats=stats,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )

    final_indices = _normalize_resolved_indices(ref_copy)
    _record_resolution_method(stats, ref_copy, unresolved=not final_indices)
    if final_indices:
        stats["absolute_references_resolved"] += 1
        return

    stats["absolute_references_unresolved"] += 1
    unresolved.append(_unresolved_reference_record(statement, ref_copy))


def _resolve_statement_references(
    statement: dict[str, Any],
    *,
    context: ResolutionContext,
    stats: dict[str, Any],
    analysis_by_kind: dict[str, dict[str, int]],
    unresolved: list[dict[str, Any]],
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> list[Any]:
    updated_references: list[Any] = []
    references = statement.get("references")
    if not isinstance(references, list):
        return updated_references

    for ref in references:
        if not isinstance(ref, dict):
            stats["references_total"] += 1
            updated_references.append(ref)
            continue

        for materialized_ref in _iter_materialized_references(ref):
            stats["references_total"] += 1
            ref_copy = _classify_materialized_reference(materialized_ref)
            kind_key = _reference_kind_key(ref_copy)

            if kind_key != "absolute":
                _resolve_non_absolute_reference(
                    ref_copy,
                    statement=statement,
                    context=context,
                    kind_key=kind_key,
                )
                _record_resolution_method(
                    stats,
                    ref_copy,
                    unresolved=not _normalize_resolved_indices(ref_copy),
                )
                _record_resolution_analysis(
                    stats,
                    analysis_by_kind,
                    ref_copy,
                    kind_key=kind_key,
                )
                updated_references.append(ref_copy)
                continue

            _resolve_absolute_reference_and_record(
                ref_copy,
                statement=statement,
                context=context,
                stats=stats,
                unresolved=unresolved,
                link_equation_bboxes=link_equation_bboxes,
                bbox_near_window=bbox_near_window,
                bbox_global_fallback=bbox_global_fallback,
                bbox_anchor_topk=bbox_anchor_topk,
            )
            _record_resolution_analysis(
                stats,
                analysis_by_kind,
                ref_copy,
                kind_key="absolute",
            )
            updated_references.append(ref_copy)

    return updated_references


def _attach_statement_reference_audit(
    statement: dict[str, Any],
    updated_references: list[Any],
    *,
    stats: dict[str, Any],
) -> None:
    statement["references"] = updated_references
    programmatic_refs, reference_audit = audit_references_for_statement(
        statement, updated_references
    )
    statement["programmatic_references"] = programmatic_refs
    statement["reference_audit"] = reference_audit
    _fold_reference_audit_stats(stats, reference_audit)


def _finalize_analysis_by_kind(
    stats: dict[str, Any], analysis_by_kind: dict[str, dict[str, int]]
) -> None:
    for kind in ("absolute", "semantic", "relative"):
        analysis_by_kind.setdefault(kind, {"success": 0, "citation": 0, "failure": 0})
    stats["analysis_by_kind"] = analysis_by_kind


def resolve_references(
    statements: list[dict[str, Any]],
    registry: dict[tuple[str, str], list[int]],
    equation_statement_registry: dict[str, list[int]],
    *,
    bbox_index: dict[str, Any] | None,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stats = _new_resolution_stats()
    analysis_by_kind = _new_analysis_by_kind()
    unresolved: list[dict[str, Any]] = []

    context = ResolutionContext(
        statements=statements,
        registry=registry,
        equation_statement_registry=equation_statement_registry,
        bbox_index=bbox_index,
        statement_norms={
            statement["index"]: normalize_statement_text(statement.get("statement", ""))
            for statement in statements
        },
    )

    for statement in statements:
        references = statement.get("references")
        if not isinstance(references, list):
            continue

        updated_references = _resolve_statement_references(
            statement,
            context=context,
            stats=stats,
            analysis_by_kind=analysis_by_kind,
            unresolved=unresolved,
            link_equation_bboxes=link_equation_bboxes,
            bbox_near_window=bbox_near_window,
            bbox_global_fallback=bbox_global_fallback,
            bbox_anchor_topk=bbox_anchor_topk,
        )
        _attach_statement_reference_audit(
            statement,
            updated_references,
            stats=stats,
        )

    _finalize_analysis_by_kind(stats, analysis_by_kind)
    attach_used_by_links(statements)
    return stats, unresolved


def resolve_directory(
    input_dir: Path,
    print_unresolved: bool = False,
    *,
    link_equation_bboxes: bool = True,
    bbox_near_window: int = 40,
    bbox_global_fallback: bool = True,
    bbox_anchor_topk: int = 3,
) -> dict[str, Any]:
    part_files = discover_part_files(input_dir)
    if not part_files:
        raise FileNotFoundError(
            f"No part files matching {PART_PATTERN!r} found in {input_dir}"
        )

    statements, parts_processed, parts_skipped, source_files = (
        load_flattened_statements(part_files)
    )
    registry = build_statement_registry(statements)
    equation_statement_registry = build_equation_statement_registry(statements)
    bbox_index = load_bbox_index(source_files) if link_equation_bboxes else None

    stats, unresolved = resolve_references(
        statements,
        registry,
        equation_statement_registry,
        bbox_index=bbox_index,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )

    absolute_total = stats["absolute_references_total"]
    references_total = stats["references_total"]
    resolution_rate = (
        round(stats["absolute_references_resolved"] / absolute_total, 6)
        if absolute_total
        else 0.0
    )
    analysis_success_rate = (
        round(stats["analysis_success_total"] / references_total, 6)
        if references_total
        else 0.0
    )
    analysis_citation_rate = (
        round(stats["analysis_citation_total"] / references_total, 6)
        if references_total
        else 0.0
    )
    analysis_failure_rate = (
        round(stats["analysis_failure_total"] / references_total, 6)
        if references_total
        else 0.0
    )
    analysis_by_kind_summary: dict[str, dict[str, float | int]] = {}
    raw_analysis_by_kind = stats.get("analysis_by_kind", {})
    for kind in ("absolute", "semantic", "relative"):
        kind_counts = raw_analysis_by_kind.get(
            kind, {"success": 0, "citation": 0, "failure": 0}
        )
        kind_total = (
            kind_counts["success"] + kind_counts["citation"] + kind_counts["failure"]
        )
        analysis_by_kind_summary[kind] = {
            "total": kind_total,
            "success": kind_counts["success"],
            "citation": kind_counts["citation"],
            "failure": kind_counts["failure"],
            "success_rate": round(kind_counts["success"] / kind_total, 6)
            if kind_total
            else 0.0,
            "citation_rate": round(kind_counts["citation"] / kind_total, 6)
            if kind_total
            else 0.0,
            "failure_rate": round(kind_counts["failure"] / kind_total, 6)
            if kind_total
            else 0.0,
        }

    summary = {
        "input_dir": str(input_dir),
        "parts_processed": parts_processed,
        "parts_skipped": parts_skipped,
        "statements_total": len(statements),
        "references_total": references_total,
        "absolute_references_total": stats["absolute_references_total"],
        "absolute_references_resolved": stats["absolute_references_resolved"],
        "absolute_references_unresolved": stats["absolute_references_unresolved"],
        "resolution_rate": resolution_rate,
        "analysis_success_total": stats["analysis_success_total"],
        "analysis_citation_total": stats["analysis_citation_total"],
        "analysis_failure_total": stats["analysis_failure_total"],
        "analysis_success_rate": analysis_success_rate,
        "analysis_citation_rate": analysis_citation_rate,
        "analysis_failure_rate": analysis_failure_rate,
        "analysis_by_kind": analysis_by_kind_summary,
        "equation_references_total": stats["equation_references_total"],
        "equation_references_linked_statement": stats[
            "equation_references_linked_statement"
        ],
        "equation_references_linked_bbox_only": stats[
            "equation_references_linked_bbox_only"
        ],
        "equation_references_unresolved": stats["equation_references_unresolved"],
        "equation_labels_total": stats["equation_labels_total"],
        "equation_labels_matched_near_bbox": stats["equation_labels_matched_near_bbox"],
        "equation_labels_matched_global_bbox": stats[
            "equation_labels_matched_global_bbox"
        ],
        "equation_labels_matched_statement_fallback": stats[
            "equation_labels_matched_statement_fallback"
        ],
        "equation_labels_unmatched": stats["equation_labels_unmatched"],
        "programmatic_reference_total": stats["programmatic_reference_total"],
        "structured_comparable_reference_total": stats[
            "structured_comparable_reference_total"
        ],
        "exact_match_total": stats["exact_match_total"],
        "same_type_wrong_locator_total": stats["same_type_wrong_locator_total"],
        "same_locator_wrong_type_total": stats["same_locator_wrong_type_total"],
        "ambiguous_total": stats["ambiguous_total"],
        "structured_only_total": stats["structured_only_total"],
        "programmatic_only_total": stats["programmatic_only_total"],
        "resolution_method_counts": dict(
            sorted(stats["resolution_method_counts"].items())
        ),
        "unresolved_resolution_method_counts": dict(
            sorted(stats["unresolved_resolution_method_counts"].items())
        ),
        "bbox_index_loaded": bool(bbox_index),
    }

    if print_unresolved and unresolved:
        print("Unresolved absolute references:")
        for item in unresolved:
            print(
                f"  part={item['part_file']} stmt_local={item['part_statement_index']} "
                f"idx={item['index']} raw={item['raw']!r} target={item['target']!r}"
            )

    return {"statements": statements, "summary": summary}
