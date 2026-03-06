from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

from latex_utils.citation_parsing import extract_citation_items, extract_locator_from_citation_group, parse_citation_groups
from latex_utils.normalization import normalize_reference_label_canonical

from .types import (
    GoldStatement,
    MatchResult,
    ReferenceAnalysisReport,
    ReferenceSignature,
    ReferenceSignatureCount,
    ReferenceStatementDiff,
    ReferenceSummary,
)

_REF_COMMAND_RE = re.compile(r"\\(?:eqref|ref|autoref|cref|Cref)\s*\{([^}]*)\}")

_METRIC_KEYS = (
    "gold_total",
    "found_total",
    "missing_total",
    "extra_total",
    "gold_target_total",
    "correct_target_links",
    "missing_target_links",
    "extra_pred_target_links",
    "gold_non_target_total",
    "found_non_target",
    "missing_non_target",
    "extra_pred_non_target",
)


def _empty_metrics() -> dict[str, int]:
    return {key: 0 for key in _METRIC_KEYS}


def _normalize_kind(value: Any) -> str:
    if not isinstance(value, str):
        return "unknown"
    compact = value.strip().lower()
    return compact or "unknown"


def _normalize_reference_raw(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = _REF_COMMAND_RE.sub(r" \1 ", text)
    text = text.replace("\\", " ")
    text = text.lower()
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "__empty__"


def _is_target_signature(signature: ReferenceSignature) -> bool:
    return signature.category in ("target_statement", "target_equation")


def _extract_statement_indices(ref: dict[str, Any]) -> list[int]:
    indices: list[int] = []
    seen: set[int] = set()

    resolved_index = ref.get("resolved_index")
    if isinstance(resolved_index, int):
        seen.add(resolved_index)
        indices.append(resolved_index)

    resolved_indices = ref.get("resolved_indices")
    if isinstance(resolved_indices, list):
        for item in resolved_indices:
            if isinstance(item, int) and item not in seen:
                seen.add(item)
                indices.append(item)

    equation_link = ref.get("equation_link")
    if isinstance(equation_link, dict):
        linked_indices = equation_link.get("linked_statement_indices")
        if isinstance(linked_indices, list):
            for item in linked_indices:
                if isinstance(item, int) and item not in seen:
                    seen.add(item)
                    indices.append(item)

    return indices


def _extract_equation_labels(ref: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()

    for key in ("equation_labels",):
        value = ref.get(key)
        if isinstance(value, list):
            for item in value:
                normalized = normalize_reference_label_canonical(item)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    labels.append(normalized)

    equation_link = ref.get("equation_link")
    if isinstance(equation_link, dict):
        linked_labels = equation_link.get("equation_labels")
        if isinstance(linked_labels, list):
            for item in linked_labels:
                normalized = normalize_reference_label_canonical(item)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    labels.append(normalized)

    return labels


def _citation_signature_key(ref: dict[str, Any]) -> str | None:
    items = ref.get("citation_items")
    if isinstance(items, list):
        citation_items = [str(item).strip() for item in items if str(item).strip()]
    else:
        citation_items = extract_citation_items(ref.get("raw"), ref.get("citation"))

    normalized_items = sorted({_normalize_reference_raw(item) for item in citation_items if item})
    if not normalized_items:
        return None

    locator = normalize_reference_label_canonical(ref.get("citation_locator") or ref.get("citation_statement_number"))
    if not locator:
        groups = parse_citation_groups(ref.get("raw"))
        if groups:
            locator = extract_locator_from_citation_group(groups[0])

    key = "|".join(normalized_items)
    if locator:
        key = f"{key}#loc:{locator}"
    return key


def _build_gold_signatures(statement: GoldStatement) -> list[ReferenceSignature]:
    signatures: list[ReferenceSignature] = []
    for ref in statement.references:
        kind = _normalize_kind(ref.get("kind"))
        target_collection = str(ref.get("target_collection") or "").strip().lower()

        if target_collection == "statements" and isinstance(ref.get("target_index"), int):
            signatures.append(
                ReferenceSignature(
                    category="target_statement",
                    key=str(ref["target_index"]),
                    kind=kind,
                )
            )
            continue

        if target_collection == "equations":
            label = normalize_reference_label_canonical(ref.get("target"))
            if label:
                signatures.append(
                    ReferenceSignature(
                        category="target_equation",
                        key=label,
                        kind=kind,
                    )
                )
                continue

        citation_key = _citation_signature_key(ref)
        if kind == "semantic" and citation_key:
            signatures.append(
                ReferenceSignature(
                    category="raw_presence",
                    key=f"citation:{citation_key}",
                    kind=kind,
                )
            )
            continue

        signatures.append(
            ReferenceSignature(
                category="raw_presence",
                key=_normalize_reference_raw(ref.get("raw")),
                kind=kind,
            )
        )

    return signatures


def _build_predicted_signatures(
    resolved_statement: dict[str, Any] | None,
    resolved_index_to_candidate_global: dict[int, int],
    llm_candidate_to_gold_target: dict[int, int],
) -> list[ReferenceSignature]:
    if resolved_statement is None:
        return []

    refs = resolved_statement.get("references")
    if not isinstance(refs, list):
        return []

    signatures: list[ReferenceSignature] = []
    for ref in refs:
        if not isinstance(ref, dict):
            continue

        kind = _normalize_kind(ref.get("kind"))
        has_target_statement = False

        for resolved_index in _extract_statement_indices(ref):
            candidate_global = resolved_index_to_candidate_global.get(resolved_index)
            if candidate_global is None:
                continue
            gold_target = llm_candidate_to_gold_target.get(candidate_global)
            if gold_target is None:
                continue
            signatures.append(
                ReferenceSignature(
                    category="target_statement",
                    key=str(gold_target),
                    kind=kind,
                )
            )
            has_target_statement = True

        if has_target_statement:
            continue

        equation_labels = _extract_equation_labels(ref)
        if equation_labels:
            for label in equation_labels:
                signatures.append(
                    ReferenceSignature(
                        category="target_equation",
                        key=label,
                        kind=kind,
                    )
                )
            continue

        citation_key = _citation_signature_key(ref)
        if kind == "semantic" and citation_key:
            signatures.append(
                ReferenceSignature(
                    category="raw_presence",
                    key=f"citation:{citation_key}",
                    kind=kind,
                )
            )
            continue

        signatures.append(
            ReferenceSignature(
                category="raw_presence",
                key=_normalize_reference_raw(ref.get("raw")),
                kind=kind,
            )
        )

    return signatures


def _counter_from_signatures(signatures: list[ReferenceSignature]) -> tuple[Counter[str], dict[str, ReferenceSignature]]:
    counter: Counter[str] = Counter()
    signature_by_id: dict[str, ReferenceSignature] = {}
    for signature in signatures:
        sig_id = signature.signature_id()
        counter[sig_id] += 1
        signature_by_id.setdefault(sig_id, signature)
    return counter, signature_by_id


def _signature_counts(
    counter: Counter[str],
    signature_by_id: dict[str, ReferenceSignature],
) -> list[ReferenceSignatureCount]:
    return [
        ReferenceSignatureCount(signature=signature_by_id[sig_id], count=count)
        for sig_id, count in sorted(counter.items())
    ]


def _update_kind_metrics(
    kind_metrics: dict[str, dict[str, int]],
    counter: Counter[str],
    signature_by_id: dict[str, ReferenceSignature],
    field_name: str,
) -> None:
    for sig_id, value in counter.items():
        signature = signature_by_id.get(sig_id)
        if signature is None:
            continue
        kind = signature.kind or "unknown"
        kind_metrics.setdefault(kind, _empty_metrics())
        kind_metrics[kind][field_name] += value
        if _is_target_signature(signature):
            if field_name == "gold_total":
                kind_metrics[kind]["gold_target_total"] += value
            elif field_name == "found_total":
                kind_metrics[kind]["correct_target_links"] += value
            elif field_name == "missing_total":
                kind_metrics[kind]["missing_target_links"] += value
            elif field_name == "extra_total":
                kind_metrics[kind]["extra_pred_target_links"] += value
        else:
            if field_name == "gold_total":
                kind_metrics[kind]["gold_non_target_total"] += value
            elif field_name == "found_total":
                kind_metrics[kind]["found_non_target"] += value
            elif field_name == "missing_total":
                kind_metrics[kind]["missing_non_target"] += value
            elif field_name == "extra_total":
                kind_metrics[kind]["extra_pred_non_target"] += value


def _sum_target_count(counter: Counter[str], signature_by_id: dict[str, ReferenceSignature]) -> int:
    return sum(value for sig_id, value in counter.items() if _is_target_signature(signature_by_id[sig_id]))


def _build_statement_diff(
    *,
    gold_signatures: list[ReferenceSignature],
    predicted_signatures: list[ReferenceSignature],
    reason: str | None,
    include_diagnostics: bool,
) -> ReferenceStatementDiff:
    gold_counter, gold_signature_by_id = _counter_from_signatures(gold_signatures)
    predicted_counter, predicted_signature_by_id = _counter_from_signatures(predicted_signatures)

    signature_by_id = {**gold_signature_by_id, **predicted_signature_by_id}

    found_counter = gold_counter & predicted_counter
    missing_counter = gold_counter - predicted_counter
    extra_counter = predicted_counter - gold_counter

    by_kind: dict[str, dict[str, int]] = {}
    _update_kind_metrics(by_kind, gold_counter, signature_by_id, "gold_total")
    _update_kind_metrics(by_kind, found_counter, signature_by_id, "found_total")
    _update_kind_metrics(by_kind, missing_counter, signature_by_id, "missing_total")
    _update_kind_metrics(by_kind, extra_counter, signature_by_id, "extra_total")

    diff = ReferenceStatementDiff(
        status="ok",
        reason=reason,
        gold_total=sum(gold_counter.values()),
        found_total=sum(found_counter.values()),
        missing_total=sum(missing_counter.values()),
        extra_total=sum(extra_counter.values()),
        gold_target_total=_sum_target_count(gold_counter, signature_by_id),
        correct_target_links=_sum_target_count(found_counter, signature_by_id),
        missing_target_links=_sum_target_count(missing_counter, signature_by_id),
        extra_pred_target_links=_sum_target_count(extra_counter, signature_by_id),
        gold_non_target_total=sum(gold_counter.values()) - _sum_target_count(gold_counter, signature_by_id),
        found_non_target=sum(found_counter.values()) - _sum_target_count(found_counter, signature_by_id),
        missing_non_target=sum(missing_counter.values()) - _sum_target_count(missing_counter, signature_by_id),
        extra_pred_non_target=sum(extra_counter.values()) - _sum_target_count(extra_counter, signature_by_id),
        by_kind=by_kind,
        missing_signatures=_signature_counts(missing_counter, signature_by_id) if include_diagnostics else None,
        extra_signatures=_signature_counts(extra_counter, signature_by_id) if include_diagnostics else None,
    )
    return diff


def analyze_references(
    gold_statements: list[GoldStatement],
    matches: list[MatchResult],
    resolved_data: dict[str, Any] | None,
    unavailable_reason: str | None,
    include_diagnostics: bool,
) -> tuple[ReferenceAnalysisReport, dict[int, ReferenceStatementDiff]]:
    if resolved_data is None:
        report = ReferenceAnalysisReport(
            enabled=True,
            status="unavailable",
            reason=unavailable_reason or "reference_analysis_unavailable",
            summary=None,
            by_kind={},
            by_result_bucket={},
        )
        return report, {}

    candidate_global_to_statement = resolved_data["candidate_global_to_statement"]
    resolved_index_to_candidate_global = resolved_data["resolved_index_to_candidate_global"]

    gold_to_llm_candidate: dict[int, int] = {}
    llm_candidate_to_gold_target: dict[int, int] = {}
    for match in matches:
        candidate = match.best_same_type_candidate
        if match.result not in ("matched", "covered") or candidate is None:
            continue
        gold_to_llm_candidate[match.gold_index] = candidate.global_index
        llm_candidate_to_gold_target[candidate.global_index] = match.gold_index - 1

    per_statement: dict[int, ReferenceStatementDiff] = {}
    by_kind_total: dict[str, dict[str, int]] = defaultdict(_empty_metrics)
    by_result_bucket: dict[str, dict[str, int]] = defaultdict(_empty_metrics)
    summary = ReferenceSummary(statements_total=len(matches))

    for match in matches:
        if match.gold_index - 1 < 0 or match.gold_index - 1 >= len(gold_statements):
            continue
        gold_statement = gold_statements[match.gold_index - 1]
        gold_signatures = _build_gold_signatures(gold_statement)
        if gold_signatures:
            summary.statements_with_gold_refs += 1

        reason: str | None = None
        predicted_signatures: list[ReferenceSignature] = []

        if match.result not in ("matched", "covered"):
            reason = "source_statement_unmatched"
        else:
            matched_candidate_global = gold_to_llm_candidate.get(match.gold_index)
            resolved_statement = (
                candidate_global_to_statement.get(matched_candidate_global)
                if matched_candidate_global is not None
                else None
            )
            if resolved_statement is None:
                reason = "resolved_statement_missing"
            else:
                predicted_signatures = _build_predicted_signatures(
                    resolved_statement,
                    resolved_index_to_candidate_global,
                    llm_candidate_to_gold_target,
                )

        diff = _build_statement_diff(
            gold_signatures=gold_signatures,
            predicted_signatures=predicted_signatures,
            reason=reason,
            include_diagnostics=include_diagnostics,
        )
        per_statement[match.gold_index] = diff

        summary.gold_total += diff.gold_total
        summary.found_total += diff.found_total
        summary.missing_total += diff.missing_total
        summary.extra_total += diff.extra_total
        summary.gold_target_total += diff.gold_target_total
        summary.correct_target_links += diff.correct_target_links
        summary.missing_target_links += diff.missing_target_links
        summary.extra_pred_target_links += diff.extra_pred_target_links
        summary.gold_non_target_total += diff.gold_non_target_total
        summary.found_non_target += diff.found_non_target
        summary.missing_non_target += diff.missing_non_target
        summary.extra_pred_non_target += diff.extra_pred_non_target

        bucket_metrics = by_result_bucket[match.result]
        for key in _METRIC_KEYS:
            bucket_metrics[key] += getattr(diff, key)

        for kind, metrics in diff.by_kind.items():
            aggregate = by_kind_total[kind]
            for key in _METRIC_KEYS:
                aggregate[key] += metrics.get(key, 0)

    report = ReferenceAnalysisReport(
        enabled=True,
        status="ok",
        reason=None,
        summary=summary,
        by_kind={kind: dict(metrics) for kind, metrics in sorted(by_kind_total.items())},
        by_result_bucket={bucket: dict(metrics) for bucket, metrics in sorted(by_result_bucket.items())},
    )
    return report, per_statement
