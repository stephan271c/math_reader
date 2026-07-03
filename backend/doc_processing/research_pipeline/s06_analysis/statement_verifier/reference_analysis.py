"""Compare gold reference expectations against resolved LLM references.

Reference analysis attaches to statement matches by verifier candidate identity.
Unmatched source statements still contribute missing gold reference evidence so
statement-level failures remain visible in aggregate reference metrics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.references.identity import (
    AbsoluteReferenceIdentity,
    ReferenceIdentity,
)
from doc_processing.references.signatures import (
    equation_command_labels as _equation_command_labels,
    equation_display_labels as _equation_display_labels,
)

from .types import (
    GoldPaper,
    MatchResult,
    ReferenceAnalysisReport,
    ReferenceSignature,
    ReferenceSignatureCount,
    ReferenceStatementDiff,
    ReferenceSummary,
    ResolvedReferenceData,
)

_METRIC_KEYS = (
    "gold_total",
    "found_total",
    "missing_total",
    "extra_total",
    "gold_link_total",
    "correct_link_total",
    "missing_link_total",
    "extra_pred_link_total",
    "gold_mention_unavailable_total",
    "gold_link_unavailable_total",
)


@dataclass(frozen=True, slots=True)
class GoldReferencePayload:
    """Gold reference evidence split into mention signatures and link targets."""

    mention_signatures: list[ReferenceSignature]
    link_entries: list[tuple[str, str]]
    mention_unavailable: int
    link_unavailable: int


def _empty_metrics() -> dict[str, int]:
    return {key: 0 for key in _METRIC_KEYS}


def _normalize_kind(value: Any) -> str:
    if not isinstance(value, str):
        return "unknown"
    compact = value.strip().lower()
    return compact or "unknown"


def _equation_object(
    gold_paper: GoldPaper, ref: dict[str, Any]
) -> dict[str, Any] | None:
    target_collection = str(ref.get("target_collection") or "").strip().lower()
    if target_collection != "ref_objects":
        return None

    target_index = ref.get("target_index")
    if (
        not isinstance(target_index, int)
        or target_index < 0
        or target_index >= len(gold_paper.ref_objects)
    ):
        return None

    ref_object = gold_paper.ref_objects[target_index]
    object_type = str(ref_object.get("object_type") or "").strip().lower()
    return ref_object if object_type == "equation" else None


def _is_gold_equation_ref(gold_paper: GoldPaper, ref: dict[str, Any]) -> bool:
    if _equation_object(gold_paper, ref) is not None:
        return True
    if _equation_display_labels(ref):
        return True
    return bool(_equation_command_labels(ref.get("raw")))


def _is_predicted_equation_ref(ref: dict[str, Any]) -> bool:
    if _equation_display_labels(ref):
        return True
    equation_link = ref.get("equation_link")
    if isinstance(equation_link, dict):
        return True
    return bool(_equation_command_labels(ref.get("raw")))


def _link_signature_id(category: str, key: str) -> str:
    return f"{category}|{key}"


def _gold_reference_payload(
    gold_paper: GoldPaper,
    ref: dict[str, Any],
) -> GoldReferencePayload:
    """Translate one gold reference annotation into comparable signatures."""
    kind = _normalize_kind(ref.get("kind"))
    target_collection = str(ref.get("target_collection") or "").strip().lower()

    if _is_gold_equation_ref(gold_paper, ref):
        equation_object = _equation_object(gold_paper, ref)
        mention_signatures: list[ReferenceSignature] = []
        link_entries: list[tuple[str, str]] = []

        if equation_object is not None:
            display_number = normalize_reference_label_canonical(
                equation_object.get("display_number")
            )
            latex_label = normalize_reference_label_canonical(
                equation_object.get("latex_label")
            )
            if display_number:
                mention_signatures = [
                    ReferenceSignature.target_equation_display(
                        display_number, kind=kind
                    )
                ]
                link_entries = [
                    (_link_signature_id("equation", f"display:{display_number}"), kind)
                ]
                return GoldReferencePayload(mention_signatures, link_entries, 0, 0)
            if latex_label:
                mention_signatures = [
                    ReferenceSignature.target_equation_label(latex_label, kind=kind)
                ]
                return GoldReferencePayload(
                    mention_signatures,
                    [],
                    0,
                    len(mention_signatures),
                )

        display_labels = _equation_display_labels(ref)
        if display_labels:
            mention_signatures = [
                ReferenceSignature.target_equation_display(label, kind=kind)
                for label in display_labels
            ]
            return GoldReferencePayload(
                mention_signatures,
                [],
                0,
                len(mention_signatures),
            )

        command_labels = _equation_command_labels(ref.get("raw"))
        if command_labels:
            mention_signatures = [
                ReferenceSignature.target_equation_label(label, kind=kind)
                for label in command_labels
            ]
            return GoldReferencePayload(
                mention_signatures,
                [],
                0,
                len(mention_signatures),
            )

        return GoldReferencePayload([], [], 1, 1)

    if target_collection == "statements" and isinstance(ref.get("target_index"), int):
        statement_sig = None
        target_index = ref.get("target_index")
        if isinstance(target_index, int) and 0 <= target_index < len(
            gold_paper.statements
        ):
            locator = normalize_reference_label_canonical(ref.get("target"))
            target_type = gold_paper.statements[target_index].statement_type
            if locator and target_type:
                statement_sig = ReferenceSignature.target_statement(
                    ReferenceIdentity.statement(
                        statement_type=target_type,
                        locator=locator,
                    ),
                    kind=kind,
                )
        mention_signatures = [statement_sig] if statement_sig is not None else []
        link_entries = [(_link_signature_id("statement", str(target_index)), kind)]
        return GoldReferencePayload(
            mention_signatures,
            link_entries,
            0 if mention_signatures else 1,
            0,
        )

    mention_signature = ReferenceSignature.raw_presence_from_payload(ref, kind=kind)
    return GoldReferencePayload([mention_signature], [], 0, 1)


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

    return indices


def _predicted_reference_payload(
    ref: dict[str, Any],
    resolved_index_to_candidate_global: dict[int, int],
    llm_candidate_to_gold_target: dict[int, int],
) -> tuple[list[ReferenceSignature], list[tuple[str, str]]]:
    """Translate one resolved predicted reference into comparable signatures."""
    kind = _normalize_kind(ref.get("kind"))

    if _is_predicted_equation_ref(ref):
        display_labels = _equation_display_labels(ref)
        if display_labels:
            mention_signatures = [
                ReferenceSignature.target_equation_display(label, kind=kind)
                for label in display_labels
            ]
        else:
            command_labels = _equation_command_labels(ref.get("raw"))
            mention_signatures = [
                ReferenceSignature.target_equation_label(label, kind=kind)
                for label in command_labels
            ]

        equation_link = ref.get("equation_link")
        has_link = (
            isinstance(equation_link, dict)
            and equation_link.get("status") != "unresolved"
        )
        link_entries = (
            [
                (_link_signature_id("equation", signature.key), kind)
                for signature in mention_signatures
            ]
            if has_link
            else []
        )
        return mention_signatures, link_entries

    statement_signature = ReferenceSignature.target_statement(
        AbsoluteReferenceIdentity.from_reference_payload(ref),
        kind=kind,
    )
    if statement_signature is not None:
        link_entries: list[tuple[str, str]] = []
        for resolved_index in _extract_statement_indices(ref):
            candidate_global = resolved_index_to_candidate_global.get(resolved_index)
            if candidate_global is None:
                continue
            gold_target = llm_candidate_to_gold_target.get(candidate_global)
            if gold_target is None:
                continue
            link_entries.append(
                (_link_signature_id("statement", str(gold_target)), kind)
            )
        return [statement_signature], link_entries

    return [ReferenceSignature.raw_presence_from_payload(ref, kind=kind)], []


def _counter_from_signatures(
    signatures: list[ReferenceSignature],
) -> tuple[Counter[str], dict[str, ReferenceSignature]]:
    counter: Counter[str] = Counter()
    signature_by_id: dict[str, ReferenceSignature] = {}
    for signature in signatures:
        sig_id = signature.signature_id()
        counter[sig_id] += 1
        signature_by_id.setdefault(sig_id, signature)
    return counter, signature_by_id


def _counter_from_link_entries(
    entries: list[tuple[str, str]],
) -> tuple[Counter[str], dict[str, str]]:
    counter: Counter[str] = Counter()
    kind_by_id: dict[str, str] = {}
    for sig_id, kind in entries:
        counter[sig_id] += 1
        kind_by_id.setdefault(sig_id, kind)
    return counter, kind_by_id


def _signature_counts(
    counter: Counter[str],
    signature_by_id: dict[str, ReferenceSignature],
) -> list[ReferenceSignatureCount]:
    return [
        ReferenceSignatureCount(signature=signature_by_id[sig_id], count=count)
        for sig_id, count in sorted(counter.items())
    ]


def _build_statement_diff(
    *,
    gold_mention_signatures: list[ReferenceSignature],
    predicted_mention_signatures: list[ReferenceSignature],
    gold_link_entries: list[tuple[str, str]],
    predicted_link_entries: list[tuple[str, str]],
    gold_mention_unavailable: Counter[str],
    gold_link_unavailable: Counter[str],
    reason: str | None,
    include_diagnostics: bool,
) -> ReferenceStatementDiff:
    gold_counter, gold_signature_by_id = _counter_from_signatures(
        gold_mention_signatures
    )
    predicted_counter, predicted_signature_by_id = _counter_from_signatures(
        predicted_mention_signatures
    )
    signature_by_id = {**gold_signature_by_id, **predicted_signature_by_id}

    found_counter = gold_counter & predicted_counter
    missing_counter = gold_counter - predicted_counter
    extra_counter = predicted_counter - gold_counter

    gold_link_counter, gold_link_kind_by_id = _counter_from_link_entries(
        gold_link_entries
    )
    predicted_link_counter, predicted_link_kind_by_id = _counter_from_link_entries(
        predicted_link_entries
    )
    link_kind_by_id = {**gold_link_kind_by_id, **predicted_link_kind_by_id}

    correct_link_counter = gold_link_counter & predicted_link_counter
    missing_link_counter = gold_link_counter - predicted_link_counter
    extra_link_counter = predicted_link_counter - gold_link_counter

    by_kind: dict[str, dict[str, int]] = {}

    def add_kind_metric(kind: str, field_name: str, value: int) -> None:
        by_kind.setdefault(kind or "unknown", _empty_metrics())
        by_kind[kind or "unknown"][field_name] += value

    mention_metric_sources = (
        (gold_counter, "gold_total"),
        (found_counter, "found_total"),
        (missing_counter, "missing_total"),
        (extra_counter, "extra_total"),
    )
    for counter, field_name in mention_metric_sources:
        for sig_id, value in counter.items():
            signature = signature_by_id.get(sig_id)
            if signature is None:
                continue
            add_kind_metric(signature.kind or "unknown", field_name, value)

    link_metric_sources = (
        (gold_link_counter, "gold_link_total"),
        (correct_link_counter, "correct_link_total"),
        (missing_link_counter, "missing_link_total"),
        (extra_link_counter, "extra_pred_link_total"),
    )
    for counter, field_name in link_metric_sources:
        for sig_id, value in counter.items():
            add_kind_metric(link_kind_by_id.get(sig_id, "unknown"), field_name, value)

    unavailable_metric_sources = (
        (gold_mention_unavailable, "gold_mention_unavailable_total"),
        (gold_link_unavailable, "gold_link_unavailable_total"),
    )
    for counter, field_name in unavailable_metric_sources:
        for kind, value in counter.items():
            add_kind_metric(kind, field_name, value)

    return ReferenceStatementDiff(
        status="ok",
        reason=reason,
        gold_total=sum(gold_counter.values()),
        found_total=sum(found_counter.values()),
        missing_total=sum(missing_counter.values()),
        extra_total=sum(extra_counter.values()),
        gold_link_total=sum(gold_link_counter.values()),
        correct_link_total=sum(correct_link_counter.values()),
        missing_link_total=sum(missing_link_counter.values()),
        extra_pred_link_total=sum(extra_link_counter.values()),
        gold_mention_unavailable_total=sum(gold_mention_unavailable.values()),
        gold_link_unavailable_total=sum(gold_link_unavailable.values()),
        by_kind=by_kind,
        missing_signatures=_signature_counts(missing_counter, signature_by_id)
        if include_diagnostics
        else None,
        extra_signatures=_signature_counts(extra_counter, signature_by_id)
        if include_diagnostics
        else None,
    )


def _validate_match_contracts(
    gold_paper: GoldPaper, matches: list[MatchResult]
) -> None:
    gold_total = len(gold_paper.statements)
    for match in matches:
        if match.gold_index < 1 or match.gold_index > gold_total:
            raise ValueError(
                f"Match gold_index out of range: {match.gold_index} "
                f"(valid range: 1..{gold_total})"
            )
        if (
            match.result in ("matched", "covered")
            and match.best_same_type_candidate is None
        ):
            raise ValueError(
                "Matched or covered result requires best_same_type_candidate "
                f"for gold_index={match.gold_index}"
            )


def analyze_references(
    gold_paper: GoldPaper,
    matches: list[MatchResult],
    resolved_data: ResolvedReferenceData | None,
    unavailable_reason: str | None,
    include_diagnostics: bool,
) -> tuple[ReferenceAnalysisReport, dict[int, ReferenceStatementDiff]]:
    """Build report-level and per-statement reference comparison payloads."""
    _validate_match_contracts(gold_paper, matches)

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

    candidate_global_to_statement = resolved_data.candidate_global_to_statement
    resolved_index_to_candidate_global = (
        resolved_data.resolved_index_to_candidate_global
    )

    gold_to_llm_candidate: dict[int, int] = {}
    llm_candidate_to_gold_target: dict[int, int] = {}
    for match in matches:
        candidate = match.best_same_type_candidate
        if match.result not in ("matched", "covered") or candidate is None:
            continue
        gold_to_llm_candidate[match.gold_index] = candidate.global_index
        # Resolved statement indices are predicted-output indices; convert them
        # back to zero-based gold statement targets through accepted matches.
        llm_candidate_to_gold_target[candidate.global_index] = match.gold_index - 1

    per_statement: dict[int, ReferenceStatementDiff] = {}
    by_kind_total: dict[str, dict[str, int]] = defaultdict(_empty_metrics)
    by_result_bucket: dict[str, dict[str, int]] = defaultdict(_empty_metrics)
    summary = ReferenceSummary(statements_total=len(matches))

    for match in matches:
        if match.gold_index - 1 < 0 or match.gold_index - 1 >= len(
            gold_paper.statements
        ):
            continue

        gold_statement = gold_paper.statements[match.gold_index - 1]
        gold_mention_signatures: list[ReferenceSignature] = []
        gold_link_entries: list[tuple[str, str]] = []
        gold_mention_unavailable: Counter[str] = Counter()
        gold_link_unavailable: Counter[str] = Counter()

        for ref in gold_statement.references:
            payload = _gold_reference_payload(gold_paper, ref)
            gold_mention_signatures.extend(payload.mention_signatures)
            gold_link_entries.extend(payload.link_entries)
            kind = _normalize_kind(ref.get("kind"))
            if payload.mention_unavailable:
                gold_mention_unavailable[kind] += payload.mention_unavailable
            if payload.link_unavailable:
                gold_link_unavailable[kind] += payload.link_unavailable

        if gold_statement.references:
            summary.statements_with_gold_refs += 1

        reason: str | None = None
        predicted_mention_signatures: list[ReferenceSignature] = []
        predicted_link_entries: list[tuple[str, str]] = []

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
                refs = resolved_statement.get("references")
                if isinstance(refs, list):
                    for ref in refs:
                        if not isinstance(ref, dict):
                            continue
                        mention_signatures, link_entries = _predicted_reference_payload(
                            ref,
                            resolved_index_to_candidate_global,
                            llm_candidate_to_gold_target,
                        )
                        predicted_mention_signatures.extend(mention_signatures)
                        predicted_link_entries.extend(link_entries)

        diff = _build_statement_diff(
            gold_mention_signatures=gold_mention_signatures,
            predicted_mention_signatures=predicted_mention_signatures,
            gold_link_entries=gold_link_entries,
            predicted_link_entries=predicted_link_entries,
            gold_mention_unavailable=gold_mention_unavailable,
            gold_link_unavailable=gold_link_unavailable,
            reason=reason,
            include_diagnostics=include_diagnostics,
        )
        per_statement[match.gold_index] = diff

        for key in _METRIC_KEYS:
            setattr(summary, key, getattr(summary, key) + getattr(diff, key))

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
        by_kind={
            kind: dict(metrics) for kind, metrics in sorted(by_kind_total.items())
        },
        by_result_bucket={
            bucket: dict(metrics)
            for bucket, metrics in sorted(by_result_bucket.items())
        },
    )
    return report, per_statement
