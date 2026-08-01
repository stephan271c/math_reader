"""Evaluate frozen legacy and named-relation reference-audit policies side by side.

Labeled correctness and unlabeled coverage intentionally live in separate sections.
The legacy weight sweep remains untouched so its historical artifacts are
reproducible; this driver reads the same resolved statements and review labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..workspace import (
    DEFAULT_PROCESSED_OUTPUT_ROOT,
    DEFAULT_REPORTS_ROOT,
)

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit import (
    audit_references_for_statement,
    audit_references_for_statement_v2,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit_config import (
    LEGACY_REFERENCE_AUDIT_POLICY_ID,
    RELATION_REFERENCE_AUDIT_POLICY_ID,
    RELATION_REFERENCE_AUDIT_SCHEMA_VERSION,
    RELATION_REFERENCE_NORMALIZATION_PROFILE_ID,
    ReferenceFuzzyConfig,
    ReferenceRelationConfig,
)

from .sweep_reference_fuzzy_params import (
    LabelRecord,
    ResolvedReport,
    build_case_id,
    load_label_records,
    load_resolved_reports,
)


EVALUATION_SCHEMA_VERSION = "reference-locator-policy-evaluation-v2.0"
DEFAULT_LABEL_ROOT = (
    DEFAULT_REPORTS_ROOT / "reference_audit/fuzzy_weight_sweep/20260518T223113Z"
)
DEFAULT_LABEL_PATHS = (
    DEFAULT_LABEL_ROOT / "train_review_labels.csv",
    DEFAULT_LABEL_ROOT / "eval_review_labels.csv",
)
KNOWN_CHANGED_CASE_IDS = {
    "022f91c04f34c396": "reviewed representation-prefix positive",
    "a968ce4e780bf99a": "reviewed representation-prefix positive",
    "0d3857ffe0d8fdea": "reviewed different-equation negative",
}


@dataclass(frozen=True, slots=True)
class PairObservation:
    case_id: str
    paper_id: str
    statement_index: int
    structured_identity: str
    programmatic_identity: str
    relation: str
    category: str
    candidate: bool
    rank1: bool
    confirmed: bool
    reciprocal_best: bool | None
    order_supported: bool | None
    disposition: str | None
    short_locator: bool
    duplicate_occurrence: bool

    def to_dict(self) -> dict[str, object]:
        return {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
        }


@dataclass(slots=True)
class PolicyRun:
    pairs: dict[str, PairObservation]
    structured_one_sided: set[tuple[str, int, str]]
    programmatic_one_sided: set[tuple[str, int, str]]
    totals: Counter[str]
    relation_prevalence: Counter[str]
    strata: Counter[str]

    @classmethod
    def empty(cls) -> "PolicyRun":
        return cls({}, set(), set(), Counter(), Counter(), Counter())


def _statement_index(statement: Mapping[str, Any], fallback: int) -> int:
    value = statement.get("index")
    return value if isinstance(value, int) and not isinstance(value, bool) else fallback


def _structured_refs(statement: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    refs = statement.get("references")
    if not isinstance(refs, list):
        return []
    return [ref for ref in refs if isinstance(ref, Mapping)]


def _identity(entry: Mapping[str, Any] | None) -> str:
    return str(entry.get("signature") or "") if entry is not None else ""


def _category(entry: Mapping[str, Any] | None) -> str:
    return str(entry.get("category") or "unknown") if entry is not None else "unknown"


def _canonical_locator(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return ""
    return str(entry.get("locator") or "")


def _observation(
    *,
    paper_id: str,
    statement_index: int,
    structured: Mapping[str, Any],
    programmatic: Mapping[str, Any],
    relation: str,
    candidate: bool,
    rank1: bool,
    confirmed: bool,
    reciprocal_best: bool | None = None,
    order_supported: bool | None = None,
    disposition: str | None = None,
    duplicate_occurrence: bool = False,
) -> PairObservation | None:
    structured_identity = _identity(structured)
    programmatic_identity = _identity(programmatic)
    if not structured_identity or not programmatic_identity:
        return None
    locator = _canonical_locator(structured)
    return PairObservation(
        case_id=build_case_id(
            paper_id,
            statement_index,
            structured_identity,
            programmatic_identity,
        ),
        paper_id=paper_id,
        statement_index=statement_index,
        structured_identity=structured_identity,
        programmatic_identity=programmatic_identity,
        relation=relation,
        category=_category(structured),
        candidate=candidate,
        rank1=rank1,
        confirmed=confirmed,
        reciprocal_best=reciprocal_best,
        order_supported=order_supported,
        disposition=disposition,
        short_locator="." not in locator,
        duplicate_occurrence=duplicate_occurrence,
    )


def _record_pair(run: PolicyRun, observation: PairObservation | None) -> None:
    if observation is None:
        return
    existing = run.pairs.get(observation.case_id)
    if existing is None or (
        observation.confirmed,
        observation.rank1,
        observation.candidate,
    ) > (existing.confirmed, existing.rank1, existing.candidate):
        run.pairs[observation.case_id] = observation
    if observation.candidate and observation.rank1:
        run.relation_prevalence[observation.relation] += 1
        run.strata[f"category:{observation.category}"] += 1
        if observation.short_locator:
            run.strata["short_locator"] += 1
        if observation.relation == "representation_prefix_removed":
            run.strata["representation_prefix"] += 1
        if observation.duplicate_occurrence:
            run.strata["duplicate_occurrence"] += 1


def _legacy_statement_observations(
    run: PolicyRun,
    *,
    paper_id: str,
    statement_index: int,
    audit: Mapping[str, Any],
) -> None:
    for mismatch in audit.get("mismatches") or []:
        if not isinstance(mismatch, Mapping):
            continue
        issue_type = str(mismatch.get("issue_type") or "")
        structured = {
            "signature": mismatch.get("structured_identity"),
            "category": str(mismatch.get("structured_identity") or "").split(":", 1)[0],
            "locator": str(mismatch.get("structured_identity") or "").split("|")[-1],
        }
        programmatic = {
            "signature": mismatch.get("programmatic_identity"),
            "category": str(mismatch.get("programmatic_identity") or "").split(":", 1)[
                0
            ],
            "locator": str(mismatch.get("programmatic_identity") or "").split("|")[-1],
        }
        if issue_type in {"same_type_wrong_locator", "same_locator_wrong_type"}:
            _record_pair(
                run,
                _observation(
                    paper_id=paper_id,
                    statement_index=statement_index,
                    structured=structured,
                    programmatic=programmatic,
                    relation=(
                        "legacy_composite_same_type_wrong_locator"
                        if issue_type == "same_type_wrong_locator"
                        else "same_locator_wrong_type"
                    ),
                    candidate=issue_type == "same_type_wrong_locator",
                    rank1=issue_type == "same_type_wrong_locator",
                    confirmed=True,
                ),
            )
        elif issue_type == "ambiguous":
            for candidate in mismatch.get("candidate_pairs") or []:
                if not isinstance(candidate, Mapping):
                    continue
                candidate_structured = {
                    "signature": candidate.get("structured_identity"),
                    "category": str(candidate.get("structured_identity") or "").split(
                        ":", 1
                    )[0],
                    "locator": str(candidate.get("structured_identity") or "").split(
                        "|"
                    )[-1],
                }
                candidate_programmatic = {
                    "signature": candidate.get("programmatic_identity"),
                    "category": str(candidate.get("programmatic_identity") or "").split(
                        ":", 1
                    )[0],
                    "locator": str(candidate.get("programmatic_identity") or "").split(
                        "|"
                    )[-1],
                }
                _record_pair(
                    run,
                    _observation(
                        paper_id=paper_id,
                        statement_index=statement_index,
                        structured=candidate_structured,
                        programmatic=candidate_programmatic,
                        relation="legacy_composite_ambiguous",
                        candidate=True,
                        rank1=False,
                        confirmed=False,
                        disposition="ambiguous",
                    ),
                )
        elif issue_type in {"structured_only", "programmatic_only"}:
            side = issue_type.removesuffix("_only")
            identity = str(mismatch.get(f"{side}_identity") or "")
            target = (
                run.structured_one_sided
                if side == "structured"
                else run.programmatic_one_sided
            )
            if identity:
                target.add((paper_id, statement_index, identity))


def _v2_statement_observations(
    run: PolicyRun,
    *,
    paper_id: str,
    statement_index: int,
    audit: Mapping[str, Any],
) -> None:
    signatures = [
        _identity(entry)
        for side_name in ("structured_only", "programmatic_only")
        for entry in audit.get(side_name) or []
        if isinstance(entry, Mapping)
    ]
    duplicate_signatures = {
        signature for signature, count in Counter(signatures).items() if count > 1
    }
    for confirmed in audit.get("confirmed") or []:
        if not isinstance(confirmed, Mapping):
            continue
        structured = confirmed.get("structured")
        programmatic = confirmed.get("programmatic")
        if not isinstance(structured, Mapping) or not isinstance(programmatic, Mapping):
            continue
        _record_pair(
            run,
            _observation(
                paper_id=paper_id,
                statement_index=statement_index,
                structured=structured,
                programmatic=programmatic,
                relation=str(confirmed.get("relation") or ""),
                candidate=False,
                rank1=False,
                confirmed=True,
                duplicate_occurrence=_identity(structured) in duplicate_signatures,
            ),
        )

    seen_candidate_ids: set[str] = set()
    for suggestion in audit.get("suggestions") or []:
        if (
            not isinstance(suggestion, Mapping)
            or suggestion.get("side") != "structured"
        ):
            continue
        structured = suggestion.get("entry")
        if not isinstance(structured, Mapping):
            continue
        primary = {
            "partner": suggestion.get("partner"),
            "relation": suggestion.get("relation"),
            "reciprocal_best": suggestion.get("reciprocal_best"),
            "order_supported": suggestion.get("order_supported"),
        }
        alternatives = suggestion.get("alternatives") or []
        candidates = [primary, *alternatives] if primary["partner"] is not None else []
        for alternative_index, alternative in enumerate(candidates):
            if not isinstance(alternative, Mapping):
                continue
            programmatic = alternative.get("partner")
            if not isinstance(programmatic, Mapping):
                continue
            observation = _observation(
                paper_id=paper_id,
                statement_index=statement_index,
                structured=structured,
                programmatic=programmatic,
                relation=str(alternative.get("relation") or ""),
                candidate=True,
                rank1=alternative_index == 0,
                confirmed=False,
                reciprocal_best=bool(alternative.get("reciprocal_best")),
                order_supported=bool(alternative.get("order_supported")),
                disposition=str(suggestion.get("disposition") or ""),
                duplicate_occurrence=_identity(structured) in duplicate_signatures,
            )
            if (
                observation is not None
                and observation.case_id not in seen_candidate_ids
            ):
                _record_pair(run, observation)
                seen_candidate_ids.add(observation.case_id)

    for side_name, target in (
        ("structured_only", run.structured_one_sided),
        ("programmatic_only", run.programmatic_one_sided),
    ):
        for entry in audit.get(side_name) or []:
            if isinstance(entry, Mapping) and (identity := _identity(entry)):
                target.add((paper_id, statement_index, identity))

    totals = audit.get("totals")
    if isinstance(totals, Mapping):
        for key, value in totals.items():
            if isinstance(value, int):
                run.totals[str(key)] += value


def evaluate_reports(
    reports: list[ResolvedReport],
) -> tuple[PolicyRun, PolicyRun, list[dict[str, object]]]:
    legacy = PolicyRun.empty()
    relations_v2 = PolicyRun.empty()
    failures: list[dict[str, object]] = []
    for report in reports:
        for fallback, statement in enumerate(report.statements):
            statement_index = _statement_index(statement, fallback)
            refs = _structured_refs(statement)
            try:
                _legacy_programmatic, legacy_audit = audit_references_for_statement(
                    statement, refs
                )
                _v2_programmatic, v2_audit = audit_references_for_statement_v2(
                    statement,
                    refs,
                    statement_position=statement_index,
                    input_provenance={
                        "paper_id": report.paper_id,
                        "resolved_report_path": report.path,
                    },
                )
            except ValueError as exc:
                failures.append(
                    {
                        "paper_id": report.paper_id,
                        "statement_index": statement_index,
                        "error": str(exc),
                    }
                )
                continue
            _legacy_statement_observations(
                legacy,
                paper_id=report.paper_id,
                statement_index=statement_index,
                audit=legacy_audit,
            )
            _v2_statement_observations(
                relations_v2,
                paper_id=report.paper_id,
                statement_index=statement_index,
                audit=v2_audit,
            )
            for key, value in legacy_audit.items():
                if key.endswith("_total") and isinstance(value, int):
                    legacy.totals[key] += value
    return legacy, relations_v2, failures


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _label_has_expected_relation(label: LabelRecord, relation: str) -> bool:
    if not label.structured_identity or not label.programmatic_identity:
        return False
    if relation == "exact_identity":
        return label.structured_identity == label.programmatic_identity
    if relation != "same_locator_wrong_type":
        return False

    def statement_parts(identity: str) -> tuple[str, str] | None:
        if not identity.startswith("statement:"):
            return None
        fields = identity.removeprefix("statement:").split("|", 1)
        return (fields[0], fields[1]) if len(fields) == 2 else None

    structured_parts = statement_parts(label.structured_identity)
    programmatic_parts = statement_parts(label.programmatic_identity)
    return (
        structured_parts is not None
        and programmatic_parts is not None
        and structured_parts[0] != programmatic_parts[0]
        and structured_parts[1] == programmatic_parts[1]
    )


def _pair_metric(
    observations: Iterable[PairObservation],
    labels: Mapping[str, LabelRecord],
    *,
    expected_relation: str | None = None,
    require_confirmed: bool = False,
) -> dict[str, object]:
    selected = [
        observation
        for observation in observations
        if (expected_relation is None or observation.relation == expected_relation)
        and (not require_confirmed or observation.confirmed)
    ]
    labeled = [observation for observation in selected if observation.case_id in labels]
    true_positive = sum(
        labels[item.case_id].label == "correct_pair" for item in labeled
    )
    false_positive = sum(
        labels[item.case_id].label
        in {
            "should_pair_different_reference",
            "should_remain_separate",
            "bad_programmatic_reference",
        }
        for item in labeled
    )
    eligible = true_positive + false_positive
    positive_labels = (
        {
            case_id
            for case_id, label in labels.items()
            if label.label == "correct_pair"
            and _label_has_expected_relation(label, expected_relation)
        }
        if expected_relation is not None
        else set()
    )
    observed_positive = {item.case_id for item in selected} & positive_labels
    return {
        "labeled_observation_total": len(labeled),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": (
            len(positive_labels - observed_positive)
            if expected_relation is not None
            else None
        ),
        "precision": _ratio(true_positive, eligible),
        "recall": (
            _ratio(len(observed_positive), len(positive_labels))
            if expected_relation is not None
            else None
        ),
    }


def _suggestion_metrics(
    run: PolicyRun, labels: Mapping[str, LabelRecord]
) -> dict[str, object]:
    candidates = [item for item in run.pairs.values() if item.candidate]
    rank1 = [item for item in candidates if item.rank1]
    positive_case_ids = {
        case_id
        for case_id, label in labels.items()
        if label.label == "correct_pair"
        and label.structured_identity
        and label.programmatic_identity
    }
    candidate_ids = {item.case_id for item in candidates}
    rank1_labeled = [item for item in rank1 if item.case_id in labels]
    rank1_correct = sum(
        labels[item.case_id].label == "correct_pair" for item in rank1_labeled
    )
    rank1_evaluable = sum(
        labels[item.case_id].label
        in {
            "correct_pair",
            "should_pair_different_reference",
            "should_remain_separate",
            "bad_programmatic_reference",
        }
        for item in rank1_labeled
    )
    by_relation: dict[str, dict[str, object]] = {}
    for relation in sorted({item.relation for item in rank1}):
        by_relation[relation] = _pair_metric(
            [item for item in rank1 if item.relation == relation], labels
        )

    calibration: dict[str, dict[str, object]] = {}
    for field_name in ("reciprocal_best", "order_supported"):
        for expected in (True, False):
            group = [
                item
                for item in rank1_labeled
                if getattr(item, field_name) is expected
                and labels[item.case_id].label
                in {
                    "correct_pair",
                    "should_pair_different_reference",
                    "should_remain_separate",
                    "bad_programmatic_reference",
                }
            ]
            correct = sum(
                labels[item.case_id].label == "correct_pair" for item in group
            )
            calibration[f"{field_name}:{str(expected).lower()}"] = {
                "labeled_total": len(group),
                "accuracy": _ratio(correct, len(group)),
            }

    return {
        "candidate_total": len(candidates),
        "rank1_total": len(rank1),
        "candidate_recall": _ratio(
            len(candidate_ids & positive_case_ids), len(positive_case_ids)
        ),
        "rank1_accuracy": _ratio(rank1_correct, rank1_evaluable),
        "rank1_labeled_total": rank1_evaluable,
        "pair_precision_by_relation": by_relation,
        "reciprocal_and_order_calibration": calibration,
    }


def _one_sided_metrics(
    run: PolicyRun, labels: Mapping[str, LabelRecord]
) -> dict[str, object]:
    labeled_rows = [
        label
        for label in labels.values()
        if bool(label.structured_identity) != bool(label.programmatic_identity)
    ]
    correct = 0
    evaluated = 0
    outcomes: Counter[str] = Counter()
    confirmed_structured = {
        (item.paper_id, item.statement_index, item.structured_identity)
        for item in run.pairs.values()
        if item.confirmed
    }
    confirmed_programmatic = {
        (item.paper_id, item.statement_index, item.programmatic_identity)
        for item in run.pairs.values()
        if item.confirmed
    }
    occurrence_ambiguous = 0
    for label in labeled_rows:
        if label.structured_identity:
            identity_key = (
                label.paper_id,
                label.statement_index,
                label.structured_identity,
            )
            emitted = identity_key in run.structured_one_sided
            confirmed_elsewhere = identity_key in confirmed_structured
        else:
            identity_key = (
                label.paper_id,
                label.statement_index,
                label.programmatic_identity,
            )
            emitted = identity_key in run.programmatic_one_sided
            confirmed_elsewhere = identity_key in confirmed_programmatic
        if not emitted and confirmed_elsewhere:
            occurrence_ambiguous += 1
            outcomes[f"{label.label}:identity_only_occurrence_ambiguous"] += 1
            continue
        outcomes[f"{label.label}:{'visible' if emitted else 'not_visible'}"] += 1
        if label.label == "should_remain_separate":
            evaluated += 1
            correct += int(emitted)
    return {
        "labeled_total": len(labeled_rows),
        "accuracy_on_should_remain_separate": _ratio(correct, evaluated),
        "evaluated_total": evaluated,
        "identity_only_occurrence_ambiguous_total": occurrence_ambiguous,
        "label_identity_limit": (
            "historical case IDs omit occurrence indices; exact and one-sided "
            "duplicates cannot always be distinguished"
        ),
        "outcomes": dict(sorted(outcomes.items())),
    }


def summarize_policy_run(
    run: PolicyRun,
    labels: Mapping[str, LabelRecord],
    *,
    policy_id: str,
    normalization_profile_id: str,
    configuration: Mapping[str, object],
) -> dict[str, object]:
    confirmed = [item for item in run.pairs.values() if item.confirmed]
    unlabeled_candidates = [
        item
        for item in run.pairs.values()
        if item.candidate and item.case_id not in labels
    ]
    dispositions = Counter(
        item.disposition or "none"
        for item in run.pairs.values()
        if item.candidate and item.rank1
    )
    return {
        "policy_id": policy_id,
        "normalization_profile_id": normalization_profile_id,
        "configuration": dict(configuration),
        "pair_level_exact_records_available": (
            policy_id != LEGACY_REFERENCE_AUDIT_POLICY_ID
        ),
        "labeled": {
            "exact_confirmed": _pair_metric(
                confirmed,
                labels,
                expected_relation="exact_identity",
                require_confirmed=True,
            ),
            "deterministic_wrong_type": _pair_metric(
                confirmed,
                labels,
                expected_relation="same_locator_wrong_type",
                require_confirmed=True,
            ),
            "suggestions": _suggestion_metrics(run, labels),
            "one_sided": _one_sided_metrics(run, labels),
            "ambiguity_unpaired_rates": {
                "disposition_counts": dict(sorted(dispositions.items())),
                "ambiguous_rate": _ratio(
                    dispositions["ambiguous"], sum(dispositions.values())
                ),
                "unpaired_entry_total": run.totals.get("combined_unpaired_total", 0),
            },
        },
        "unlabeled": {
            "correctness_metrics": None,
            "coverage_candidate_total": len(unlabeled_candidates),
            "review_queue_size": len(unlabeled_candidates),
            "relation_prevalence": dict(
                sorted(Counter(item.relation for item in unlabeled_candidates).items())
            ),
            "strata_coverage": dict(sorted(run.strata.items())),
        },
        "run_totals": dict(sorted(run.totals.items())),
    }


def _merge_labels(paths: Iterable[Path]) -> dict[str, LabelRecord]:
    merged: dict[str, LabelRecord] = {}
    for path in paths:
        overlap = set(merged) & set(load_label_records(path))
        if overlap:
            raise ValueError(
                f"duplicate label case IDs across inputs: {sorted(overlap)[:3]}"
            )
        merged.update(load_label_records(path))
    return merged


def _sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_evaluation_payload(
    reports: list[ResolvedReport],
    labels: Mapping[str, LabelRecord],
    *,
    input_paths: Iterable[Path] = (),
    label_paths: Iterable[Path] = (),
) -> dict[str, object]:
    statement_scope = {
        (report.paper_id, _statement_index(statement, fallback))
        for report in reports
        for fallback, statement in enumerate(report.statements)
    }
    scoped_labels = {
        case_id: label
        for case_id, label in labels.items()
        if (label.paper_id, label.statement_index) in statement_scope
    }
    legacy, relations_v2, failures = evaluate_reports(reports)
    legacy_rank1 = {case_id for case_id, item in legacy.pairs.items() if item.rank1}
    v2_rank1 = {case_id for case_id, item in relations_v2.pairs.items() if item.rank1}
    changed_ids = legacy_rank1 ^ v2_rank1
    changed_review_queue = [
        {
            "case_id": case_id,
            "change": (
                "added_by_relations_v2"
                if case_id in v2_rank1
                else "removed_from_legacy_rank1"
            ),
            "label": scoped_labels[case_id].label if case_id in scoped_labels else None,
            "known_case": KNOWN_CHANGED_CASE_IDS.get(case_id),
            "legacy": legacy.pairs[case_id].to_dict()
            if case_id in legacy.pairs
            else None,
            "relations_v2": relations_v2.pairs[case_id].to_dict()
            if case_id in relations_v2.pairs
            else None,
        }
        for case_id in sorted(changed_ids)
    ]
    report_paths = list(input_paths)
    resolved_label_paths = list(label_paths)
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "policy_schema_version": RELATION_REFERENCE_AUDIT_SCHEMA_VERSION,
        "input_provenance": {
            "report_total": len(reports),
            "report_paths": [str(path) for path in report_paths],
            "sha256": _sha256_files(report_paths) if report_paths else None,
            "failed_statement_total": len(failures),
            "failures": failures,
        },
        "label_set_provenance": {
            "label_total": len(labels),
            "evaluated_label_total": len(scoped_labels),
            "case_ids_include_occurrence_indices": False,
            "duplicate_occurrence_limit": (
                "historical identity-only case IDs cannot distinguish duplicate "
                "occurrences"
            ),
            "label_paths": [str(path) for path in resolved_label_paths],
            "sha256": (
                _sha256_files(resolved_label_paths) if resolved_label_paths else None
            ),
        },
        "policies": {
            "legacy": summarize_policy_run(
                legacy,
                scoped_labels,
                policy_id=LEGACY_REFERENCE_AUDIT_POLICY_ID,
                normalization_profile_id="legacy-reference-normalization-v1",
                configuration=asdict(ReferenceFuzzyConfig()),
            ),
            "relations_v2": summarize_policy_run(
                relations_v2,
                scoped_labels,
                policy_id=RELATION_REFERENCE_AUDIT_POLICY_ID,
                normalization_profile_id=RELATION_REFERENCE_NORMALIZATION_PROFILE_ID,
                configuration=asdict(ReferenceRelationConfig()),
            ),
        },
        "changed_decision_review_queue": changed_review_queue,
        "known_changed_cases": {
            case_id: {
                "description": description,
                "present": case_id in legacy.pairs or case_id in relations_v2.pairs,
                "label": scoped_labels[case_id].label
                if case_id in scoped_labels
                else None,
            }
            for case_id, description in KNOWN_CHANGED_CASE_IDS.items()
        },
    }


def _render_markdown(payload: Mapping[str, Any]) -> str:
    policies = payload["policies"]
    rows = []
    for name in ("legacy", "relations_v2"):
        policy = policies[name]
        suggestions = policy["labeled"]["suggestions"]
        unlabeled = policy["unlabeled"]
        rows.append(
            "| {name} | {policy_id} | {recall} | {accuracy} | {queue} |".format(
                name=name,
                policy_id=policy["policy_id"],
                recall=suggestions["candidate_recall"],
                accuracy=suggestions["rank1_accuracy"],
                queue=unlabeled["review_queue_size"],
            )
        )
    return f"""# Reference locator policy evaluation

Schema: `{payload["schema_version"]}`. Labeled correctness and unlabeled coverage are
reported separately; no unlabeled row contributes to precision or recall.

| Policy | Policy ID | Labeled candidate recall | Labeled rank-1 accuracy | Unlabeled review queue |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(rows)}

## Interpretation

The relation policy never confirms a fuzzy locator pair. `exact_identity` and unique
`same_locator_wrong_type` are the only confirmed V2 relations. All named locator
relations remain one-sided review suggestions with reciprocal-best and source-order
metadata. Exact/wrong-type precision and recall are `null` when the historical label
set contains no applicable confirmed-pair labels.

Changed-decision review rows: {len(payload["changed_decision_review_queue"])}.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_OUTPUT_ROOT
    )
    parser.add_argument("--buckets", default="1-100,101-200,201-300")
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument("--report-name", default="resolved_statements.json")
    parser.add_argument("--label-path", type=Path, action="append")
    parser.add_argument("--max-reports", type=int)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=(
            DEFAULT_REPORTS_ROOT / "reference_audit/named_relations_v2/"
            "train_1_300_side_by_side_20260724.json"
        ),
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=(
            DEFAULT_REPORTS_ROOT / "reference_audit/named_relations_v2/"
            "train_1_300_side_by_side_20260724.md"
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    label_paths = tuple(args.label_path or DEFAULT_LABEL_PATHS)
    labels = _merge_labels(label_paths)
    reports: list[ResolvedReport] = []
    for bucket in [item.strip() for item in args.buckets.split(",") if item.strip()]:
        reports.extend(
            load_resolved_reports(
                args.processed_root / bucket,
                model=args.model,
                report_name=args.report_name,
            )
        )
    if args.max_reports is not None:
        reports = reports[: args.max_reports]
    input_paths = [Path(report.path) for report in reports]
    payload = build_evaluation_payload(
        reports,
        labels,
        input_paths=input_paths,
        label_paths=label_paths,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(_render_markdown(payload), encoding="utf-8")
    print(
        f"Evaluated {len(reports)} reports; wrote {args.output_json} and "
        f"{args.output_markdown}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
