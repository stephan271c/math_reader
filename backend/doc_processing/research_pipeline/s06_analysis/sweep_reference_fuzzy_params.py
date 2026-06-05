from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from project_paths import PROCESSED_OUTPUT_ROOT, REPORTS_ROOT

from doc_processing.llm_io.model_paths import sanitize_model_name
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit import (
    audit_prepared_comparable_reference_entries,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit_config import (
    ReferenceFuzzyConfig,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.comparable_entries import (
    ComparableReferenceEntryPayload,
    expand_comparable_entries,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.locator_matching import (
    LocatorCandidateEdge,
    LocatorSimilarityScore,
    build_locator_candidate_edge_views,
    consume_exact_matches,
    locator_segments,
    pair_same_locator_wrong_type,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.semantic_extraction import (
    extract_programmatic_references,
)

DEFAULT_AMBIG_MIN_COMPOSITE_VALUES = (72.0, 76.0, 78.0, 82.0, 86.0)
DEFAULT_AMBIG_MIN_EDIT_VALUES = (68.0, 72.0, 76.0, 80.0)
DEFAULT_HIGH_MIN_COMPOSITE_VALUES = (84.0, 88.0, 92.0, 96.0)
DEFAULT_HIGH_MIN_EDIT_VALUES = (78.0, 82.0, 86.0, 90.0)
DEFAULT_MARGIN_MIN_VALUES = (6.0, 8.0, 10.0, 12.0)

BASELINE_AMBIG_MIN_COMPOSITE = 78.0
BASELINE_AMBIG_MIN_EDIT = 72.0
BASELINE_HIGH_MIN_COMPOSITE = 88.0
BASELINE_HIGH_MIN_EDIT = 82.0
BASELINE_MARGIN_MIN = 8.0

SUMMARY_KEYS = (
    "programmatic_reference_total",
    "structured_comparable_reference_total",
    "exact_match_total",
    "same_type_wrong_locator_total",
    "same_locator_wrong_type_total",
    "ambiguous_total",
    "structured_only_total",
    "programmatic_only_total",
)

MEANINGFUL_COMPOSITE_MIN = 60.0
MEANINGFUL_EFFECTIVE_EDIT_MIN = 65.0
NEAR_THRESHOLD_BAND = 4.0
LOW_MARGIN_BAND = 4.0

VALID_REVIEW_LABELS = {
    "correct_pair",
    "should_pair_different_reference",
    "should_remain_separate",
    "bad_structured_reference",
    "bad_programmatic_reference",
    "uncertain",
}

_WORKER_REPORTS: list["ResolvedReport"] = []
_WORKER_LABELS: dict[str, "LabelRecord"] = {}
_WORKER_BASELINE_LOOKUP: dict[tuple[str, int, str, str], dict[str, Any]] = {}
AcceptedLookup = dict[tuple[str, int, str, str], dict[str, Any]]

SUMMARY_FIELDS = [
    "config_id",
    "ambig_min_composite",
    "ambig_min_edit",
    "high_min_composite",
    "high_min_edit",
    "margin_min",
    "reports_total",
    "statements_total",
    "comparable_total",
    "programmatic_reference_total",
    "structured_comparable_reference_total",
    "exact_match_total",
    "same_type_wrong_locator_total",
    "same_locator_wrong_type_total",
    "ambiguous_total",
    "structured_only_total",
    "programmatic_only_total",
    "delta_exact_match_total",
    "delta_same_type_wrong_locator_total",
    "delta_ambiguous_total",
    "delta_structured_only_total",
    "delta_programmatic_only_total",
    "labeled_true_positive",
    "labeled_false_positive",
    "labeled_false_negative",
    "labeled_precision",
    "labeled_recall",
    "labeled_f1",
    "is_recommended",
]

REVIEW_QUEUE_FIELDS = [
    "case_id",
    "case_kind",
    "risk_reasons",
    "config_id",
    "ambig_min_composite",
    "ambig_min_edit",
    "high_min_composite",
    "high_min_edit",
    "margin_min",
    "paper_id",
    "resolved_report_path",
    "statement_index",
    "part_file",
    "part_statement_index",
    "unmatched_side",
    "current_result",
    "baseline_result",
    "structured_identity",
    "structured_category",
    "structured_type",
    "structured_locator",
    "structured_raw",
    "programmatic_identity",
    "programmatic_category",
    "programmatic_type",
    "programmatic_locator",
    "programmatic_raw",
    "programmatic_source_field",
    "edit_ratio",
    "partial_ratio",
    "effective_edit_ratio",
    "prefix_segment_ratio",
    "common_prefix_segments",
    "segment_count_match",
    "tail_numeric_delta",
    "differing_segment_position",
    "differing_segment_delta",
    "single_segment_numeric_typo",
    "composite",
    "structured_best_alternative_margin",
    "programmatic_best_alternative_margin",
    "statement_excerpt",
    "proof_excerpt",
]

REVIEW_LABEL_FIELDS = [
    "case_id",
    "paper_id",
    "statement_index",
    "structured_identity",
    "programmatic_identity",
    "label",
    "reviewer",
    "notes",
    "updated_at_utc",
]


@dataclass(frozen=True, slots=True)
class SweepProfile:
    ambig_min_composite: float
    ambig_min_edit: float
    high_min_composite: float
    high_min_edit: float
    margin_min: float

    @property
    def config_id(self) -> str:
        return (
            f"ac{format_sweep_number(self.ambig_min_composite)}"
            f"_ae{format_sweep_number(self.ambig_min_edit)}"
            f"_hc{format_sweep_number(self.high_min_composite)}"
            f"_he{format_sweep_number(self.high_min_edit)}"
            f"_m{format_sweep_number(self.margin_min)}"
        )

    def fuzzy_config(self) -> ReferenceFuzzyConfig:
        return ReferenceFuzzyConfig(
            ambig_min_composite=self.ambig_min_composite,
            ambig_min_edit=self.ambig_min_edit,
            high_min_composite=self.high_min_composite,
            high_min_edit=self.high_min_edit,
            margin_min=self.margin_min,
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "ambig_min_composite": self.ambig_min_composite,
            "ambig_min_edit": self.ambig_min_edit,
            "high_min_composite": self.high_min_composite,
            "high_min_edit": self.high_min_edit,
            "margin_min": self.margin_min,
        }


@dataclass(frozen=True, slots=True)
class ResolvedReport:
    paper_id: str
    path: str
    statements: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class LabelRecord:
    case_id: str
    paper_id: str
    statement_index: int
    structured_identity: str
    programmatic_identity: str
    label: str


@dataclass(frozen=True, slots=True)
class LabeledMetrics:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None

    def to_summary_fields(self) -> dict[str, int | float | None]:
        return {
            "labeled_true_positive": self.true_positive,
            "labeled_false_positive": self.false_positive,
            "labeled_false_negative": self.false_negative,
            "labeled_precision": self.precision,
            "labeled_recall": self.recall,
            "labeled_f1": self.f1,
        }


@dataclass(frozen=True, slots=True)
class StatementReferenceReviewEvaluation:
    reference_audit: dict[str, Any]
    structured_entries: list[ComparableReferenceEntryPayload]
    programmatic_entries: list[ComparableReferenceEntryPayload]
    emitted_pairs: dict[tuple[str, str], dict[str, Any]]
    candidate_edges: list[LocatorCandidateEdge]


def format_sweep_number(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _format_number(value: float) -> str:
    return format_sweep_number(value)


def build_case_id(
    paper_id: str,
    statement_index: int,
    structured_identity: str,
    programmatic_identity: str,
) -> str:
    raw = f"reference_fuzzy|{paper_id}|{statement_index}|{structured_identity}|{programmatic_identity}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def build_one_sided_case_id(
    unmatched_kind: str,
    paper_id: str,
    statement_index: int,
    identity: str,
) -> str:
    if unmatched_kind not in {"structured_only", "programmatic_only"}:
        raise ValueError(f"Unsupported one-sided reference case kind: {unmatched_kind}")
    raw = (
        f"reference_one_sided|{unmatched_kind}|{paper_id}|{statement_index}|{identity}"
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def baseline_profile() -> SweepProfile:
    return SweepProfile(
        ambig_min_composite=BASELINE_AMBIG_MIN_COMPOSITE,
        ambig_min_edit=BASELINE_AMBIG_MIN_EDIT,
        high_min_composite=BASELINE_HIGH_MIN_COMPOSITE,
        high_min_edit=BASELINE_HIGH_MIN_EDIT,
        margin_min=BASELINE_MARGIN_MIN,
    )


def iter_sweep_profiles(
    ambig_min_composite_values: Iterable[float] = DEFAULT_AMBIG_MIN_COMPOSITE_VALUES,
    ambig_min_edit_values: Iterable[float] = DEFAULT_AMBIG_MIN_EDIT_VALUES,
    high_min_composite_values: Iterable[float] = DEFAULT_HIGH_MIN_COMPOSITE_VALUES,
    high_min_edit_values: Iterable[float] = DEFAULT_HIGH_MIN_EDIT_VALUES,
    margin_min_values: Iterable[float] = DEFAULT_MARGIN_MIN_VALUES,
    *,
    max_profiles: int | None = None,
) -> list[SweepProfile]:
    profiles: list[SweepProfile] = []
    for ambig_min_composite in ambig_min_composite_values:
        for ambig_min_edit in ambig_min_edit_values:
            for high_min_composite in high_min_composite_values:
                if high_min_composite < ambig_min_composite:
                    continue
                for high_min_edit in high_min_edit_values:
                    if high_min_edit < ambig_min_edit:
                        continue
                    for margin_min in margin_min_values:
                        profiles.append(
                            SweepProfile(
                                ambig_min_composite=ambig_min_composite,
                                ambig_min_edit=ambig_min_edit,
                                high_min_composite=high_min_composite,
                                high_min_edit=high_min_edit,
                                margin_min=margin_min,
                            )
                        )
                        if max_profiles is not None and len(profiles) >= max_profiles:
                            return profiles
    return profiles


def discover_resolved_reports(
    processed_dir: Path, *, model: str | None, report_name: str
) -> list[Path]:
    model_dir_name = sanitize_model_name(model) if model else None
    reports: list[Path] = []
    for path in processed_dir.rglob(report_name):
        if not path.is_file():
            continue
        if path.parent.parent.name != "llm_output":
            continue
        if model_dir_name is not None and path.parent.name != model_dir_name:
            continue
        reports.append(path)
    return sorted(reports)


def load_resolved_reports(
    processed_dir: Path, *, model: str | None, report_name: str
) -> list[ResolvedReport]:
    reports: list[ResolvedReport] = []
    for path in discover_resolved_reports(
        processed_dir, model=model, report_name=report_name
    ):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        statements = payload.get("statements")
        if not isinstance(statements, list):
            continue
        reports.append(
            ResolvedReport(
                paper_id=path.parent.parent.parent.name,
                path=str(path),
                statements=[item for item in statements if isinstance(item, dict)],
            )
        )
    return reports


def _entry_identity(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return ""
    return str(entry.get("signature") or "")


def _pair_key(
    paper_id: str,
    statement_index: int,
    structured_identity: str,
    programmatic_identity: str,
) -> tuple[str, int, str, str]:
    return (paper_id, statement_index, structured_identity, programmatic_identity)


def _accepted_lookup_entry(
    *,
    paper_id: str,
    statement_index: int,
    structured_identity: str,
    programmatic_identity: str,
    result: Any,
) -> dict[str, Any]:
    return {
        "result": result,
        "case_id": build_case_id(
            paper_id,
            statement_index,
            structured_identity,
            programmatic_identity,
        ),
    }


def _statement_index(statement: dict[str, Any], fallback: int) -> int:
    value = statement.get("index")
    return value if isinstance(value, int) else fallback


def _excerpt(value: Any, limit: int = 300) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def _score_fields(score: dict[str, Any]) -> dict[str, Any]:
    return {
        "edit_ratio": score.get("edit_ratio"),
        "partial_ratio": score.get("partial_ratio"),
        "effective_edit_ratio": score.get("effective_edit_ratio"),
        "prefix_segment_ratio": score.get("prefix_segment_ratio"),
        "common_prefix_segments": score.get("common_prefix_segments"),
        "segment_count_match": score.get("segment_count_match"),
        "tail_numeric_delta": score.get("tail_numeric_delta"),
        "differing_segment_position": score.get("differing_segment_position"),
        "differing_segment_delta": score.get("differing_segment_delta"),
        "single_segment_numeric_typo": score.get("single_segment_numeric_typo"),
        "composite": score.get("composite"),
    }


def _entry_fields(prefix: str, entry: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_identity": entry.get("signature"),
        f"{prefix}_category": entry.get("category"),
        f"{prefix}_type": entry.get("statement_type"),
        f"{prefix}_locator": entry.get("locator"),
        f"{prefix}_raw": entry.get("raw"),
        f"{prefix}_source_field": entry.get("source_field"),
    }


def _structured_reference_payloads(statement: dict[str, Any]) -> list[dict[str, Any]]:
    refs = statement.get("references")
    return (
        [ref for ref in refs if isinstance(ref, dict)] if isinstance(refs, list) else []
    )


def _reference_entries(
    statement: dict[str, Any],
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
]:
    structured_refs = _structured_reference_payloads(statement)
    programmatic_refs = extract_programmatic_references(statement)
    structured_entries = expand_comparable_entries(structured_refs, origin="structured")
    programmatic_entries = expand_comparable_entries(
        programmatic_refs, origin="programmatic"
    )
    return structured_entries, programmatic_entries


def _evaluate_statement_for_review(
    statement: dict[str, Any],
    profile: SweepProfile,
) -> StatementReferenceReviewEvaluation:
    structured_entries, programmatic_entries = _reference_entries(statement)
    fuzzy_config = profile.fuzzy_config()
    remaining_structured, remaining_programmatic, exact_matches = consume_exact_matches(
        structured_entries,
        programmatic_entries,
    )
    remaining_structured, remaining_programmatic, wrong_type = (
        pair_same_locator_wrong_type(
            remaining_structured,
            remaining_programmatic,
        )
    )
    audit_edges, review_edges = build_locator_candidate_edge_views(
        remaining_structured,
        remaining_programmatic,
        fuzzy_config,
        review_score_is_eligible=_is_meaningful_score,
    )
    reference_audit = audit_prepared_comparable_reference_entries(
        structured_reference_total=len(structured_entries),
        programmatic_reference_total=len(programmatic_entries),
        remaining_structured_entries=remaining_structured,
        remaining_programmatic_entries=remaining_programmatic,
        exact_match_total=exact_matches,
        same_locator_wrong_type_mismatches=wrong_type,
        fuzzy_config=fuzzy_config,
        candidate_edges=audit_edges,
    )
    return StatementReferenceReviewEvaluation(
        reference_audit=reference_audit,
        structured_entries=structured_entries,
        programmatic_entries=programmatic_entries,
        emitted_pairs=_emitted_pairs_from_audit(reference_audit),
        candidate_edges=review_edges,
    )


def _is_meaningful_score(score: LocatorSimilarityScore) -> bool:
    if float(score.get("composite") or 0.0) >= MEANINGFUL_COMPOSITE_MIN:
        return True
    if float(score.get("effective_edit_ratio") or 0.0) >= MEANINGFUL_EFFECTIVE_EDIT_MIN:
        return True
    return (
        bool(score.get("single_segment_numeric_typo"))
        and int(score.get("common_prefix_segments") or 0) > 0
    )


def _emitted_pairs_from_audit(
    audit: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for mismatch in audit.get("mismatches") or []:
        if not isinstance(mismatch, dict):
            continue
        issue_type = str(mismatch.get("issue_type") or "")
        if issue_type == "same_type_wrong_locator":
            structured_identity = str(mismatch.get("structured_identity") or "")
            programmatic_identity = str(mismatch.get("programmatic_identity") or "")
            if structured_identity and programmatic_identity:
                pairs[(structured_identity, programmatic_identity)] = {
                    "result": "same_type_wrong_locator",
                    "score": mismatch.get("match_score") or {},
                    "structured_best_alternative_margin": mismatch.get(
                        "structured_best_alternative_margin"
                    ),
                    "programmatic_best_alternative_margin": mismatch.get(
                        "programmatic_best_alternative_margin"
                    ),
                }
            continue
        if issue_type == "ambiguous":
            for candidate_pair in mismatch.get("candidate_pairs") or []:
                if not isinstance(candidate_pair, dict):
                    continue
                structured_identity = str(
                    candidate_pair.get("structured_identity") or ""
                )
                programmatic_identity = str(
                    candidate_pair.get("programmatic_identity") or ""
                )
                if structured_identity and programmatic_identity:
                    pairs[(structured_identity, programmatic_identity)] = {
                        "result": "ambiguous",
                        "score": candidate_pair.get("score") or {},
                        "structured_best_alternative_margin": candidate_pair.get(
                            "structured_best_alternative_margin"
                        ),
                        "programmatic_best_alternative_margin": candidate_pair.get(
                            "programmatic_best_alternative_margin"
                        ),
                    }
    return pairs


def _risk_reasons(
    *,
    profile: SweepProfile,
    result: str,
    score: dict[str, Any],
    structured_margin: float | None,
    programmatic_margin: float | None,
    baseline_entry: dict[str, Any] | None,
) -> list[str]:
    reasons: list[str] = []
    if baseline_entry is None or baseline_entry.get("result") != result:
        if profile.config_id != baseline_profile().config_id:
            reasons.append("accepted_only_by_lenient_or_changed_from_baseline")

    composite = float(score.get("composite") or 0.0)
    effective_edit = float(score.get("effective_edit_ratio") or 0.0)
    if composite < profile.high_min_composite + NEAR_THRESHOLD_BAND:
        reasons.append("composite_near_high_threshold")
    if effective_edit < profile.high_min_edit + NEAR_THRESHOLD_BAND:
        reasons.append("edit_near_high_threshold")

    for label, margin in (
        ("low_structured_alternative_margin", structured_margin),
        ("low_programmatic_alternative_margin", programmatic_margin),
    ):
        if margin is not None and float(margin) < profile.margin_min + LOW_MARGIN_BAND:
            reasons.append(label)

    if not score.get("segment_count_match"):
        reasons.append("segment_count_mismatch")

    tail_delta = score.get("tail_numeric_delta")
    if isinstance(tail_delta, int) and tail_delta > 1:
        reasons.append("tail_numeric_delta_gt_1")

    if result == "ambiguous":
        reasons.append("ambiguous_component")
    return reasons


def _top_level_changes(
    structured_entry: dict[str, Any], programmatic_entry: dict[str, Any]
) -> bool:
    structured_segments = locator_segments(str(structured_entry.get("locator") or ""))
    programmatic_segments = locator_segments(
        str(programmatic_entry.get("locator") or "")
    )
    return bool(
        structured_segments
        and programmatic_segments
        and structured_segments[0] != programmatic_segments[0]
    )


def _review_row(
    *,
    report: ResolvedReport,
    statement: dict[str, Any],
    statement_index: int,
    profile: SweepProfile,
    case_kind: str,
    current_result: str,
    risk_reasons: list[str],
    structured_entry: dict[str, Any],
    programmatic_entry: dict[str, Any],
    score: dict[str, Any],
    structured_margin: float | None,
    programmatic_margin: float | None,
    baseline_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    structured_identity = _entry_identity(structured_entry)
    programmatic_identity = _entry_identity(programmatic_entry)
    return {
        "case_id": build_case_id(
            report.paper_id, statement_index, structured_identity, programmatic_identity
        ),
        "case_kind": case_kind,
        "risk_reasons": ";".join(risk_reasons),
        **profile.to_config_dict(),
        "paper_id": report.paper_id,
        "resolved_report_path": report.path,
        "statement_index": statement_index,
        "part_file": statement.get("part_file"),
        "part_statement_index": statement.get("part_statement_index"),
        "current_result": current_result,
        "baseline_result": baseline_entry.get("result") if baseline_entry else None,
        **_entry_fields("structured", structured_entry),
        **_entry_fields("programmatic", programmatic_entry),
        **_score_fields(score),
        "structured_best_alternative_margin": structured_margin,
        "programmatic_best_alternative_margin": programmatic_margin,
        "statement_excerpt": _excerpt(statement.get("statement")),
        "proof_excerpt": _excerpt(statement.get("proof")),
    }


def _one_sided_review_row(
    *,
    report: ResolvedReport,
    statement: dict[str, Any],
    statement_index: int,
    profile: SweepProfile,
    unmatched_kind: str,
    entry: dict[str, Any],
) -> dict[str, Any]:
    identity = _entry_identity(entry)
    side = unmatched_kind.removesuffix("_only")
    structured_fields = {key: "" for key in _entry_fields("structured", {})}
    programmatic_fields = {key: "" for key in _entry_fields("programmatic", {})}
    return {
        "case_id": build_one_sided_case_id(
            unmatched_kind, report.paper_id, statement_index, identity
        ),
        "case_kind": f"{unmatched_kind}_unmatched",
        "risk_reasons": f"{unmatched_kind}_unmatched",
        **profile.to_config_dict(),
        "paper_id": report.paper_id,
        "resolved_report_path": report.path,
        "statement_index": statement_index,
        "part_file": statement.get("part_file"),
        "part_statement_index": statement.get("part_statement_index"),
        "unmatched_side": side,
        "current_result": unmatched_kind,
        "baseline_result": None,
        **structured_fields,
        **programmatic_fields,
        **_entry_fields(side, entry),
        **_score_fields({}),
        "structured_best_alternative_margin": None,
        "programmatic_best_alternative_margin": None,
        "statement_excerpt": _excerpt(statement.get("statement")),
        "proof_excerpt": _excerpt(statement.get("proof")),
    }


def _one_sided_review_rows_from_audit(
    *,
    report: ResolvedReport,
    statement: dict[str, Any],
    statement_index: int,
    profile: SweepProfile,
    audit: dict[str, Any],
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    entries_by_identity = {
        _entry_identity(entry): entry
        for entry in [*structured_entries, *programmatic_entries]
        if _entry_identity(entry)
    }
    rows: list[dict[str, Any]] = []
    for mismatch in audit.get("mismatches") or []:
        if not isinstance(mismatch, dict):
            continue
        issue_type = str(mismatch.get("issue_type") or "")
        if issue_type == "structured_only":
            unmatched_kind = "structured_only"
            identity = str(mismatch.get("structured_identity") or "")
        elif issue_type == "programmatic_only":
            unmatched_kind = "programmatic_only"
            identity = str(mismatch.get("programmatic_identity") or "")
        else:
            continue
        entry = entries_by_identity.get(identity)
        if entry is None:
            continue
        rows.append(
            _one_sided_review_row(
                report=report,
                statement=statement,
                statement_index=statement_index,
                profile=profile,
                unmatched_kind=unmatched_kind,
                entry=entry,
            )
        )
    return rows


def _collect_statement_review_rows(
    *,
    report: ResolvedReport,
    statement: dict[str, Any],
    statement_index: int,
    profile: SweepProfile,
    statement_evaluation: StatementReferenceReviewEvaluation,
    baseline_lookup: AcceptedLookup,
) -> tuple[list[dict[str, Any]], set[str], AcceptedLookup]:
    edge_by_pair = {
        (
            _entry_identity(edge["structured_entry"]),
            _entry_identity(edge["programmatic_entry"]),
        ): edge
        for edge in statement_evaluation.candidate_edges
    }

    rows: list[dict[str, Any]] = []
    accepted_case_ids: set[str] = set()
    accepted_lookup: AcceptedLookup = {}
    for pair_key, emitted in statement_evaluation.emitted_pairs.items():
        structured_identity, programmatic_identity = pair_key
        case_id = build_case_id(
            report.paper_id, statement_index, structured_identity, programmatic_identity
        )
        accepted_case_ids.add(case_id)
        accepted_lookup[
            _pair_key(
                report.paper_id,
                statement_index,
                structured_identity,
                programmatic_identity,
            )
        ] = _accepted_lookup_entry(
            paper_id=report.paper_id,
            statement_index=statement_index,
            structured_identity=structured_identity,
            programmatic_identity=programmatic_identity,
            result=emitted.get("result"),
        )

        edge = edge_by_pair.get(pair_key)
        if edge is None:
            continue
        baseline_entry = baseline_lookup.get(
            _pair_key(
                report.paper_id,
                statement_index,
                structured_identity,
                programmatic_identity,
            )
        )
        structured_margin = emitted.get("structured_best_alternative_margin")
        programmatic_margin = emitted.get("programmatic_best_alternative_margin")
        score = emitted.get("score") or edge["score"]
        reasons = _risk_reasons(
            profile=profile,
            result=str(emitted.get("result") or ""),
            score=score,
            structured_margin=structured_margin,
            programmatic_margin=programmatic_margin,
            baseline_entry=baseline_entry,
        )
        if _top_level_changes(edge["structured_entry"], edge["programmatic_entry"]):
            reasons.append("top_level_locator_segment_changed")
        if reasons:
            rows.append(
                _review_row(
                    report=report,
                    statement=statement,
                    statement_index=statement_index,
                    profile=profile,
                    case_kind="false_positive",
                    current_result=str(emitted.get("result") or ""),
                    risk_reasons=reasons,
                    structured_entry=edge["structured_entry"],
                    programmatic_entry=edge["programmatic_entry"],
                    score=score,
                    structured_margin=structured_margin,
                    programmatic_margin=programmatic_margin,
                    baseline_entry=baseline_entry,
                )
            )

    for pair_key, edge in edge_by_pair.items():
        if pair_key in statement_evaluation.emitted_pairs:
            continue
        structured_identity, programmatic_identity = pair_key
        baseline_entry = baseline_lookup.get(
            _pair_key(
                report.paper_id,
                statement_index,
                structured_identity,
                programmatic_identity,
            )
        )
        reasons = ["unmatched_meaningful_candidate"]
        if _top_level_changes(edge["structured_entry"], edge["programmatic_entry"]):
            reasons.append("top_level_locator_segment_changed")
        rows.append(
            _review_row(
                report=report,
                statement=statement,
                statement_index=statement_index,
                profile=profile,
                case_kind="false_negative",
                current_result="not_paired",
                risk_reasons=reasons,
                structured_entry=edge["structured_entry"],
                programmatic_entry=edge["programmatic_entry"],
                score=edge["score"],
                structured_margin=edge.get("structured_best_alternative_margin"),
                programmatic_margin=edge.get("programmatic_best_alternative_margin"),
                baseline_entry=baseline_entry,
            )
        )

    rows.extend(
        _one_sided_review_rows_from_audit(
            report=report,
            statement=statement,
            statement_index=statement_index,
            profile=profile,
            audit=statement_evaluation.reference_audit,
            structured_entries=statement_evaluation.structured_entries,
            programmatic_entries=statement_evaluation.programmatic_entries,
        )
    )

    return rows, accepted_case_ids, accepted_lookup


def _evaluate_report(
    report: ResolvedReport,
    profile: SweepProfile,
    baseline_lookup: AcceptedLookup,
) -> tuple[Counter[str], list[dict[str, Any]], set[str], AcceptedLookup, int]:
    totals: Counter[str] = Counter()
    review_rows: list[dict[str, Any]] = []
    accepted_case_ids: set[str] = set()
    accepted_lookup: AcceptedLookup = {}

    for fallback, statement in enumerate(report.statements):
        statement_evaluation = _evaluate_statement_for_review(statement, profile)
        audit = statement_evaluation.reference_audit
        for key in SUMMARY_KEYS:
            totals[key] += int(audit.get(key, 0) or 0)
        statement_index = _statement_index(statement, fallback)
        rows, statement_cases, statement_lookup = _collect_statement_review_rows(
            report=report,
            statement=statement,
            statement_index=statement_index,
            profile=profile,
            statement_evaluation=statement_evaluation,
            baseline_lookup=baseline_lookup,
        )
        review_rows.extend(rows)
        accepted_case_ids.update(statement_cases)
        accepted_lookup.update(statement_lookup)

    return (
        totals,
        review_rows,
        accepted_case_ids,
        accepted_lookup,
        len(report.statements),
    )


def build_accepted_lookup(
    reports: list[ResolvedReport],
    profile: SweepProfile,
) -> AcceptedLookup:
    lookup: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for report in reports:
        for fallback, statement in enumerate(report.statements):
            statement_evaluation = _evaluate_statement_for_review(statement, profile)
            statement_index = _statement_index(statement, fallback)
            for (
                structured_identity,
                programmatic_identity,
            ), emitted in statement_evaluation.emitted_pairs.items():
                lookup[
                    _pair_key(
                        report.paper_id,
                        statement_index,
                        structured_identity,
                        programmatic_identity,
                    )
                ] = _accepted_lookup_entry(
                    paper_id=report.paper_id,
                    statement_index=statement_index,
                    structured_identity=structured_identity,
                    programmatic_identity=programmatic_identity,
                    result=emitted.get("result"),
                )
    return lookup


def compute_labeled_metrics(
    labels: dict[str, LabelRecord], accepted_case_ids: set[str]
) -> LabeledMetrics:
    if not labels:
        return LabeledMetrics()

    positive_structured: set[tuple[str, int, str]] = set()
    correct_case_by_structured: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    for record in labels.values():
        if not record.structured_identity or not record.programmatic_identity:
            continue
        structured_key = (
            record.paper_id,
            record.statement_index,
            record.structured_identity,
        )
        if record.label == "correct_pair":
            positive_structured.add(structured_key)
            correct_case_by_structured[structured_key].add(record.case_id)
        elif record.label == "should_pair_different_reference":
            positive_structured.add(structured_key)

    true_positive = 0
    false_positive = 0
    for case_id in accepted_case_ids:
        record = labels.get(case_id)
        if record is None:
            continue
        if not record.structured_identity or not record.programmatic_identity:
            continue
        if record.label == "correct_pair":
            true_positive += 1
        elif record.label in {
            "should_pair_different_reference",
            "should_remain_separate",
            "bad_programmatic_reference",
        }:
            false_positive += 1

    false_negative = 0
    for structured_key in positive_structured:
        correct_cases = correct_case_by_structured.get(structured_key, set())
        if not correct_cases or accepted_case_ids.isdisjoint(correct_cases):
            false_negative += 1

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    f1 = None
    if precision is not None and recall is not None:
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
    return LabeledMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=round(precision, 6) if precision is not None else None,
        recall=round(recall, 6) if recall is not None else None,
        f1=round(f1, 6) if f1 is not None else None,
    )


def evaluate_profile(
    reports: list[ResolvedReport],
    profile: SweepProfile,
    labels: dict[str, LabelRecord],
    *,
    baseline_lookup: AcceptedLookup | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str]]:
    result = evaluate_profile_with_accepted_lookup(
        reports,
        profile,
        labels,
        baseline_lookup=baseline_lookup,
    )
    return result[0], result[1], result[2]


def evaluate_profile_with_accepted_lookup(
    reports: list[ResolvedReport],
    profile: SweepProfile,
    labels: dict[str, LabelRecord],
    *,
    baseline_lookup: AcceptedLookup | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str], AcceptedLookup]:
    baseline_lookup = baseline_lookup or {}
    totals: Counter[str] = Counter()
    review_rows: list[dict[str, Any]] = []
    accepted_case_ids: set[str] = set()
    accepted_lookup: AcceptedLookup = {}
    statements_total = 0

    for report in reports:
        (
            report_totals,
            report_rows,
            report_cases,
            report_lookup,
            report_statement_count,
        ) = _evaluate_report(
            report,
            profile,
            baseline_lookup,
        )
        totals.update(report_totals)
        review_rows.extend(report_rows)
        accepted_case_ids.update(report_cases)
        accepted_lookup.update(report_lookup)
        statements_total += report_statement_count

    comparable_total = sum(
        totals[key]
        for key in SUMMARY_KEYS
        if key
        not in {"programmatic_reference_total", "structured_comparable_reference_total"}
    )
    labeled_metrics = compute_labeled_metrics(labels, accepted_case_ids)
    row = {
        **profile.to_config_dict(),
        "reports_total": len(reports),
        "statements_total": statements_total,
        "comparable_total": comparable_total,
        **{key: totals.get(key, 0) for key in SUMMARY_KEYS},
        **labeled_metrics.to_summary_fields(),
        "is_recommended": False,
    }
    return row, review_rows, accepted_case_ids, accepted_lookup


def _init_profile_worker(
    reports: list[ResolvedReport],
    labels: dict[str, LabelRecord],
    baseline_lookup: AcceptedLookup,
) -> None:
    global _WORKER_REPORTS, _WORKER_LABELS, _WORKER_BASELINE_LOOKUP
    _WORKER_REPORTS = reports
    _WORKER_LABELS = labels
    _WORKER_BASELINE_LOOKUP = baseline_lookup


def _evaluate_profile_worker(
    index_and_profile: tuple[int, SweepProfile],
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    index, profile = index_and_profile
    row, review_rows, _ = evaluate_profile(
        _WORKER_REPORTS,
        profile,
        _WORKER_LABELS,
        baseline_lookup=_WORKER_BASELINE_LOOKUP,
    )
    return index, row, review_rows


def load_label_records(path: Path | None) -> dict[str, LabelRecord]:
    if path is None or not path.exists():
        return {}

    records: dict[str, LabelRecord] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            case_id = str(row.get("case_id") or "").strip()
            label = str(row.get("label") or "").strip()
            if not case_id or label not in VALID_REVIEW_LABELS:
                continue
            try:
                statement_index = int(row.get("statement_index") or 0)
            except ValueError:
                continue
            records[case_id] = LabelRecord(
                case_id=case_id,
                paper_id=str(row.get("paper_id") or "").strip(),
                statement_index=statement_index,
                structured_identity=str(row.get("structured_identity") or "").strip(),
                programmatic_identity=str(
                    row.get("programmatic_identity") or ""
                ).strip(),
                label=label,
            )
    return records


def _label_stub(review_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": review_row.get("case_id"),
        "paper_id": review_row.get("paper_id"),
        "statement_index": review_row.get("statement_index"),
        "structured_identity": review_row.get("structured_identity"),
        "programmatic_identity": review_row.get("programmatic_identity"),
        "label": "",
        "reviewer": "",
        "notes": "",
        "updated_at_utc": "",
    }


def sync_review_labels(path: Path, review_rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_case_ids: set[str] = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            existing_case_ids = {
                str(row.get("case_id") or "").strip()
                for row in csv.DictReader(handle)
                if str(row.get("case_id") or "").strip()
            }

    unique_cases: dict[str, dict[str, Any]] = {}
    for row in review_rows:
        case_id = str(row.get("case_id") or "")
        if case_id and case_id not in unique_cases:
            unique_cases[case_id] = row

    missing_rows = [
        row
        for case_id, row in sorted(unique_cases.items())
        if case_id not in existing_case_ids
    ]
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=REVIEW_LABEL_FIELDS, extrasaction="ignore"
            )
            writer.writeheader()
            for row in missing_rows:
                writer.writerow(_label_stub(row))
        return

    if missing_rows:
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=REVIEW_LABEL_FIELDS, extrasaction="ignore"
            )
            for row in missing_rows:
                writer.writerow(_label_stub(row))


def _config_distance_from_baseline(row: dict[str, Any]) -> float:
    return (
        abs(float(row["ambig_min_composite"]) - BASELINE_AMBIG_MIN_COMPOSITE)
        + abs(float(row["ambig_min_edit"]) - BASELINE_AMBIG_MIN_EDIT)
        + abs(float(row["high_min_composite"]) - BASELINE_HIGH_MIN_COMPOSITE)
        + abs(float(row["high_min_edit"]) - BASELINE_HIGH_MIN_EDIT)
        + abs(float(row["margin_min"]) - BASELINE_MARGIN_MIN)
    )


def choose_recommended_config(rows: list[dict[str, Any]]) -> str | None:
    labeled_rows = [row for row in rows if row.get("labeled_f1") is not None]
    if not labeled_rows:
        return None

    best = max(
        labeled_rows,
        key=lambda row: (
            float(row["labeled_f1"]),
            -int(row["labeled_false_positive"]),
            -int(row["ambiguous_total"]),
            -(int(row["structured_only_total"]) + int(row["programmatic_only_total"])),
            -_config_distance_from_baseline(row),
        ),
    )
    return str(best["config_id"])


def _with_deltas(
    rows: list[dict[str, Any]], baseline_row: dict[str, Any]
) -> list[dict[str, Any]]:
    for row in rows:
        row["delta_exact_match_total"] = int(row.get("exact_match_total", 0)) - int(
            baseline_row.get("exact_match_total", 0)
        )
        row["delta_same_type_wrong_locator_total"] = int(
            row.get("same_type_wrong_locator_total", 0)
        ) - int(baseline_row.get("same_type_wrong_locator_total", 0))
        row["delta_ambiguous_total"] = int(row.get("ambiguous_total", 0)) - int(
            baseline_row.get("ambiguous_total", 0)
        )
        row["delta_structured_only_total"] = int(
            row.get("structured_only_total", 0)
        ) - int(baseline_row.get("structured_only_total", 0))
        row["delta_programmatic_only_total"] = int(
            row.get("programmatic_only_total", 0)
        ) - int(baseline_row.get("programmatic_only_total", 0))
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: "" if row.get(key) is None else row.get(key)
                    for key in fieldnames
                }
            )


def parse_float_values(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def _parse_float_values(raw: str) -> list[float]:
    return parse_float_values(raw)


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep reference-audit fuzzy locator parameters."
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=PROCESSED_OUTPUT_ROOT / "1-100"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPORTS_ROOT / "reference_audit" / "fuzzy_sweep",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument("--report-name", default="resolved_statements.json")
    parser.add_argument(
        "--ambig-min-composite-values",
        default=",".join(str(v) for v in DEFAULT_AMBIG_MIN_COMPOSITE_VALUES),
    )
    parser.add_argument(
        "--ambig-min-edit-values",
        default=",".join(str(v) for v in DEFAULT_AMBIG_MIN_EDIT_VALUES),
    )
    parser.add_argument(
        "--high-min-composite-values",
        default=",".join(str(v) for v in DEFAULT_HIGH_MIN_COMPOSITE_VALUES),
    )
    parser.add_argument(
        "--high-min-edit-values",
        default=",".join(str(v) for v in DEFAULT_HIGH_MIN_EDIT_VALUES),
    )
    parser.add_argument(
        "--margin-min-values",
        default=",".join(str(v) for v in DEFAULT_MARGIN_MIN_VALUES),
    )
    parser.add_argument("--max-profiles", type=int, default=None)
    parser.add_argument("--limit-reports", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or _utc_run_id()
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    labels_path = args.labels_csv or output_dir / "review_labels.csv"
    labels = load_label_records(labels_path)
    model = args.model.strip() or None
    reports = load_resolved_reports(
        args.processed_dir, model=model, report_name=args.report_name
    )
    if args.limit_reports is not None:
        reports = reports[: args.limit_reports]

    baseline = baseline_profile()
    baseline_row, baseline_review_rows, _, baseline_lookup = (
        evaluate_profile_with_accepted_lookup(reports, baseline, labels)
    )

    profiles = iter_sweep_profiles(
        parse_float_values(args.ambig_min_composite_values),
        parse_float_values(args.ambig_min_edit_values),
        parse_float_values(args.high_min_composite_values),
        parse_float_values(args.high_min_edit_values),
        parse_float_values(args.margin_min_values),
        max_profiles=args.max_profiles,
    )

    rows_by_index: dict[int, dict[str, Any]] = {}
    review_rows: list[dict[str, Any]] = list(baseline_review_rows)
    seen_profile_ids: set[str] = set()
    worker_jobs: list[tuple[int, SweepProfile]] = []
    for index, profile in enumerate(profiles):
        if profile.config_id == baseline.config_id:
            rows_by_index[index] = dict(baseline_row)
        else:
            worker_jobs.append((index, profile))
        seen_profile_ids.add(profile.config_id)

    workers = max(1, int(args.workers or 1))
    if workers == 1 or len(worker_jobs) <= 1:
        for index, profile in worker_jobs:
            row, profile_review_rows, _ = evaluate_profile(
                reports,
                profile,
                labels,
                baseline_lookup=baseline_lookup,
            )
            rows_by_index[index] = row
            review_rows.extend(profile_review_rows)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_profile_worker,
            initargs=(reports, labels, baseline_lookup),
        ) as executor:
            futures = [
                executor.submit(_evaluate_profile_worker, job) for job in worker_jobs
            ]
            for future in as_completed(futures):
                index, row, profile_review_rows = future.result()
                rows_by_index[index] = row
                review_rows.extend(profile_review_rows)

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    if baseline.config_id not in seen_profile_ids:
        rows.insert(0, dict(baseline_row))

    _with_deltas(rows, baseline_row)
    recommended_config_id = choose_recommended_config(rows)
    for row in rows:
        row["is_recommended"] = row["config_id"] == recommended_config_id

    _write_csv(output_dir / "sweep_summary.csv", SUMMARY_FIELDS, rows)
    _write_csv(output_dir / "review_queue.csv", REVIEW_QUEUE_FIELDS, review_rows)
    sync_review_labels(output_dir / "review_labels.csv", review_rows)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "processed_dir": str(args.processed_dir),
            "model": model,
            "report_name": args.report_name,
            "report_count": len(reports),
        },
        "baseline_config_id": baseline.config_id,
        "recommended_config_id": recommended_config_id,
        "label_source": str(labels_path) if labels_path.exists() else None,
        "valid_review_labels": sorted(VALID_REVIEW_LABELS),
        "outputs": {
            "sweep_summary_csv": str(output_dir / "sweep_summary.csv"),
            "review_queue_csv": str(output_dir / "review_queue.csv"),
            "review_labels_csv": str(output_dir / "review_labels.csv"),
        },
        "summaries": rows,
    }
    (output_dir / "sweep_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> int:
    args = build_parser().parse_args()
    if not args.processed_dir.exists():
        print(f"Error: processed dir not found: {args.processed_dir}")
        return 1

    payload = run_sweep(args)
    outputs = payload["outputs"]
    print(
        f"Evaluated {len(payload['summaries'])} profile(s) over "
        f"{payload['dataset']['report_count']} resolved report(s) with {max(1, int(args.workers or 1))} worker(s)."
    )
    if payload["recommended_config_id"]:
        print(f"Recommended config from labels: {payload['recommended_config_id']}")
    print(f"Wrote: {outputs['sweep_summary_csv']}")
    print(f"Wrote: {outputs['review_queue_csv']}")
    print(f"Wrote: {outputs['review_labels_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
