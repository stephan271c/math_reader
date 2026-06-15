#!/usr/bin/env python3
"""Evaluate gold-facing reference metrics for structured + programmatic refs.

This analysis reuses existing GLM statement outputs and verifier reports. It does
not call any LLMs. For each resolved statement it keeps the structured references
already emitted by the LLM and appends deterministic programmatic references
whose comparable signatures are not already present. The unioned references are
then resolved and scored against TeX-derived gold references.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from project_paths import DATA_ROOT, PROCESSED_OUTPUT_ROOT, REPORTS_ROOT

from doc_processing.references.resolver import resolve_references
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit import (
    audit_references_for_statement,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.comparable_entries import (
    expand_comparable_entries,
)
from .statement_verifier.io import load_candidates, load_gold_paper
from .statement_verifier.reference_analysis import analyze_references
from .statement_verifier.types import (
    CandidateReport,
    CoverageMetrics,
    MatchResult,
    ParseabilityError,
)

METRIC_KEYS = (
    "statements_total",
    "statements_with_gold_refs",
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

SUMMARY_CSV_FIELDS = (
    "run_id",
    "generated_at_utc",
    "processed_root",
    "data_root",
    "model",
    "reports_discovered",
    "reports_included",
    "reports_skipped",
    *METRIC_KEYS,
    "mention_precision",
    "mention_recall",
    "mention_f1",
    "link_precision",
    "link_recall",
    "link_f1",
    "structured_refs_total",
    "programmatic_refs_total",
    "programmatic_refs_added_total",
)

_JSON_LOAD_FAILED = object()


def _empty_metrics() -> Counter[str]:
    return Counter({key: 0 for key in METRIC_KEYS})


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 1.0


def _precision(tp: int, fp: int) -> float:
    return _rate(tp, tp + fp)


def _recall(tp: int, fn: int) -> float:
    return _rate(tp, tp + fn)


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 6)


def _default_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"reference_union_verifier_{timestamp}"


def _discover_reports(processed_root: Path, *, model: str) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("verification_report.json")
        if path.is_file()
        and path.parent.name == model
        and path.parent.parent.name == "llm_output"
    )


def _paper_context_from_report(
    report_path: Path, *, processed_root: Path
) -> tuple[str, str]:
    rel = report_path.relative_to(processed_root)
    if len(rel.parts) < 7:
        raise ValueError(f"unexpected report path shape: {report_path}")
    bucket = rel.parts[0]
    paper_id = rel.parts[1]
    return bucket, paper_id


def _candidate_report(payload: dict[str, Any] | None) -> CandidateReport | None:
    if not isinstance(payload, dict):
        return None
    metrics = payload.get("metrics")
    return CandidateReport(
        part_file=str(payload.get("part_file") or ""),
        part_number=int(payload.get("part_number") or 0),
        index_in_part=int(payload.get("index_in_part") or 0),
        global_index=int(payload.get("global_index") or 0),
        type=str(payload.get("type") or ""),
        excerpt=str(payload.get("excerpt") or ""),
        metrics=dict(metrics) if isinstance(metrics, dict) else {},
    )


def _coverage_metrics(payload: dict[str, Any] | None) -> CoverageMetrics | None:
    if not isinstance(payload, dict):
        return None
    return CoverageMetrics(
        token_recall=float(payload.get("token_recall") or 0.0),
        token_precision=float(payload.get("token_precision") or 0.0),
        accepted_by=str(payload.get("accepted_by") or ""),
    )


def _matches_from_report(payload: dict[str, Any]) -> list[MatchResult]:
    matches: list[MatchResult] = []
    for item in payload.get("matches") or []:
        if not isinstance(item, dict):
            continue
        matches.append(
            MatchResult(
                gold_index=int(item.get("gold_index") or 0),
                gold_type=str(item.get("gold_type") or ""),
                gold_label=item.get("gold_label")
                if isinstance(item.get("gold_label"), str)
                else None,
                gold_line_number=item.get("gold_line_number")
                if isinstance(item.get("gold_line_number"), int)
                else None,
                gold_excerpt=str(item.get("gold_excerpt") or ""),
                result=item.get("result") or "missing",
                reason=str(item.get("reason") or ""),
                match_quality=item.get("match_quality") or "none",
                coverage_metrics=_coverage_metrics(item.get("coverage_metrics")),
                recovered_out_of_window=bool(item.get("recovered_out_of_window")),
                best_same_type_candidate=_candidate_report(
                    item.get("best_same_type_candidate")
                ),
                best_cross_type_candidate=_candidate_report(
                    item.get("best_cross_type_candidate")
                ),
            )
        )
    return matches


def _reference_signatures(refs: list[dict[str, Any]], *, origin: str) -> set[str]:
    return {
        str(entry.get("signature"))
        for entry in expand_comparable_entries(refs, origin=origin)
        if entry.get("signature")
    }


def _union_references_for_statement(
    statement: dict[str, Any],
) -> tuple[list[Any], int, int, int]:
    structured_refs = [
        deepcopy(ref)
        for ref in statement.get("references") or []
        if isinstance(ref, dict)
    ]
    programmatic_refs = statement.get("programmatic_references")
    if not isinstance(programmatic_refs, list):
        programmatic_refs, _audit = audit_references_for_statement(
            statement, structured_refs
        )

    seen_signatures = _reference_signatures(structured_refs, origin="structured")
    union_refs: list[Any] = list(structured_refs)
    added = 0

    for ref in programmatic_refs:
        if not isinstance(ref, dict):
            continue
        ref_copy = deepcopy(ref)
        signatures = _reference_signatures([ref_copy], origin="programmatic")
        if signatures and signatures.issubset(seen_signatures):
            continue
        union_refs.append(ref_copy)
        added += 1
        seen_signatures.update(signatures)

    return union_refs, len(structured_refs), len(programmatic_refs), added


def _build_union_statements(
    resolved_payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    raw_statements = resolved_payload.get("statements")
    if not isinstance(raw_statements, list):
        raise ValueError("resolved payload has no statements list")

    stats: Counter[str] = Counter()
    statements = deepcopy(raw_statements)
    for statement in statements:
        if not isinstance(statement, dict):
            continue
        union_refs, structured_count, programmatic_count, added_count = (
            _union_references_for_statement(statement)
        )
        statement["references"] = union_refs
        stats["structured_refs_total"] += structured_count
        stats["programmatic_refs_total"] += programmatic_count
        stats["programmatic_refs_added_total"] += added_count

    return statements, stats


def _resolved_data_from_union_statements(
    *,
    statements: list[dict[str, Any]],
    candidates: list[Any],
    report_path: Path,
) -> dict[str, Any]:
    tuple_to_candidate_global: dict[tuple[str, int], int] = {
        (candidate.part_file, candidate.index_in_part): candidate.global_index
        for candidate in candidates
    }
    candidate_global_to_statement: dict[int, dict[str, Any]] = {}
    resolved_index_to_candidate_global: dict[int, int] = {}
    part_tuple_to_statement: dict[tuple[str, int], dict[str, Any]] = {}

    for statement in statements:
        part_file = statement.get("part_file")
        part_index = statement.get("part_statement_index")
        if not isinstance(part_file, str) or not isinstance(part_index, int):
            continue

        part_key = (part_file, part_index)
        part_tuple_to_statement[part_key] = statement
        candidate_global = tuple_to_candidate_global.get(part_key)
        if (
            candidate_global is not None
            and candidate_global not in candidate_global_to_statement
        ):
            candidate_global_to_statement[candidate_global] = statement

        resolved_index = statement.get("index")
        if isinstance(resolved_index, int) and candidate_global is not None:
            resolved_index_to_candidate_global[resolved_index] = candidate_global

    return {
        "report_path": str(report_path),
        "candidate_global_to_statement": candidate_global_to_statement,
        "resolved_index_to_candidate_global": resolved_index_to_candidate_global,
        "part_tuple_to_statement": part_tuple_to_statement,
    }


def _copy_resolved_references_by_index(
    *,
    evaluation_statements: list[dict[str, Any]],
    resolved_statements: list[dict[str, Any]],
) -> None:
    resolved_references_by_index = {
        statement["index"]: statement.get("references", [])
        for statement in resolved_statements
        if isinstance(statement.get("index"), int)
    }

    for statement in evaluation_statements:
        statement_index = statement.get("index")
        if not isinstance(statement_index, int):
            continue
        if statement_index not in resolved_references_by_index:
            continue
        statement["references"] = resolved_references_by_index[statement_index]


def _add_metrics(target: Counter[str], metrics: dict[str, Any]) -> None:
    for key in METRIC_KEYS:
        target[key] += int(metrics.get(key, 0) or 0)


def _add_nested_metrics(
    target: defaultdict[str, Counter[str]], rows: dict[str, Any]
) -> None:
    for name, metrics in rows.items():
        if isinstance(metrics, dict):
            _add_metrics(target[str(name)], metrics)


def _summary_rates(totals: dict[str, int]) -> dict[str, float]:
    mention_precision = _precision(totals["found_total"], totals["extra_total"])
    mention_recall = _recall(totals["found_total"], totals["missing_total"])
    link_precision = _precision(
        totals["correct_link_total"], totals["extra_pred_link_total"]
    )
    link_recall = _recall(totals["correct_link_total"], totals["missing_link_total"])
    return {
        "mention_precision": mention_precision,
        "mention_recall": mention_recall,
        "mention_f1": _f1(mention_precision, mention_recall),
        "link_precision": link_precision,
        "link_recall": link_recall,
        "link_f1": _f1(link_precision, link_recall),
    }


def _load_json_for_evaluation(
    path: Path,
    *,
    skipped_reasons: Counter[str],
    unreadable_reason: str,
    malformed_reason: str,
) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        skipped_reasons[unreadable_reason] += 1
        return _JSON_LOAD_FAILED
    except json.JSONDecodeError:
        skipped_reasons[malformed_reason] += 1
        return _JSON_LOAD_FAILED


def _load_gold_paper_for_evaluation(
    statements_path: Path,
    *,
    skipped_reasons: Counter[str],
) -> Any | None:
    try:
        return load_gold_paper(statements_path)
    except OSError:
        skipped_reasons["unreadable_gold_statements"] += 1
        return None
    except json.JSONDecodeError:
        skipped_reasons["malformed_gold_statements_json"] += 1
        return None
    except ParseabilityError:
        skipped_reasons["invalid_gold_statement_schema"] += 1
        return None


def evaluate_reports(
    report_paths: list[Path],
    *,
    data_root: Path,
    processed_root: Path,
    model: str,
    run_id: str,
    skip_unexpected_errors: bool = False,
) -> dict[str, Any]:
    totals = _empty_metrics()
    by_kind: defaultdict[str, Counter[str]] = defaultdict(_empty_metrics)
    by_result_bucket: defaultdict[str, Counter[str]] = defaultdict(_empty_metrics)
    skipped_reasons: Counter[str] = Counter()
    included: list[str] = []
    union_stats: Counter[str] = Counter()

    for report_path in report_paths:
        try:
            bucket, paper_id = _paper_context_from_report(
                report_path, processed_root=processed_root
            )
            statements_path = data_root / bucket / paper_id / "statements.json"
            if not statements_path.exists():
                skipped_reasons["missing_gold_statements"] += 1
                continue

            report_payload = _load_json_for_evaluation(
                report_path,
                skipped_reasons=skipped_reasons,
                unreadable_reason="unreadable_report_json",
                malformed_reason="malformed_report_json",
            )
            if report_payload is _JSON_LOAD_FAILED:
                continue
            matches = _matches_from_report(report_payload)

            model_dir = report_path.parent
            resolved_path = model_dir / "resolved_statements.json"
            if not resolved_path.exists():
                skipped_reasons["missing_resolved_statements"] += 1
                continue
            resolved_payload = _load_json_for_evaluation(
                resolved_path,
                skipped_reasons=skipped_reasons,
                unreadable_reason="unreadable_resolved_json",
                malformed_reason="malformed_resolved_json",
            )
            if resolved_payload is _JSON_LOAD_FAILED:
                continue
            statements, paper_union_stats = _build_union_statements(resolved_payload)

            candidates, parse_errors, _file_count, _parse_warnings = load_candidates(
                [model_dir]
            )
            if parse_errors:
                skipped_reasons["candidate_parse_errors"] += 1
                continue

            resolution = resolve_references(
                statements,
                bbox_index=None,
                link_equation_bboxes=False,
                bbox_near_window=40,
                bbox_global_fallback=True,
                bbox_anchor_topk=3,
            )
            _copy_resolved_references_by_index(
                evaluation_statements=statements,
                resolved_statements=resolution.statements,
            )

            resolved_data = _resolved_data_from_union_statements(
                statements=statements,
                candidates=candidates,
                report_path=resolved_path,
            )
            gold_paper = _load_gold_paper_for_evaluation(
                statements_path, skipped_reasons=skipped_reasons
            )
            if gold_paper is None:
                continue
            reference_report, _per_statement = analyze_references(
                gold_paper=gold_paper,
                matches=matches,
                resolved_data=resolved_data,
                unavailable_reason=None,
                include_diagnostics=False,
            )
            if reference_report.summary is None:
                skipped_reasons["reference_report_missing_summary"] += 1
                continue

            summary_dict = reference_report.summary.to_dict()
            _add_metrics(totals, summary_dict)
            _add_nested_metrics(by_kind, reference_report.by_kind)
            _add_nested_metrics(by_result_bucket, reference_report.by_result_bucket)
            union_stats.update(paper_union_stats)
            included.append(str(report_path))
        except Exception as exc:  # noqa: BLE001
            if skip_unexpected_errors:
                skipped_reasons[f"error:{type(exc).__name__}"] += 1
                continue
            raise RuntimeError(
                f"Failed to evaluate union reference report: {report_path}"
            ) from exc

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    totals_dict = dict(totals)
    return {
        "run_id": run_id,
        "generated_at_utc": generated_at,
        "processed_root": str(processed_root),
        "data_root": str(data_root),
        "model": model,
        "reports_discovered": len(report_paths),
        "reports_included": len(included),
        "reports_skipped": len(report_paths) - len(included),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "totals": totals_dict,
        **_summary_rates(totals_dict),
        "union_reference_counts": dict(union_stats),
        "by_kind": {name: dict(metrics) for name, metrics in sorted(by_kind.items())},
        "by_result_bucket": {
            name: dict(metrics) for name, metrics in sorted(by_result_bucket.items())
        },
        "included_reports": included,
    }


def _summary_csv_row(summary: dict[str, Any]) -> dict[str, Any]:
    row = {
        "run_id": summary["run_id"],
        "generated_at_utc": summary["generated_at_utc"],
        "processed_root": summary["processed_root"],
        "data_root": summary["data_root"],
        "model": summary["model"],
        "reports_discovered": summary["reports_discovered"],
        "reports_included": summary["reports_included"],
        "reports_skipped": summary["reports_skipped"],
        "mention_precision": summary["mention_precision"],
        "mention_recall": summary["mention_recall"],
        "mention_f1": summary["mention_f1"],
        "link_precision": summary["link_precision"],
        "link_recall": summary["link_recall"],
        "link_f1": summary["link_f1"],
    }
    for key in METRIC_KEYS:
        row[key] = summary["totals"].get(key, 0)
    union_counts = summary.get("union_reference_counts") or {}
    for key in (
        "structured_refs_total",
        "programmatic_refs_total",
        "programmatic_refs_added_total",
    ):
        row[key] = union_counts.get(key, 0)
    return row


def write_outputs(summary: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        writer.writerow(_summary_csv_row(summary))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate gold-facing reference metrics after unioning structured "
            "and programmatic references."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_OUTPUT_ROOT)
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPORTS_ROOT / "reference_union_verifier",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--skip-unexpected-errors",
        action="store_true",
        help="Skip reports that fail with unexpected local errors instead of failing fast.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_id = args.run_id or _default_run_id()
    report_paths = _discover_reports(args.processed_root, model=args.model)
    summary = evaluate_reports(
        report_paths,
        data_root=args.data_root,
        processed_root=args.processed_root,
        model=args.model,
        run_id=run_id,
        skip_unexpected_errors=args.skip_unexpected_errors,
    )
    output_dir = args.output_root / run_id
    write_outputs(summary, output_dir)
    print(f"Wrote: {output_dir / 'summary.json'}")
    print(
        "Summary:"
        f" reports_included={summary['reports_included']}"
        f" reports_skipped={summary['reports_skipped']}"
        f" mention_precision={summary['mention_precision']}"
        f" mention_recall={summary['mention_recall']}"
        f" mention_f1={summary['mention_f1']}"
        f" link_precision={summary['link_precision']}"
        f" link_recall={summary['link_recall']}"
        f" link_f1={summary['link_f1']}"
    )
    return 0 if summary["reports_skipped"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
