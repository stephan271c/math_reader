#!/usr/bin/env python3
"""Aggregate gold-vs-LLM reference metrics from verifier reports."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..workspace import (
    DEFAULT_PROCESSED_OUTPUT_ROOT,
    DEFAULT_REPORTS_ROOT,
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
    "model",
    "report_name",
    "reports_discovered",
    "reports_included",
    "reports_skipped",
    *METRIC_KEYS,
    "mention_gold_coverage",
    "link_gold_coverage",
)


def default_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"reference_gold_verifier_{timestamp}"


def discover_reports(
    processed_root: Path, *, model: str, report_name: str
) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob(report_name)
        if path.is_file()
        and path.parent.name == model
        and path.parent.parent.name == "llm_output"
    )


def _empty_metrics() -> Counter[str]:
    return Counter({key: 0 for key in METRIC_KEYS})


def _add_metrics(target: Counter[str], row: dict[str, Any]) -> None:
    for key in METRIC_KEYS:
        target[key] += int(row.get(key, 0) or 0)


def _add_nested_metrics(
    target: defaultdict[str, Counter[str]], rows: dict[str, Any]
) -> None:
    for name, metrics in rows.items():
        if not isinstance(metrics, dict):
            continue
        _add_metrics(target[str(name)], metrics)


def _gold_coverage(found: int, gold_total: int) -> float | None:
    """Return gold-denominator coverage, distinct from confusion-matrix recall."""

    return round(found / gold_total, 6) if gold_total else None


def aggregate_reports(
    report_paths: list[Path],
    *,
    processed_root: Path,
    model: str,
    report_name: str,
    run_id: str,
) -> dict[str, Any]:
    totals = _empty_metrics()
    by_kind: defaultdict[str, Counter[str]] = defaultdict(_empty_metrics)
    by_result_bucket: defaultdict[str, Counter[str]] = defaultdict(_empty_metrics)
    skipped_reasons: Counter[str] = Counter()
    included: list[str] = []

    for path in report_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            skipped_reasons[f"invalid_json:{type(exc).__name__}"] += 1
            continue

        reference_analysis = payload.get("reference_analysis")
        if not isinstance(reference_analysis, dict):
            skipped_reasons["missing_reference_analysis"] += 1
            continue
        if reference_analysis.get("status") != "ok":
            reason = str(reference_analysis.get("reason") or "status_not_ok")
            skipped_reasons[reason] += 1
            continue

        summary = reference_analysis.get("summary")
        if not isinstance(summary, dict):
            skipped_reasons["missing_reference_summary"] += 1
            continue

        included.append(str(path))
        _add_metrics(totals, summary)
        _add_nested_metrics(by_kind, reference_analysis.get("by_kind") or {})
        _add_nested_metrics(
            by_result_bucket, reference_analysis.get("by_result_bucket") or {}
        )

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    totals_dict = dict(totals)
    return {
        "run_id": run_id,
        "generated_at_utc": generated_at,
        "processed_root": str(processed_root),
        "model": model,
        "report_name": report_name,
        "reports_discovered": len(report_paths),
        "reports_included": len(included),
        "reports_skipped": len(report_paths) - len(included),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "totals": totals_dict,
        "mention_gold_coverage": _gold_coverage(
            totals["found_total"], totals["gold_total"]
        ),
        "link_gold_coverage": _gold_coverage(
            totals["correct_link_total"], totals["gold_link_total"]
        ),
        "by_kind": {name: dict(metrics) for name, metrics in sorted(by_kind.items())},
        "by_result_bucket": {
            name: dict(metrics) for name, metrics in sorted(by_result_bucket.items())
        },
        "included_reports": included,
    }


def summary_csv_row(summary: dict[str, Any]) -> dict[str, Any]:
    totals = summary["totals"]
    row = {
        "run_id": summary["run_id"],
        "generated_at_utc": summary["generated_at_utc"],
        "processed_root": summary["processed_root"],
        "model": summary["model"],
        "report_name": summary["report_name"],
        "reports_discovered": summary["reports_discovered"],
        "reports_included": summary["reports_included"],
        "reports_skipped": summary["reports_skipped"],
        "mention_gold_coverage": summary["mention_gold_coverage"],
        "link_gold_coverage": summary["link_gold_coverage"],
    }
    for key in METRIC_KEYS:
        row[key] = totals.get(key, 0)
    return row


def write_outputs(summary: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        writer.writerow(summary_csv_row(summary))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate gold-vs-LLM reference metrics from verifier reports"
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_OUTPUT_ROOT,
        help="Root processed_output directory",
    )
    parser.add_argument(
        "--model", default="GLM-5", help="Model directory under llm_output"
    )
    parser.add_argument(
        "--report-name",
        default="verification_report.json",
        help="Verifier report filename inside the model directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "reference_gold_verifier",
        help="Directory where run output directories are written",
    )
    parser.add_argument("--run-id", default=None, help="Output run id")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.processed_root.exists():
        print(f"Error: processed root not found: {args.processed_root}")
        return 1

    run_id = args.run_id or default_run_id()
    report_paths = discover_reports(
        args.processed_root, model=args.model, report_name=args.report_name
    )
    summary = aggregate_reports(
        report_paths,
        processed_root=args.processed_root,
        model=args.model,
        report_name=args.report_name,
        run_id=run_id,
    )
    output_dir = args.output_root / run_id
    write_outputs(summary, output_dir)
    print(f"Wrote: {output_dir / 'summary.json'}")
    print(f"Wrote: {output_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
