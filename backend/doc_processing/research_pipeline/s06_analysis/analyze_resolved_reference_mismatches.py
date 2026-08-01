#!/usr/bin/env python3
"""Aggregate structured/programmatic reference mismatch reports.

Resolved statement reports are treated as immutable analysis artifacts. This
script only totals their summary counters and mismatch records; it does not
re-resolve references or reinterpret comparable signatures.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from ..workspace import DEFAULT_PROCESSED_OUTPUT_ROOT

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


def _discover_resolved_reports(
    processed_dir: Path, model: str, report_name: str
) -> list[Path]:
    reports: list[Path] = []
    for path in processed_dir.rglob(report_name):
        if path.parent.name != model:
            continue
        if path.parent.parent.name != "llm_output":
            continue
        reports.append(path)
    return sorted(reports)


def _identity_category(signature: Any) -> str | None:
    if not isinstance(signature, str) or ":" not in signature:
        return None
    return signature.split(":", 1)[0]


def analyze(
    processed_dir: Path, *, model: str, report_name: str, top_n: int
) -> dict[str, Any]:
    """Summarize mismatch counters for one model's resolved reports."""

    reports = _discover_resolved_reports(processed_dir, model, report_name)

    totals: Counter[str] = Counter()
    issue_counts: Counter[str] = Counter()
    issue_category_counts: Counter[str] = Counter()
    structured_only_raw: Counter[str] = Counter()
    structured_only_identity: Counter[str] = Counter()
    programmatic_only_raw: Counter[str] = Counter()
    programmatic_only_identity: Counter[str] = Counter()

    for path in reports:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        summary = payload.get("summary", {})
        for key in SUMMARY_KEYS:
            totals[key] += int(summary.get(key, 0) or 0)

        for statement in payload.get("statements", []):
            audit = statement.get("reference_audit") or {}
            for mismatch in audit.get("mismatches", []) or []:
                issue = str(mismatch.get("issue_type") or "").strip()
                if not issue:
                    continue
                issue_counts[issue] += 1

                structured_category = _identity_category(
                    mismatch.get("structured_identity")
                )
                if structured_category:
                    issue_category_counts[
                        f"{issue}:structured:{structured_category}"
                    ] += 1
                programmatic_category = _identity_category(
                    mismatch.get("programmatic_identity")
                )
                if programmatic_category:
                    issue_category_counts[
                        f"{issue}:programmatic:{programmatic_category}"
                    ] += 1

                if issue == "structured_only":
                    raw = str(mismatch.get("structured_raw") or "").strip()
                    identity = str(mismatch.get("structured_identity") or "").strip()
                    if raw:
                        structured_only_raw[raw] += 1
                    if identity:
                        structured_only_identity[identity] += 1
                elif issue == "programmatic_only":
                    raw = str(mismatch.get("programmatic_raw") or "").strip()
                    identity = str(mismatch.get("programmatic_identity") or "").strip()
                    if raw:
                        programmatic_only_raw[raw] += 1
                    if identity:
                        programmatic_only_identity[identity] += 1

    comparable_total = (
        totals["exact_match_total"]
        + totals["same_type_wrong_locator_total"]
        + totals["same_locator_wrong_type_total"]
        + totals["ambiguous_total"]
        + totals["structured_only_total"]
        + totals["programmatic_only_total"]
    )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "processed_dir": str(processed_dir),
        "model": model,
        "report_name": report_name,
        "files_seen": len(reports),
        "comparable_total": comparable_total,
        "totals": dict(totals),
        "issue_counts": issue_counts.most_common(),
        "issue_category_counts": issue_category_counts.most_common(),
        "top_structured_only_raw": structured_only_raw.most_common(top_n),
        "top_programmatic_only_raw": programmatic_only_raw.most_common(top_n),
        "top_structured_only_identity": structured_only_identity.most_common(top_n),
        "top_programmatic_only_identity": programmatic_only_identity.most_common(top_n),
    }


def _format_pairs(pairs: list[tuple[str, int]]) -> list[str]:
    return [f"- `{label}`: {count}" for label, count in pairs]


def render_markdown(report: dict[str, Any], *, top_n: int) -> str:
    totals = report["totals"]
    comparable_total = int(report["comparable_total"])
    exact_total = int(totals.get("exact_match_total", 0))
    exact_share = (
        round((exact_total / comparable_total) * 100, 2) if comparable_total else 0.0
    )

    lines = [
        f"# {report['model']} Resolved Reference Mismatch Analysis",
        "",
        f"Generated on {report['generated_at']} from `{report['files_seen']}` `{report['model']}` `resolved_statements.json` files under `{report['processed_dir']}`.",
        "",
        "## Headline Counts",
        "",
        f"- Comparable references: `{comparable_total}`",
        f"- Exact matches: `{exact_total}` (`{exact_share}%`)",
        f"- Structured-only mismatches: `{totals.get('structured_only_total', 0)}`",
        f"- Programmatic-only mismatches: `{totals.get('programmatic_only_total', 0)}`",
        f"- Ambiguous mismatches: `{totals.get('ambiguous_total', 0)}`",
        f"- Close mismatches: `{int(totals.get('same_type_wrong_locator_total', 0)) + int(totals.get('same_locator_wrong_type_total', 0))}`",
        "",
        "## Aggregate Buckets",
        "",
        f"- `exact_match_total`: `{totals.get('exact_match_total', 0)}`",
        f"- `same_type_wrong_locator_total`: `{totals.get('same_type_wrong_locator_total', 0)}`",
        f"- `same_locator_wrong_type_total`: `{totals.get('same_locator_wrong_type_total', 0)}`",
        f"- `ambiguous_total`: `{totals.get('ambiguous_total', 0)}`",
        f"- `structured_only_total`: `{totals.get('structured_only_total', 0)}`",
        f"- `programmatic_only_total`: `{totals.get('programmatic_only_total', 0)}`",
        "",
        "## Mismatch Categories",
        "",
        *_format_pairs(report["issue_category_counts"][:top_n]),
        "",
        "## Top Structured-Only Raw Patterns",
        "",
        *_format_pairs(report["top_structured_only_raw"]),
        "",
        "## Top Programmatic-Only Raw Patterns",
        "",
        *_format_pairs(report["top_programmatic_only_raw"]),
        "",
        "## Top Structured-Only Identities",
        "",
        *_format_pairs(report["top_structured_only_identity"]),
        "",
        "## Top Programmatic-Only Identities",
        "",
        *_format_pairs(report["top_programmatic_only_identity"]),
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze mismatch patterns from resolved_statements.json files"
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_OUTPUT_ROOT,
        help="Root processed output directory",
    )
    parser.add_argument(
        "--model", default="GLM-5", help="Model directory under llm_output"
    )
    parser.add_argument(
        "--report-name",
        default="resolved_statements.json",
        help="Resolved report filename inside each model directory",
    )
    parser.add_argument(
        "--top-n", type=int, default=20, help="How many top patterns to include"
    )
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", type=Path, help="Optional output path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.processed_dir.exists():
        print(f"Error: processed dir not found: {args.processed_dir}")
        return 1

    report = analyze(
        args.processed_dir,
        model=args.model,
        report_name=args.report_name,
        top_n=max(1, args.top_n),
    )
    rendered = (
        json.dumps(report, indent=2, ensure_ascii=False)
        if args.format == "json"
        else render_markdown(report, top_n=max(1, args.top_n))
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote: {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
