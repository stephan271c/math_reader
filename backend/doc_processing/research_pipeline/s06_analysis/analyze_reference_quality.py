#!/usr/bin/env python3
"""Summarize reference-link quality metrics from stage output statements.

This script reads every ``statements.json`` below a data root and reports on the
reference fields as produced by earlier pipeline stages. It accepts both the
current ``resolution_status`` field and older orphan-style fields so historical
runs can be compared without rewriting their artifacts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..workspace import DEFAULT_DATA_ROOT


def _infer_resolution_status(ref: dict[str, Any]) -> str:
    status = ref.get("resolution_status")
    if status in {"linked", "unlinked", "out_of_scope"}:
        return str(status)
    if ref.get("orphan_reason") == "out_of_scope":
        return "out_of_scope"
    if ref.get("orphaned") is False:
        return "linked"
    return "unlinked"


def analyze(data_dir: Path, top_n: int) -> dict[str, Any]:
    """Aggregate reference quality counters across discovered statement files."""

    status_counts: Counter[str] = Counter()
    orphan_reason_counts: Counter[str] = Counter()
    unlinked_kind_reason_counts: Counter[str] = Counter()
    noisy_raw_counts: Counter[str] = Counter()
    ref_scope_counts: Counter[str] = Counter()
    bracket_origin_count = 0
    total_refs = 0
    files_seen = 0

    for statements_file in sorted(data_dir.rglob("statements.json")):
        files_seen += 1
        try:
            payload = json.loads(statements_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        for statement in payload.get("statements", []):
            for ref in statement.get("references", []):
                total_refs += 1
                status = _infer_resolution_status(ref)
                status_counts[status] += 1
                # Older payloads only marked out-of-scope through orphan reasons;
                # this keeps math/non-math scope metrics comparable across runs.
                inferred_scope = "non_math" if status == "out_of_scope" else "math"
                scope = str(ref.get("ref_scope") or inferred_scope)
                ref_scope_counts[scope] += 1

                raw = str(ref.get("raw") or "").strip()
                if (
                    ref.get("kind") == "semantic"
                    and raw.startswith("[")
                    and raw.endswith("]")
                ):
                    bracket_origin_count += 1

                if status == "unlinked":
                    reason = str(ref.get("orphan_reason") or "unknown")
                    kind = str(ref.get("kind") or "unknown")
                    unlinked_kind_reason_counts[f"{kind}:{reason}"] += 1
                    if reason != "out_of_scope":
                        orphan_reason_counts[reason] += 1
                    if raw:
                        noisy_raw_counts[raw] += 1
                elif status == "out_of_scope" and raw:
                    noisy_raw_counts[raw] += 1

    return {
        "files_seen": files_seen,
        "total_references": total_refs,
        "resolution_counts": dict(status_counts),
        "ref_scope_counts": dict(ref_scope_counts),
        "orphan_reasons_excluding_out_of_scope": dict(orphan_reason_counts),
        "unlinked_kind_reason_counts": dict(unlinked_kind_reason_counts),
        "bracket_origin_reference_count": bracket_origin_count,
        "top_noisy_raw_patterns": noisy_raw_counts.most_common(top_n),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze reference-link quality from statements.json outputs"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root data dir containing bucket folders",
    )
    parser.add_argument(
        "--top-n", type=int, default=25, help="How many noisy raw patterns to show"
    )
    parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format"
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Error: data dir not found: {args.data_dir}")
        return 1

    report = analyze(args.data_dir, args.top_n)
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("Reference Quality Report")
    print(f"files_seen: {report['files_seen']}")
    print(f"total_references: {report['total_references']}")
    print("resolution_counts:")
    for key, value in sorted(report["resolution_counts"].items()):
        print(f"  {key}: {value}")
    print("ref_scope_counts:")
    for key, value in sorted(report["ref_scope_counts"].items()):
        print(f"  {key}: {value}")
    print("orphan_reasons_excluding_out_of_scope:")
    for key, value in sorted(
        report["orphan_reasons_excluding_out_of_scope"].items(),
        key=lambda item: -item[1],
    ):
        print(f"  {key}: {value}")
    print("unlinked_kind_reason_counts:")
    for key, value in sorted(
        report["unlinked_kind_reason_counts"].items(), key=lambda item: -item[1]
    ):
        print(f"  {key}: {value}")
    print(f"bracket_origin_reference_count: {report['bracket_origin_reference_count']}")
    print("top_noisy_raw_patterns:")
    for raw, count in report["top_noisy_raw_patterns"]:
        print(f"  {count}  {raw}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
