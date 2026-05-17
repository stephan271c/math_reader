#!/usr/bin/env python3
"""Compare extracted mathematical statements between two LLMs.

Treats LLM 1's statements as the reference set and measures how well
LLM 2 captures, misses, or adds extra statements relative to LLM 1.

Reuses the fuzzy-matching engine from the ``statement_verifier`` package.

Usage
-----
    python -m doc_processing.research_pipeline.s06_analysis.compare_llm_outputs \
        --llm1 GLM-4.7 \
        --llm2 kimi-2.5 \
        --paper-id 2012.40007 \
        --processed-dir ../processed_data/1-100

    python -m doc_processing.research_pipeline.s06_analysis.compare_llm_outputs \
        --llm1 GLM-4.7 \
        --llm2 kimi-2.5 \
        --all \
        --processed-dir ../processed_data/1-100
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doc_processing.llm_io.discovery import discover_paper_ids_from_llm_parts
from doc_processing.llm_io.model_paths import find_llm_model_dir
from doc_processing.statement_verifier.io import (
    candidates_to_gold_statements,
    load_candidates,
)
from doc_processing.statement_verifier.match import compare_paper
from doc_processing.statement_verifier.report import summarize_matches
from doc_processing.statement_verifier.types import ThresholdConfig


@dataclass(slots=True)
class ComparisonResult:
    """Aggregated comparison metrics for a single paper."""

    paper_id: str
    llm1_name: str
    llm2_name: str
    llm1_total: int
    llm2_total: int
    captured: int
    missed: int
    extra_in_llm2: int
    match_details: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "llm1": self.llm1_name,
            "llm2": self.llm2_name,
            "llm1_total": self.llm1_total,
            "llm2_total": self.llm2_total,
            "captured": self.captured,
            "missed": self.missed,
            "extra_in_llm2": self.extra_in_llm2,
            "match_details": self.match_details,
        }


def compare_llms_for_paper(
    paper_id: str,
    processed_dir: Path,
    llm1_name: str,
    llm2_name: str,
    cfg: ThresholdConfig,
    lookahead: int = 120,
    strictness: str = "balanced",
) -> ComparisonResult:
    """Compare two LLMs' extracted statements for a single paper."""

    llm1_dir = find_llm_model_dir(processed_dir, paper_id, llm1_name)
    llm2_dir = find_llm_model_dir(processed_dir, paper_id, llm2_name)

    if llm1_dir is None:
        raise FileNotFoundError(
            f"No output directory found for LLM '{llm1_name}' on paper {paper_id}"
        )
    if llm2_dir is None:
        raise FileNotFoundError(
            f"No output directory found for LLM '{llm2_name}' on paper {paper_id}"
        )

    # Load LLM 1 as the reference
    llm1_candidates, llm1_errors, _, _ = load_candidates([llm1_dir])
    if llm1_errors:
        raise RuntimeError(
            f"Parse errors in {llm1_name} output for {paper_id}: "
            + "; ".join(e.error for e in llm1_errors)
        )

    # Load LLM 2 as the candidates to evaluate
    llm2_candidates, llm2_errors, _, _ = load_candidates([llm2_dir])
    if llm2_errors:
        raise RuntimeError(
            f"Parse errors in {llm2_name} output for {paper_id}: "
            + "; ".join(e.error for e in llm2_errors)
        )

    # Convert LLM 1 candidates to gold statements
    gold_from_llm1 = candidates_to_gold_statements(llm1_candidates)

    # Run the matching engine: which LLM 1 statements are captured by LLM 2?
    accept_covered = strictness == "lenient"
    reorder_recovery = strictness == "lenient"

    matches = compare_paper(
        gold_statements=gold_from_llm1,
        candidates=llm2_candidates,
        cfg=cfg,
        lookahead=lookahead,
        selection="earliest_acceptable",
        reorder_recovery_enabled=reorder_recovery,
        accept_covered=accept_covered,
        include_diagnostics=True,
    )

    summary = summarize_matches(matches)

    # Find which LLM 2 candidates were matched (used)
    used_llm2_indices: set[int] = set()
    for m in matches:
        if (
            m.result in ("matched", "covered")
            and m.best_same_type_candidate is not None
        ):
            used_llm2_indices.add(m.best_same_type_candidate.global_index)

    extra_in_llm2 = len(llm2_candidates) - len(used_llm2_indices)

    return ComparisonResult(
        paper_id=paper_id,
        llm1_name=llm1_name,
        llm2_name=llm2_name,
        llm1_total=len(llm1_candidates),
        llm2_total=len(llm2_candidates),
        captured=summary.matched_total,
        missed=summary.missing + summary.truncated_like + summary.type_mismatch_only,
        extra_in_llm2=extra_in_llm2,
        match_details=[m.to_dict() for m in matches],
    )


def discover_paper_ids(processed_dir: Path) -> list[str]:
    """Find all paper IDs that have llm_output directories."""
    return discover_paper_ids_from_llm_parts(processed_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare extracted statements between two LLMs"
    )
    parser.add_argument(
        "--llm1", required=True, help="Name of reference LLM (directory name)"
    )
    parser.add_argument(
        "--llm2", required=True, help="Name of comparison LLM (directory name)"
    )
    parser.add_argument("--paper-id", help="Compare a specific paper ID")
    parser.add_argument(
        "--all", action="store_true", help="Compare all papers in processed-dir"
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        required=True,
        help="Path to processed tree (e.g. ../processed_data/1-100)",
    )
    parser.add_argument("--lookahead", type=int, default=120)
    parser.add_argument(
        "--strictness",
        choices=["balanced", "strict", "lenient"],
        default="balanced",
    )
    parser.add_argument(
        "--report-name",
        default="llm_comparison_report.json",
        help="Filename for JSON report (saved per-paper in llm_output parent)",
    )
    return parser


def print_result(result: ComparisonResult) -> None:
    """Print a human-readable summary line for one paper."""
    captured_pct = (
        f"{result.captured / result.llm1_total * 100:.1f}%"
        if result.llm1_total
        else "N/A"
    )
    print(
        f"  {result.paper_id}:  "
        f"LLM1={result.llm1_total}  LLM2={result.llm2_total}  "
        f"captured={result.captured} ({captured_pct})  "
        f"missed={result.missed}  "
        f"extra={result.extra_in_llm2}"
    )


def main() -> int:
    args = build_parser().parse_args()

    if not args.processed_dir.exists():
        print(
            f"Error: processed directory not found: {args.processed_dir}",
            file=sys.stderr,
        )
        return 1

    if not args.paper_id and not args.all:
        build_parser().print_help()
        return 1

    cfg = ThresholdConfig.from_preset(args.strictness)

    # Collect paper IDs
    if args.paper_id:
        paper_ids = [args.paper_id]
    else:
        paper_ids = discover_paper_ids(args.processed_dir)
        if not paper_ids:
            print("No papers found in processed directory.", file=sys.stderr)
            return 1

    print(f"\nComparing {args.llm1} (reference) vs {args.llm2}")
    print(f"Strictness: {args.strictness}  |  Papers: {len(paper_ids)}")
    print("-" * 72)

    results: list[ComparisonResult] = []
    skipped: list[tuple[str, str]] = []

    for paper_id in paper_ids:
        try:
            result = compare_llms_for_paper(
                paper_id=paper_id,
                processed_dir=args.processed_dir,
                llm1_name=args.llm1,
                llm2_name=args.llm2,
                cfg=cfg,
                lookahead=args.lookahead,
                strictness=args.strictness,
            )
            results.append(result)
            print_result(result)
        except FileNotFoundError as exc:
            skipped.append((paper_id, str(exc)))
        except RuntimeError as exc:
            skipped.append((paper_id, str(exc)))

    # Aggregate totals
    if results:
        total_llm1 = sum(r.llm1_total for r in results)
        total_llm2 = sum(r.llm2_total for r in results)
        total_captured = sum(r.captured for r in results)
        total_missed = sum(r.missed for r in results)
        total_extra = sum(r.extra_in_llm2 for r in results)
        captured_pct = (
            f"{total_captured / total_llm1 * 100:.1f}%" if total_llm1 else "N/A"
        )

        print("-" * 72)
        print(f"TOTALS ({len(results)} papers):")
        print(f"  {args.llm1} statements: {total_llm1}")
        print(f"  {args.llm2} statements: {total_llm2}")
        print(f"  Captured by {args.llm2}: {total_captured} ({captured_pct})")
        print(f"  Missed by {args.llm2}:   {total_missed}")
        print(f"  Extra in {args.llm2}:    {total_extra}")

    if skipped:
        print(f"\nSkipped {len(skipped)} paper(s):")
        for paper_id, reason in skipped:
            print(f"  {paper_id}: {reason}")

    # Write aggregate report
    if results:
        report = {
            "llm1": args.llm1,
            "llm2": args.llm2,
            "strictness": args.strictness,
            "papers_compared": len(results),
            "papers_skipped": len(skipped),
            "totals": {
                "llm1_total": total_llm1,
                "llm2_total": total_llm2,
                "captured": total_captured,
                "missed": total_missed,
                "extra_in_llm2": total_extra,
            },
            "per_paper": [r.to_dict() for r in results],
        }

        report_path = args.processed_dir / args.report_name
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nReport written to {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
