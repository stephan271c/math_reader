from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from project_paths import DATA_ROOT

from .engine import verify_paper
from .io import find_all_statements_files, find_statements_file
from .types import ParseabilityError, ThresholdConfig
from .v2 import (
    EVIDENCE_V2_BASELINE_PROFILE,
    EVIDENCE_V2_POLICY_ID,
    LEGACY_POLICY_ID,
    policy_profile_by_id,
    recall_policy_profiles,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify statements.json against llm_output JSON statements"
    )
    parser.add_argument("--paper-id", help="Verify a specific paper ID")
    parser.add_argument(
        "--all", action="store_true", help="Verify all papers in data dir"
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--processed-dir",
        type=Path,
        required=True,
        help="Path to processed tree containing <bucket>/<paper>/llm_output/*.json",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Specific model subdirectory in llm_output to verify (e.g., GLM-5).",
    )
    parser.add_argument(
        "--policy",
        choices=[LEGACY_POLICY_ID, EVIDENCE_V2_POLICY_ID],
        default=LEGACY_POLICY_ID,
        help=(
            "Verifier policy. Defaults to frozen legacy-2026; evidence-v2 writes "
            "distinct versioned JSON and Markdown reports and never replaces the "
            "legacy report."
        ),
    )
    parser.add_argument(
        "--report-name",
        default=None,
        help=(
            "Output filename. Defaults to verification_report.json for legacy-2026 "
            "and verification_report.evidence-v2.json for evidence-v2."
        ),
    )
    parser.add_argument(
        "--v2-profile",
        choices=[profile.profile_id for profile in recall_policy_profiles()],
        default=EVIDENCE_V2_BASELINE_PROFILE.profile_id,
        help="Named shared-core research interpretation profile.",
    )
    parser.add_argument("--lookahead", type=int, default=120, help="Legacy-only.")
    parser.add_argument(
        "--in-window-selection",
        choices=["earliest_acceptable", "best_composite"],
        default="earliest_acceptable",
        help="Legacy-only.",
    )
    parser.add_argument(
        "--strictness",
        choices=["balanced", "strict", "lenient"],
        default="balanced",
        help="Legacy-only.",
    )
    parser.add_argument(
        "--accept-covered", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--reorder-recovery", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--include-diagnostics", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--reference-analysis",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable reference-level analysis using resolved_statements.json.",
    )
    parser.add_argument(
        "--resolved-report-name",
        default="resolved_statements.json",
        help="Filename for resolved reference report inside model directory.",
    )
    parser.add_argument("--min-composite", type=float, default=None)
    parser.add_argument("--min-token-set", type=float, default=None)
    parser.add_argument("--min-partial", type=float, default=None)
    parser.add_argument("--min-len-ratio", type=float, default=None)
    return parser


def collect_paper_ids(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, Path]], str | None]:
    pairs: list[tuple[str, Path]] = []
    if args.paper_id:
        statements_path = find_statements_file(args.paper_id, args.data_dir)
        if statements_path is None:
            return (
                pairs,
                f"Error: statements.json not found for paper {args.paper_id}",
            )
        pairs.append((args.paper_id, statements_path))

    if args.all:
        for statements_path in find_all_statements_files(args.data_dir):
            pairs.append((statements_path.parent.name, statements_path))

    return pairs, None


def main() -> int:
    args = build_parser().parse_args()

    legacy_only_overrides = {
        "lookahead": args.lookahead != 120,
        "in_window_selection": args.in_window_selection != "earliest_acceptable",
        "strictness": args.strictness != "balanced",
        "accept_covered": args.accept_covered is not None,
        "reorder_recovery": args.reorder_recovery is not None,
        "min_composite": args.min_composite is not None,
        "min_token_set": args.min_token_set is not None,
        "min_partial": args.min_partial is not None,
        "min_len_ratio": args.min_len_ratio is not None,
    }
    if args.policy == EVIDENCE_V2_POLICY_ID:
        invalid = sorted(
            name for name, changed in legacy_only_overrides.items() if changed
        )
        if invalid:
            print(
                "Error: legacy-only option(s) cannot tune evidence-v2: "
                + ", ".join(invalid)
            )
            return 2
    elif args.v2_profile != EVIDENCE_V2_BASELINE_PROFILE.profile_id:
        print("Error: --v2-profile requires --policy evidence-v2")
        return 2

    for directory, label in (
        (args.data_dir, "data"),
        (args.processed_dir, "processed"),
    ):
        if not directory.exists():
            print(f"Error: {label} directory not found: {directory}")
            return 1

    if not args.paper_id and not args.all:
        build_parser().print_help()
        return 1

    cfg = ThresholdConfig.from_preset(
        args.strictness,
        min_composite=args.min_composite,
        min_token_set=args.min_token_set,
        min_partial=args.min_partial,
        min_len_ratio=args.min_len_ratio,
    )

    common_kwargs: dict[str, Any] = {
        "processed_dir": args.processed_dir,
        "cfg": cfg,
        "lookahead": args.lookahead,
        "report_name": args.report_name,
        "selection": args.in_window_selection,
        "strictness": args.strictness,
        "accept_covered": args.accept_covered,
        "reorder_recovery": args.reorder_recovery,
        "include_diagnostics": args.include_diagnostics,
        "model": args.model,
        "reference_analysis": args.reference_analysis,
        "resolved_report_name": args.resolved_report_name,
        "policy": args.policy,
        "v2_profile": (
            policy_profile_by_id(args.v2_profile)
            if args.policy == EVIDENCE_V2_POLICY_ID
            else None
        ),
    }

    papers, selection_error = collect_paper_ids(args)
    if selection_error is not None:
        print(selection_error)
        return 1

    reports: list[dict[str, Any]] = []
    for paper_id, statements_path in papers:
        try:
            reports.append(
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    **common_kwargs,
                )
            )
        except ParseabilityError as exc:
            first = exc.errors[0]
            print(
                "Error: found unparseable llm_output file(s). "
                "Current pipelines write normalized extraction payloads directly, "
                "so these files likely came from an older run or were edited manually. "
                "Re-run extraction with the current LiteLLM pipeline before verify.\n"
                f"First issue: {first['file']} -> {first['error']}"
            )
            return 1

    passed = sum(report["status"] == "pass" for report in reports)
    print(
        f"\nSummary: {passed} pass, {len(reports) - passed} fail, {len(reports)} total"
    )
    return 0 if passed == len(reports) else 1
