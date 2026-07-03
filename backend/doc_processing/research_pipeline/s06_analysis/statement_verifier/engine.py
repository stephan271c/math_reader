"""Orchestrate statement verification and persist the report contract.

The engine reads one gold ``statements.json`` payload plus selected
``llm_output`` part files. When no model is specified, candidate loading recurses
through all model directories under ``llm_output``. Reports distinguish strict
pass/fail from coverage-only acceptance.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from ...llm_artifacts.model_paths import (
    find_llm_output_dir,
    find_paper_dir,
    sanitize_model_name,
)

from .io import (
    load_candidates,
    load_gold_paper,
    load_resolved_reference_data,
)
from .match import compare_paper
from .reference_analysis import analyze_references
from .report import (
    coverage_thresholds,
    compute_verification_statuses,
    resolve_report_path,
    strictness_thresholds,
    summarize_matches,
)
from .types import (
    ParseabilityError,
    ReferenceAnalysisReport,
    ThresholdConfig,
    VerificationReport,
    VerifierConfig,
)

logger = logging.getLogger(__name__)


def verify_paper(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    cfg: ThresholdConfig,
    lookahead: int,
    report_name: str,
    selection: str = "earliest_acceptable",
    strictness: str = "balanced",
    accept_covered: bool | None = None,
    reorder_recovery: bool | None = None,
    include_diagnostics: bool = True,
    model: str | None = None,
    reference_analysis: bool = False,
    resolved_report_name: str = "resolved_statements.json",
) -> dict[str, Any]:
    """Verify one paper and write the stable per-paper report payload."""
    accept_cov = (strictness == "lenient") if accept_covered is None else accept_covered
    do_reorder = (
        (strictness == "lenient") if reorder_recovery is None else reorder_recovery
    )

    config = VerifierConfig(
        thresholds=cfg,
        lookahead=lookahead,
        selection_mode=selection,
        reorder_recovery=do_reorder,
        accept_covered=accept_cov,
        include_diagnostics=include_diagnostics,
        reference_analysis=reference_analysis,
        resolved_report_name=resolved_report_name,
    )

    gold_paper = load_gold_paper(statements_path)
    gold = list(gold_paper.statements)
    llm_output_dir = find_llm_output_dir(processed_dir, paper_id)
    if llm_output_dir is None:
        paper_dir = find_paper_dir(processed_dir, paper_id)
        expected_dir = (
            paper_dir / "llm_output"
            if paper_dir is not None
            else processed_dir / paper_id / "llm_output"
        )
        raise ParseabilityError(
            [
                {
                    "file": str(expected_dir),
                    "error": (
                        f"Missing llm_output directory for {paper_id}: {expected_dir}"
                    ),
                }
            ]
        )

    if model:
        model_dir = llm_output_dir / sanitize_model_name(model)
        if not model_dir.is_dir():
            raise ParseabilityError(
                [
                    {
                        "file": str(llm_output_dir),
                        "error": f"Model directory {model} not found for {paper_id}",
                    }
                ]
            )
        llm_output_dirs = [model_dir]
    else:
        llm_output_dirs = [llm_output_dir]

    candidates, parse_errors, file_count, parse_warnings = load_candidates(
        llm_output_dirs
    )

    # Invalid files make the run non-comparable, while malformed response items
    # are counted as skipped candidates and kept visible in the report.
    if parse_errors:
        raise ParseabilityError([issue.to_dict() for issue in parse_errors])

    matches = compare_paper(
        gold,
        candidates,
        config.thresholds,
        config.lookahead,
        selection=config.selection_mode,
        reorder_recovery_enabled=config.reorder_recovery,
        accept_covered=config.accept_covered,
        include_diagnostics=config.include_diagnostics,
    )

    if config.reference_analysis:
        resolved_data, unavailable_reason = load_resolved_reference_data(
            llm_output_dirs=llm_output_dirs,
            candidates=candidates,
            resolved_report_name=config.resolved_report_name,
        )
        reference_analysis, per_statement_ref_diff = analyze_references(
            gold_paper=gold_paper,
            matches=matches,
            resolved_data=resolved_data,
            unavailable_reason=unavailable_reason,
            include_diagnostics=config.include_diagnostics,
        )
        matches = [
            replace(
                match,
                reference_comparison=per_statement_ref_diff.get(match.gold_index),
            )
            for match in matches
        ]
    else:
        reference_analysis = ReferenceAnalysisReport(
            enabled=False,
            status="unavailable",
            reason="disabled",
            summary=None,
            by_kind={},
            by_result_bucket={},
        )

    summary = summarize_matches(
        matches,
        output_total=len(candidates),
        output_files=file_count,
        parse_errors=len(parse_errors),
        skipped_candidates=len(parse_warnings),
    )
    status_strict, status_coverage = compute_verification_statuses(
        summary,
        accept_covered=config.accept_covered,
    )

    report_path = resolve_report_path(
        paper_id, statements_path, processed_dir, llm_output_dirs, report_name
    )
    report = VerificationReport(
        paper_id=paper_id,
        status=status_strict,
        status_strict=status_strict,
        status_coverage=status_coverage,
        summary=summary,
        config={
            "strictness_thresholds": strictness_thresholds(config.thresholds),
            "coverage_thresholds": coverage_thresholds(config.thresholds),
            "lookahead": config.lookahead,
            "in_window_selection": config.selection_mode,
            "strictness": strictness,
            "accept_covered": config.accept_covered,
            "reorder_recovery": config.reorder_recovery,
            "include_diagnostics": config.include_diagnostics,
            "reference_analysis": config.reference_analysis,
            "resolved_report_name": config.resolved_report_name,
        },
        parse_errors=[issue.to_dict() for issue in parse_errors],
        parse_warnings=[warning.to_dict() for warning in parse_warnings],
        matches=matches,
        report_path=str(report_path),
        reference_analysis=reference_analysis,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    logger.debug("Verification report written to %s", report_path)
    if status_strict == "pass":
        print(
            f"PASS {paper_id} matched_exact={summary.matched_exact}/{summary.gold_total} "
            f"matched_covered={summary.matched_covered}"
        )
    else:
        print(
            f"FAIL {paper_id} missing={summary.missing} truncated={summary.truncated_like} "
            f"type_mismatch={summary.type_mismatch_only} covered={summary.matched_covered} "
            f"parse_errors={summary.parse_errors}"
        )

    return report.to_dict()
