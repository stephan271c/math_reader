from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.llm_io.model_paths import find_llm_model_dir, find_llm_output_dir

from .io import (
    load_candidates,
    load_gold_paper,
    load_resolved_reference_data,
)
from .match import compare_paper
from .reference_analysis import analyze_references
from .report import resolve_report_path, summarize_matches
from .types import (
    ParseabilityError,
    ReferenceAnalysisReport,
    ThresholdConfig,
    VerificationReport,
    VerifierConfig,
)

logger = logging.getLogger(__name__)


class Verifier:
    def __init__(self, config: VerifierConfig) -> None:
        self.config = config

    def compare_paper(self, gold: list, candidates: list) -> list:
        return compare_paper(
            gold,
            candidates,
            self.config.thresholds,
            self.config.lookahead,
            selection=self.config.selection_mode,
            reorder_recovery_enabled=self.config.reorder_recovery,
            accept_covered=self.config.accept_covered,
            include_diagnostics=self.config.include_diagnostics,
        )

    def verify_paper(
        self,
        paper_id: str,
        statements_path: Path,
        processed_dir: Path,
        report_name: str,
        strictness: str = "balanced",
        model: str | None = None,
    ) -> VerificationReport:
        gold_paper = load_gold_paper(statements_path)
        gold = list(gold_paper.statements)
        if model:
            model_dir = find_llm_model_dir(processed_dir, paper_id, model)
            if model_dir is None:
                raise ParseabilityError([{"file": str(processed_dir), "error": f"Model directory {model} not found for {paper_id}"}])
            llm_output_dirs = [model_dir]
        else:
            llm_output_dir = find_llm_output_dir(processed_dir, paper_id)
            llm_output_dirs = [llm_output_dir] if llm_output_dir is not None else []

        candidates, parse_errors, file_count, parse_warnings = load_candidates(llm_output_dirs)

        if parse_errors:
            raise ParseabilityError([issue.to_dict() for issue in parse_errors])

        matches = self.compare_paper(gold, candidates)

        if self.config.reference_analysis:
            resolved_data, unavailable_reason = load_resolved_reference_data(
                llm_output_dirs=llm_output_dirs,
                candidates=candidates,
                resolved_report_name=self.config.resolved_report_name,
            )
            reference_analysis, per_statement_ref_diff = analyze_references(
                gold_paper=gold_paper,
                matches=matches,
                resolved_data=resolved_data,
                unavailable_reason=unavailable_reason,
                include_diagnostics=self.config.include_diagnostics,
            )
            for match in matches:
                match.reference_comparison = per_statement_ref_diff.get(match.gold_index)
        else:
            reference_analysis = ReferenceAnalysisReport(
                enabled=False,
                status="unavailable",
                reason="disabled",
                summary=None,
                by_kind={},
                by_result_bucket={},
            )

        summary = summarize_matches(matches)
        summary.output_total = len(candidates)
        summary.output_files = file_count
        summary.parse_errors = len(parse_errors)
        summary.skipped_candidates = len(parse_warnings)

        has_issues = summary.missing or summary.truncated_like or summary.type_mismatch_only
        status_strict = "fail" if (has_issues or (summary.matched_covered and not self.config.accept_covered)) else "pass"
        status_coverage = "fail" if has_issues else "pass"

        report_path = resolve_report_path(paper_id, statements_path, processed_dir, llm_output_dirs, report_name)
        report = VerificationReport(
            paper_id=paper_id,
            status=status_strict,
            status_strict=status_strict,
            status_coverage=status_coverage,
            summary=summary,
            config={
                "strictness_thresholds": {
                    "min_composite": self.config.thresholds.min_composite,
                    "min_token_set": self.config.thresholds.min_token_set,
                    "min_partial": self.config.thresholds.min_partial,
                    "min_len_ratio": self.config.thresholds.min_len_ratio,
                },
                "coverage_thresholds": {
                    "min_composite": self.config.thresholds.cov_min_composite,
                    "min_token_set": self.config.thresholds.cov_min_token_set,
                    "min_token_recall": self.config.thresholds.cov_min_recall,
                    "min_len_ratio": self.config.thresholds.min_len_ratio,
                },
                "lookahead": self.config.lookahead,
                "in_window_selection": self.config.selection_mode,
                "strictness": strictness,
                "accept_covered": self.config.accept_covered,
                "reorder_recovery": self.config.reorder_recovery,
                "include_diagnostics": self.config.include_diagnostics,
                "reference_analysis": self.config.reference_analysis,
                "resolved_report_name": self.config.resolved_report_name,
            },
            parse_errors=[issue.to_dict() for issue in parse_errors],
            parse_warnings=[warning.to_dict() for warning in parse_warnings],
            matches=matches,
            report_path=str(report_path),
            reference_analysis=reference_analysis,
        )

        report_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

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

        return report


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
    accept_cov = (strictness == "lenient") if accept_covered is None else accept_covered
    do_reorder = (strictness == "lenient") if reorder_recovery is None else reorder_recovery

    verifier = Verifier(
        VerifierConfig(
            thresholds=cfg,
            lookahead=lookahead,
            selection_mode=selection,
            reorder_recovery=do_reorder,
            accept_covered=accept_cov,
            include_diagnostics=include_diagnostics,
            reference_analysis=reference_analysis,
            resolved_report_name=resolved_report_name,
        )
    )
    report = verifier.verify_paper(
        paper_id=paper_id,
        statements_path=statements_path,
        processed_dir=processed_dir,
        report_name=report_name,
        strictness=strictness,
        model=model,
    )
    return report.to_dict()
