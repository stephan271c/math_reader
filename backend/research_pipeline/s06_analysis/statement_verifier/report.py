"""Build report DTOs, summaries, thresholds, and pass/fail statuses."""

from __future__ import annotations

from pathlib import Path

from ...llm_artifacts.model_paths import default_report_path

from .match_status import is_covered_match, is_full_match
from .types import (
    CandidateReport,
    CoverageMetrics,
    MatchResult,
    ScoredCandidate,
    ThresholdConfig,
    VerificationSummary,
)


def clip_text(text: str, size: int = 220) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= size else compact[: size - 3] + "..."


def scored_to_candidate_report(
    scored: ScoredCandidate | None,
) -> CandidateReport | None:
    if scored is None:
        return None
    return CandidateReport(
        part_file=scored.candidate.part_file,
        part_number=scored.candidate.part_number,
        index_in_part=scored.candidate.index_in_part,
        global_index=scored.candidate.global_index,
        type=scored.candidate.statement_type,
        excerpt=clip_text(scored.candidate.statement_raw),
        metrics=scored.scores.as_dict(),
    )


def classify_match(scored: ScoredCandidate | None, cfg: ThresholdConfig) -> str:
    """Classify the scored candidate by the tier that would accept it."""
    if scored is None:
        return "none"
    if is_full_match(scored.scores, cfg):
        return "strict"
    if is_covered_match(scored.scores, cfg):
        return "coverage_tier"
    return "none"


def build_coverage_metrics(
    scored: ScoredCandidate | None, cfg: ThresholdConfig
) -> CoverageMetrics | None:
    if scored is None:
        return None
    return CoverageMetrics(
        token_recall=scored.scores.token_recall,
        token_precision=scored.scores.token_precision,
        accepted_by=classify_match(scored, cfg),
    )


def summarize_matches(
    matches: list[MatchResult],
    *,
    output_total: int = 0,
    output_files: int = 0,
    parse_errors: int = 0,
    skipped_candidates: int = 0,
) -> VerificationSummary:
    """Aggregate per-statement buckets into the JSON report summary."""
    summary = VerificationSummary(
        gold_total=len(matches),
        output_total=output_total,
        output_files=output_files,
        parse_errors=parse_errors,
        skipped_candidates=skipped_candidates,
    )
    buckets = {
        "matched": ["matched_exact", "matched_full", "matched_total"],
        "covered": ["matched_covered", "matched_total"],
        "missing": ["missing"],
        "truncated_like": ["truncated_like"],
        "type_mismatch": ["type_mismatch_only"],
    }

    for item in matches:
        if item.result not in buckets:
            raise ValueError(f"Unknown match result: {item.result!r}")
        for key in buckets[item.result]:
            setattr(summary, key, getattr(summary, key) + 1)

    summary.unmatched_total = summary.gold_total - summary.matched_total
    return summary


def compute_verification_statuses(
    summary: VerificationSummary, *, accept_covered: bool
) -> tuple[str, str]:
    """Return ``(status_strict, status_coverage)`` for one report summary.

    Strict status fails on unresolved issues and, unless configured otherwise,
    on coverage-only matches. Coverage status ignores the strict/covered split
    but still fails for missing, truncated, or type-mismatch evidence.
    """
    has_issues = summary.missing or summary.truncated_like or summary.type_mismatch_only
    status_strict = (
        "fail"
        if (has_issues or (summary.matched_covered and not accept_covered))
        else "pass"
    )
    status_coverage = "fail" if has_issues else "pass"
    return status_strict, status_coverage


def strictness_thresholds(cfg: ThresholdConfig) -> dict[str, float]:
    return {
        "min_composite": cfg.min_composite,
        "min_token_set": cfg.min_token_set,
        "min_partial": cfg.min_partial,
        "min_len_ratio": cfg.min_len_ratio,
    }


def coverage_thresholds(cfg: ThresholdConfig) -> dict[str, float]:
    return {
        "min_composite": cfg.cov_min_composite,
        "min_token_set": cfg.cov_min_token_set,
        "min_token_recall": cfg.cov_min_recall,
        "min_len_ratio": cfg.min_len_ratio,
    }


def flat_thresholds(cfg: ThresholdConfig) -> dict[str, float]:
    return {
        **strictness_thresholds(cfg),
        "cov_min_composite": cfg.cov_min_composite,
        "cov_min_token_set": cfg.cov_min_token_set,
        "cov_min_recall": cfg.cov_min_recall,
    }


def resolve_report_path(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    llm_output_dirs: list[Path],
    report_name: str,
) -> Path:
    if llm_output_dirs:
        return llm_output_dirs[0] / report_name

    bucket = statements_path.parent.parent.name
    output_path = default_report_path(
        processed_dir, paper_id, report_name, bucket=bucket
    )
    return output_path
