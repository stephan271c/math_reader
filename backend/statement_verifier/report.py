from __future__ import annotations

from pathlib import Path

from backend.llm_io.model_paths import default_report_path

from .scoring import is_covered_match, is_full_match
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


def scored_to_candidate_report(scored: ScoredCandidate | None) -> CandidateReport | None:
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
    if scored is None:
        return "none"
    if is_full_match(scored.scores, cfg):
        return "strict"
    if is_covered_match(scored.scores, cfg):
        return "coverage_tier"
    return "none"


def build_coverage_metrics(scored: ScoredCandidate | None, cfg: ThresholdConfig) -> CoverageMetrics | None:
    if scored is None:
        return None
    return CoverageMetrics(
        token_recall=scored.scores.token_recall,
        token_precision=scored.scores.token_precision,
        accepted_by=classify_match(scored, cfg),
    )


def summarize_matches(matches: list[MatchResult]) -> VerificationSummary:
    summary = VerificationSummary(gold_total=len(matches))
    buckets = {
        "matched": ["matched_exact", "matched_full", "matched_total"],
        "covered": ["matched_covered", "matched_total"],
        "missing": ["missing"],
        "truncated_like": ["truncated_like"],
        "type_mismatch": ["type_mismatch_only"],
    }

    for item in matches:
        for key in buckets.get(item.result, []):
            setattr(summary, key, getattr(summary, key) + 1)

    summary.unmatched_total = summary.gold_total - summary.matched_total
    return summary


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
    output_path = default_report_path(processed_dir, paper_id, report_name, bucket=bucket)
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_path
