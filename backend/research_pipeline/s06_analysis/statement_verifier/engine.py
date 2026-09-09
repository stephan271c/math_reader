"""Orchestrate statement verification and persist the report contract.

The engine reads one gold ``statements.json`` payload plus selected
``llm_output`` part files. When no model is specified, candidate loading recurses
through all model directories under ``llm_output``. Reports distinguish strict
pass/fail from coverage-only acceptance.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from core.digests import canonical_json_sha256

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
    VerifierInputError,
    ReferenceAnalysisReport,
    ThresholdConfig,
    VerificationReport,
    VerifierConfig,
    VerifierMode,
)
from .v1 import (
    EVIDENCE_V1_MARKDOWN_REPORT_NAME,
    EVIDENCE_V1_NORMALIZATION_PROFILE_ID,
    EVIDENCE_V1_POLICY_ID,
    EVIDENCE_V1_REPORT_NAME,
    EVIDENCE_V1_SCHEMA_VERSION,
    EVIDENCE_V1_BASELINE_PROFILE,
    attach_reference_diffs,
    compare_paper_v1,
    render_v1_markdown_report,
    summarize_v1_matches,
    v1_reference_adapter,
)

logger = logging.getLogger(__name__)


EVIDENCE_V1_PAPER_INPUT_HASH_SCHEMA_VERSION = "statement-verifier-paper-input-v1"


def evidence_v1_paper_input_payload_v1(
    *,
    paper_id: str,
    gold: Sequence[Any],
    candidates: Sequence[Any],
) -> dict[str, Any]:
    """Return the exact input identity payload owned by the V1 report producer."""

    return {
        "paper_id": paper_id,
        "gold": [
            {
                "index": item.index,
                "raw_statement_type": item.raw_statement_type,
                "content_raw": item.content_raw,
            }
            for item in gold
        ],
        "candidates": [
            {
                "global_index": item.global_index,
                "raw_statement_type": item.raw_statement_type,
                "statement_raw": item.statement_raw,
                "part_file": item.part_file,
                "index_in_part": item.index_in_part,
            }
            for item in candidates
        ],
    }


def evidence_v1_paper_input_sha256_v1(
    *,
    paper_id: str,
    gold: Sequence[Any],
    candidates: Sequence[Any],
) -> str:
    """Hash one paper exactly as an Evidence V1 report records it."""

    return canonical_json_sha256(
        evidence_v1_paper_input_payload_v1(
            paper_id=paper_id,
            gold=gold,
            candidates=candidates,
        ),
        ensure_ascii=False,
    )


def verify_paper(
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    cfg: ThresholdConfig,
    lookahead: int,
    report_name: str | None = None,
    selection: str = "earliest_acceptable",
    strictness: str = "balanced",
    accept_covered: bool | None = None,
    reorder_recovery: bool | None = None,
    collect_diagnostics: bool = False,
    model: str | None = None,
    reference_analysis: bool = False,
    resolved_report_name: str = "resolved_statements.json",
    mode: VerifierMode = "modern",
) -> dict[str, Any]:
    """Verify one paper with the modern baseline or explicit historical legacy."""
    if mode not in {"modern", "historical"}:
        raise ValueError(f"Unknown verifier mode: {mode}")
    if mode == "modern":
        modern_baseline = ThresholdConfig.from_preset("balanced")
        legacy_overrides = {
            "thresholds": cfg != modern_baseline,
            "lookahead": lookahead != 120,
            "selection": selection != "earliest_acceptable",
            "strictness": strictness != "balanced",
            "accept_covered": accept_covered is not None,
            "reorder_recovery": reorder_recovery is not None,
        }
        invalid = sorted(name for name, changed in legacy_overrides.items() if changed)
        if invalid:
            raise ValueError(
                "legacy-only option(s) require mode='historical': " + ", ".join(invalid)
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
        raise VerifierInputError(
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
            raise VerifierInputError(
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
        raise VerifierInputError([issue.to_dict() for issue in parse_errors])

    if mode == "modern":
        return _verify_paper_modern(
            paper_id=paper_id,
            statements_path=statements_path,
            processed_dir=processed_dir,
            gold_paper=gold_paper,
            candidates=candidates,
            llm_output_dirs=llm_output_dirs,
            file_count=file_count,
            parse_warnings=parse_warnings,
            report_name=report_name,
            collect_diagnostics=collect_diagnostics,
            model=model,
            reference_analysis=reference_analysis,
            resolved_report_name=resolved_report_name,
        )
    accept_cov = (strictness == "lenient") if accept_covered is None else accept_covered
    do_reorder = (
        strictness == "lenient" if reorder_recovery is None else reorder_recovery
    )
    config = VerifierConfig(
        thresholds=cfg,
        lookahead=lookahead,
        selection_mode=selection,
        reorder_recovery=do_reorder,
        accept_covered=accept_cov,
        collect_diagnostics=collect_diagnostics,
        reference_analysis=reference_analysis,
        resolved_report_name=resolved_report_name,
    )
    matches = compare_paper(
        gold,
        candidates,
        config.thresholds,
        config.lookahead,
        selection=config.selection_mode,
        reorder_recovery=config.reorder_recovery,
        accept_covered=config.accept_covered,
        include_diagnostics=config.collect_diagnostics,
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
            include_diagnostics=config.collect_diagnostics,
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
        paper_id,
        statements_path,
        processed_dir,
        llm_output_dirs,
        report_name or "verification_report.json",
    )
    report = VerificationReport(
        paper_id=paper_id,
        status=status_strict,
        status_strict=status_strict,
        status_coverage=status_coverage,
        summary=summary,
        config={
            "mode": "historical",
            "strictness_thresholds": strictness_thresholds(config.thresholds),
            "coverage_thresholds": coverage_thresholds(config.thresholds),
            "lookahead": config.lookahead,
            "in_window_selection": config.selection_mode,
            "strictness": strictness,
            "accept_covered": config.accept_covered,
            "reorder_recovery": config.reorder_recovery,
            "include_diagnostics": config.collect_diagnostics,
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


def _verify_paper_modern(
    *,
    paper_id: str,
    statements_path: Path,
    processed_dir: Path,
    gold_paper: Any,
    candidates: list[Any],
    llm_output_dirs: list[Path],
    file_count: int,
    parse_warnings: list[Any],
    report_name: str | None,
    collect_diagnostics: bool,
    model: str | None,
    reference_analysis: bool,
    resolved_report_name: str,
) -> dict[str, Any]:
    """Run the production baseline without constructing historical matcher state."""

    profile = EVIDENCE_V1_BASELINE_PROFILE
    selected_report_name = report_name or EVIDENCE_V1_REPORT_NAME
    selected_report_path = Path(selected_report_name)
    if selected_report_path.name != selected_report_name:
        raise ValueError(
            "modern report name must be a filename without path separators"
        )
    if selected_report_path.name == "verification_report.json":
        raise ValueError(
            "modern mode requires a distinct report filename; omit --report-name "
            f"to use {EVIDENCE_V1_REPORT_NAME!r}"
        )
    expected_suffix = f".{profile.profile_id}.json"
    if not selected_report_path.name.endswith(expected_suffix):
        raise ValueError(
            f"modern machine-readable report filename must end in {expected_suffix!r}"
        )
    matches = compare_paper_v1(
        list(gold_paper.statements),
        candidates,
        profile=profile,
        collect_diagnostics=collect_diagnostics,
    )
    if reference_analysis:
        resolved_data, unavailable_reason = load_resolved_reference_data(
            llm_output_dirs=llm_output_dirs,
            candidates=candidates,
            resolved_report_name=resolved_report_name,
        )
        reference_report, per_statement_ref_diff = analyze_references(
            gold_paper=gold_paper,
            matches=v1_reference_adapter(matches),
            resolved_data=resolved_data,
            unavailable_reason=unavailable_reason,
            include_diagnostics=collect_diagnostics,
        )
        matches = attach_reference_diffs(matches, per_statement_ref_diff)
    else:
        reference_report = ReferenceAnalysisReport(
            enabled=False,
            status="unavailable",
            reason="disabled",
            summary=None,
            by_kind={},
            by_result_bucket={},
        )

    summary = summarize_v1_matches(
        matches,
        output_total=len(candidates),
        output_files=file_count,
        skipped_candidates=len(parse_warnings),
    )
    status_strict = (
        "fail" if any(not match.identity_confirmed for match in matches) else "pass"
    )
    status_coverage = (
        "fail" if any(not match.index_eligible for match in matches) else "pass"
    )
    report_path = resolve_report_path(
        paper_id,
        statements_path,
        processed_dir,
        llm_output_dirs,
        selected_report_name,
    )
    legacy_report_path = resolve_report_path(
        paper_id,
        statements_path,
        processed_dir,
        llm_output_dirs,
        "verification_report.json",
    )
    if report_path.resolve() == legacy_report_path.resolve():
        raise ValueError("modern report path resolves to the historical report path")
    markdown_report_path = (
        report_path.with_name(EVIDENCE_V1_MARKDOWN_REPORT_NAME)
        if selected_report_name == EVIDENCE_V1_REPORT_NAME
        else report_path.with_suffix(".md")
    )
    profile_config = profile.to_dict()
    corpus_sha256 = evidence_v1_paper_input_sha256_v1(
        paper_id=paper_id,
        gold=gold_paper.statements,
        candidates=candidates,
    )
    payload: dict[str, Any] = {
        "schema_version": EVIDENCE_V1_SCHEMA_VERSION,
        "policy_id": profile.profile_id,
        "policy_family_id": EVIDENCE_V1_POLICY_ID,
        "normalization_profile_id": EVIDENCE_V1_NORMALIZATION_PROFILE_ID,
        "paper_id": paper_id,
        "status": status_strict,
        "status_strict": status_strict,
        "status_coverage": status_coverage,
        "summary": summary,
        "config": {
            "mode": "modern",
            **profile_config,
            "collect_diagnostics": collect_diagnostics,
            "reference_analysis": reference_analysis,
            "resolved_report_name": resolved_report_name,
        },
        "input_provenance": {
            "statements_path": str(statements_path),
            "processed_dir": str(processed_dir),
            "llm_output_dirs": [str(path) for path in llm_output_dirs],
            "model": model,
            "candidate_file_count": file_count,
            "document_order": {
                "status": "historical_source_discovery_order_unverified",
                "trustworthy": False,
                "reason": (
                    "statements.json does not carry canonical production source-graph "
                    "preparation; canonical replay is a separate evaluation lane"
                ),
            },
        },
        "input_manifest": {
            "corpus_hash_schema_version": (EVIDENCE_V1_PAPER_INPUT_HASH_SCHEMA_VERSION),
            "corpus_sha256": corpus_sha256,
            "labels_sha256": None,
            "labels_status": "not_applicable_unlabeled_per_paper_report",
        },
        "parse_errors": [],
        "parse_warnings": [warning.to_dict() for warning in parse_warnings],
        "matches": [match.to_dict() for match in matches],
        "report_path": str(report_path),
        "markdown_report_path": str(markdown_report_path),
        "reference_analysis": reference_report.to_dict(),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    markdown_report_path.write_text(
        render_v1_markdown_report(
            paper_id=paper_id,
            matches=matches,
            summary=summary,
            json_report_path=str(report_path),
            profile=profile,
        ),
        encoding="utf-8",
    )
    logger.debug("Evidence V1 verification report written to %s", report_path)
    print(
        f"{status_strict.upper()} {paper_id} policy={profile.profile_id} "
        f"confirmed={summary.get('confirmed_identity_total', 0)}/{summary['gold_total']}"
    )
    return payload
