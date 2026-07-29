#!/usr/bin/env python3
"""Compare reference metrics at legacy and Evidence V2 match boundaries.

The retained boundary is an intentionally optimistic counterfactual. It allows
the same LLM candidate to stand in for multiple TeX statements and treats a
predicted internal target as correct when any retained target identity agrees.
Production reference attachment must continue to use confirmed identities.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from doc_processing.research_pipeline.s06_analysis.confusion_metrics import (
    ConfusionMetrics,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_union_reference_verifier import (
    _matches_from_report,
)

from .statement_verifier.io import (
    load_candidates,
    load_gold_paper,
    load_resolved_reference_data,
)
from .statement_verifier.reference_analysis import (
    _extract_statement_indices,
    _gold_reference_payload,
    _is_predicted_equation_ref,
    _normalize_kind,
    _predicted_reference_payload,
    analyze_references,
)
from .statement_verifier.types import CandidateReport, MatchResult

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


def _candidate_report(payload: dict[str, Any]) -> CandidateReport:
    evidence = payload.get("evidence") or {}
    token_evidence = evidence.get("token_evidence") or {}
    return CandidateReport(
        part_file=str(payload.get("part_file") or ""),
        part_number=int(payload.get("part_number") or 0),
        index_in_part=int(payload.get("index_in_part") or 0),
        global_index=int(payload["global_index"]),
        type=str(payload.get("type") or ""),
        excerpt=str(payload.get("excerpt") or ""),
        metrics={
            "token_recall": float(token_evidence.get("source_recall") or 0.0),
            "token_precision": float(token_evidence.get("candidate_precision") or 0.0),
            "ordered_similarity": float(
                evidence.get("whole_string_order_similarity") or 0.0
            ),
        },
    )


def _v2_matches(payload: dict[str, Any], boundary: str) -> list[MatchResult]:
    accepted_field = {
        "confirmed": "identity_confirmed",
        "selected": "identity_selected",
        "retained": "index_eligible",
    }[boundary]
    matches: list[MatchResult] = []
    for row in payload.get("matches") or []:
        candidate_payload = row.get("best_candidate")
        accepted = bool(row.get(accepted_field)) and isinstance(candidate_payload, dict)
        candidate = _candidate_report(candidate_payload) if accepted else None
        matches.append(
            MatchResult(
                gold_index=int(row["gold_index"]),
                gold_type=str(row.get("gold_type") or ""),
                gold_label=row.get("gold_label"),
                gold_line_number=row.get("gold_line_number"),
                gold_excerpt=str(row.get("gold_excerpt") or ""),
                result="matched" if accepted else "missing",
                reason=f"evidence_v2_{boundary}_boundary",
                match_quality="exact" if accepted else "none",
                coverage_metrics=None,
                recovered_out_of_window=False,
                best_same_type_candidate=candidate,
                best_cross_type_candidate=None,
            )
        )
    return matches


def _rates(metrics: Counter[str]) -> dict[str, float | None]:
    mention = ConfusionMetrics.from_counts(
        true_positive=metrics["found_total"],
        false_positive=metrics["extra_total"],
        false_negative=metrics["missing_total"],
    )
    link = ConfusionMetrics.from_counts(
        true_positive=metrics["correct_link_total"],
        false_positive=metrics["extra_pred_link_total"],
        false_negative=metrics["missing_link_total"],
    )
    return {
        "mention_precision": mention.precision,
        "mention_recall": mention.recall,
        "mention_f1": mention.f1,
        "link_precision": link.precision,
        "link_recall": link.recall,
        "link_f1": link.f1,
    }


def _summary(metrics: Counter[str]) -> dict[str, int | float | None]:
    return {**{key: metrics[key] for key in METRIC_KEYS}, **_rates(metrics)}


def _add_standard_report(metrics: Counter[str], report: Any) -> None:
    if report.summary is None:
        return
    summary = report.summary
    for key in METRIC_KEYS:
        metrics[key] += int(getattr(summary, key))


def _maximum_option_matches(
    gold_links: list[tuple[str, str]],
    predicted_options: list[tuple[frozenset[str], str]],
) -> int:
    """Return maximum cardinality matching for ambiguous predicted targets."""

    gold_owner: dict[int, int] = {}

    def assign(predicted_index: int, visited: set[int]) -> bool:
        options, predicted_kind = predicted_options[predicted_index]
        for gold_index, (signature, gold_kind) in enumerate(gold_links):
            if (
                gold_index in visited
                or gold_kind != predicted_kind
                or signature not in options
            ):
                continue
            visited.add(gold_index)
            previous = gold_owner.get(gold_index)
            if previous is None or assign(previous, visited):
                gold_owner[gold_index] = predicted_index
                return True
        return False

    return sum(
        assign(predicted_index, set())
        for predicted_index in range(len(predicted_options))
    )


def _add_optimistic_retained(
    metrics: Counter[str], gold_paper: Any, matches: list[MatchResult], resolved: Any
) -> None:
    """Score all retained source identities with multi-target optimistic links."""

    candidate_to_gold_targets: dict[int, set[int]] = {}
    gold_to_candidate: dict[int, int] = {}
    for match in matches:
        candidate = match.best_same_type_candidate
        if match.result != "matched" or candidate is None:
            continue
        gold_to_candidate[match.gold_index] = candidate.global_index
        candidate_to_gold_targets.setdefault(candidate.global_index, set()).add(
            match.gold_index - 1
        )

    metrics["statements_total"] += len(matches)
    for match in matches:
        gold_statement = gold_paper.statements[match.gold_index - 1]
        if gold_statement.references:
            metrics["statements_with_gold_refs"] += 1

        gold_mentions = []
        gold_links: list[tuple[str, str]] = []
        for ref in gold_statement.references:
            payload = _gold_reference_payload(gold_paper, ref)
            gold_mentions.extend(payload.mention_signatures)
            gold_links.extend(payload.link_entries)
            metrics["gold_mention_unavailable_total"] += payload.mention_unavailable
            metrics["gold_link_unavailable_total"] += payload.link_unavailable

        predicted_mentions = []
        predicted_options: list[tuple[frozenset[str], str]] = []
        candidate_global = gold_to_candidate.get(match.gold_index)
        resolved_statement = resolved.candidate_global_to_statement.get(
            candidate_global
        )
        if resolved_statement is not None:
            refs = resolved_statement.get("references")
            for ref in refs if isinstance(refs, list) else []:
                if not isinstance(ref, dict):
                    continue
                mentions, fixed_links = _predicted_reference_payload(
                    ref,
                    resolved.resolved_index_to_candidate_global,
                    {
                        candidate: min(targets)
                        for candidate, targets in candidate_to_gold_targets.items()
                    },
                )
                predicted_mentions.extend(mentions)
                kind = _normalize_kind(ref.get("kind"))
                if _is_predicted_equation_ref(ref):
                    predicted_options.extend(
                        (frozenset((signature,)), link_kind)
                        for signature, link_kind in fixed_links
                    )
                    continue
                for resolved_index in _extract_statement_indices(ref):
                    target_candidate = resolved.resolved_index_to_candidate_global.get(
                        resolved_index
                    )
                    targets = candidate_to_gold_targets.get(target_candidate, set())
                    if targets:
                        predicted_options.append(
                            (
                                frozenset(f"statement|{target}" for target in targets),
                                kind,
                            )
                        )

        gold_counter = Counter(item.signature_id() for item in gold_mentions)
        predicted_counter = Counter(item.signature_id() for item in predicted_mentions)
        found = sum((gold_counter & predicted_counter).values())
        metrics["gold_total"] += sum(gold_counter.values())
        metrics["found_total"] += found
        metrics["missing_total"] += sum(gold_counter.values()) - found
        metrics["extra_total"] += sum(predicted_counter.values()) - found

        correct_links = _maximum_option_matches(gold_links, predicted_options)
        metrics["gold_link_total"] += len(gold_links)
        metrics["correct_link_total"] += correct_links
        metrics["missing_link_total"] += len(gold_links) - correct_links
        metrics["extra_pred_link_total"] += len(predicted_options) - correct_links


def evaluate(*, processed_root: Path, report_name: str, model: str) -> dict[str, Any]:
    report_paths = sorted(
        path for path in processed_root.rglob(report_name) if path.parent.name == model
    )
    totals = {
        name: Counter()
        for name in ("legacy", "confirmed", "selected", "retained_optimistic")
    }
    collision = Counter()
    skipped = Counter()
    included = 0

    for report_path in report_paths:
        v2_payload = json.loads(report_path.read_text(encoding="utf-8"))
        provenance = v2_payload.get("input_provenance") or {}
        statements_path = Path(str(provenance.get("statements_path") or ""))
        if not statements_path.exists():
            skipped["missing_gold"] += 1
            continue
        llm_dir = report_path.parent
        candidates, parse_errors, _, _ = load_candidates([llm_dir])
        if parse_errors:
            skipped["candidate_parse_error"] += 1
            continue
        resolved, reason = load_resolved_reference_data(
            [llm_dir], candidates, "resolved_statements.json"
        )
        if resolved is None:
            skipped[reason or "missing_resolved"] += 1
            continue
        legacy_path = llm_dir / "verification_report.json"
        if not legacy_path.exists():
            skipped["missing_legacy_report"] += 1
            continue

        gold_paper = load_gold_paper(statements_path)
        boundary_matches = {
            "legacy": _matches_from_report(
                json.loads(legacy_path.read_text(encoding="utf-8"))
            ),
            "confirmed": _v2_matches(v2_payload, "confirmed"),
            "selected": _v2_matches(v2_payload, "selected"),
            "retained_optimistic": _v2_matches(v2_payload, "retained"),
        }
        for name in ("legacy", "confirmed", "selected"):
            reference_report, _ = analyze_references(
                gold_paper,
                boundary_matches[name],
                resolved,
                None,
                False,
            )
            _add_standard_report(totals[name], reference_report)
        _add_optimistic_retained(
            totals["retained_optimistic"],
            gold_paper,
            boundary_matches["retained_optimistic"],
            resolved,
        )

        retained_by_candidate: Counter[int] = Counter()
        for match in boundary_matches["retained_optimistic"]:
            candidate = match.best_same_type_candidate
            if candidate is not None:
                retained_by_candidate[candidate.global_index] += 1
                collision["retained_assignments"] += 1
        duplicate_counts = [
            count for count in retained_by_candidate.values() if count > 1
        ]
        if duplicate_counts:
            collision["papers_with_candidate_reuse"] += 1
            collision["reused_candidate_ids"] += len(duplicate_counts)
            collision["assignments_beyond_one_to_one"] += sum(
                count - 1 for count in duplicate_counts
            )
            collision["maximum_candidate_multiplicity"] = max(
                collision["maximum_candidate_multiplicity"], max(duplicate_counts)
            )
        included += 1

    return {
        "schema_version": "reference-alignment-boundary-evaluation-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_provenance": {
            "processed_root": str(processed_root),
            "model": model,
            "v2_report_name": report_name,
            "resolved_report_name": "resolved_statements.json",
            "legacy_report_name": "verification_report.json",
        },
        "coverage": {
            "reports_discovered": len(report_paths),
            "reports_included": included,
            "reports_skipped": sum(skipped.values()),
            "skipped_reasons": dict(skipped),
        },
        "boundaries": {name: _summary(value) for name, value in totals.items()},
        "retained_collision_audit": dict(collision),
        "retained_counterfactual_contract": {
            "source_assignment": "every index-eligible best candidate is treated as chosen",
            "candidate_reuse": "allowed across multiple TeX gold statements",
            "internal_target_scoring": "optimistic maximum match against any retained gold target for the candidate",
            "interpretation": "upper bound, not a deployable one-to-one identity mapping",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-root", type=Path, default=Path("../processed_output")
    )
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument(
        "--report-name",
        default="verification_report.evidence-v2-recall-first-2026.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        processed_root=args.processed_root,
        report_name=args.report_name,
        model=args.model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["coverage"], indent=2))
    for name, metrics in result["boundaries"].items():
        print(name, json.dumps(metrics, sort_keys=True))
    return 0 if result["coverage"]["reports_skipped"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
