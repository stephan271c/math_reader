"""Replay canonical unequal-label policy against a content-only baseline.

The historical reconciliation adapter cannot evaluate display-label policy: its
archived TeX rows retain source labels, while the archived AUX summary retains
only compiler posture and not label-to-display mappings.  This command therefore
replays the checked-in live TeX source and, when requested, runs the bounded
production AUX compiler to reconstruct canonical display numbers.

The baseline disables only the label-conflict classifier, while the
counterfactual runs the complete production reconciliation.  Assignment, body
repair, merged-row recovery, ordinary OCR recovery, and reference recovery are
therefore replayed on both sides.  No statement or TeX body is serialized.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Literal
from unittest.mock import patch

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.reconciliation import ReconciliationPolicy, reconcile_statements
from doc_processing.reconciliation import statement_linker
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import TexExtractionResult

from .evaluate_reconciliation_corpus import _paper_id
from .run_statement_repair_evaluation import (
    _paper_evaluation_timeout,
    _replay_paper,
)


COUNTERFACTUAL_SCHEMA_VERSION = "statement-label-counterfactual-v1"
MAX_REJECTION_EXAMPLES = 24

LabelRelation = Literal["unavailable", "noncanonical", "equal", "unequal"]

_CANONICAL_AUTHOR_LABEL_RE = re.compile(r"^(?:[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]+)$")


@dataclass(frozen=True, slots=True)
class _EvaluationJob:
    paper_id: str
    data_root: Path
    processed_data_root: Path
    processed_output_root: Path
    model: str
    compile_aux: bool
    aux_timeout_seconds: float
    paper_timeout_seconds: float


def _label_relation(tex_label: object, llm_label: object) -> LabelRelation:
    normalized_tex = normalize_label_canonical(tex_label)
    normalized_llm = normalize_label_canonical(llm_label)
    if normalized_tex is None or normalized_llm is None:
        return "unavailable"
    if not _CANONICAL_AUTHOR_LABEL_RE.fullmatch(
        normalized_tex
    ) or not _CANONICAL_AUTHOR_LABEL_RE.fullmatch(normalized_llm):
        return "noncanonical"
    return "equal" if normalized_tex == normalized_llm else "unequal"


def _bounded_rejection_example(
    *,
    paper_id: str,
    tex_index: int,
    tex_id: str,
    llm_stable_id: str,
    tex_label: str,
    llm_label: str,
    tex_type: str | None,
    llm_type: str | None,
    exact_safe: bool,
    recall: float,
    precision: float,
    ordered_similarity: float,
    body_repair_action: str,
) -> dict[str, object]:
    return {
        "paper_id": paper_id,
        "tex_index": tex_index,
        "tex_id": tex_id,
        "llm_stable_id": llm_stable_id,
        "tex_label": tex_label,
        "llm_label": llm_label,
        "tex_type": tex_type,
        "llm_type": llm_type,
        "exact_safe": exact_safe,
        "tex_recall": round(recall, 9),
        "llm_precision": round(precision, 9),
        "ordered_similarity": round(ordered_similarity, 9),
        "body_repair_action": body_repair_action,
        "evidence": "canonical_unequal_display_labels",
    }


def _mapping_classifications(result: ReconciliationResult) -> Counter[str]:
    reference_actions = {
        row.target_tex_index: row.action
        for row in result.reference_recovery_decisions
        if row.action in {"aliased", "admitted"}
    }
    merged_roles = {
        segment.tex_id: segment.role
        for decision in result.merged_row_recovery_decisions
        if decision.action == "split_recovered"
        for segment in decision.segments
        if segment.role in {"owner", "recovered"}
    }
    counts: Counter[str] = Counter()
    for tex_index, _ in result.tex_to_final_index:
        link = result.link_decisions[tex_index]
        if reference_actions.get(tex_index) == "aliased":
            category = "reference_alias"
        elif reference_actions.get(tex_index) == "admitted":
            category = "reference_admitted"
        elif merged_roles.get(link.tex_id) == "owner":
            category = "merged_row_owner"
        elif merged_roles.get(link.tex_id) == "recovered":
            category = "merged_row_recovered"
        elif link.outcome == "linked" and link.link_method == "definitive_alignment":
            category = "definitive_link"
        elif link.outcome == "linked":
            raise ValueError(f"mapped link lacks typed provenance: {link.tex_id}")
        else:
            category = "ordinary_statement_recovery"
        counts[category] += 1
    return counts


def _statement_recoveries(counts: Mapping[str, int]) -> int:
    return sum(
        counts.get(name, 0)
        for name in (
            "ordinary_statement_recovery",
            "reference_admitted",
            "merged_row_recovered",
        )
    )


def evaluate_paper_counterfactual(
    *,
    paper_id: str,
    tex_result: TexExtractionResult,
    llm_rows: Sequence[FlattenedStatement],
    baseline_reconciliation: ReconciliationResult,
    counterfactual_reconciliation: ReconciliationResult,
) -> dict[str, object]:
    """Compare complete content-only and label-aware reconciliation replays."""

    llm_by_id = {f"{row.part_file}#{row.part_statement_index}": row for row in llm_rows}
    baseline_mapping = _mapping_classifications(baseline_reconciliation)
    current_mapping = _mapping_classifications(counterfactual_reconciliation)
    baseline_repairs = Counter(
        row.action for row in baseline_reconciliation.body_repair_decisions
    )
    current_repairs = Counter(
        row.action for row in counterfactual_reconciliation.body_repair_decisions
    )
    conflict_by_pair = {
        (row.tex_id, row.llm_stable_id): row
        for row in counterfactual_reconciliation.statement_link_identity_conflicts
    }
    counts: Counter[str] = Counter()
    counts["tex_rows"] = len(tex_result.statements)
    examples: list[dict[str, object]] = []
    for tex_index, decision in enumerate(baseline_reconciliation.link_decisions):
        if (
            decision.outcome != "linked"
            or decision.link_method != "definitive_alignment"
        ):
            continue
        assert decision.llm_stable_id is not None and decision.scores is not None
        llm = llm_by_id[decision.llm_stable_id]
        tex = tex_result.statements[tex_index]
        counts["definitive_links"] += 1
        relation = _label_relation(tex.display_number, llm.author_label)
        counts[f"label_relation:{relation}"] += 1
        if relation == "equal" and normalize_type(tex.canonical_type) != normalize_type(
            llm.type
        ):
            counts["retained_equal_label_type_mismatches"] += 1
        conflict = conflict_by_pair.get((decision.tex_id, decision.llm_stable_id))
        if relation != "unequal" or conflict is None:
            continue
        counts["counterfactual_rejections"] += 1
        counts[
            "counterfactual_rejections_exact"
            if conflict.exact_safe
            else "counterfactual_rejections_fuzzy"
        ] += 1
        if len(examples) < MAX_REJECTION_EXAMPLES:
            repair = next(
                (
                    row.action
                    for row in baseline_reconciliation.body_repair_decisions
                    if row.tex_id == decision.tex_id
                    and row.llm_stable_id == decision.llm_stable_id
                ),
                "not_applicable",
            )
            examples.append(
                _bounded_rejection_example(
                    paper_id=paper_id,
                    tex_index=tex_index,
                    tex_id=decision.tex_id,
                    llm_stable_id=decision.llm_stable_id,
                    tex_label=conflict.tex_label,
                    llm_label=conflict.llm_label,
                    tex_type=normalize_type(tex.canonical_type),
                    llm_type=normalize_type(llm.type),
                    exact_safe=conflict.exact_safe,
                    recall=conflict.scores.multiset_recall,
                    precision=conflict.scores.multiset_precision,
                    ordered_similarity=conflict.scores.ordered_similarity,
                    body_repair_action=repair,
                )
            )
    label_available = counts["label_relation:equal"] + counts["label_relation:unequal"]
    mapping_delta = {
        name: current_mapping[name] - baseline_mapping[name]
        for name in sorted(set(baseline_mapping) | set(current_mapping))
    }
    repair_delta = {
        name: current_repairs[name] - baseline_repairs[name]
        for name in sorted(set(baseline_repairs) | set(current_repairs))
    }
    baseline_recoveries = _statement_recoveries(baseline_mapping)
    current_recoveries = _statement_recoveries(current_mapping)
    return {
        "paper_id": paper_id,
        "aux_status": tex_result.aux.status,
        "aux_mapping_count": len(tex_result.aux.label_to_display_number),
        "counts": dict(sorted(counts.items())),
        "baseline": {
            "mapping_classifications": dict(sorted(baseline_mapping.items())),
            "body_repair_actions": dict(sorted(baseline_repairs.items())),
            "statement_recoveries": baseline_recoveries,
            "final_statement_count": len(baseline_reconciliation.statements),
        },
        "coverage": {
            "selected_links_with_both_labels": label_available,
            "selected_link_label_coverage": (
                label_available / counts["definitive_links"]
                if counts["definitive_links"]
                else None
            ),
            "equal_labels": counts["label_relation:equal"],
            "unequal_labels": counts["label_relation:unequal"],
            "unavailable_labels": counts["label_relation:unavailable"],
            "noncanonical_labels": counts["label_relation:noncanonical"],
        },
        "counterfactual": {
            "mapping_classifications": dict(sorted(current_mapping.items())),
            "body_repair_actions": dict(sorted(current_repairs.items())),
            "statement_recoveries": current_recoveries,
            "final_statement_count": len(counterfactual_reconciliation.statements),
            "rejected_links": counts["counterfactual_rejections"],
            "deltas": {
                "mapping_classifications": mapping_delta,
                "body_repair_actions": repair_delta,
                "statement_recoveries": current_recoveries - baseline_recoveries,
                "final_statements": len(counterfactual_reconciliation.statements)
                - len(baseline_reconciliation.statements),
            },
        },
        "rejection_examples": examples,
    }


def _evaluate_job(job: _EvaluationJob) -> dict[str, object]:
    try:
        with _paper_evaluation_timeout(job.paper_timeout_seconds):
            replay = _replay_paper(
                paper_id=job.paper_id,
                data_root=job.data_root,
                processed_data_root=job.processed_data_root,
                processed_output_root=job.processed_output_root,
                model=job.model,
                compile_aux_enabled=job.compile_aux,
                aux_timeout_seconds=job.aux_timeout_seconds,
            )
            with patch.object(
                statement_linker, "_identity_conflict", return_value=None
            ):
                baseline = reconcile_statements(
                    replay.llm_rows,
                    markdown_text=replay.markdown,
                    tex_result=replay.tex_result,
                    llm_spans=replay.llm_spans,
                    policy=ReconciliationPolicy(automatic_recovery_enabled=True),
                )
        return {
            "status": "evaluated",
            "paper": evaluate_paper_counterfactual(
                paper_id=job.paper_id,
                tex_result=replay.tex_result,
                llm_rows=replay.llm_rows,
                baseline_reconciliation=baseline,
                counterfactual_reconciliation=replay.result,
            ),
        }
    except (FileNotFoundError, TimeoutError, ValueError, OSError) as exc:
        return {
            "status": "skipped",
            "paper_id": job.paper_id,
            "reason_type": type(exc).__name__,
            "reason": str(exc)[:240],
        }


def _sum_nested_counts(
    papers: Sequence[Mapping[str, object]], key: str
) -> Counter[str]:
    total: Counter[str] = Counter()
    for paper in papers:
        values = paper.get(key)
        if not isinstance(values, Mapping):
            raise ValueError(f"counterfactual paper field {key!r} must be an object")
        for name, value in values.items():
            if isinstance(value, int) and not isinstance(value, bool):
                total[str(name)] += value
    return total


def _sum_section_counts(
    papers: Sequence[Mapping[str, object]], section: str, key: str
) -> Counter[str]:
    total: Counter[str] = Counter()
    for paper in papers:
        section_value = paper.get(section)
        if not isinstance(section_value, Mapping):
            raise ValueError(
                f"counterfactual paper field {section!r} must be an object"
            )
        values = section_value.get(key)
        if not isinstance(values, Mapping):
            raise ValueError(
                f"counterfactual paper field {section}.{key} must be an object"
            )
        for name, value in values.items():
            if isinstance(value, int) and not isinstance(value, bool):
                total[str(name)] += value
    return total


def aggregate_counterfactual(
    results: Sequence[Mapping[str, object]],
    *,
    compile_aux: bool,
    requested_paper_count: int,
) -> dict[str, object]:
    papers = [
        result["paper"]
        for result in results
        if result.get("status") == "evaluated"
        and isinstance(result.get("paper"), Mapping)
    ]
    skipped = [dict(result) for result in results if result.get("status") == "skipped"]
    counts = _sum_nested_counts(papers, "counts")
    baseline_mapping = _sum_section_counts(
        papers, "baseline", "mapping_classifications"
    )
    current_mapping = _sum_section_counts(
        papers, "counterfactual", "mapping_classifications"
    )
    baseline_repairs = _sum_section_counts(papers, "baseline", "body_repair_actions")
    current_repairs = _sum_section_counts(
        papers, "counterfactual", "body_repair_actions"
    )
    baseline_links = counts["definitive_links"]
    label_available = counts["label_relation:equal"] + counts["label_relation:unequal"]
    rejected = counts["counterfactual_rejections"]
    examples = sorted(
        (
            example
            for paper in papers
            for example in paper.get("rejection_examples", [])
            if isinstance(example, Mapping)
        ),
        key=lambda row: (
            str(row.get("paper_id")),
            int(row.get("tex_index", 0)),
            str(row.get("tex_id")),
        ),
    )[:MAX_REJECTION_EXAMPLES]
    aux_status_counts = Counter(str(paper["aux_status"]) for paper in papers)
    baseline_recoveries = _statement_recoveries(baseline_mapping)
    current_recoveries = _statement_recoveries(current_mapping)
    baseline_mapped = sum(baseline_mapping.values())
    current_mapped = sum(current_mapping.values())
    mapping_delta = {
        name: current_mapping[name] - baseline_mapping[name]
        for name in sorted(set(baseline_mapping) | set(current_mapping))
    }
    repair_delta = {
        name: current_repairs[name] - baseline_repairs[name]
        for name in sorted(set(baseline_repairs) | set(current_repairs))
    }
    baseline_final_count = sum(
        int(paper["baseline"]["final_statement_count"])  # type: ignore[index]
        for paper in papers
    )
    current_final_count = sum(
        int(paper["counterfactual"]["final_statement_count"])  # type: ignore[index]
        for paper in papers
    )
    return {
        "schema_version": COUNTERFACTUAL_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "baseline": "production reconciliation with label conflicts disabled",
            "counterfactual": (
                "complete production replay with unequal canonical author-label "
                "pairs excluded before final assignment"
            ),
            "production_changed": True,
            "reassignment_performed": True,
            "statement_recovery_replayed": True,
        },
        "scope": {
            "requested_paper_count": requested_paper_count,
            "evaluated_paper_count": len(papers),
            "skipped_paper_count": len(skipped),
            "compile_aux": compile_aux,
            "aux_status_counts": dict(sorted(aux_status_counts.items())),
            "papers_with_aux_mappings": sum(
                int(paper.get("aux_mapping_count", 0)) > 0 for paper in papers
            ),
            "aux_mapping_count": sum(
                int(paper.get("aux_mapping_count", 0)) for paper in papers
            ),
        },
        "coverage": {
            "baseline_definitive_links": baseline_links,
            "selected_links_with_both_labels": label_available,
            "selected_link_label_coverage": (
                label_available / baseline_links if baseline_links else None
            ),
            "equal_labels": counts["label_relation:equal"],
            "unequal_labels": counts["label_relation:unequal"],
            "unavailable_labels": counts["label_relation:unavailable"],
            "noncanonical_labels": counts["label_relation:noncanonical"],
            "retained_equal_label_type_mismatches": counts[
                "retained_equal_label_type_mismatches"
            ],
        },
        "baseline": {
            "mapping_classifications": dict(sorted(baseline_mapping.items())),
            "body_repair_actions": dict(sorted(baseline_repairs.items())),
            "statement_recoveries": baseline_recoveries,
            "mapped_tex_statements": baseline_mapped,
            "unmapped_tex_statements": counts["tex_rows"] - baseline_mapped,
            "final_statement_count": baseline_final_count,
        },
        "counterfactual": {
            "mapping_classifications": dict(sorted(current_mapping.items())),
            "body_repair_actions": dict(sorted(current_repairs.items())),
            "statement_recoveries": current_recoveries,
            "mapped_tex_statements": current_mapped,
            "unmapped_tex_statements": counts["tex_rows"] - current_mapped,
            "final_statement_count": current_final_count,
            "rejected_links": rejected,
            "rejected_exact_links": counts["counterfactual_rejections_exact"],
            "rejected_fuzzy_links": counts["counterfactual_rejections_fuzzy"],
            "deltas": {
                "mapping_classifications": mapping_delta,
                "body_repair_actions": repair_delta,
                "statement_recoveries": current_recoveries - baseline_recoveries,
                "mapped_tex_statements": current_mapped - baseline_mapped,
                "unmapped_tex_statements": baseline_mapped - current_mapped,
                "final_statements": current_final_count - baseline_final_count,
            },
        },
        "rejection_examples": examples,
        "skipped": skipped,
        "papers": sorted(papers, key=lambda paper: str(paper["paper_id"])),
    }


def evaluate_corpus(
    *,
    data_root: Path,
    processed_data_root: Path,
    processed_output_root: Path,
    model: str = "GLM-5",
    paper_ids: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
    compile_aux: bool = False,
    aux_timeout_seconds: float = 45.0,
    paper_timeout_seconds: float = 300.0,
) -> dict[str, object]:
    if workers < 1:
        raise ValueError("counterfactual workers must be positive")
    discovered = sorted(
        {
            _paper_id(path)
            for path in processed_output_root.glob(
                f"**/llm_output/{model}/resolved_statements.json"
            )
        }
    )
    requested = set(paper_ids)
    if requested:
        discovered = [paper_id for paper_id in discovered if paper_id in requested]
    if limit is not None:
        if limit < 1:
            raise ValueError("counterfactual limit must be positive")
        discovered = discovered[:limit]
    jobs = tuple(
        _EvaluationJob(
            paper_id,
            data_root,
            processed_data_root,
            processed_output_root,
            model,
            compile_aux,
            aux_timeout_seconds,
            paper_timeout_seconds,
        )
        for paper_id in discovered
    )
    if workers == 1:
        results = tuple(_evaluate_job(job) for job in jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = tuple(executor.map(_evaluate_job, jobs))
    return aggregate_counterfactual(
        results,
        compile_aux=compile_aux,
        requested_paper_count=len(jobs),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--processed-data-root", type=Path, required=True)
    parser.add_argument("--processed-output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compile-aux", action="store_true")
    parser.add_argument("--aux-timeout-seconds", type=float, default=45.0)
    parser.add_argument("--paper-timeout-seconds", type=float, default=300.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = evaluate_corpus(
        data_root=args.data_root,
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        model=args.model,
        paper_ids=args.paper_id,
        limit=args.limit,
        workers=args.workers,
        compile_aux=args.compile_aux,
        aux_timeout_seconds=args.aux_timeout_seconds,
        paper_timeout_seconds=args.paper_timeout_seconds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "scope": report["scope"],
                "coverage": report["coverage"],
                "counterfactual": report["counterfactual"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
