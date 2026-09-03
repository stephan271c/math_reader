"""Rescore locked sampled-RAG rankings without recomputing embeddings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from scripts.evaluate_sampled_rag_fts import (
    DEFAULT_METRIC_DEPTHS,
    _mean_metrics,
    _paper_cluster_ci,
    query_metrics,
)


PRIMARY_COMPARISONS = (
    ("vector_custom_english_bm25_rrf", "vector_only"),
    ("vector_custom_english_bm25_rrf", "vector_raw_english_bm25_rrf"),
    ("vector_raw_english_bm25_rrf", "vector_only"),
    ("custom_english_bm25", "raw_english_bm25"),
    ("vector_custom_english_rrf", "vector_only"),
    ("vector_custom_english_rrf", "vector_raw_english_rrf"),
    ("vector_raw_english_rrf", "vector_only"),
    ("custom_english_fts", "raw_english_fts"),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locked-results", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument(
        "--papers",
        type=Path,
        help="Optional paper manifest used to stratify metrics by sample_origin.",
    )
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    return parser


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_query_type(value: str) -> str:
    lowered = value.lower()
    if "notation" in lowered or "latex" in lowered or "unicode" in lowered:
        return "notation"
    if "morph" in lowered or "stem" in lowered:
        return "stemming"
    if "natural" in lowered:
        return "natural"
    return "other"


def _paired_cluster_delta_ci(
    rows: Sequence[tuple[str, str, Mapping[str, float], Mapping[str, float]]],
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    by_paper: dict[str, list[tuple[Mapping[str, float], Mapping[str, float]]]] = (
        defaultdict(list)
    )
    for paper_id, _case_id, challenger, baseline in rows:
        by_paper[paper_id].append((challenger, baseline))
    paper_ids = sorted(by_paper)
    rng = random.Random(seed)
    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sampled = [rng.choice(paper_ids) for _ in paper_ids]
        pairs = [pair for paper_id in sampled for pair in by_paper[paper_id]]
        for metric in pairs[0][0]:
            distributions[metric].append(
                sum(
                    challenger[metric] - baseline[metric]
                    for challenger, baseline in pairs
                )
                / len(pairs)
            )
    result: dict[str, list[float]] = {}
    for metric, values in distributions.items():
        ordered = sorted(values)
        low = ordered[round(0.025 * (len(ordered) - 1))]
        high = ordered[round(0.975 * (len(ordered) - 1))]
        result[metric] = [round(low, 4), round(high, 4)]
    return result


def _agreement(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    agreement = payload.get("agreement")
    return agreement if isinstance(agreement, Mapping) else None


def rescore(args: argparse.Namespace) -> int:
    locked = _read(args.locked_results)
    cases_payload = _read(args.cases)
    judgment_payload = _read(args.judgments)
    cases = {case["id"]: case for case in cases_payload["cases"]}
    paper_origins = (
        {
            paper["paper_id"]: paper.get("sample_origin", "unknown")
            for paper in _read(args.papers)["papers"]
        }
        if args.papers
        else {}
    )
    judgments: dict[str, dict[str, int]] = defaultdict(dict)
    for item in judgment_payload["judgments"]:
        judgments[item["case_id"]][item["chunk_id"]] = int(item["grade"])

    per_mode: dict[tuple[str, str], list[tuple[str, str, str, dict[str, float]]]] = (
        defaultdict(list)
    )
    query_rows: list[dict[str, Any]] = []
    for ranking_result in locked["rankings"]:
        case = cases[ranking_result["case_id"]]
        relevance = {
            (chunk_id if ":" in chunk_id else f"{case['paper_id']}:{chunk_id}"): int(
                grade
            )
            for chunk_id, grade in case["authored_relevance"].items()
        }
        relevance.update(judgments.get(case["id"], {}))
        scoped_relevance = (
            relevance
            if ranking_result["scope"] == "corpus"
            else {
                chunk_id: grade
                for chunk_id, grade in relevance.items()
                if chunk_id.startswith(f"{case['paper_id']}:")
            }
        )
        query_type = _canonical_query_type(case.get("query_type", "other"))
        metrics_by_mode: dict[str, dict[str, float]] = {}
        for mode, rows in ranking_result["modes"].items():
            ranking = [row["chunk_id"] for row in rows]
            metrics: dict[str, float] = {}
            for depth in DEFAULT_METRIC_DEPTHS:
                metrics.update(query_metrics(ranking, scoped_relevance, depth=depth))
            metrics_by_mode[mode] = metrics
            per_mode[(ranking_result["scope"], mode)].append(
                (case["paper_id"], case["id"], query_type, metrics)
            )
        query_rows.append(
            {
                "case_id": case["id"],
                "paper_id": case["paper_id"],
                "sample_origin": paper_origins.get(case["paper_id"], "unknown"),
                "query_type": query_type,
                "scope": ranking_result["scope"],
                "relevance": scoped_relevance,
                "metrics": metrics_by_mode,
            }
        )

    aggregate: dict[str, dict[str, Any]] = defaultdict(dict)
    stratified: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for (scope, mode), rows in per_mode.items():
        metrics = [row[3] for row in rows]
        aggregate[scope][mode] = {
            "queries": len(rows),
            "metrics": _mean_metrics(metrics),
            "paper_cluster_bootstrap_95_ci": _paper_cluster_ci(
                [(row[0], row[3]) for row in rows],
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed,
            ),
        }
        by_type: dict[str, list[Mapping[str, float]]] = defaultdict(list)
        for _paper_id, _case_id, query_type, row_metrics in rows:
            by_type[query_type].append(row_metrics)
        for query_type, type_rows in by_type.items():
            stratified[scope][query_type][mode] = {
                "queries": len(type_rows),
                "metrics": _mean_metrics(type_rows),
            }

    paired: dict[str, dict[str, Any]] = defaultdict(dict)
    for scope in aggregate:
        for challenger, baseline in PRIMARY_COMPARISONS:
            challenger_rows = {
                case_id: (paper_id, metrics)
                for paper_id, case_id, _query_type, metrics in per_mode[
                    (scope, challenger)
                ]
            }
            baseline_rows = {
                case_id: metrics
                for _paper_id, case_id, _query_type, metrics in per_mode[
                    (scope, baseline)
                ]
            }
            if not challenger_rows or challenger_rows.keys() != baseline_rows.keys():
                continue
            paired_rows = [
                (paper_id, case_id, challenger_metrics, baseline_rows[case_id])
                for case_id, (paper_id, challenger_metrics) in challenger_rows.items()
            ]
            point_delta = {
                metric: round(
                    sum(
                        challenger_metrics[metric] - baseline_metrics[metric]
                        for _paper_id, _case_id, challenger_metrics, baseline_metrics in paired_rows
                    )
                    / len(paired_rows),
                    4,
                )
                for metric in paired_rows[0][2]
            }
            paired[scope][f"{challenger}_minus_{baseline}"] = {
                "delta": point_delta,
                "paper_cluster_bootstrap_95_ci": _paired_cluster_delta_ci(
                    paired_rows,
                    samples=args.bootstrap_samples,
                    seed=args.bootstrap_seed,
                ),
            }

    by_origin: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    if args.papers:
        origin_rows: dict[
            tuple[str, str, str], list[tuple[str, Mapping[str, float]]]
        ] = defaultdict(list)
        for row in query_rows:
            for mode, metrics in row["metrics"].items():
                origin_rows[(row["sample_origin"], row["scope"], mode)].append(
                    (row["paper_id"], metrics)
                )
        for (origin, scope, mode), rows in origin_rows.items():
            by_origin[origin][scope][mode] = {
                "queries": len(rows),
                "metrics": _mean_metrics([metrics for _paper_id, metrics in rows]),
                "paper_cluster_bootstrap_95_ci": _paper_cluster_ci(
                    rows,
                    samples=args.bootstrap_samples,
                    seed=args.bootstrap_seed,
                ),
            }

    output = {
        key: value
        for key, value in locked.items()
        if key not in {"aggregate", "queries"}
    }
    output.update(
        {
            "schema_version": 4 if args.papers else 3,
            "rescored_at": datetime.now(UTC).isoformat(),
            "locked_results_sha256": _sha256(args.locked_results),
            "cases_sha256": _sha256(args.cases),
            **({"papers_sha256": _sha256(args.papers)} if args.papers else {}),
            "judgments_sha256": _sha256(args.judgments),
            "judgments_supplied": True,
            "judgment_count": sum(len(value) for value in judgments.values()),
            "agreement": _agreement(judgment_payload),
            "aggregate": dict(aggregate),
            "stratified_by_query_type": {
                scope: dict(values) for scope, values in stratified.items()
            },
            **(
                {
                    "stratified_by_sample_origin": {
                        origin: {scope: dict(modes) for scope, modes in scopes.items()}
                        for origin, scopes in by_origin.items()
                    }
                }
                if args.papers
                else {}
            ),
            "paired_deltas": dict(paired),
            "queries": query_rows,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    return rescore(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
