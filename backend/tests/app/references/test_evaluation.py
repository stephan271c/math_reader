from __future__ import annotations

from pathlib import Path

import pytest

from scripts.evaluate_reference_search import (
    QueryObservation,
    calculate_source_metrics,
    load_judgments,
)
from scripts.sync_reference_corpora import build_parser as build_sync_parser


def test_sync_command_accepts_omitted_sources_for_both_corpora_default() -> None:
    assert build_sync_parser().parse_args([]).sources == []


def test_checked_in_reference_judgments_define_a_supported_cutoff() -> None:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "fixtures/reference_search/judged_queries.json"
    )

    cutoff, queries = load_judgments(fixture)

    assert cutoff == 5
    assert {query.case_id for query in queries} >= {
        "nlab-exact-title",
        "stacks-exact-tag",
        "negative",
    }


def test_source_metrics_calculate_recall_mrr_negative_hits_and_latency() -> None:
    observations = (
        QueryObservation(
            case_id="hit-at-two",
            source="nlab",
            kind="definition",
            relevant=("nlab:target",),
            returned=("nlab:distractor", "nlab:target"),
            first_relevant_rank=2,
            elapsed_ms=1.0,
        ),
        QueryObservation(
            case_id="miss",
            source="nlab",
            kind="formula",
            relevant=("nlab:missing",),
            returned=("nlab:distractor",),
            first_relevant_rank=None,
            elapsed_ms=2.0,
        ),
        QueryObservation(
            case_id="negative",
            source="nlab",
            kind="negative",
            relevant=(),
            returned=("nlab:first", "nlab:second"),
            first_relevant_rank=None,
            elapsed_ms=4.0,
        ),
    )

    metrics = calculate_source_metrics(observations, cutoff=5)

    assert metrics["recall_at_5"] == 0.5
    assert metrics["mrr_positive"] == 0.25
    assert metrics["negative_query_hit_count"] == 2
    assert metrics["negative_query_hits"] == {"negative": 2}
    assert metrics["latency_ms"] == pytest.approx({"p50": 2.0, "p95": 3.8})
