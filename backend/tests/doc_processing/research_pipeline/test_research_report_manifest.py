from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from doc_processing.research_pipeline.s06_analysis.research_report_manifest import (
    ResearchReportManifest,
    main,
    write_report_manifest,
)


FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures/research_report_manifest"


def _textual_metrics() -> dict[str, float]:
    return {
        "recall": 0.8,
        "candidate_recall_at_k": 0.9,
        "confirmed_precision": 0.95,
        "harmful_wrong_identity_rate": 0.01,
        "retained_index_growth": 0.1,
        "context_growth": 0.05,
        "label_coverage": 0.75,
    }


def test_manifest_generation_is_byte_stable(tmp_path) -> None:
    corpus = FIXTURE_ROOT / "corpus.json"
    labels = FIXTURE_ROOT / "labels.csv"
    manifest = ResearchReportManifest(
        report_family="fixture-textual-policy",
        generator_id="tests.fixture",
        generator_version="1",
        command="python -m tests.fixture --input corpus.json",
        corpus_id="fixture-v1",
        input_files=(corpus,),
        label_source="human review fixture",
        label_files=(labels,),
        policy_configuration={"candidate_rank": 3},
        random_seed=0,
        shard="all",
        ordering="paper_id,case_id",
        coverage_kind="caller_supplied_labeled_incomplete",
        summary_metrics=_textual_metrics(),
        coverage_gaps=("one paper fixture",),
        promotion_criteria={"recall_non_regression": True},
        textual_policy=True,
    )
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    write_report_manifest(manifest, first)
    write_report_manifest(manifest, second)

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == (FIXTURE_ROOT / "expected_manifest.json").read_bytes()
    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["reproducibility"]["timestamp_omitted_for_stability"] is True
    assert len(payload["semantic_sha256"]) == 64


def test_manifest_cli_is_byte_stable_for_checked_in_fixture(
    tmp_path, monkeypatch
) -> None:
    first = tmp_path / "cli-first.json"
    second = tmp_path / "cli-second.json"
    common_args = [
        "research_report_manifest",
        "--report-family",
        "fixture-textual-policy",
        "--generator-id",
        "tests.fixture",
        "--generator-version",
        "1",
        "--command",
        "python -m tests.fixture --input corpus.json",
        "--corpus-id",
        "fixture-v1",
        "--input",
        str(FIXTURE_ROOT / "corpus.json"),
        "--label-source",
        "human review fixture",
        "--label",
        str(FIXTURE_ROOT / "labels.csv"),
        "--policy-configuration",
        str(FIXTURE_ROOT / "policy.json"),
        "--summary-metrics",
        str(FIXTURE_ROOT / "summary_metrics.json"),
        "--promotion-criteria",
        str(FIXTURE_ROOT / "promotion_criteria.json"),
        "--coverage-kind",
        "caller_supplied_labeled_incomplete",
        "--coverage-gap",
        "one paper fixture",
        "--random-seed",
        "0",
        "--shard",
        "all",
        "--ordering",
        "paper_id,case_id",
        "--textual-policy",
    ]

    for output in (first, second):
        monkeypatch.setattr(sys, "argv", [*common_args, "--output", str(output)])
        assert main() == 0

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == (FIXTURE_ROOT / "expected_manifest.json").read_bytes()


def test_manifest_rejects_missing_labels_and_incomplete_textual_metrics() -> None:
    with pytest.raises(ValueError, match="label files"):
        ResearchReportManifest(
            report_family="bad",
            generator_id="generator",
            generator_version="1",
            command="python -m generator",
            corpus_id="corpus",
            input_files=(),
            label_source="human review",
            label_files=(),
            policy_configuration={},
            random_seed=None,
            shard=None,
            ordering="caller order",
            coverage_kind="caller_supplied_labeled",
            summary_metrics={},
            coverage_gaps=(),
            promotion_criteria={},
        )

    with pytest.raises(ValueError, match="summary is missing"):
        ResearchReportManifest(
            report_family="bad-textual",
            generator_id="generator",
            generator_version="1",
            command="python -m generator",
            corpus_id="corpus",
            input_files=(),
            label_source="none",
            label_files=(),
            policy_configuration={},
            random_seed=None,
            shard=None,
            ordering="caller order",
            coverage_kind="caller_supplied_unlabeled",
            summary_metrics={},
            coverage_gaps=(),
            promotion_criteria={"recall_non_regression": True},
            textual_policy=True,
        )


def test_manifest_distinguishes_missing_corpus_and_metrics_from_zero() -> None:
    with pytest.raises(ValueError, match="hashed corpus input"):
        ResearchReportManifest(
            report_family="missing-input",
            generator_id="generator",
            generator_version="1",
            command="python -m generator",
            corpus_id="corpus",
            input_files=(),
            label_source="none",
            label_files=(),
            policy_configuration={"policy": "fixture"},
            random_seed=None,
            shard=None,
            ordering="caller order",
            coverage_kind="synthetic",
            summary_metrics={"row_count": 0},
            coverage_gaps=("synthetic fixture",),
            promotion_criteria={"status": "not_applicable"},
        )

    metrics = _textual_metrics()
    metrics["harmful_wrong_identity_rate"] = 0.0
    manifest = ResearchReportManifest(
        report_family="zero-is-observed",
        generator_id="generator",
        generator_version="1",
        command="python -m generator",
        corpus_id="corpus",
        input_files=(FIXTURE_ROOT / "corpus.json",),
        label_source="human review fixture",
        label_files=(FIXTURE_ROOT / "labels.csv",),
        policy_configuration={"candidate_rank": 3},
        random_seed=0,
        shard="all",
        ordering="paper_id,case_id",
        coverage_kind="caller_supplied_labeled_incomplete",
        summary_metrics=metrics,
        coverage_gaps=("one paper fixture",),
        promotion_criteria={"recall_non_regression": True},
        textual_policy=True,
    )

    assert (
        manifest.to_payload()["summary_metrics"]["harmful_wrong_identity_rate"] == 0.0
    )
