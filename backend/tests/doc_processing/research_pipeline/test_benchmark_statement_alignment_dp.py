from __future__ import annotations

import json
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.benchmark_numba_proof_endpoints import (
    benchmark_numba_and_proof_endpoints,
)
from doc_processing.research_pipeline.s06_analysis.benchmark_statement_alignment_dp import (
    AlignmentCase,
    load_alignment_cases,
)


def test_alignment_case_loader_preserves_production_shaped_corpus_inputs(
    tmp_path: Path,
) -> None:
    processed_data_root = tmp_path / "processed_data"
    processed_output_root = tmp_path / "processed_output"
    paper_relative = Path("1-100") / "paper"
    split_directory = processed_data_root / paper_relative / "split"
    model_directory = (
        processed_output_root / paper_relative / "llm_output" / "test-model"
    )
    split_directory.mkdir(parents=True)
    model_directory.mkdir(parents=True)
    part_name = "paper_part_001"
    (split_directory / f"{part_name}.md").write_text(
        "north south east west red blue green orange "
        "alpha beta gamma cedar birch maple oak pine ash elm fir spruce willow poplar "
        "beech delta epsilon zeta silver gold copper iron tin zinc lead nickel cobalt "
        "after finalone finaltwo finalthree finalfour",
        encoding="utf-8",
    )
    (model_directory / f"{part_name}.json").write_text(
        json.dumps(
            {
                "response": [
                    {
                        "statement": "alpha beta gamma",
                        "proof": "delta epsilon zeta",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cases, corpus = load_alignment_cases(
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        model_directory="test-model",
    )

    assert [case.source_kind for case in cases] == ["statement", "proof"]
    assert [case.query for case in cases] == [
        ("alpha", "beta", "gamma"),
        ("delta", "epsilon", "zeta"),
    ]
    assert [case.candidate for case in cases] == [
        (
            "north",
            "south",
            "east",
            "west",
            "red",
            "blue",
            "green",
            "orange",
            "alpha",
            "beta",
            "gamma",
            "cedar",
            "birch",
            "maple",
            "oak",
            "pine",
            "ash",
            "elm",
            "fir",
            "spruce",
            "willow",
            "poplar",
        ),
        (
            "pine",
            "ash",
            "elm",
            "fir",
            "spruce",
            "willow",
            "poplar",
            "beech",
            "delta",
            "epsilon",
            "zeta",
            "silver",
            "gold",
            "copper",
            "iron",
            "tin",
            "zinc",
            "lead",
            "nickel",
            "cobalt",
            "after",
            "finalone",
        ),
    ]
    assert [case.case_id for case in cases] == [
        "paper_part_001:0:statement:0",
        "paper_part_001:0:proof:0",
    ]
    assert all(case.paper_id == "paper" for case in cases)
    assert corpus == {
        "papers": 1,
        "parts": 1,
        "statement_queries": 1,
        "proof_queries": 1,
        "cases": 2,
    }


def test_numba_and_proof_endpoint_benchmark_reports_selected_kernel_results() -> None:
    proof = tuple(f"proof{index}" for index in range(128))
    cases = [
        AlignmentCase(
            case_id="paper:statement:0",
            paper_id="paper",
            source_kind="statement",
            query=("a", "b"),
            candidate=("before", "a", "b", "after"),
        ),
        AlignmentCase(
            case_id="paper:proof:0",
            paper_id="paper",
            source_kind="proof",
            query=proof,
            candidate=("before", *proof, "after"),
        ),
    ]

    report = benchmark_numba_and_proof_endpoints(cases)

    assert report["numba_exact_matches"] == 2
    assert report["numba_evidence_exact_matches"] == 2
    assert report["long_proof_cases"] == 1
    assert report["proof_search_tiers"] == {"full_exact": 1}
    assert report["proof_endpoint_fast_paths"] == 1
    assert report["proof_full_fallbacks"] == 0
    assert report["proof_span_matches"] == 1
