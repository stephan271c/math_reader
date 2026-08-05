from __future__ import annotations

import pytest

from doc_processing.extraction.statement_offsets import (
    align_token_sequences_semi_global,
)
from doc_processing.research_pipeline.s06_analysis.benchmark_statement_alignment_dp import (
    AlignmentCase,
    AlignmentVariant,
    align_token_sequences_anchored_banded,
    benchmark_alignment_variants,
)
from doc_processing.research_pipeline.s06_analysis.benchmark_numba_proof_endpoints import (
    benchmark_numba_and_proof_endpoints,
)


@pytest.mark.parametrize(
    ("query", "candidate", "anchor_pair"),
    [
        (("a", "b"), ("x", "a", "c", "b", "y"), (0, 1)),
        (("a", "b", "a"), ("a", "a"), (0, 0)),
        (("a", "a"), ("a", "a", "a"), (0, 1)),
    ],
)
def test_full_width_anchor_band_matches_exact_dp(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
    anchor_pair: tuple[int, int],
) -> None:
    result = align_token_sequences_anchored_banded(
        query,
        candidate,
        anchor_query_index=anchor_pair[0],
        anchor_candidate_index=anchor_pair[1],
        radius=len(query) + len(candidate),
    )

    assert result.alignment == align_token_sequences_semi_global(query, candidate)
    assert result.evaluated_cells == len(query) * (len(candidate) + 1)


def test_supported_pair_guard_falls_back_for_uncertain_converged_alignment() -> None:
    query = tuple(f"token{index}" for index in range(10))
    candidate = ("before", *query[:4], *query[5:], "after")
    case = AlignmentCase(
        case_id="paper_part_001:0:statement:0",
        paper_id="paper",
        source_kind="statement",
        query=query,
        candidate=candidate,
        anchor_query_index=0,
        anchor_candidate_indices=(1,),
    )
    variant = AlignmentVariant(
        name="guarded",
        radii=(4, 8),
        require_convergence=True,
        minimum_supported_recall=0.95,
    )

    report = benchmark_alignment_variants([case], [variant], repeats=1)
    [variant_report] = report["variants"]

    assert variant_report["exact_alignment_matches"] == 1
    assert variant_report["acceptance_matches"] == 1
    assert variant_report["full_fallback_count"] == 1


def test_supported_pair_guard_keeps_strong_converged_alignment_in_band() -> None:
    query = tuple(f"token{index}" for index in range(20))
    candidate = (*(("before",) * 20), *query, *(("after",) * 20))
    case = AlignmentCase(
        case_id="paper_part_001:0:statement:0",
        paper_id="paper",
        source_kind="statement",
        query=query,
        candidate=candidate,
        anchor_query_index=5,
        anchor_candidate_indices=(25,),
    )
    variant = AlignmentVariant(
        name="guarded",
        radii=(4, 8),
        require_convergence=True,
        minimum_supported_recall=0.95,
    )

    report = benchmark_alignment_variants([case], [variant], repeats=1)
    [variant_report] = report["variants"]

    assert variant_report["exact_alignment_matches"] == 1
    assert variant_report["full_fallback_count"] == 0
    assert variant_report["cell_fraction"] < 1.0


def test_supported_pair_guard_documents_anchor_decoy_counterexample() -> None:
    query = ("x", *(f"token{index}" for index in range(1, 40)))
    decoy = list(query)
    decoy[10] = "bad10"
    decoy[20] = "bad20"
    better = list(query)
    better[0] = "y"
    candidate = (*decoy, *(("gap",) * 10), *better)
    case = AlignmentCase(
        case_id="adversarial",
        paper_id="adversarial",
        source_kind="statement",
        query=query,
        candidate=candidate,
        anchor_query_index=0,
        anchor_candidate_indices=(0,),
    )
    variant = AlignmentVariant(
        name="guarded",
        radii=(4, 8),
        require_convergence=True,
        minimum_supported_recall=0.95,
    )

    report = benchmark_alignment_variants([case], [variant], repeats=1)
    [variant_report] = report["variants"]

    assert variant_report["exact_alignment_matches"] == 0
    assert variant_report["full_fallback_count"] == 0
    [difference] = variant_report["difference_examples"]
    assert difference["baseline"]["token_start"] == 50
    assert difference["variant"]["token_start"] == 0


def test_numba_and_proof_endpoint_benchmark_reports_exact_spans() -> None:
    proof = tuple(f"proof{index}" for index in range(128))
    cases = [
        AlignmentCase(
            case_id="paper:statement:0",
            paper_id="paper",
            source_kind="statement",
            query=("a", "b"),
            candidate=("before", "a", "b", "after"),
            anchor_query_index=0,
            anchor_candidate_indices=(1,),
        ),
        AlignmentCase(
            case_id="paper:proof:0",
            paper_id="paper",
            source_kind="proof",
            query=proof,
            candidate=("before", *proof, "after"),
            anchor_query_index=0,
            anchor_candidate_indices=(1,),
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
