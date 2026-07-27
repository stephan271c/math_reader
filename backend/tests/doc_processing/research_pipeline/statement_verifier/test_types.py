from __future__ import annotations

import pytest

from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    CandidateReport,
    MatchResult,
)


def _candidate() -> CandidateReport:
    return CandidateReport(
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=0,
        global_index=0,
        type="definition",
        excerpt="alpha beta gamma",
        metrics={},
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {"result": "matched", "match_quality": "exact"},
            "requires best_same_type_candidate",
            id="matched-needs-candidate",
        ),
        pytest.param(
            {
                "result": "covered",
                "match_quality": "covered",
                "best_same_type_candidate": _candidate(),
            },
            "requires coverage_metrics",
            id="covered-needs-coverage",
        ),
        pytest.param(
            {"result": "missing", "match_quality": "exact"},
            "requires match_quality='none'",
            id="missing-needs-none-quality",
        ),
    ],
)
def test_match_result_rejects_invalid_domain_combinations(
    overrides: dict[str, object], message: str
) -> None:
    values = {
        "gold_index": 1,
        "gold_type": "definition",
        "gold_label": None,
        "gold_line_number": 1,
        "gold_excerpt": "alpha beta gamma",
        "result": "missing",
        "reason": "test",
        "match_quality": "none",
        "coverage_metrics": None,
        "recovered_out_of_window": False,
        "best_same_type_candidate": None,
        "best_cross_type_candidate": None,
        **overrides,
    }
    with pytest.raises(ValueError, match=message):
        MatchResult(**values)  # type: ignore[arg-type]
