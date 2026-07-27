from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    load_candidates,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    CandidateReport,
    MatchResult,
    ReferenceAnalysisReport,
    ReferenceSummary,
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


def test_candidate_global_index_is_assigned_immutably(tmp_path: Path) -> None:
    llm_output_dir = tmp_path / "llm_output"
    llm_output_dir.mkdir()
    payload_1 = {"response": [{"type": "theorem", "statement": "zeta"}]}
    payload_2 = {"response": [{"type": "theorem", "statement": "alpha"}]}
    (llm_output_dir / "paper_part_002.json").write_text(
        json.dumps(payload_1), encoding="utf-8"
    )
    (llm_output_dir / "paper_part_001.json").write_text(
        json.dumps(payload_2), encoding="utf-8"
    )

    candidates, parse_errors, _, parse_warnings = load_candidates([llm_output_dir])

    assert parse_errors == []
    assert parse_warnings == []
    assert [candidate.global_index for candidate in candidates] == [0, 1]
    assert candidates[0].statement_raw == "alpha"
    with pytest.raises(FrozenInstanceError):
        candidates[0].global_index = 99


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        pytest.param((0, 0, 0), None, id="empty"),
        pytest.param((2, 0, 0), 1.0, id="true-positive-only"),
        pytest.param((0, 2, 0), None, id="false-positive-only"),
        pytest.param((0, 0, 2), 0.0, id="false-negative-only"),
        pytest.param((2, 1, 2), 0.5, id="mixed"),
    ],
)
def test_reference_report_summary_uses_shared_recall_policy(
    counts: tuple[int, int, int], expected: float | None
) -> None:
    true_positive, false_positive, false_negative = counts
    report = ReferenceAnalysisReport(
        enabled=True,
        status="ok",
        reason=None,
        summary=ReferenceSummary(
            found_total=true_positive,
            extra_total=false_positive,
            missing_total=false_negative,
            correct_link_total=true_positive,
            extra_pred_link_total=false_positive,
            missing_link_total=false_negative,
        ),
    ).to_dict()

    assert report["summary"]["recall"] == expected
    assert report["summary"]["link_recall"] == expected
