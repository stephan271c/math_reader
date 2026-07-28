from __future__ import annotations

from types import SimpleNamespace

import pytest

from doc_processing.research_pipeline.s06_analysis.statement_repair_workflow_evaluation import (
    PaperWorkflowObservations,
    ProductionRepairObservation,
    ReferenceProjectionObservation,
    SourceOnlyStatementObservation,
    aggregate_workflow_observations,
    assert_production_case_parity,
    build_body_difference_observations,
)
from doc_processing.research_pipeline.s06_analysis.statement_repair_evaluation import (
    ProductionRepairEvidence,
)
from doc_processing.text_spans import TextSpan


def _case(*, projected: str | None, llm: str) -> SimpleNamespace:
    return SimpleNamespace(
        case_id="case-a",
        paper_id="paper-a",
        tex_id="tex-a",
        llm_stable_id="part.json#0",
        identity_selected=True,
        replay_unavailable_reason=None,
        projected_tex_body=projected,
        llm_body=llm,
        raw_tex_body=projected,
    )


def test_body_difference_observes_single_token_changes_without_proposing_them() -> None:
    observations = build_body_difference_observations(
        [
            _case(
                projected="Every value is strictly positive.",
                llm="Every value is positive.",
            )
        ],
        [SimpleNamespace(case_id="case-a", material_omission=False)],
    )
    assert len(observations) == 1
    assert observations[0].kind == "small_local_difference"
    assert observations[0].missing_tex_token_count == 1
    assert observations[0].material_omission is False


def test_body_difference_records_projection_abstention() -> None:
    observation = build_body_difference_observations(
        [_case(projected=None, llm="Every value is positive.")],
        [SimpleNamespace(case_id="case-a", material_omission=False)],
    )[0]
    assert observation.kind == "projection_unavailable"
    assert observation.tex_token_count == 0


def test_source_only_observation_requires_exact_ocr_slice() -> None:
    with pytest.raises(ValueError, match="equal its OCR slice"):
        SourceOnlyStatementObservation(
            "paper-a",
            "tex-a",
            "theorem",
            "duplicate_overlap",
            "accepted",
            TextSpan(10, 20),
            "short",
            "A source theorem.",
        )


def test_workflow_aggregate_keeps_statement_and_reference_strata_separate() -> None:
    source = SourceOnlyStatementObservation(
        "paper-a",
        "tex-a",
        "theorem",
        "admitted",
        "accepted",
        TextSpan(0, 12),
        "OCR theorem.",
        "TeX theorem.",
        4,
    )
    reference = ReferenceProjectionObservation(
        "paper-a",
        "mention-a",
        r"\ref{theorem-a}",
        "projected",
        0,
        1,
        4,
        7,
        "statement",
        None,
    )
    paper = PaperWorkflowObservations(
        "paper-a",
        2,
        1,
        1,
        (source,),
        (reference,),
        body_repairs=(
            ProductionRepairObservation(
                "paper-a",
                "tex-a",
                "part.json#0",
                ProductionRepairEvidence(
                    "replace_from_tex",
                    "fixture",
                    "tex",
                    "a" * 64,
                    "best_effort",
                    "f" * 64,
                ),
            ),
        ),
        statement_text_origins=(("tex", 1),),
        proof_ownership_methods=(("fuzzy_llm_proof_monotonic", 1),),
        approximate_geometry_count=1,
    )
    aggregate = aggregate_workflow_observations((paper,), ())
    assert aggregate["source_only_statements"] == {
        "count": 1,
        "by_outcome": {"admitted": 1},
    }
    assert aggregate["reference_projection"] == {
        "count": 1,
        "by_decision": {"projected": 1},
    }
    assert aggregate["body_repair_actions"] == {"replace_from_tex": 1}
    assert aggregate["body_repair_body_sources"] == {"tex": 1}
    assert aggregate["tex_projection_statuses"] == {"best_effort": 1}
    assert aggregate["statement_text_origins"] == {"tex": 1}
    assert aggregate["proof_ownership_methods"] == {"fuzzy_llm_proof_monotonic": 1}
    assert aggregate["approximate_geometry_count"] == 1
    assert len(str(aggregate["semantic_sha256"])) == 64


def test_production_case_parity_rejects_action_or_body_source_mismatch() -> None:
    repair = ProductionRepairEvidence(
        "replace_from_tex", "fixture", "tex", "a" * 64, "rendered", "f" * 64
    )
    paper = PaperWorkflowObservations(
        "paper-a",
        1,
        1,
        1,
        (),
        (),
        body_repairs=(
            ProductionRepairObservation("paper-a", "tex-a", "part.json#0", repair),
        ),
    )
    matching_case = SimpleNamespace(
        paper_id="paper-a",
        tex_id="tex-a",
        llm_stable_id="part.json#0",
        production_repair=repair,
    )
    assert_production_case_parity((paper,), (matching_case,))  # type: ignore[arg-type]
    digest_mismatch = SimpleNamespace(
        paper_id="paper-a",
        tex_id="tex-a",
        llm_stable_id="part.json#0",
        production_repair=ProductionRepairEvidence(
            "replace_from_tex", "fixture", "tex", "a" * 64, "rendered", "e" * 64
        ),
    )
    with pytest.raises(ValueError, match="production/case repair mismatch"):
        assert_production_case_parity((paper,), (digest_mismatch,))  # type: ignore[arg-type]
    mismatched = SimpleNamespace(
        paper_id="paper-a",
        tex_id="tex-a",
        llm_stable_id="part.json#0",
        production_repair=ProductionRepairEvidence(
            "replace_from_ocr", "fixture", "ocr", "b" * 64, None, "e" * 64
        ),
    )
    with pytest.raises(ValueError, match="production/case repair mismatch"):
        assert_production_case_parity((paper,), (mismatched,))  # type: ignore[arg-type]
