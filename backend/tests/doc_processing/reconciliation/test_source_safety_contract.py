from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.reconciliation import reconcile_statements
from tests.statement_scenarios import (
    admitted_statement_payload,
    available_tex_result,
    unusable_tex_result,
)


def test_production_reconciliation_has_no_research_or_retired_policy_imports() -> None:
    root = Path(__file__).parents[3] / "doc_processing" / "reconciliation"
    source = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))

    assert "research_pipeline" not in source
    for retired in (
        "StatementRepairCandidate",
        "StatementFidelityDecision",
        "OccupiedSpanRepairDecision",
        "automatic_fidelity_repair_enabled",
        "automatic_occupied_span_repair_enabled",
    ):
        assert retired not in source


def test_neutral_matching_has_no_production_or_research_imports() -> None:
    root = Path(__file__).parents[3] / "doc_processing" / "matching"
    source = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))

    assert "doc_processing.reconciliation" not in source
    assert "doc_processing.research_pipeline" not in source


@pytest.mark.parametrize("tex_status", ["invalid", "unavailable"])
def test_unusable_tex_preserves_the_complete_admitted_llm_payload(
    tex_status: Literal["invalid", "unavailable"],
) -> None:
    statement = "Every admitted field must survive an unusable TeX source."
    payload = admitted_statement_payload(statement)
    source = FlattenedStatement.from_payload(payload)

    result = reconcile_statements(
        [source],
        markdown_text=statement,
        tex_result=unusable_tex_result(tex_status),
        llm_spans={0: (0, len(statement))},
    )

    assert result.statements == (payload,)
    assert result.statement_text_origins == ("llm",)
    assert result.render_admission_decisions == ()
    assert result.pair_decisions == ()


def test_linked_incomplete_statement_uses_complete_tex_guided_ocr_body() -> None:
    admitted = (
        "Every compact metric space has a finite epsilon net and one countable "
        "dense subset under the stated regularity assumptions."
    )
    source_claim = f"{admitted} Uniqueness follows."
    source = FlattenedStatement.from_payload(admitted_statement_payload(admitted))
    tex_result = available_tex_result(source_claim=source_claim)

    result = reconcile_statements(
        [source],
        markdown_text=source_claim,
        tex_result=tex_result,
        llm_spans={0: (0, len(admitted))},
    )

    assert result.pair_decisions[0].outcome == "paired"
    assert result.fragment_decisions[0].kind == "paired_containment"
    assert result.statement_text_origins == ("ocr",)
    assert result.statements[0]["statement"] == source_claim
