from __future__ import annotations

from typing import Literal

import pytest

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.reconciliation import reconcile_statements
from tests.statement_scenarios import (
    admitted_statement_payload,
    available_tex_result,
    unusable_tex_result,
)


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
    assert result.statement_text_origins == ("tex",)
    assert result.statements[0]["statement"] == source_claim
