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
    assert result.statement_decisions == ()
    assert result.fidelity_decisions == ()


def test_untrusted_tex_can_match_but_cannot_replace_the_admitted_statement() -> None:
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
        tex_source_trusted=False,
    )

    assert result.statement_decisions[0].decision == "matched"
    assert result.fidelity_decisions[0].action == "abstain"
    assert result.fidelity_decisions[0].final_text_origin == "llm"
    assert result.statements[0] == admitted_statement_payload(admitted)
