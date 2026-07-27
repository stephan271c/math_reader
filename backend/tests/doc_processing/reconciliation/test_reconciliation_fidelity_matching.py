from __future__ import annotations

from dataclasses import replace

import pytest

import doc_processing.reconciliation.reconciler as reconciler_module
from doc_processing.matching.content import (
    ContentGateThresholds,
)
from doc_processing.reconciliation import (
    ReconciliationPolicy,
    reconcile_statements,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    TexDisplayDiagnostic,
    TexStatementDisplayProjection,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement as _llm,
    tex_proof as _proof,
    tex_result as _tex,
    tex_statement as _statement,
    tex_with_display as _tex_with_display,
)


def test_exact_match_is_one_to_one_and_keeps_llm_payload() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].method == "exact"
    assert result.statements[0]["statement"] == text
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(text))


def test_fidelity_classifies_complete_ocr_without_mutating_when_disabled() -> None:
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    complete = f"{partial} Uniqueness follows."
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
        policy=ReconciliationPolicy(automatic_fidelity_repair_enabled=False),
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "llm_incomplete_ocr_complete"
    assert fidelity.action == "abstain"
    assert fidelity.final_text_origin == "llm"
    assert result.statements[0]["statement"] == partial


def test_fidelity_decision_rejects_unknown_or_impossible_states() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex_with_display(_statement(0, text), text),
        llm_spans={0: (0, len(text))},
    )
    decision = result.fidelity_decisions[0]

    with pytest.raises(ValueError, match="unknown fidelity outcome"):
        replace(decision, outcome="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="incompatible"):
        replace(decision, action="replace_from_tex")


def test_fidelity_replaces_incomplete_llm_with_unique_whole_ocr_body() -> None:
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    complete = f"{partial} Uniqueness follows."
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "llm_incomplete_ocr_complete"
    assert fidelity.action == "replace_from_ocr"
    assert fidelity.final_text_origin == "ocr"
    assert result.statements[0]["statement"] == complete
    location = dict(result.statement_locations)[0]
    assert markdown[location.span.start : location.span.end] == complete


def test_fidelity_does_not_relocate_an_admitted_span_to_another_occurrence() -> None:
    partial = (
        "Every compact metric space has a finite epsilon net and one countable "
        "dense subset under the stated regularity assumptions."
    )
    complete = f"{partial} Canonically."
    markdown = f"{partial}\n\nRepeated discussion:\n{complete}"
    statement = _statement(0, complete)

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (0, len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.action == "abstain"
    assert fidelity.reason_codes == ("ocr_candidate_does_not_contain_llm_content",)
    assert result.statements[0]["statement"] == partial
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(partial))


def test_fidelity_fails_fast_on_contradictory_admitted_statement_order() -> None:
    first = "First unique theorem body."
    second = "Second unique theorem body."
    third = "Third unique theorem body."
    markdown = f"{third}\n\n{second}\n\n{first}"
    starts = {text: markdown.index(text) for text in (first, second, third)}

    with pytest.raises(ValueError, match="contradict statement order"):
        reconcile_statements(
            [_llm(first, 0), _llm(second, 1), _llm(third, 2)],
            markdown_text=markdown,
            tex_result=_tex(
                (
                    _statement(0, first),
                    _statement(1, second),
                    _statement(2, third),
                )
            ),
            llm_spans={
                0: (starts[first], starts[first] + len(first)),
                1: (starts[second], starts[second] + len(second)),
                2: (starts[third], starts[third] + len(third)),
            },
        )


def test_fidelity_replaces_a_middle_omission_from_whole_ocr_body() -> None:
    complete = "Every compact metric space has a finite epsilon net and one dense set."
    partial = "Every compact has a finite epsilon net and one dense set."
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        tex_source_trusted=True,
    )

    assert result.fidelity_decisions[0].action == "replace_from_ocr"
    assert result.statements[0]["statement"] == complete
    location = dict(result.statement_locations)[0]
    assert markdown[location.span.start : location.span.end] == complete


def test_proof_attachment_uses_the_repaired_statement_boundary() -> None:
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    complete = f"{partial} Uniqueness follows."
    proof_text = "The conclusion follows from the preceding compactness argument."
    markdown = f"# Theorem 1\n{complete}\n# Proof\n{proof_text}"
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")
    proof = _proof(1, proof_text, owner_id=statement.tex_id)
    tex_result = replace(
        _tex((statement,), (proof,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection("rendered", complete)
        },
    )

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    statement_span = dict(result.statement_locations)[0].span
    proof_decision = result.proof_decisions[0]
    assert proof_decision.decision == "attached"
    assert proof_decision.markdown_start_offset is not None
    assert proof_decision.markdown_start_offset >= statement_span.end


def test_fidelity_expansion_blocks_overlapping_source_only_recovery() -> None:
    partial = (
        "Every compact metric space in this complete separable setting has one "
        "finite epsilon net for every positive scale and admits a fixed countable "
        "dense subset under the stated regularity assumptions and all compatible "
        "maps preserve these objects throughout the canonical construction."
    )
    added = "The final uniqueness clause holds for every admissible construction."
    complete = f"{partial} {added}"
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    start = markdown.index(partial)
    owner = _statement(0, complete, display_number="1")
    duplicate = _statement(1, added)
    tex_result = replace(
        _tex((owner, duplicate)),
        statement_display_projections={
            owner.tex_id: TexStatementDisplayProjection("rendered", complete),
            duplicate.tex_id: TexStatementDisplayProjection("rendered", added),
        },
    )

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    assert result.fidelity_decisions[0].action == "replace_from_ocr"
    assert result.statement_decisions[1].decision == "ambiguous"
    assert len(result.statements) == 1
    assert len(result.statement_locations) == 1


def test_fidelity_abstains_when_part_of_missing_content_is_in_proof() -> None:
    partial = (
        "Every compact metric space in this complete setting has a finite epsilon "
        "net at every positive scale and admits a countable dense subset under "
        "the stated regularity assumptions while all compatible maps preserve "
        "these objects throughout the canonical construction."
    )
    relocated = "The first omitted conclusion holds."
    complete = f"{partial} {relocated} A second conclusion follows."
    markdown = f"# Theorem 1\n{complete}\n# Proof\n{relocated}"
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0, proof=relocated)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "local_content_conflict"
    assert fidelity.action == "abstain"
    assert "missing_content_is_in_llm_related_field" in fidelity.reason_codes
    assert result.statements[0]["statement"] == partial
    assert result.statements[0]["proof"] == relocated


def test_fidelity_replaces_from_tex_without_claiming_complete_ocr_geometry() -> None:
    complete = (
        "Every compact metric space has a finite epsilon net and one dense set. "
        "Uniqueness follows."
    )
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    markdown = f"# Theorem 1\n{partial}\n# Proof\nImmediate."
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "ocr_incomplete_tex_complete"
    assert fidelity.action == "replace_from_tex"
    assert fidelity.final_text_origin == "tex"
    assert result.statements[0]["statement"] == complete
    assert dict(result.statement_locations) == {}
    assert fidelity.visible_ocr_start_offset == start
    assert "complete_ocr_body_not_established" in fidelity.reason_codes
    assert "ocr_locator:completeness_gate" in fidelity.reason_codes


def test_fidelity_does_not_publish_a_high_scoring_but_incomplete_ocr_body() -> None:
    words = [f"term{index}" for index in range(50)]
    complete = " ".join(words) + "."
    ocr_partial = " ".join(words[:-2]) + "."
    llm_partial = " ".join(words[:-5]) + "."
    markdown = f"# Theorem 1\n{ocr_partial}\n# Proof\nImmediate."
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(llm_partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: None},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.tex_ocr_scores is not None
    assert fidelity.tex_ocr_scores.multiset_recall >= 0.94
    assert fidelity.outcome == "ocr_incomplete_tex_complete"
    assert fidelity.action == "replace_from_tex"
    assert "ocr_candidate_incomplete_against_tex" in fidelity.reason_codes
    assert result.statements[0]["statement"] == complete
    assert dict(result.statement_locations) == {}


def test_fidelity_abstains_when_strict_tex_projection_abstained() -> None:
    text = "Every compact metric space has a finite epsilon net and one dense set."
    statement = _statement(0, text)
    tex_result = replace(
        _tex((statement,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                status="abstained",
                markdown=None,
                diagnostics=(
                    TexDisplayDiagnostic("complex_macro", "parameterized macro"),
                ),
            )
        },
    )

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=tex_result,
        llm_spans={0: (0, len(text))},
        tex_source_trusted=True,
    )

    assert result.fidelity_decisions[0].outcome == "not_evaluable"
    assert result.fidelity_decisions[0].action == "abstain"
    assert result.statements[0]["statement"] == text


def test_unknown_commands_cannot_create_an_exact_or_fuzzy_identity() -> None:
    shared = "Every sufficiently regular compact object has one canonical limit"
    tex_text = rf"{shared} \Foo."
    llm_text = rf"{shared} \Bar."

    result = reconcile_statements(
        [_llm(llm_text, 0, statement_type="Theorem")],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text, statement_type="lemma"),)),
        llm_spans={0: (0, len(llm_text))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    decision = result.statement_decisions[0]
    assert decision.decision in {"ambiguous", "unmatched"}
    assert decision.method != "exact"
    assert result.statements[0]["type"] == "Theorem"


def test_shared_unknown_command_is_not_exact_but_can_match_by_full_body() -> None:
    text = "Every sufficiently regular compact object has one canonical limit \\Foo."

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    decision = result.statement_decisions[0]
    assert decision.decision == "matched"
    assert decision.method == "fuzzy"


def test_conflicting_lossy_math_structures_do_not_match() -> None:
    shared = "For every sufficiently regular compact object the canonical value is"
    tex_text = rf"{shared} \frac{{n}}{{k}}."
    llm_text = rf"{shared} \binom{{n}}{{k}}."

    result = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text),)),
        llm_spans={0: (0, len(llm_text))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    assert result.statement_decisions[0].decision in {"ambiguous", "unmatched"}
    assert result.statement_decisions[0].method != "exact"


def test_large_exact_duplicate_group_abstains() -> None:
    text = "A repeated statement body used to exercise exact matching buckets."
    result = reconcile_statements(
        [_llm(text, index) for index in range(500)],
        markdown_text=text,
        tex_result=_tex(tuple(_statement(index, text) for index in range(500))),
    )

    assert len(result.statement_decisions) == 500
    assert {decision.decision for decision in result.statement_decisions} == {
        "ambiguous"
    }
    assert {decision.reason for decision in result.statement_decisions} == {
        "repeated exact content is not a mutual singleton"
    }


def test_public_reconciliation_classifies_raw_locations_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Every compact metric space has a finite epsilon net."
    original = reconciler_module.classify_statement_span_offsets
    calls = 0

    def counting_classification(
        *,
        document_markdown: str,
        statement_text: str,
        start: object,
        end: object,
    ) -> StatementSpanValidation:
        nonlocal calls
        calls += 1
        return original(
            document_markdown=document_markdown,
            statement_text=statement_text,
            start=start,
            end=end,
        )

    monkeypatch.setattr(
        reconciler_module,
        "classify_statement_span_offsets",
        counting_classification,
    )

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=None,
        llm_spans={0: (0, len(text))},
    )

    assert calls == 1
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(text))


def test_exact_match_ignores_llm_type_and_publishes_tex_type() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0, statement_type="Lemma")],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.statement_decisions[0].decision == "matched"
    assert result.statements[0]["type"] == "Theorem"


def test_repeated_exact_content_is_ambiguous() -> None:
    text = "A repeated theorem statement with enough words for matching."
    result = reconcile_statements(
        [_llm(text, 0), _llm(text, 1)],
        markdown_text=f"{text}\n{text}",
        tex_result=_tex((_statement(0, text),)),
    )
    assert result.statement_decisions[0].decision == "ambiguous"
    assert result.tex_to_final_index == ()


def test_repeated_exact_content_is_not_disambiguated_by_llm_type() -> None:
    text = "A shared body can occur under two distinct statement environments."
    result = reconcile_statements(
        [
            _llm(text, 0, statement_type="Theorem"),
            _llm(text, 1, statement_type="Lemma"),
        ],
        markdown_text=f"{text}\n{text}",
        tex_result=_tex(
            (
                _statement(0, text, statement_type="theorem"),
                _statement(1, text, statement_type="lemma"),
            )
        ),
    )
    assert [row.decision for row in result.statement_decisions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert result.tex_to_final_index == ()


def test_fuzzy_match_obeys_threshold_and_order_evidence() -> None:
    tex_text = "Every bounded sequence of real numbers has a convergent subsequence."
    llm_text = (
        "Every bounded sequence in the real numbers has a convergent subsequence."
    )
    result = reconcile_statements(
        [_llm(llm_text, 0, statement_type="Lemma")],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text),)),
        llm_spans={0: (0, len(llm_text))},
        policy=replace(
            ReconciliationPolicy(),
            duplicate_gate=ContentGateThresholds(4, 0.75, 0.75, 0.75),
        ),
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].method == "fuzzy"
    assert result.statements[0]["type"] == "Theorem"
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(llm_text))


def test_fuzzy_match_requires_the_minimum_shared_token_evidence() -> None:
    tex_text = "alpha beta gamma delta epsilon zeta eta theta"
    llm_text = "alpha beta gamma delta epsilon zeta eta iota"
    tex_result = _tex((_statement(0, tex_text),))

    default = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=tex_result,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )
    relaxed = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=tex_result,
        policy=replace(
            ReconciliationPolicy(automatic_recovery_enabled=False),
            duplicate_gate=ContentGateThresholds(7, 0.80, 0.70, 0.70),
        ),
    )

    assert default.statement_decisions[0].decision == "unmatched"
    assert relaxed.statement_decisions[0].decision == "matched"


