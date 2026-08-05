"""Focused authority and safety tests for the single OCR body-repair workflow."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest

from doc_processing.matching.content import PreparedStatementContent, score_content
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation import reconciler as production_reconciler
from doc_processing.matching.command_evidence import classify_command_evidence
from doc_processing.reconciliation.statement_body_repair import (
    STATEMENT_BODY_REPAIR_VERSION,
    StatementBodyRepairDecision,
    StatementBodyRepairLlmRow,
    apply_statement_body_repair,
    repair_linked_statement,
)
from doc_processing.reconciliation.statement_linker import (
    STATEMENT_LINKER_VERSION,
    StatementLinkDecision,
    statement_correction_eligibility,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexStatementDisplayProjection

from .scenarios import (
    llm_statement,
    reconcile_with_part_scope,
    tex_proof,
    tex_result,
    tex_statement,
    tex_with_display,
)


def _prepared(text: str) -> PreparedStatementContent:
    return PreparedStatementContent.from_text(text)


def _linked(
    tex: str, llm: str, *, llm_id: str = "part.json#0"
) -> StatementLinkDecision:
    tex_content = _prepared(tex)
    llm_content = _prepared(llm)
    exact_safe = tex_content.exact_key == llm_content.exact_key
    scores = score_content(tex_content, llm_content)
    command_evidence = classify_command_evidence(tex_content, llm_content)
    eligibility = statement_correction_eligibility(
        tex_id="tex-row-0",
        llm_stable_id=llm_id,
        link_method="definitive_alignment",
        assignment_method=None,
        order_disposition=None,
        exact_safe=exact_safe,
        scores=scores,
        command_evidence=command_evidence,
        correction_margin=None,
        number_authority=None,
        tex_canonical_type=None,
        ocr_heading_type=None,
        ocr_heading_label=None,
    )
    return StatementLinkDecision(
        tex_id="tex-row-0",
        outcome="linked",
        llm_stable_id=llm_id,
        exact_safe=exact_safe,
        scores=scores,
        tie_break_id=f"tex-row-0|{llm_id}",
        command_evidence=command_evidence,
        reason=None,
        correction_eligibility=eligibility,
    )


def _row(
    body: str,
    *,
    index: int = 0,
    span: TextSpan | None,
    proof: str | None = None,
    equations: list[str] | None = None,
) -> StatementBodyRepairLlmRow:
    return StatementBodyRepairLlmRow(
        stable_id=f"part.json#{index}",
        payload=llm_statement(
            body,
            index,
            statement_type="Lemma",
            author_label="kept-label",
            proof=proof,
            equations=equations,
            references=[
                {
                    "raw": "kept reference",
                    "kind": "semantic",
                    "citation": None,
                    "target": None,
                }
            ],
        ),
        span=span,
    )


def _repair(
    complete: str,
    partial: str,
    *,
    markdown: str | None = None,
    target_span: TextSpan | None | str = "accepted",
    proof: str | None = None,
    equations: list[str] | None = None,
    other_rows: tuple[StatementBodyRepairLlmRow, ...] = (),
    claimed_spans: tuple[TextSpan, ...] | None = None,
    proof_spans: tuple[TextSpan, ...] = (),
    rendered_tex: str | None = None,
    raw_tex: str | None = None,
) -> tuple[StatementBodyRepairDecision, StatementBodyRepairLlmRow, TextSpan]:
    markdown = complete if markdown is None else markdown
    start = markdown.index(complete)
    accepted = TextSpan(start, start + len(complete))
    if target_span == "accepted":
        admitted_target_span: TextSpan | None = accepted
    else:
        assert target_span is None or isinstance(target_span, TextSpan)
        admitted_target_span = target_span
    target = _row(
        partial,
        span=admitted_target_span,
        proof=proof,
        equations=equations,
    )
    if claimed_spans is None:
        claimed_spans = (
            (admitted_target_span,) if admitted_target_span is not None else ()
        )
    rendered = complete if rendered_tex is None else rendered_tex
    decision = repair_linked_statement(
        link=_linked(rendered, partial),
        tex_content=_prepared(rendered),
        rendered_tex_content=_prepared(rendered),
        raw_tex_content=_prepared(raw_tex if raw_tex is not None else rendered),
        target=target,
        llm_rows=(target, *other_rows),
        markdown_text=markdown,
        accepted_ocr_span=accepted,
        claimed_statement_spans=claimed_spans,
        proof_spans=proof_spans,
    )
    return decision, target, accepted


def _tex_fallback(
    authored_tex: str,
    llm_body: str,
    *,
    projected_body: str | None = None,
    raw_tex: str | None = None,
    projection_status: Literal["rendered", "best_effort"] = "rendered",
) -> tuple[StatementBodyRepairDecision, StatementBodyRepairLlmRow]:
    target = _row(llm_body, span=TextSpan(4, 12))
    projected_body = authored_tex if projected_body is None else projected_body
    decision = repair_linked_statement(
        link=_linked(authored_tex, llm_body),
        tex_content=_prepared(authored_tex),
        rendered_tex_content=_prepared(projected_body),
        raw_tex_content=_prepared(raw_tex if raw_tex is not None else authored_tex),
        target=target,
        llm_rows=(target,),
        markdown_text=llm_body,
        accepted_ocr_span=None,
        claimed_statement_spans=(),
        proof_spans=(),
        tex_replacement_body=projected_body,
        tex_projection_status=projection_status,
        allow_tex_fallback=True,
    )
    return decision, target


def test_replacement_is_the_whole_accepted_ocr_span() -> None:
    complete = "Every compact metric space admits one finite epsilon net."
    partial = "Every compact metric space admits"

    decision, _, accepted = _repair(complete, partial)

    assert decision.action == "replace_from_ocr"
    assert decision.original_body == partial
    assert decision.final_ocr_body == complete
    assert (decision.ocr_start_offset, decision.ocr_end_offset) == (
        accepted.start,
        accepted.end,
    )


def test_unchanged_body_is_kept_without_replacement_authority() -> None:
    body = "The linked LLM statement is already complete."

    decision, _, _ = _repair(body, body)

    assert decision.action == "keep"
    assert decision.reason == "LLM body already equals the accepted OCR body"
    assert decision.original_body is None
    assert decision.final_ocr_body is None
    with pytest.raises(ValueError, match="only OCR replacements"):
        decision.to_ocr_provenance_payload()


@pytest.mark.parametrize(
    "partial",
    [
        "alpha beta gamma",
        "alpha beta zeta eta",
        "epsilon zeta eta",
    ],
    ids=("prefix", "middle", "suffix"),
)
def test_prefix_middle_and_suffix_omissions_replace_from_canonical_occurrence(
    partial: str,
) -> None:
    complete = "alpha beta gamma delta epsilon zeta eta"

    decision, _, _ = _repair(complete, partial)

    assert decision.action == "replace_from_ocr"
    assert decision.final_ocr_body == complete


def test_llm_occurrence_is_not_required_inside_the_accepted_ocr_body() -> None:
    complete = "alpha beta gamma delta epsilon"

    unique, _, _ = _repair(complete, "beta gamma", target_span=None)
    outside, _, _ = _repair(
        complete,
        "outside occurrence",
        markdown=f"{complete}\n\noutside occurrence",
        target_span=None,
    )

    assert unique.action == "replace_from_ocr"
    assert outside.action == "replace_from_ocr"


def test_unique_normalization_safe_local_occurrence_can_replace() -> None:
    complete = r"The relation $x \in A$ has the required property"

    decision, _, _ = _repair(
        complete,
        "The relation x in A",
        target_span=None,
    )

    assert decision.action == "replace_from_ocr"
    assert decision.final_ocr_body == complete


def test_repeated_llm_occurrence_does_not_veto_a_unique_tex_ocr_location() -> None:
    complete = "alpha beta gamma alpha beta delta"

    decision, _, _ = _repair(complete, "alpha beta", target_span=None)

    assert decision.action == "replace_from_ocr"


def test_complete_llm_body_is_not_reformatted_from_ocr() -> None:
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm = f"(Descriptive title). {complete}"
    ocr = "alpha  beta gamma delta epsilon zeta eta theta iota kappa"

    decision, _, _ = _repair(ocr, llm, rendered_tex=complete)

    assert decision.action == "keep"
    assert decision.reason == "LLM body already covers the TeX statement"


def test_scattered_normalization_differences_do_not_look_like_an_omitted_phrase() -> (
    None
):
    tex = "alpha beta gamma delta epsilon zeta eta theta"
    llm = "alpha beta_variant gamma delta epsilon_variant zeta eta theta"

    decision, _, _ = _repair(tex, llm, rendered_tex=tex)

    assert decision.action == "keep"
    assert decision.reason == "LLM body already covers the TeX statement"


def test_tex_fallback_ignores_extra_tokens_created_only_by_display_projection() -> None:
    authored = "Every compact metric space has one finite epsilon net."
    projected = f"{authored} unresolved display artifact tokens"

    decision, _ = _tex_fallback(
        authored,
        authored,
        projected_body=projected,
    )

    assert decision.action == "keep"
    assert decision.reason == "complete OCR statement span unavailable"


def test_tex_fallback_replaces_a_structurally_truncated_llm_body() -> None:
    authored = (
        "Every compact metric space admits one finite epsilon net and every "
        "sequence has a convergent subsequence in the space."
    )
    truncated = "Every compact metric space admits one finite epsilon net"

    decision, target = _tex_fallback(authored, truncated)

    assert decision.action == "replace_from_tex"
    assert decision.final_tex_body == authored
    assert (
        apply_statement_body_repair(target.payload, decision)["statement"] == authored
    )


def test_tex_fallback_recovers_a_material_interior_clause_despite_net_noise() -> None:
    prefix = [f"prefix{index}" for index in range(20)]
    omitted_clause = [f"clause{index}" for index in range(6)]
    suffix = [f"suffix{index}" for index in range(24)]
    authored = " ".join((*prefix, *omitted_clause, *suffix))
    llm_body = " ".join(
        (*prefix, "ocrnoise", *suffix, "tailnoise0", "tailnoise1", "tailnoise2")
    )

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "replace_from_tex"
    assert decision.reason == (
        "recall-oriented TeX projection completed a linked partial body"
    )


def test_tex_fallback_recovers_a_long_trailing_clause_with_bounded_noise() -> None:
    common = [f"common{index}" for index in range(20)]
    authored = " ".join((*common, *(f"ending{index}" for index in range(13))))
    llm_body = " ".join(("noise0", "noise1", "noise2", *common[3:]))

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "replace_from_tex"
    assert decision.final_tex_body == authored


def test_tex_fallback_allows_a_bounded_llm_title_before_a_truncated_prefix() -> None:
    prefix = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    authored = (
        f"{prefix} and every sequence has a convergent subsequence whose limit "
        "belongs to the compact metric space under consideration."
    )
    llm_body = f"Compactness criterion statement. {prefix}"

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "replace_from_tex"


def test_tex_fallback_publishes_the_projection_and_never_the_raw_tex_body() -> None:
    authored = (
        "Every compact metric space admits one finite epsilon net and every "
        "sequence has a convergent subsequence in the space."
    )
    projected = authored.replace("epsilon", r"$\epsilon$")
    raw_tex = rf"\begin{{theorem}}{authored}\label{{thm:net}}\end{{theorem}}"
    truncated = "Every compact metric space admits one finite epsilon net"

    decision, target = _tex_fallback(
        authored,
        truncated,
        projected_body=projected,
        raw_tex=raw_tex,
    )

    assert decision.action == "replace_from_tex"
    assert decision.final_tex_body == projected
    assert decision.final_tex_body != raw_tex
    assert (
        apply_statement_body_repair(target.payload, decision)["statement"] == projected
    )


@pytest.mark.parametrize(
    ("source_tex", "projected"),
    [
        (
            r"Every compact metric space admits one finite epsilon net \unknown{} "
            "and every sequence has a convergent subsequence in the space.",
            r"Every compact metric space admits one finite epsilon net \unknown{} "
            "and every sequence has a convergent subsequence in the space.",
        ),
        (
            "Every compact metric space admits one finite epsilon net and "
            r"\begin{eqnarray}x&=&x\end{eqnarray} every sequence has a "
            "convergent subsequence in the space.",
            "Every compact metric space admits one finite epsilon net and "
            "x&=&x every sequence has a convergent subsequence in the space.",
        ),
    ],
    ids=("unsupported-command", "unsupported-environment"),
)
def test_best_effort_tex_projection_can_complete_a_selected_partial_body(
    source_tex: str,
    projected: str,
) -> None:
    partial = "Every compact metric space admits one finite epsilon net"

    decision, target = _tex_fallback(
        source_tex,
        partial,
        projected_body=projected,
        raw_tex=source_tex,
        projection_status="best_effort",
    )

    assert decision.action == "replace_from_tex"
    assert decision.tex_projection_status == "best_effort"
    assert decision.final_tex_body == projected
    assert decision.to_payload()["tex_projection_status"] == "best_effort"
    assert (
        apply_statement_body_repair(target.payload, decision)["statement"] == projected
    )
    with pytest.raises(ValueError, match="only OCR replacements"):
        decision.to_ocr_provenance_payload()


def test_empty_best_effort_tex_projection_has_no_replacement_authority() -> None:
    authored = (
        "Every compact metric space admits one finite epsilon net and every "
        "sequence has a convergent subsequence in the space."
    )

    decision, _ = _tex_fallback(
        authored,
        "Every compact metric space admits one finite epsilon net",
        projected_body="",
        projection_status="best_effort",
    )

    assert decision.action == "keep"
    assert decision.reason == "complete OCR statement span unavailable"


def test_tex_fallback_keeps_equal_length_nonsemantic_word_differences() -> None:
    authored = "alpha beta gamma delta epsilon zeta eta theta"
    llm_body = "alpha beta noisy words epsilon zeta eta theta"

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "keep"


def test_tex_reference_preamble_enriches_separately_without_replacing_body() -> None:
    llm_body = "If alpha beta gamma delta epsilon, then zeta eta theta holds."
    authored = f"See Proposition 1.3.16 CoxLitSch. {llm_body}"

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "keep"


def test_reference_to_a_theorem_does_not_hide_a_missing_hypothesis() -> None:
    llm_body = "Then zeta eta theta iota kappa lambda holds."
    authored = (
        f"By Theorem 2, suppose alpha beta gamma delta epsilon is compact. {llm_body}"
    )

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "replace_from_tex"


def test_missing_leading_mathematical_premise_is_still_recovered() -> None:
    llm_body = "Then zeta eta theta iota kappa lambda holds."
    authored = (
        "Assume alpha beta gamma delta epsilon and the compactness condition. "
        f"{llm_body}"
    )

    decision, _ = _tex_fallback(authored, llm_body)

    assert decision.action == "replace_from_tex"


def test_tex_fallback_repairs_short_semantic_operator_conflict() -> None:
    authored = r"The point satisfies $x \in A$."
    llm_body = r"The point satisfies $x \notin A$."

    decision, target = _tex_fallback(authored, llm_body)

    assert decision.action == "replace_from_tex"
    assert decision.reason == "TeX projection corrected a linked mathematical operator"
    assert (
        apply_statement_body_repair(target.payload, decision)["statement"] == authored
    )


def test_tex_fallback_rejects_projection_that_changes_the_authored_operator() -> None:
    authored = r"The point satisfies $x \in A$."
    llm_body = r"The point satisfies $x \notin A$."
    projected = r"The point satisfies $x \subset A$."

    decision, _ = _tex_fallback(
        authored,
        llm_body,
        projected_body=projected,
    )

    assert decision.action == "keep"
    assert decision.reason == "TeX projection changes an explicit mathematical operator"


def test_overlapping_proof_geometry_keeps_the_llm_body() -> None:
    complete = "alpha beta gamma delta epsilon"
    partial = "alpha beta gamma"

    overlapping, _, accepted = _repair(
        complete,
        partial,
        proof_spans=(TextSpan(10, len(complete) + 5),),
        markdown=f"{complete} proof tail",
    )

    assert overlapping.action == "keep"
    assert overlapping.reason == "OCR candidate intersects protected content"
    assert accepted.start < accepted.end


def test_another_claimed_statement_span_blocks_replacement() -> None:
    complete = "alpha beta gamma delta epsilon"
    partial = "alpha beta gamma"
    other_claim = TextSpan(6, 20)

    decision, _, accepted = _repair(
        complete,
        partial,
        claimed_spans=(accepted_target := TextSpan(0, len(complete)), other_claim),
    )

    assert accepted_target == accepted
    assert decision.action == "keep"
    assert decision.reason == "OCR candidate intersects protected content"


def test_target_equations_are_checked_as_individual_and_joined_content() -> None:
    complete = "alpha beta gamma delta epsilon zeta"
    partial = "alpha beta zeta"

    decision, target, _ = _repair(
        complete,
        partial,
        equations=["gamma delta", "epsilon"],
    )

    assert decision.action == "keep"
    assert decision.reason == "omitted TeX content already belongs to a related field"
    assert target.payload.equations == ("gamma delta", "epsilon")


def test_other_row_equations_are_checked_as_individual_and_joined_content() -> None:
    complete = "alpha beta gamma delta epsilon zeta"
    partial = "alpha beta zeta"
    other = _row(
        "An unrelated sibling remains separate.",
        index=1,
        span=None,
        equations=["gamma delta", "epsilon"],
    )

    decision, _, _ = _repair(complete, partial, other_rows=(other,))

    assert decision.action == "keep"
    assert decision.reason == "omitted TeX content already belongs to a related field"


def test_tex_llm_operator_substitution_is_repaired_when_tex_and_ocr_agree() -> None:
    complete = r"x \in A and the requested property holds"
    partial = r"x \notin A"

    decision, _, _ = _repair(complete, partial)

    assert decision.action == "replace_from_ocr"


def test_tex_ocr_operator_substitution_blocks_replacement() -> None:
    rendered_tex = r"x \boxplus y has the requested algebraic property"
    ocr_body = r"x \boxtimes y has the requested algebraic property"
    partial = r"x \boxplus y has the requested"

    decision, _, _ = _repair(
        ocr_body,
        partial,
        rendered_tex=rendered_tex,
        raw_tex=rendered_tex,
    )

    assert decision.action == "keep"
    assert decision.reason == "OCR candidate changes an explicit mathematical operator"


def test_structural_tex_ocr_command_difference_is_a_warning_not_a_veto() -> None:
    rendered_tex = r"\frac{x}{y} has the requested algebraic property"
    ocr_body = r"\binom{x}{y} has the requested algebraic property"
    partial = "x y has the requested"

    decision, _, _ = _repair(
        ocr_body,
        partial,
        rendered_tex=rendered_tex,
        raw_tex=rendered_tex,
    )

    assert decision.action == "replace_from_ocr"


def test_decision_does_not_mutate_non_body_llm_payload_fields() -> None:
    complete = "alpha beta gamma delta epsilon"
    partial = "alpha beta gamma"
    decision, target, _ = _repair(
        complete,
        partial,
        proof="Kept proof.",
        equations=["kept equation"],
    )
    before = target.payload.to_payload()

    assert decision.action == "replace_from_ocr"
    assert target.payload.to_payload() == before
    assert target.payload.type == "Lemma"
    assert target.payload.author_label == "kept-label"
    assert target.payload.proof == "Kept proof."
    assert target.payload.equations == ("kept equation",)
    assert target.payload.references[0][0] == "kept reference"


def test_replacement_provenance_has_the_one_exact_persisted_shape() -> None:
    complete = "alpha beta gamma delta epsilon"
    partial = "alpha beta gamma"

    decision, _, accepted = _repair(complete, partial)
    provenance = decision.to_ocr_provenance_payload()

    assert provenance == {
        "schema_version": 1,
        "action": "replace_from_ocr",
        "tex_row_id": "tex-row-0",
        "llm_row_id": "part.json#0",
        "linker_version": STATEMENT_LINKER_VERSION,
        "repair_version": STATEMENT_BODY_REPAIR_VERSION,
        "original_body": partial,
        "final_ocr_body": complete,
        "accepted_ocr_span": {
            "span_id": decision.accepted_ocr_span_id,
            "start_offset": accepted.start,
            "end_offset": accepted.end,
        },
    }
    with pytest.raises(ValueError, match="span identity is inconsistent"):
        replace(decision, accepted_ocr_span_id="wrong")


def test_shared_body_repair_application_preserves_keep_payload_exactly() -> None:
    body = "The linked statement is already complete and authoritative."
    decision, target, _ = _repair(body, body)

    assert decision.action == "keep"
    assert apply_statement_body_repair(target.payload, decision) == (
        target.payload.to_payload()
    )


def test_shared_body_repair_application_changes_only_the_statement_body() -> None:
    complete = "alpha beta gamma delta epsilon"
    partial = "alpha beta gamma"
    decision, target, _ = _repair(
        complete,
        partial,
        proof="Kept proof.",
        equations=["kept equation"],
    )
    before = target.payload.to_payload()

    applied = apply_statement_body_repair(target.payload, decision)

    assert applied["statement"] == complete
    assert {key: value for key, value in applied.items() if key != "statement"} == {
        key: value for key, value in before.items() if key != "statement"
    }


def test_shared_body_repair_application_rejects_a_different_linked_row() -> None:
    decision, target, _ = _repair(
        "alpha beta gamma delta epsilon",
        "alpha beta gamma",
    )

    with pytest.raises(ValueError, match="different linked row"):
        apply_statement_body_repair(
            target.payload,
            replace(decision, llm_stable_id="part.json#9"),
        )


def test_proofless_document_can_authorize_production_replacement() -> None:
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    partial = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    result = reconcile_with_part_scope(
        [llm_statement(partial, 0)],
        markdown_text=complete,
        tex_result=tex_with_display(tex_statement(0, complete), complete),
    )

    assert result.link_decisions[0].outcome == "linked"
    assert result.body_repair_decisions[0].action == "replace_from_ocr"
    assert result.statements[0]["statement"] == complete
    assert result.statement_text_origins == ("ocr",)


def test_unresolved_reference_annotation_does_not_reduce_ocr_body_coverage() -> None:
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    partial = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    statement = tex_statement(0, complete)
    source = replace(
        tex_result((statement,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                "rendered",
                f"{complete} [unresolved citation: source]",
            )
        },
    )

    result = reconcile_with_part_scope(
        [llm_statement(partial, 0)],
        markdown_text=complete,
        tex_result=source,
    )

    assert result.body_repair_decisions[0].action == "replace_from_ocr"
    assert result.statements[0]["statement"] == complete


def test_positive_nonoverlapping_proof_geometry_allows_production_replacement() -> None:
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    partial = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    proof = "this retained proof has enough separate stable tokens"
    markdown = f"{complete}\n{proof}"
    result = reconcile_statements(
        [llm_statement(partial, 0, proof=proof)],
        markdown_text=markdown,
        tex_result=tex_with_display(tex_statement(0, complete), complete),
        llm_spans={0: (0, len(partial))},
    )

    assert result.body_repair_decisions[0].action == "replace_from_ocr"
    assert result.statements[0]["statement"] == complete
    assert result.statements[0]["proof"] == proof
    assert result.statement_text_origins == ("ocr",)


@pytest.mark.parametrize("proof_source", ["tex", "llm", "both"])
def test_each_proof_evidence_source_inside_statement_vetoes_replacement(
    proof_source: str,
) -> None:
    partial = " ".join(f"word{index}" for index in range(60))
    tex_proof_text = "tex proof has enough separate stable tokens"
    llm_proof_text = "llm proof has other separate stable tokens"
    complete = f"{partial} {tex_proof_text} {llm_proof_text}"
    statement = tex_statement(0, complete)
    source = tex_with_display(statement, complete)
    if proof_source in {"tex", "both"}:
        source = replace(
            source,
            proof_candidates=(tex_proof(0, tex_proof_text, owner_id=statement.tex_id),),
        )

    result = reconcile_with_part_scope(
        [
            llm_statement(
                partial,
                0,
                proof=(llm_proof_text if proof_source in {"llm", "both"} else None),
            )
        ],
        markdown_text=complete,
        tex_result=source,
    )

    assert result.body_repair_decisions[0].action == "keep"
    assert result.body_repair_decisions[0].reason == (
        "OCR candidate intersects protected content"
    )
    assert result.statements[0]["statement"] == partial


def test_ambiguous_proof_location_vetoes_without_repair_fallback() -> None:
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    partial = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    proof = "this retained proof has enough separate stable tokens"
    markdown = f"{complete}\n{proof}\n{proof}"
    result = reconcile_statements(
        [llm_statement(partial, 0, proof=proof)],
        markdown_text=markdown,
        tex_result=tex_with_display(tex_statement(0, complete), complete),
        llm_spans={0: (0, len(partial))},
    )

    assert len(result.body_repair_decisions) == 1
    assert result.body_repair_decisions[0].action == "keep"
    assert result.body_repair_decisions[0].reason == (
        "OCR candidate intersects protected content"
    )
    assert result.statements[0]["statement"] == partial


def test_final_union_uses_shared_application_and_preserves_non_body_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    partial = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    proof = "this retained proof has enough separate stable tokens"
    second = "nu xi omicron pi rho sigma tau upsilon phi chi psi omega"
    markdown = f"{complete}\n{proof}\n{second}"
    first_tex = tex_statement(0, complete, statement_type="lemma", display_number="A")
    second_tex = tex_statement(
        1,
        second,
        statement_type="theorem",
        display_number="B",
    )
    source = replace(
        tex_result((first_tex, second_tex)),
        statement_display_projections={
            first_tex.tex_id: TexStatementDisplayProjection(
                status="rendered", markdown=complete
            ),
            second_tex.tex_id: TexStatementDisplayProjection(
                status="rendered", markdown=second
            ),
        },
    )
    first = llm_statement(
        partial,
        0,
        statement_type="Lemma",
        author_label="A",
        proof=proof,
        equations=["x = y"],
        references=[
            {
                "raw": "Theorem B",
                "kind": "absolute",
                "citation": None,
                "target": "2",
            }
        ],
    )
    second_row = llm_statement(
        second,
        1,
        statement_type="Theorem",
        author_label="B",
    )
    calls: list[str] = []
    real_apply = production_reconciler.apply_statement_body_repair

    def observed_apply(
        linked_statement,
        decision: StatementBodyRepairDecision,
    ):
        calls.append(decision.action)
        return real_apply(linked_statement, decision)

    monkeypatch.setattr(
        production_reconciler,
        "apply_statement_body_repair",
        observed_apply,
    )

    result = reconcile_statements(
        [first, second_row],
        markdown_text=markdown,
        tex_result=source,
        llm_spans={
            0: (0, len(partial)),
            1: (markdown.index(second), markdown.index(second) + len(second)),
        },
    )

    assert calls == ["replace_from_ocr", "keep"]
    assert result.tex_to_final_index == ((0, 0), (1, 1))
    assert [row["statement"] for row in result.statements] == [complete, second]
    assert result.statements[0]["type"] == first.type
    assert result.statements[0]["author_label"] == first.author_label
    assert result.statements[0]["proof"] == first.proof
    assert result.statements[0]["equations"] == list(first.equations)
    assert result.statements[0]["part_file"] == first.part_file
    assert result.statements[0]["part_statement_index"] == first.part_statement_index
    assert result.statements[0]["references"][0]["raw"] == "Theorem B"
    assert (
        result.statements[1]["part_statement_index"] == second_row.part_statement_index
    )
