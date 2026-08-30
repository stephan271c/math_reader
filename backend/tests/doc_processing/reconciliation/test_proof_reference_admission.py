from __future__ import annotations

from dataclasses import replace

from doc_processing.reconciliation import reconcile_statements
from doc_processing.references.prepared_tex_references import prepare_tex_reference_view
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    TexDocumentPosition,
    TexDisplayDiagnostic,
    TexStatementDisplayProjection,
    TexSourceSpan,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_proof,
    tex_result,
    tex_result_with_statement_reference,
    tex_statement,
)


def _inexact_projection(text: str) -> TexStatementDisplayProjection:
    return TexStatementDisplayProjection(
        status="best_effort",
        markdown=text,
        diagnostics=(TexDisplayDiagnostic("unsupported_macro", "fixture"),),
    )


def test_proof_cannot_resurrect_an_ignored_tex_owner() -> None:
    body = "The ignored TeX owner has a corresponding ordinary LLM extraction."
    proof_text = "This proof must not attach through a rejected TeX owner."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    extraction = tex_result((statement,), (proof,))
    extraction = replace(
        extraction,
        statement_display_projections={statement.tex_id: _inexact_projection(body)},
    )

    result = reconcile_statements(
        [llm_statement(body, 0)],
        markdown_text=f"{body}\n\n{proof_text}",
        tex_result=extraction,
        llm_spans={0: (0, len(body))},
    )

    assert result.tex_to_final_index == ()
    assert result.statements[0]["proof"] is None
    [decision] = result.proof_admission_decisions
    assert decision.status == "ignored"
    assert decision.reason == "owner_not_admitted"
    assert decision.owner_final_index is None


def test_reference_view_has_no_final_owner_for_ignored_tex_target() -> None:
    source_text = "The source statement refers to the separate target statement."
    target_text = "The target statement is retained only through its LLM extraction."
    markdown = f"{source_text}\n\n{target_text}"
    source = tex_statement(0, source_text)
    target = tex_statement(1, target_text, statement_type="lemma")
    extraction = tex_result_with_statement_reference(source, target)
    extraction = replace(
        extraction,
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection(
                status="rendered", markdown=source_text
            ),
            target.tex_id: _inexact_projection(target_text),
        },
    )
    target_start = len(source_text) + 2

    result = reconcile_statements(
        [
            llm_statement(source_text, 0),
            llm_statement(target_text, 1, statement_type="Observation"),
        ],
        markdown_text=markdown,
        tex_result=extraction,
        llm_spans={
            0: (0, len(source_text)),
            1: (target_start, len(markdown)),
        },
    )
    view = prepare_tex_reference_view(
        tex_result=extraction,
        reconciliation=result,
    )

    assert 0 in view.final_index_by_tex_index
    assert 1 not in view.final_index_by_tex_index
    assert result.statements[1]["type"] == "Observation"


def test_admitted_tex_proof_replaces_conflicting_llm_proof() -> None:
    body = "The admitted owner has enough distinct tokens for exact reconciliation."
    tex_proof_text = "The exact authored proof follows from compactness and finiteness."
    unrelated = "This unrelated LLM proof discusses a different algebraic construction."
    statement = tex_statement(0, body)
    proof = tex_proof(0, tex_proof_text, owner_id=statement.tex_id)
    extraction = tex_result((statement,), (proof,))

    result = reconcile_statements(
        [llm_statement(body, 0, proof=unrelated)],
        markdown_text=f"{body}\n\n{tex_proof_text}\n\n{unrelated}",
        tex_result=extraction,
        llm_spans={0: (0, len(body))},
    )

    [admission] = result.proof_admission_decisions
    [publication] = result.canonical_proof_decisions
    assert admission.status == "usable"
    assert result.statements[0]["proof"] == tex_proof_text
    assert publication.origin == "ocr_from_tex"
    assert publication.llm_proof_present is True


def test_matching_llm_proof_is_still_published_from_admitted_tex_ocr() -> None:
    body = "The paired owner has enough distinct exact tokens for reconciliation."
    proof_text = "The matching proof follows from compactness and exact finiteness."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    markdown = f"{body}\n\n{proof_text}"

    result = reconcile_statements(
        [llm_statement(body, 0, proof=proof_text)],
        markdown_text=markdown,
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (0, len(body))},
    )

    publication = result.canonical_proof_decisions[0]
    assert result.statements[0]["proof"] == proof_text
    assert publication.origin == "ocr_from_tex"
    assert publication.tex_proof_id == proof.proof_id
    assert publication.llm_proof_present is True
    assert publication.markdown_start_offset == markdown.index(proof_text)


def test_admitted_tex_proof_publishes_without_llm_proof() -> None:
    body = "The owner statement has enough distinct words for exact reconciliation."
    proof_text = "The authored argument follows by compactness and exactness."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)

    result = reconcile_statements(
        [llm_statement(body, 0)],
        markdown_text=f"{body}\n\n{proof_text}",
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.statements[0]["proof"] == proof_text
    assert result.canonical_proof_decisions[0].origin == "ocr_from_tex"
    assert result.canonical_proof_decisions[0].llm_proof_present is False


def test_admitted_tex_proof_without_ocr_match_uses_projection_without_geometry() -> (
    None
):
    body = "The represented statement remains safely identified by exact TeX content."
    llm_proof = "The LLM supplied proof is superseded by exact source authority."
    tex_proof_text = "The exact TeX projection is canonical even when OCR omitted it."
    statement = tex_statement(0, body)
    proof = tex_proof(0, tex_proof_text, owner_id=statement.tex_id)

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=body,
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (0, len(body))},
    )

    publication = result.canonical_proof_decisions[0]
    assert result.statements[0]["proof"] == tex_proof_text
    assert publication.origin == "projected_tex"
    assert publication.markdown_start_offset is None
    assert publication.markdown_end_offset is None


def test_inexact_tex_proof_retains_llm_proof() -> None:
    body = "The represented statement has a proof that cannot be strictly rendered."
    llm_proof = "The ordinary LLM proof remains the deterministic fallback."
    proof_text = r"The source proof uses \unsupported{rendering}."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    extraction = replace(
        tex_result((statement,), (proof,)),
        proof_display_projections={proof.proof_id: _inexact_projection(proof_text)},
    )

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=f"{body}\n\n{llm_proof}",
        tex_result=extraction,
        llm_spans={0: (0, len(body))},
    )

    assert result.proof_admission_decisions[0].reason == "projection_not_exact"
    assert result.statements[0]["proof"] == llm_proof
    assert result.canonical_proof_decisions[0].origin == "retained_llm"


def test_internally_inconsistent_proof_boundaries_retain_llm_proof() -> None:
    body = "The represented theorem has malformed proof source boundary evidence."
    llm_proof = "The LLM proof remains because malformed source spans are ignored."
    proof_text = "The source proof text does not agree with its claimed exact span."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    malformed = replace(
        proof,
        span=TexSourceSpan(
            proof.span.source_file,
            proof.span.char_start,
            proof.span.char_end + 1,
            proof.span.line_start,
            proof.span.line_end,
        ),
    )

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=f"{body}\n\n{proof_text}",
        tex_result=tex_result((statement,), (malformed,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.proof_admission_decisions[0].reason == "malformed_boundaries"
    assert result.statements[0]["proof"] == llm_proof


def test_unresolved_proof_ownership_cannot_replace_llm_proof() -> None:
    body = "The represented theorem has an ambiguously owned source proof candidate."
    llm_proof = "The LLM proof remains because source ownership never resolved."
    proof_text = "This exact proof text has no resolved statement owner."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=None, status="none")

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=f"{body}\n\n{proof_text}",
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.proof_admission_decisions[0].reason == "unresolved_owner"
    assert result.statements[0]["proof"] == llm_proof
    assert result.canonical_proof_decisions[0].origin == "retained_llm"


def test_multiple_usable_tex_proofs_abstain_and_retain_llm_proof() -> None:
    body = "The represented owner must not receive a traversal-order proof choice."
    llm_proof = "The LLM proof survives conflicting independently usable source proofs."
    statement = tex_statement(0, body)
    first = tex_proof(
        0, "First exact source proof candidate.", owner_id=statement.tex_id
    )
    second = tex_proof(
        1, "Second exact source proof candidate.", owner_id=statement.tex_id
    )

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=f"{body}\n\n{first.raw_tex}\n\n{second.raw_tex}",
        tex_result=tex_result((statement,), (first, second)),
        llm_spans={0: (0, len(body))},
    )

    assert [row.reason for row in result.proof_admission_decisions] == [
        "owner_conflict",
        "owner_conflict",
    ]
    assert result.statements[0]["proof"] == llm_proof
    assert result.canonical_proof_decisions[0].origin == "retained_llm"


def test_standalone_usable_tex_statement_publishes_its_admitted_proof() -> None:
    body = "The standalone source theorem has a canonical exact statement body."
    proof_text = "The standalone source proof follows from the displayed construction."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)

    result = reconcile_statements(
        [],
        markdown_text=f"{body}\n\n{proof_text}",
        tex_result=tex_result((statement,), (proof,)),
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.fragment_decisions[0].kind == "tex_standalone"
    assert result.statements[0]["proof"] == proof_text
    assert result.canonical_proof_decisions[0].origin == "ocr_from_tex"


def test_tex_represented_statement_without_tex_proof_retains_llm_proof() -> None:
    body = "The represented theorem has no independently extracted source proof."
    llm_proof = "The LLM proof therefore remains canonical for this final statement."
    statement = tex_statement(0, body)

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=f"{body}\n\n{llm_proof}",
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.statements[0]["proof"] == llm_proof
    assert result.canonical_proof_decisions[0].origin == "retained_llm"


def test_partial_overlap_union_uses_the_same_tex_proof_authority() -> None:
    words = [
        "alphaone",
        "betatwo",
        "gammathree",
        "deltafour",
        "epsilonfive",
        "zetasix",
        "etaseven",
        "thetaeight",
        "iotanine",
        "kappaten",
        "lambdaeleven",
        "mutwelve",
    ]
    statement_markdown = " ".join(words)
    tex_body = " ".join(words[:10])
    llm_body = " ".join(words[2:])
    proof_text = "The exact union proof follows from all twelve ordered tokens."
    statement = tex_statement(0, tex_body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    markdown = f"{statement_markdown}\n\n{proof_text}"
    llm_start = statement_markdown.index(words[2])

    result = reconcile_statements(
        [llm_statement(llm_body, 0, proof="Conflicting LLM union proof.")],
        markdown_text=markdown,
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (llm_start, len(statement_markdown))},
    )

    assert result.fragment_decisions[0].kind == "paired_overlap"
    assert result.statements[0]["proof"] == proof_text
    assert result.canonical_proof_decisions[0].origin == "ocr_from_tex"


def test_delayed_proof_attaches_to_owner_but_searches_after_intervening_lemmas() -> (
    None
):
    theorem_text = "Theorem owner content has distinct tokens for an exact safe match."
    lemma_one_text = "First intervening lemma has its own exact stable token sequence."
    lemma_two_text = (
        "Second intervening lemma supplies the nearest preceding OCR anchor."
    )
    proof_text = "The delayed theorem proof appears only after both intervening lemmas."
    theorem = tex_statement(
        0,
        theorem_text,
        document_position=TexDocumentPosition(1, 0),
    )
    lemma_one = tex_statement(
        1,
        lemma_one_text,
        statement_type="lemma",
        document_position=TexDocumentPosition(3, 0),
    )
    lemma_two = tex_statement(
        2,
        lemma_two_text,
        statement_type="lemma",
        document_position=TexDocumentPosition(5, 0),
    )
    proof = tex_proof(
        0,
        proof_text,
        owner_id=theorem.tex_id,
        document_position=TexDocumentPosition(6, 0),
    )
    bodies = (theorem_text, lemma_one_text, lemma_two_text, proof_text)
    markdown = "\n\n".join(bodies)
    starts = [markdown.index(body) for body in bodies]

    result = reconcile_statements(
        [
            llm_statement(theorem_text, 0),
            llm_statement(lemma_one_text, 1, statement_type="Lemma"),
            llm_statement(lemma_two_text, 2, statement_type="Lemma"),
        ],
        markdown_text=markdown,
        tex_result=tex_result((theorem, lemma_one, lemma_two), (proof,)),
        llm_spans={
            index: (starts[index], starts[index] + len(bodies[index]))
            for index in range(3)
        },
    )

    proof_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "proof"
    )
    assert result.statements[0]["proof"] == proof_text
    assert result.canonical_proof_decisions[0].tex_proof_id == proof.proof_id
    assert result.canonical_proof_decisions[0].markdown_start_offset == starts[3]
    assert result.canonical_proof_decisions[0].markdown_start_offset != (
        proof.span.char_start
    )
    assert proof_search.bound.kind == "preceding_only"
    assert proof_search.bound.preceding_anchor_id == lemma_two.tex_id
    assert proof_search.bound.lower_markdown_bound == starts[2] + len(lemma_two_text)


def test_adjacent_structural_proof_is_bounded_between_owner_and_next_statement() -> (
    None
):
    owner_text = "The adjacent proof owner has one exact stable statement surface."
    proof_text = "The adjacent structural proof occupies the bounded middle fragment."
    next_text = "The following lemma provides the trustworthy upper OCR anchor."
    owner = tex_statement(0, owner_text, document_position=TexDocumentPosition(1, 0))
    following = tex_statement(
        1,
        next_text,
        statement_type="lemma",
        document_position=TexDocumentPosition(3, 0),
    )
    proof = tex_proof(
        0,
        proof_text,
        owner_id=owner.tex_id,
        document_position=TexDocumentPosition(2, 0),
    )
    markdown = f"{owner_text}\n\n{proof_text}\n\n{next_text}"
    proof_start = markdown.index(proof_text)
    next_start = markdown.index(next_text)

    result = reconcile_statements(
        [
            llm_statement(owner_text, 0),
            llm_statement(next_text, 1, statement_type="Lemma"),
        ],
        markdown_text=markdown,
        tex_result=tex_result((owner, following), (proof,)),
        llm_spans={
            0: (0, len(owner_text)),
            1: (next_start, next_start + len(next_text)),
        },
    )

    proof_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "proof"
    )
    assert proof_search.bound.kind == "two_sided"
    assert (
        proof_search.bound.lower_markdown_bound,
        proof_search.bound.upper_markdown_bound,
    ) == (len(owner_text), next_start)
    assert result.canonical_proof_decisions[0].markdown_start_offset == proof_start


def test_concluding_prose_without_tex_proof_candidate_cannot_override_llm_proof() -> (
    None
):
    body = (
        "The represented theorem keeps ordinary proof authority without a proof span."
    )
    llm_proof = "The LLM proof remains because no exact TeX proof candidate exists."
    concluding_prose = "The remaining discussion ends; therefore Theorem 4.5 is proved."
    statement = tex_statement(0, body)

    result = reconcile_statements(
        [llm_statement(body, 0, proof=llm_proof)],
        markdown_text=f"{body}\n\n{concluding_prose}",
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.proof_admission_decisions == ()
    assert result.statements[0]["proof"] == llm_proof
    assert result.canonical_proof_decisions[0].origin == "retained_llm"


def test_accepted_proof_anchors_the_next_proof_without_changing_ownership() -> None:
    first_body = "First source theorem owns the first exact structural proof."
    second_body = "Second source theorem owns the earlier-positioned second proof."
    first_proof_text = "First proof has exact unique compactness argument tokens."
    second_proof_text = "Second proof has exact unique finiteness argument tokens."
    first = tex_statement(0, first_body, document_position=TexDocumentPosition(1, 0))
    second = tex_statement(
        1,
        second_body,
        document_position=TexDocumentPosition(4, 0),
    )
    first_proof = tex_proof(
        0,
        first_proof_text,
        owner_id=first.tex_id,
        document_position=TexDocumentPosition(2, 0),
    )
    second_proof = tex_proof(
        1,
        second_proof_text,
        owner_id=second.tex_id,
        document_position=TexDocumentPosition(3, 0),
    )
    bodies = (first_body, first_proof_text, second_proof_text, second_body)
    markdown = "\n\n".join(bodies)
    starts = [markdown.index(body) for body in bodies]

    result = reconcile_statements(
        [llm_statement(first_body, 0), llm_statement(second_body, 1)],
        markdown_text=markdown,
        tex_result=tex_result((first, second), (second_proof, first_proof)),
        llm_spans={
            0: (starts[0], starts[0] + len(first_body)),
            1: (starts[3], starts[3] + len(second_body)),
        },
    )

    proof_searches = [
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "proof"
    ]
    assert [row.bound.subject_id for row in proof_searches] == [
        first_proof.proof_id,
        second_proof.proof_id,
    ]
    assert proof_searches[1].bound.preceding_anchor_id == first_proof.proof_id
    assert result.statements[1]["proof"] == second_proof_text
    assert result.canonical_proof_decisions[1].tex_proof_id == second_proof.proof_id


def test_failed_proof_location_is_published_without_becoming_an_anchor() -> None:
    first_body = "First theorem retains exact statement geometry for proof planning."
    second_body = "Second theorem owns the later exact proof in source order."
    missing_proof_text = "Missing proof is available only from strict TeX projection."
    second_proof_text = "Visible second proof has stable exact source content."
    first = tex_statement(0, first_body, document_position=TexDocumentPosition(1, 0))
    second = tex_statement(
        1,
        second_body,
        document_position=TexDocumentPosition(4, 0),
    )
    missing_proof = tex_proof(
        0,
        missing_proof_text,
        owner_id=first.tex_id,
        document_position=TexDocumentPosition(2, 0),
    )
    second_proof = tex_proof(
        1,
        second_proof_text,
        owner_id=second.tex_id,
        document_position=TexDocumentPosition(3, 0),
    )
    markdown = f"{first_body}\n\n{second_proof_text}\n\n{second_body}"
    second_proof_start = markdown.index(second_proof_text)
    second_start = markdown.index(second_body)

    result = reconcile_statements(
        [llm_statement(first_body, 0), llm_statement(second_body, 1)],
        markdown_text=markdown,
        tex_result=tex_result((first, second), (second_proof, missing_proof)),
        llm_spans={
            0: (0, len(first_body)),
            1: (second_start, second_start + len(second_body)),
        },
    )

    proof_searches = {
        row.bound.subject_id: row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "proof"
    }
    assert result.statements[0]["proof"] == missing_proof_text
    assert result.canonical_proof_decisions[0].origin == "projected_tex"
    assert (
        proof_searches[second_proof.proof_id].bound.preceding_anchor_id == first.tex_id
    )
    assert proof_searches[second_proof.proof_id].bound.preceding_anchor_id != (
        missing_proof.proof_id
    )
    assert result.canonical_proof_decisions[1].markdown_start_offset == (
        second_proof_start
    )


def test_failed_strict_tex_statement_location_does_not_seed_proof_search() -> None:
    tex_body = (
        "alphaone betatwo gammathree deltafour epsilonfive zetasix "
        "etaseven thetaeight iotanine kappaten"
    )
    llm_fragment = "deltafour epsilonfive zetasix etaseven"
    proof_text = "Visible proof has distinct exact compactness and finiteness tokens."
    statement = tex_statement(0, tex_body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    markdown = f"{llm_fragment}\n\n{proof_text}"

    result = reconcile_statements(
        [llm_statement(llm_fragment, 0)],
        markdown_text=markdown,
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (0, len(llm_fragment))},
    )

    statement_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "statement"
    )
    proof_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "proof"
    )
    assert statement_search.accepted is False
    assert result.statements[0]["statement"] == tex_body
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(llm_fragment))
    assert proof_search.bound.kind == "global"
    assert proof_search.bound.reason == "no_anchors"
    assert result.statements[0]["proof"] == proof_text


def test_proof_exclusion_ignores_abstained_statement_geometry() -> None:
    shared = (
        "Shared proof interval has enough distinct stable exact tokens for admission."
    )
    owner_body = "Later TeX owner has separate stable exact content for admission."
    markdown = f"{shared}\n\n{owner_body}"
    owner = tex_statement(
        0,
        owner_body,
        document_position=TexDocumentPosition(4, 0),
    )
    proof = tex_proof(
        0,
        shared,
        owner_id=owner.tex_id,
        document_position=TexDocumentPosition(1, 0),
    )

    result = reconcile_statements(
        [llm_statement(shared, index) for index in range(3)],
        markdown_text=markdown,
        tex_result=tex_result((owner,), (proof,)),
        llm_spans={index: (0, len(shared)) for index in range(3)},
    )

    assert result.residual_geometry_abstention_count == 3
    assert all(not result.fragment_decisions[index].has_markdown for index in range(3))
    proof_decision = result.canonical_proof_decisions[3]
    assert proof_decision.origin == "ocr_from_tex"
    assert proof_decision.markdown_start_offset == 0
    assert proof_decision.markdown_end_offset == len(shared)
    proof_search = next(
        row
        for row in result.source_order_search_decisions
        if row.bound.subject_kind == "proof"
    )
    assert proof_search.accepted is True
    assert proof_search.failure_reason is None
