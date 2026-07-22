from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pymupdf
import pytest
from doc_processing.extraction.contracts import EnrichmentConfig
from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.extraction.extraction_runner import ExtractionPart
from doc_processing.extraction.region_enrichment import run_enrichment
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_pdf_backed_document_layout_context,
)
from doc_processing.reconciliation import (
    ReconciliationPolicy,
    build_reconciliation_identity,
    locate_ocr_content,
    reconcile_statements,
)
from doc_processing.reconciliation.scoring import NormalizedContent, score_content
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipEvidence,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


def _llm(
    text: str,
    *,
    index: int,
    statement_type: str = "Theorem",
    proof: str | None = None,
    author_label: str | None = None,
) -> FlattenedStatementPayload:
    return {
        "type": statement_type,
        "author_label": author_label,
        "system_number": str(index + 1),
        "inferred": False,
        "statement": text,
        "proof": proof,
        "equations": [],
        "references": [],
        "index": index,
        "part_file": "part-0001.json",
        "part_statement_index": index,
    }


def _span(index: int) -> TexSourceSpan:
    return TexSourceSpan(
        "paper.tex", index * 100, index * 100 + 50, index + 1, index + 2
    )


def _statement(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    display_number: str | None = None,
    proof_ids: tuple[str, ...] = (),
) -> TexStatement:
    return TexStatement(
        tex_id=f"tex-statement-{index}",
        canonical_type=statement_type,
        environment_name=statement_type,
        latex_label=f"raw:{index}",
        display_number=display_number,
        raw_tex=text,
        span=_span(index),
        source_order=index,
        proof_candidate_ids=proof_ids,
    )


def _proof(
    index: int,
    text: str,
    *,
    owner_id: str | None,
    associated: bool = True,
) -> TexProofCandidate:
    return TexProofCandidate(
        proof_id=f"tex-proof-{index}",
        raw_tex=text,
        span=_span(index + 20),
        source_order=index,
        title=None,
        ownership=ProofOwnershipEvidence(
            association_status="associated" if associated else "unassociated",
            association_method="structural_adjacency" if associated else None,
            owner_statement_id=owner_id if associated else None,
            structural_adjacency=associated,
        ),
    )


def _tex_result(
    statements: tuple[TexStatement, ...],
    *,
    proofs: tuple[TexProofCandidate, ...] = (),
    reference_mentions: tuple[TexReferenceMention, ...] = (),
    reference_targets: tuple[TexReferenceTarget, ...] = (),
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="source-hash",
        statements=statements,
        proof_candidates=proofs,
        reference_mentions=reference_mentions,
        reference_targets=reference_targets,
        aux=AuxCompilationResult(),
    )


def _enabled_policy() -> ReconciliationPolicy:
    return ReconciliationPolicy(automatic_recovery_enabled=True)


def _layout(markdown: str) -> PdfBackedDocumentLayoutContext:
    document = pymupdf.open()
    page = document.new_page(width=500, height=700)
    y = 60.0
    for line in markdown.splitlines():
        if line:
            page.insert_text((40, y), line.lstrip("# "), fontsize=10)
        y += 16.0
    source_pdf = document.tobytes()
    document.close()
    return build_pdf_backed_document_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=None,
        source_pdf=source_pdf,
    )


def test_exact_duplicate_is_global_one_to_one_and_tex_type_wins() -> None:
    text = "Every compact metric space has a finite epsilon net."
    llm = [_llm(text, index=0, statement_type="Lemma")]
    result = reconcile_statements(
        llm,
        markdown_text=text,
        tex_result=_tex_result((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    assert result.totals.matched == 1
    assert result.tex_index_to_final_index == ((0, 0),)
    assert result.statements[0]["type"] == "Theorem"
    assert result.tex_results[0].type_conflict == "lemma->theorem"
    assert result.tex_results[0].matching_method == "normalized_exact"
    assert result.tex_results[0].visible_label_source == "system_number"


def test_normalized_duplicate_matches_latex_and_ocr_formula_spelling() -> None:
    tex = r"For every $x \in X$, there is a unique $y\leq 4$."
    ocr = "For every x in X, there is a unique y le 4."
    result = reconcile_statements(
        [_llm(ocr, index=0)],
        markdown_text=ocr,
        tex_result=_tex_result((_statement(0, tex),)),
        llm_spans={0: (0, len(ocr))},
    )

    assert result.tex_results[0].classification == "matched"


def test_repeated_token_and_missing_list_item_fail_completeness() -> None:
    full = "alpha alpha beta gamma first condition second condition final conclusion"
    truncated = "alpha beta gamma first condition final conclusion"
    scores = score_content(
        NormalizedContent.from_text(full), NormalizedContent.from_text(truncated)
    )
    assert scores.multiset_recall < 0.92

    markdown = f"**Theorem 1.** {truncated}"
    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex_result((_statement(0, full, display_number="1"),)),
    )
    assert result.tex_results[0].classification == "unmatched"
    assert result.statements == ()


def test_long_candidates_skip_expensive_partial_character_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from doc_processing.reconciliation import scoring

    text = "alpha beta gamma " * 1_500
    normalized = NormalizedContent.from_text(text)
    monkeypatch.setattr(
        scoring.fuzz,
        "WRatio",
        lambda *_args: pytest.fail("long inputs must not use weighted partial ratio"),
    )

    scores = score_content(normalized, normalized)

    assert scores.character_similarity == 1.0
    assert scores.composite == pytest.approx(1.0)


def test_reconciliation_indexes_ocr_document_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from doc_processing.reconciliation import reconciler

    first = "Every compact metric space has a finite epsilon net."
    second = "Every finite metric space is compact."
    markdown = f"# Theorem 1\n\n{first}\n\n# Theorem 2\n\n{second}"
    calls = 0
    original = reconciler.build_ocr_location_index

    def counted(text: str):
        nonlocal calls
        calls += 1
        return original(text)

    monkeypatch.setattr(reconciler, "build_ocr_location_index", counted)

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex_result((_statement(0, first), _statement(1, second))),
        policy=_enabled_policy(),
    )

    assert result.totals.recovered == 2
    assert calls == 1


def test_runner_up_ambiguity_abstains_deterministically() -> None:
    text = "The same complete theorem appears twice with identical wording."
    llm = [_llm(text, index=0), _llm(text, index=1)]
    result = reconcile_statements(
        llm,
        markdown_text=f"{text}\n\n{text}",
        tex_result=_tex_result((_statement(0, text),)),
        llm_spans={0: (0, len(text)), 1: (len(text) + 2, len(text) * 2 + 2)},
        policy=replace(ReconciliationPolicy(), duplicate_ambiguity_margin=0.2),
    )

    assert result.tex_results[0].classification == "ambiguous"
    assert result.tex_results[0].ambiguity_margin is not None
    assert result.tex_index_to_final_index == ()


def test_bounded_reorder_pass_recovers_crossed_unique_duplicates() -> None:
    first = "The first unique theorem has enough words to identify it exactly."
    second = "The second unique lemma has entirely different identifying words."
    llm = [_llm(second, index=0, statement_type="Lemma"), _llm(first, index=1)]
    markdown = f"{second}\n\n{first}"
    result = reconcile_statements(
        llm,
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(0, first),
                _statement(1, second, statement_type="lemma"),
            )
        ),
        llm_spans={0: (0, len(second)), 1: (len(second) + 2, len(markdown))},
    )

    assert result.totals.matched == 2
    assert result.tex_index_to_final_index == ((0, 1), (1, 0))
    assert any("reordered" in item.matching_method for item in result.tex_results)


def test_heading_first_recovery_uses_exact_ocr_slice_and_aux_number() -> None:
    body = "A multiline statement holds.\n\n- first item\n- second item\n\n$$x+y=z$$"
    markdown = f"# Theorem 2.3\n\n{body}\n\n# Proof\n\nLater text."
    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex_result((_statement(0, body, display_number="2.3"),)),
        policy=_enabled_policy(),
    )

    recovered = result.statements[0]
    decision = result.tex_results[0]
    assert decision.classification == "recovered"
    assert decision.visible_label_source == "ocr_heading"
    assert recovered["author_label"] == "2.3"
    assert (
        recovered["statement"]
        == markdown[decision.markdown_start_offset : decision.markdown_end_offset]
    )
    assert recovered["statement"] == body


def test_reversible_missing_heading_location_and_bounded_neighbor_search() -> None:
    body = "Rare prefix words establish the middle argument and rare suffix conclusion"
    markdown = f"Anchor before.\n\n{body}\n\nAnchor after."
    decision = locate_ocr_content(
        markdown,
        body,
        start=markdown.index(body) - 2,
        end=markdown.index("Anchor after"),
    )

    assert decision.accepted is not None
    span = decision.accepted.candidate
    assert markdown[span.start : span.end] == body
    assert span.method == "exact_tokens"


def test_overlap_based_duplicate_suppression_retains_llm_row() -> None:
    body = "A complete source statement with enough distinctive words for recovery."
    markdown = f"# Theorem 1\n\n{body}"
    # Deliberately distort LLM text enough to miss content matching while its
    # independently known span still substantially overlaps the source recovery.
    llm_text = "OCR output row retained despite a failed source content comparison."
    body_start = markdown.index(body)
    result = reconcile_statements(
        [_llm(llm_text, index=0)],
        markdown_text=markdown,
        tex_result=_tex_result((_statement(0, body, display_number="1"),)),
        llm_spans={0: (body_start, body_start + len(body))},
    )

    assert len(result.statements) == 1
    assert result.statements[0]["statement"] == llm_text
    assert result.tex_results[0].matching_method == "ocr_span_overlap"


def test_delayed_headingless_proof_backfills_matched_statement() -> None:
    theorem = "Every bounded monotone sequence converges to its supremum."
    lemma = "An intervening lemma has its own exact statement interval."
    proof = "Let s be the supremum and choose terms within epsilon of s. This proves convergence."
    markdown = f"{theorem}\n\n# Lemma 2\n\n{lemma}\n\n# Appendix\n\n{proof}"
    proof_candidate = _proof(0, proof, owner_id="tex-statement-0")
    result = reconcile_statements(
        [_llm(theorem, index=0), _llm(lemma, index=1, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(0, theorem, proof_ids=(proof_candidate.proof_id,)),
                _statement(1, lemma, statement_type="lemma"),
            ),
            proofs=(proof_candidate,),
        ),
        llm_spans={
            0: (0, len(theorem)),
            1: (markdown.index(lemma), markdown.index(lemma) + len(lemma)),
        },
    )

    outcome = result.tex_results[0].proofs[0]
    assert outcome.classification == "attached"
    assert outcome.accepted_for_attachment
    assert outcome.strictly_after_owner
    assert result.statements[0]["proof"] == proof


def test_exact_proof_before_owner_is_never_attached() -> None:
    theorem = "The owning theorem occurs after the alleged proof."
    proof = "This complete proof text unfortunately occurs before its owner."
    markdown = f"{proof}\n\n{theorem}"
    proof_candidate = _proof(0, proof, owner_id="tex-statement-0")
    theorem_start = markdown.index(theorem)
    result = reconcile_statements(
        [_llm(theorem, index=0)],
        markdown_text=markdown,
        tex_result=_tex_result(
            (_statement(0, theorem, proof_ids=(proof_candidate.proof_id,)),),
            proofs=(proof_candidate,),
        ),
        llm_spans={0: (theorem_start, theorem_start + len(theorem))},
    )

    outcome = result.tex_results[0].proofs[0]
    assert outcome.classification == "before_owner"
    assert not outcome.accepted_for_attachment
    assert result.statements[0]["proof"] is None


def test_located_proof_with_unknown_owner_stays_diagnostic_only() -> None:
    proof = "A complete but unowned proof appears in the OCR document."
    candidate = _proof(0, proof, owner_id=None, associated=False)
    result = reconcile_statements(
        [],
        markdown_text=proof,
        tex_result=_tex_result((), proofs=(candidate,)),
    )

    assert len(result.unowned_proofs) == 1
    outcome = result.unowned_proofs[0]
    assert outcome.classification == "owner_unreliable"
    assert outcome.markdown_start_offset == 0
    assert not outcome.accepted_for_attachment


def test_run_enrichment_recovers_before_resolution_and_passes_app_validation() -> None:
    existing = "Every finite discrete space is compact."
    missing = "Every closed subset of a compact space is compact."
    markdown = f"{existing}\n\n# Lemma 2\n\n{missing}"
    payload = {
        "source_file": "chunk.md",
        "model": "fixture",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": [
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": "1",
                "inferred": False,
                "statement": existing,
                "proof": None,
                "equations": [],
                "references": [],
            }
        ],
    }
    part = ExtractionPart(
        part_name="part-0001.json",
        source_chunk_id="chunk-1",
        source_text=markdown,
        source_start=0,
        source_end=len(markdown),
        payload=cast(Any, payload),
    )
    layout = _layout(markdown)
    resolved, details = run_enrichment(
        document_id="doc",
        markdown_text=markdown,
        layout_context=layout,
        parts=[part],
        config=EnrichmentConfig(),
        tex_result=_tex_result(
            (
                _statement(0, existing),
                _statement(1, missing, statement_type="lemma", display_number="2"),
            )
        ),
        reconciliation_policy=_enabled_policy(),
    )

    assert [row["statement"] for row in resolved["statements"]] == [existing, missing]
    assert details["reconciliation_totals"]["recovered"] == 1
    recovered = resolved["statements"][1]
    assert recovered["markdown_start_offset"] == markdown.index(missing)
    assert recovered["markdown_end_offset"] == len(markdown)
    assert (
        markdown[recovered["markdown_start_offset"] : recovered["markdown_end_offset"]]
        == recovered["statement"]
    )
    validation = classify_statement_span_offsets(
        document_markdown=markdown,
        statement_text=recovered["statement"],
        start=recovered["markdown_start_offset"],
        end=recovered["markdown_end_offset"],
    )
    assert validation.accepted


def test_changed_policy_changes_reconciliation_identity_without_llm_inputs() -> None:
    statement = _llm("Stable LLM statement text.", index=0)
    tex = _tex_result((_statement(0, statement["statement"]),))
    first = build_reconciliation_identity(
        markdown_text=statement["statement"],
        llm_statements=[statement],
        tex_result=tex,
        policy=ReconciliationPolicy(),
    )
    second = build_reconciliation_identity(
        markdown_text=statement["statement"],
        llm_statements=[statement],
        tex_result=tex,
        policy=replace(ReconciliationPolicy(), version="policy-v2"),
    )
    assert first != second


def test_final_union_reassigns_system_numbers_after_inserting_recovery() -> None:
    recovered = "A source-only theorem appears before the extracted theorem."
    existing = "The extracted theorem remains second in document order."
    markdown = f"# Theorem 1\n\n{recovered}\n\n# Theorem 2\n\n{existing}"
    existing_start = markdown.index(existing)
    result = reconcile_statements(
        [_llm(existing, index=0)],
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(0, recovered, display_number="1"),
                _statement(1, existing, display_number="2"),
            )
        ),
        llm_spans={0: (existing_start, existing_start + len(existing))},
        policy=_enabled_policy(),
    )

    assert [row["system_number"] for row in result.statements] == ["1", "2"]
    assert [row["statement"] for row in result.statements] == [recovered, existing]


def test_two_tex_rows_cannot_recover_the_same_ocr_span() -> None:
    body = "Only one complete theorem body exists in the OCR document."
    markdown = f"# Theorem 1\n\n{body}"
    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(0, body, display_number="1"),
                _statement(1, body, display_number="1"),
            )
        ),
        policy=_enabled_policy(),
    )

    assert len(result.statements) == 1
    assert result.tex_results[0].classification == "recovered"
    assert result.tex_results[1].classification in {"excluded", "unmatched"}


def test_complete_existing_llm_proof_is_not_overwritten() -> None:
    theorem = "A theorem with a proof already extracted by the model."
    proof = "The complete proof follows from the stated hypotheses directly."
    markdown = f"{theorem}\n\n# Proof\n\n{proof}"
    proof_candidate = _proof(0, proof, owner_id="tex-statement-0")
    result = reconcile_statements(
        [_llm(theorem, index=0, proof=proof)],
        markdown_text=markdown,
        tex_result=_tex_result(
            (_statement(0, theorem, proof_ids=(proof_candidate.proof_id,)),),
            proofs=(proof_candidate,),
        ),
        llm_spans={0: (0, len(theorem))},
    )

    outcome = result.tex_results[0].proofs[0]
    assert outcome.classification == "already_complete"
    assert outcome.strictly_after_owner
    assert not outcome.accepted_for_attachment
    assert result.statements[0]["proof"] == proof
    assert result.totals.proofs_total == 1
    assert result.totals.proofs_already_complete == 1
    assert result.totals.proofs_abstained == 0


def test_reconciliation_is_deterministic_for_identical_inputs() -> None:
    body = "A deterministic source recovery has one exact OCR location."
    markdown = f"# Lemma 3\n\n{body}"
    tex_result = _tex_result(
        (_statement(0, body, statement_type="lemma", display_number="3"),)
    )

    first = reconcile_statements(
        [], markdown_text=markdown, tex_result=tex_result, policy=_enabled_policy()
    )
    second = reconcile_statements(
        [], markdown_text=markdown, tex_result=tex_result, policy=_enabled_policy()
    )

    assert first == second


def test_omitted_policy_reports_recovery_without_indexing_it() -> None:
    body = "A complete unique source statement is proposed but not yet enabled."
    markdown = f"# Theorem 4\n\n{body}"
    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex_result((_statement(0, body, display_number="4"),)),
    )

    decision = result.tex_results[0]
    assert result.statements == ()
    assert decision.classification == "recovered"
    assert not decision.admitted
    assert decision.final_index is None
    assert decision.proposed_final_index == 0
    assert decision.markdown_start_offset == markdown.index(body)
    assert decision.reasons == ("automatic recovery disabled by rollout policy",)
    assert [row["statement"] for row in result.proposed_statements] == [body]
    assert result.proposed_tex_index_to_final_index == ((0, 0),)
    assert result.totals.proposed_recovered == 1
    assert result.totals.recovered == 0


def test_diagnostics_and_enabled_modes_share_the_same_virtual_plan() -> None:
    body = "A complete source statement has one deterministic virtual admission."
    markdown = f"# Theorem 5\n\n{body}"
    tex_result = _tex_result((_statement(0, body, display_number="5"),))

    diagnostics = reconcile_statements(
        [], markdown_text=markdown, tex_result=tex_result
    )
    enabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result,
        policy=_enabled_policy(),
    )

    assert diagnostics.plan_identity == enabled.plan_identity
    assert diagnostics.proposed_statements == enabled.proposed_statements
    assert (
        diagnostics.proposed_tex_index_to_final_index
        == enabled.proposed_tex_index_to_final_index
    )
    assert not diagnostics.tex_results[0].admitted
    assert enabled.tex_results[0].admitted


def test_spanless_llm_row_makes_recovery_order_ambiguous_without_moving_rows() -> None:
    recovered = "A source-only theorem appears before all represented exact anchors."
    spanless = "The first LLM row has no exact OCR span but keeps source order."
    later = "The later represented lemma has one exact OCR span."
    markdown = f"{recovered}\n\n{spanless}\n\n{later}"
    later_start = markdown.index(later)

    result = reconcile_statements(
        [
            _llm(spanless, index=0),
            _llm(later, index=1, statement_type="Lemma"),
        ],
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(0, recovered),
                _statement(1, later, statement_type="lemma"),
            )
        ),
        llm_spans={0: None, 1: (later_start, later_start + len(later))},
        policy=_enabled_policy(),
    )

    assert [row["statement"] for row in result.statements] == [spanless, later]
    assert result.tex_results[0].classification == "ambiguous"
    assert "multiple recovery insertion slots" in result.tex_results[0].reasons[0]


def test_proof_candidate_cannot_contain_another_statement_interval() -> None:
    theorem = "The owner theorem has an exact OCR statement interval."
    lemma = "A separate lemma interrupts the apparent proof body."
    prefix = "Choose arbitrary points and repeatedly apply compactness to the nested closed subsets."
    suffix = "The resulting common point satisfies every condition and completes the desired argument."
    tex_proof = f"{prefix} {suffix}"
    markdown = f"{theorem}\n\n# Proof\n\n{prefix}\n\n{lemma}\n\n{suffix}"
    proof = _proof(0, tex_proof, owner_id="tex-statement-0")
    lemma_start = markdown.index(lemma)

    result = reconcile_statements(
        [_llm(theorem, index=0), _llm(lemma, index=1, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(0, theorem, proof_ids=(proof.proof_id,)),
                _statement(1, lemma, statement_type="lemma"),
            ),
            proofs=(proof,),
        ),
        llm_spans={
            0: (0, len(theorem)),
            1: (lemma_start, lemma_start + len(lemma)),
        },
    )

    outcome = result.tex_results[0].proofs[0]
    assert outcome.classification == "statement_overlap"
    assert not outcome.accepted_for_attachment
    assert result.statements[0]["proof"] is None


def test_multiple_accepted_proofs_claim_one_singular_statement_field() -> None:
    theorem = "The theorem has two independently located proof candidates."
    first_text = "The first argument applies compactness and establishes the result."
    second_text = "The second argument applies duality and reaches the same conclusion."
    markdown = f"{theorem}\n\n# Proof\n\n{first_text}\n\n# Proof\n\n{second_text}"
    first = _proof(0, first_text, owner_id="tex-statement-0")
    second = _proof(1, second_text, owner_id="tex-statement-0")

    result = reconcile_statements(
        [_llm(theorem, index=0)],
        markdown_text=markdown,
        tex_result=_tex_result(
            (
                _statement(
                    0,
                    theorem,
                    proof_ids=(second.proof_id, first.proof_id),
                ),
            ),
            proofs=(second, first),
        ),
        llm_spans={0: (0, len(theorem))},
    )

    assert result.statements[0]["proof"] == first_text
    assert [row.proof_id for row in result.tex_results[0].proofs] == [
        first.proof_id,
        second.proof_id,
    ]
    assert [row.classification for row in result.tex_results[0].proofs] == [
        "attached",
        "attachment_conflict",
    ]
    assert result.totals.proofs_total == 2
    assert result.totals.proofs_proposed_attached == 1
    assert result.totals.proofs_attached == 1
    assert result.totals.proofs_already_complete == 0
    assert result.totals.proofs_abstained == 1


def test_result_contract_rejects_mapping_row_and_total_inconsistency() -> None:
    body = "A matched theorem produces one internally consistent result row."
    result = reconcile_statements(
        [_llm(body, index=0)],
        markdown_text=body,
        tex_result=_tex_result((_statement(0, body),)),
        llm_spans={0: (0, len(body))},
    )

    with pytest.raises(ValueError, match="invalid TeX index"):
        replace(result, tex_index_to_final_index=((1, 0),))

    inconsistent_admission = replace(
        result.tex_results[0],
        admitted=False,
    )
    with pytest.raises(ValueError, match="admission disagrees"):
        replace(result, tex_results=(inconsistent_admission,))

    inconsistent_proposed = replace(
        result.tex_results[0],
        proposed_final_index=None,
    )
    with pytest.raises(ValueError, match="absent from proposed union"):
        replace(result, tex_results=(inconsistent_proposed,))

    with pytest.raises(ValueError, match="total matched is inconsistent"):
        replace(result, totals=replace(result.totals, matched=0))


def test_matched_rows_record_visible_label_provenance() -> None:
    body = "A matched theorem retains the authoritative visible label source."
    markdown = f"# Theorem 7\n\n{body}"
    start = markdown.index(body)
    result = reconcile_statements(
        [_llm(body, index=0, author_label="7")],
        markdown_text=markdown,
        tex_result=_tex_result((_statement(0, body, display_number="7"),)),
        llm_spans={0: (start, start + len(body))},
    )

    assert result.tex_results[0].visible_label_source == "ocr_heading"


def test_unknown_proof_identity_is_a_fatal_source_graph_invariant() -> None:
    body = "A valid statement cannot point at a missing typed proof identity."
    with pytest.raises(ValueError, match="references unknown proof"):
        reconcile_statements(
            [_llm(body, index=0)],
            markdown_text=body,
            tex_result=_tex_result(
                (_statement(0, body, proof_ids=("missing-proof",)),)
            ),
            llm_spans={0: (0, len(body))},
        )


def test_enrichment_projects_tex_edges_after_ordinary_resolution() -> None:
    theorem = "The primary theorem has a unique source-backed statement body."
    proposition = "The proposition applies the primary theorem to this setting."
    markdown = f"{theorem}\n\n{proposition}"
    target = TexReferenceTarget(
        target_id="target-theorem",
        target_kind="statement",
        latex_label="thm:primary",
        display_number="1",
        statement_id="tex-statement-0",
    )
    mention = TexReferenceMention(
        mention_id="mention-primary",
        owner_kind="statement",
        owner_id="tex-statement-1",
        raw_tex=r"\ref{thm:primary}",
        command="ref",
        labels=("thm:primary",),
        span=_span(10),
        resolution_status="linked",
        target_ids=(target.target_id,),
    )
    tex_statements = (
        _statement(0, theorem),
        replace(
            _statement(1, proposition, statement_type="proposition"),
            reference_mention_ids=(mention.mention_id,),
        ),
    )
    payload = {
        "source_file": "chunk.md",
        "model": "fixture",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": [
            {
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "inferred": False,
                "statement": theorem,
                "proof": None,
                "equations": [],
                "references": [],
            },
            {
                "type": "Proposition",
                "author_label": "2",
                "system_number": "2",
                "inferred": False,
                "statement": proposition,
                "proof": None,
                "equations": [],
                "references": [],
            },
        ],
    }
    part = ExtractionPart(
        part_name="part-0001.json",
        source_chunk_id="chunk-1",
        source_text=markdown,
        source_start=0,
        source_end=len(markdown),
        payload=cast(Any, payload),
    )

    resolved, details = run_enrichment(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_layout(markdown),
        parts=[part],
        config=EnrichmentConfig(),
        tex_result=_tex_result(
            tex_statements,
            reference_mentions=(mention,),
            reference_targets=(target,),
        ),
    )

    assert resolved["statements"][1]["references"][0]["resolved_index"] == 0
    assert resolved["statements"][0]["used_by"][0]["statement_index"] == 1
    assert details["reference_projection_totals"]["newly_projected_edges"] == 1
    projection = resolved["summary"]["reconciliation"]["reference_projection"]
    assert projection["decisions"][0]["decision"] == "projected"
