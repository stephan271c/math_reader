from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.reconciliation import ReconciliationPolicy, reconcile_statements
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipEvidence,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


def _llm(
    text: str, index: int, *, statement_type: str = "Theorem", proof: str | None = None
) -> FlattenedStatementPayload:
    return {
        "type": statement_type,
        "author_label": None,
        "system_number": str(index + 1),
        "inferred": False,
        "statement": text,
        "proof": proof,
        "equations": [],
        "references": [],
        "index": index,
        "part_file": "part.json",
        "part_statement_index": index,
    }


def _span(index: int, *, source_file: str = "paper.tex") -> TexSourceSpan:
    return TexSourceSpan(
        source_file, index * 100, index * 100 + 50, index + 1, index + 2
    )


def _statement(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    display_number: str | None = None,
    source_file: str = "paper.tex",
) -> TexStatement:
    return TexStatement(
        tex_id=f"s{index}",
        canonical_type=statement_type,
        environment_name=statement_type,
        latex_label=f"thm:{index}",
        display_number=display_number,
        raw_tex=text,
        span=_span(index, source_file=source_file),
        source_order=index * 2,
        document_position=TexDocumentPosition(index, 0),
    )


def _proof(
    index: int,
    text: str,
    *,
    owner_id: str | None,
    title: str | None = None,
    status: str = "associated",
) -> TexProofCandidate:
    return TexProofCandidate(
        proof_id=f"p{index}",
        raw_tex=text,
        span=_span(index + 20),
        source_order=index * 2 + 1,
        title=title,
        document_position=TexDocumentPosition(index, 50),
        ownership=ProofOwnershipEvidence(
            association_status=status,  # type: ignore[arg-type]
            association_method="title_label" if title else "structural_adjacency",
            owner_statement_id=owner_id,
            structural_adjacency=title is None,
        ),
    )


def _tex(
    statements: tuple[TexStatement, ...], proofs: tuple[TexProofCandidate, ...] = ()
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        statements=statements,
        proof_candidates=proofs,
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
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


def test_exact_match_with_type_conflict_abstains() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0, statement_type="Lemma")],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    assert result.tex_to_final_index == ()
    assert result.statement_decisions[0].decision == "unmatched"
    assert "incompatible" in (result.statement_decisions[0].reason or "")


def test_repeated_exact_content_is_ambiguous() -> None:
    text = "A repeated theorem statement with enough words for matching."
    result = reconcile_statements(
        [_llm(text, 0), _llm(text, 1)],
        markdown_text=f"{text}\n{text}",
        tex_result=_tex((_statement(0, text),)),
    )
    assert result.statement_decisions[0].decision == "ambiguous"
    assert result.tex_to_final_index == ()


def test_repeated_exact_content_is_claimed_by_unique_compatible_type() -> None:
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
        "matched",
        "matched",
    ]
    assert result.tex_to_final_index == ((0, 0), (1, 1))


def test_fuzzy_match_obeys_threshold_and_order_evidence() -> None:
    tex_text = "Every bounded sequence of real numbers has a convergent subsequence."
    llm_text = (
        "Every bounded sequence in the real numbers has a convergent subsequence."
    )
    result = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text),)),
        llm_spans={0: (0, len(llm_text))},
        policy=replace(
            ReconciliationPolicy(),
            duplicate_min_composite=0.75,
            duplicate_min_recall=0.75,
            duplicate_min_precision=0.75,
            duplicate_min_order=0.75,
            duplicate_min_char=0.75,
        ),
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].method == "fuzzy"


def test_safe_recovery_changes_only_union_admission() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    markdown = f"# Theorem 1\n{body}"
    tex_result = _tex((_statement(0, body, display_number="1"),))
    disabled = reconcile_statements([], markdown_text=markdown, tex_result=tex_result)
    enabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result,
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert disabled.statement_decisions[0].decision == "recovered"
    assert enabled.statement_decisions[0].decision == "recovered"
    assert (
        disabled.statement_decisions[0].markdown_start_offset
        == enabled.statement_decisions[0].markdown_start_offset
    )
    assert disabled.statements == ()
    assert len(enabled.statements) == 1


def test_recovery_rejects_template_provenance() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body, source_file="template/paper.tex"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"
    assert result.statements == ()


@pytest.mark.parametrize("source_file", ["template.tex", "sample-paper.tex"])
def test_recovery_rejects_template_like_filenames(source_file: str) -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body, source_file=source_file),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"


def test_recovery_rejects_body_beneath_incompatible_heading() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Lemma 1\n{body}",
        tex_result=_tex((_statement(0, body, statement_type="theorem"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"
    assert "incompatible statement heading" in (
        result.statement_decisions[0].reason or ""
    )


def test_recovery_rejects_truncated_ocr_body() -> None:
    body = (
        "Every continuous function on a compact metric space is uniformly continuous "
        "with a modulus that works simultaneously for every point in the domain."
    )
    truncated = body[: body.index(" with a modulus")]
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{truncated}",
        tex_result=_tex((_statement(0, body),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"
    assert result.statements == ()


def test_recovery_rejects_repeated_and_unanchored_tex_content() -> None:
    repeated = "Every finite-dimensional normed vector space is complete."
    repeated_result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{repeated}",
        tex_result=_tex((_statement(0, repeated), _statement(1, repeated))),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert [row.decision for row in repeated_result.statement_decisions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert repeated_result.statements == ()

    absent = "Every compact Hausdorff space is normal."
    absent_result = reconcile_statements(
        [],
        markdown_text="# Introduction\nNo theorem statement appears here.",
        tex_result=_tex((_statement(0, absent),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert absent_result.statement_decisions[0].decision == "unmatched"
    assert absent_result.statements == ()


def test_overlapping_recovery_claims_all_abstain() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    similar = "Each continuous function on a compact set is uniformly continuous."
    policy = replace(
        ReconciliationPolicy(automatic_recovery_enabled=True),
        location_min_composite=0.70,
        location_min_recall=0.70,
        location_min_precision=0.70,
        location_min_order=0.70,
        location_min_char=0.70,
    )
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body), _statement(1, similar))),
        policy=policy,
    )
    assert [row.decision for row in result.statement_decisions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert result.statements == ()


def test_prefix_span_is_not_used_as_canonical_safety_interval() -> None:
    text = "Every finite group of prime order is cyclic and has no nontrivial subgroup."
    prefix_end = text.index(" is cyclic")
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, prefix_end)},
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].markdown_start_offset is None
    assert any("not complete" in item for item in result.diagnostics)


def test_public_reconciler_uses_canonical_statement_span_validation() -> None:
    common = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    statement = f"{common} abcdefghijklmnopqrstuvwxyz conclusion"
    ocr = f"{common} zyxwvutsrqponmlkjihgfedcba conclusion"
    validation = classify_statement_span_offsets(
        document_markdown=ocr,
        statement_text=statement,
        start=0,
        end=len(ocr),
    )
    assert validation.accepted is False

    result = reconcile_statements(
        [_llm(statement, 0)],
        markdown_text=ocr,
        tex_result=_tex((_statement(0, statement),)),
        llm_spans={0: (0, len(ocr))},
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].markdown_start_offset is None


def test_explicit_unresolved_proof_does_not_fall_back() -> None:
    statement = _statement(0, "Every compact metric space is complete.")
    proof = _proof(
        0,
        "This follows from sequential compactness.",
        owner_id=None,
        title="Theorem 9",
        status="unassociated",
    )
    result = reconcile_statements(
        [_llm(statement.raw_tex, 0)],
        markdown_text=statement.raw_tex,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )
    assert result.proof_decisions[0].decision == "ambiguous"
    assert result.proof_decisions[0].owner_tex_index is None


def test_headingless_proof_uses_nearest_preceding_statement() -> None:
    first = _statement(0, "Every compact metric space is complete.")
    second = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        "The assertion follows immediately from the definitions and finiteness."
    )
    markdown = f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}\n# Proof\n{proof_text}"
    proof = _proof(1, proof_text, owner_id=None, status="unassociated")
    second_start = markdown.index(second.raw_tex)
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (
                markdown.index(first.raw_tex),
                markdown.index(first.raw_tex) + len(first.raw_tex),
            ),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )
    assert result.proof_decisions[0].owner_tex_index == 1
    assert result.proof_decisions[0].decision == "attached"
    assert result.statements[1]["proof"] == proof_text


def test_headingless_proof_skips_nearer_unrepresented_statement() -> None:
    represented = _statement(0, "Every compact metric space is complete.")
    absent = _statement(1, "This statement does not occur in OCR.")
    proof_text = (
        "The assertion follows from the completeness criterion and compactness."
    )
    markdown = f"{represented.raw_tex}\n# Proof\n{proof_text}"
    proof = _proof(1, proof_text, owner_id=None, status="unassociated")
    result = reconcile_statements(
        [_llm(represented.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((represented, absent), (proof,)),
        llm_spans={0: (0, len(represented.raw_tex))},
    )
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"


def test_proof_before_typed_owner_is_rejected() -> None:
    owner = _statement(0, "Every compact metric space is complete.", display_number="1")
    proof_text = "The conclusion follows from sequential compactness."
    proof = replace(
        _proof(0, proof_text, owner_id=owner.tex_id, title="Theorem 1"),
        source_order=-1,
        document_position=TexDocumentPosition(0, 0),
        ownership=ProofOwnershipEvidence(
            association_status="associated",
            association_method="aux_number",
            owner_statement_id=owner.tex_id,
            resolved_visible_number="1",
            eligible_by_source_order=False,
        ),
    )
    markdown = f"{owner.raw_tex}\n# Proof\n{proof_text}"
    result = reconcile_statements(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner,), (proof,)),
        llm_spans={0: (0, len(owner.raw_tex))},
    )
    assert result.proof_decisions[0].decision == "before_owner"


def test_proof_span_containing_llm_only_statement_is_rejected() -> None:
    owner_text = "Every compact metric space is complete."
    embedded = "Every finite metric space is compact."
    proof_text = f"First observe that {embedded} This completes the requested argument."
    markdown = f"{owner_text}\n{proof_text}"
    embedded_start = markdown.index(embedded)
    proof = _proof(0, proof_text, owner_id="s0")
    result = reconcile_statements(
        [_llm(owner_text, 0), _llm(embedded, 1, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, owner_text),), (proof,)),
        llm_spans={
            0: (0, len(owner_text)),
            1: (embedded_start, embedded_start + len(embedded)),
        },
    )
    assert result.proof_decisions[0].decision == "statement_overlap"


def test_conflicting_existing_llm_proof_is_not_overwritten() -> None:
    owner_text = "Every compact metric space is complete."
    tex_proof = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )
    existing = "A different short argument was emitted by the language model."
    markdown = f"{owner_text}\n# Proof\n{tex_proof}"
    result = reconcile_statements(
        [_llm(owner_text, 0, proof=existing)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),), (_proof(0, tex_proof, owner_id="s0"),)
        ),
        llm_spans={0: (0, len(owner_text))},
    )
    assert result.proof_decisions[0].decision == "attachment_conflict"
    assert result.statements[0]["proof"] == existing


def test_explicit_numbered_proof_crosses_intervening_statement() -> None:
    first = _statement(0, "Every compact metric space is complete.", display_number="1")
    second = _statement(1, "Every finite metric space is compact.", display_number="2")
    proof_text = "Sequential compactness supplies the required Cauchy subsequence."
    markdown = (
        f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"
        f"\n# Proof of Theorem 1\n{proof_text}"
    )
    proof = _proof(
        2, proof_text, owner_id=None, title="Theorem 1", status="unassociated"
    )
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (
                markdown.index(first.raw_tex),
                markdown.index(first.raw_tex) + len(first.raw_tex),
            ),
            1: (
                markdown.index(second.raw_tex),
                markdown.index(second.raw_tex) + len(second.raw_tex),
            ),
        },
    )
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"


def test_explicit_delayed_proof_reference_projects_from_decided_owner() -> None:
    first = _statement(0, "Every compact metric space is complete.", display_number="1")
    second = _statement(1, "Every finite metric space is compact.", display_number="2")
    proof_text = "By the second theorem, the required compactness implication follows."
    proof = replace(
        _proof(2, proof_text, owner_id=None, title="Theorem 1", status="unassociated"),
        proof_id="p0",
    )
    mention = TexReferenceMention(
        mention_id="m0",
        owner_kind="proof",
        owner_id="p0",
        raw_tex=r"\ref{thm:1}",
        command="ref",
        labels=("thm:1",),
        span=_span(40),
        resolution_status="linked",
        target_ids=("t0",),
    )
    target = TexReferenceTarget(
        target_id="t0",
        target_kind="statement",
        statement_id=second.tex_id,
    )
    tex_result = replace(
        _tex((first, second), (proof,)),
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = (
        f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"
        f"\n# Proof of Theorem 1\n{proof_text}"
    )
    second_start = markdown.index(second.raw_tex)
    reconciliation = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (
                markdown.index(first.raw_tex),
                markdown.index(first.raw_tex) + len(first.raw_tex),
            ),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
    )
    decision = projection.decisions[0]
    assert reconciliation.proof_decisions[0].owner_tex_index == 0
    assert decision.source_tex_index == 0
    assert decision.target_tex_index == 1
    assert decision.decision == "projected"


def test_typed_explicit_label_avoids_prefix_collision() -> None:
    first = replace(
        _statement(0, "Every compact metric space is complete."),
        latex_label="thm:1",
    )
    second = replace(
        _statement(1, "Every finite metric space is compact."),
        latex_label="thm:10",
    )
    proof_text = "The first theorem follows from the sequential criterion."
    proof = replace(
        _proof(2, proof_text, owner_id=first.tex_id, title=r"Theorem \ref{thm:1}"),
        ownership=ProofOwnershipEvidence(
            association_status="associated",
            association_method="title_label",
            owner_statement_id=first.tex_id,
            resolved_owner_label="thm:1",
        ),
    )
    markdown = f"{first.raw_tex}\n{second.raw_tex}\n# Proof\n{proof_text}"
    second_start = markdown.index(second.raw_tex)
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )
    assert result.proof_decisions[0].owner_tex_id == first.tex_id
    assert result.proof_decisions[0].owner_tex_index == 0


def test_recovery_insertion_renumbers_and_maps_every_final_row() -> None:
    first = "Every compact metric space is complete."
    middle = "Every continuous function on a compact set is uniformly continuous."
    last = "Every finite metric space is compact."
    markdown = f"# Theorem 1\n{first}\n# Theorem 2\n{middle}\n# Theorem 3\n{last}"
    first_start = markdown.index(first)
    last_start = markdown.index(last)
    result = reconcile_statements(
        [_llm(first, 0), _llm(last, 1)],
        markdown_text=markdown,
        tex_result=_tex(
            (
                _statement(0, first, display_number="1"),
                _statement(1, middle, display_number="2"),
                _statement(2, last, display_number="3"),
            )
        ),
        llm_spans={
            0: (first_start, first_start + len(first)),
            1: (last_start, last_start + len(last)),
        },
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.tex_to_final_index == ((0, 0), (1, 1), (2, 2))
    assert [row["system_number"] for row in result.statements] == ["1", "2", "3"]


def test_spanless_llm_rows_keep_order_and_block_uncertain_insertion() -> None:
    first = "The first extracted statement remains in its original position."
    second = "The second extracted statement remains after the first statement."
    recovery = "A missing theorem appears between those two extracted statements."
    result = reconcile_statements(
        [_llm(first, 0), _llm(second, 1)],
        markdown_text=f"{first}\n{recovery}\n{second}",
        tex_result=_tex((_statement(0, recovery),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert [row["statement"] for row in result.statements] == [first, second]
    assert result.statement_decisions[0].decision == "unmatched"
    assert "unique insertion point" in (result.statement_decisions[0].reason or "")


def test_malformed_inputs_are_fatal_but_missing_tex_is_usable() -> None:
    text = "Every compact metric space has a finite epsilon net."
    malformed = _llm(text, 0)
    malformed["index"] = 2
    with pytest.raises(ValueError, match="contiguous"):
        reconcile_statements([malformed], markdown_text=text, tex_result=None)
    with pytest.raises(ValueError, match="invalid LLM statement span"):
        reconcile_statements(
            [_llm(text, 0)],
            markdown_text=text,
            tex_result=None,
            llm_spans={0: (-1, 4)},
        )
    result = reconcile_statements([_llm(text, 0)], markdown_text=text, tex_result=None)
    assert result.statements[0]["statement"] == text


def test_invalid_result_mapping_is_rejected() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )
    with pytest.raises(ValueError, match="disagrees"):
        replace(result, tex_to_final_index=())


def test_result_rejects_statement_and_proof_owner_mutations() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = "The conclusion follows from sequential compactness."
    markdown = f"{owner_text}\n# Proof\n{proof_text}"
    result = reconcile_statements(
        [_llm(owner_text, 0)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),), (_proof(0, proof_text, owner_id="s0"),)
        ),
        llm_spans={0: (0, len(owner_text))},
    )
    with pytest.raises(ValueError, match="matched statement"):
        replace(
            result,
            statement_decisions=(
                replace(result.statement_decisions[0], llm_index=None),
            ),
        )
    with pytest.raises(ValueError, match="owner identity"):
        replace(
            result,
            proof_decisions=(replace(result.proof_decisions[0], owner_tex_id="wrong"),),
        )
    with pytest.raises(ValueError, match="admitted owner"):
        replace(
            result,
            proof_decisions=(
                replace(result.proof_decisions[0], owner_final_index=None),
            ),
        )
