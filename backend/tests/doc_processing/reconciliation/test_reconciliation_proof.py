from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

import doc_processing.reconciliation.proof_reconciliation as proof_reconciliation_module
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchSourceScope,
    extraction_part_source_scope,
)
from doc_processing.extraction.proof_assignment import proof_candidate_hazard_spans
from doc_processing.extraction.region_enrichment import _pre_reconciliation_locations
from doc_processing.extraction.statement_location import LocatedSpan
from doc_processing.latex_utils.references.normalization import SourceLabelKey
from doc_processing.matching.content import (
    ContentGateThresholds,
)
from doc_processing.reconciliation.location import build_ocr_location_index
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.reconciliation import (
    ReconciliationPolicy,
    reconcile_statements,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexDisplayDiagnostic,
    TexDocumentPosition,
    TexReferenceMention,
    TexReferenceTarget,
    TexStatementDisplayProjection,
    TexExtractionResult,
)
from doc_processing.text_spans import TextSpan
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement as _llm,
    source_span as _span,
    tex_proof as _proof,
    tex_result as _tex,
    tex_statement as _statement,
)


def _part(raw_text: str, *, document_markdown: str) -> StatementSearchSourceScope:
    return extraction_part_source_scope(
        part_name="part.json",
        source_chunk_id="part",
        raw_text=raw_text,
        document_start=0,
        document_end=len(raw_text),
        document_markdown=document_markdown,
    )


def _reconcile_with_part_scope(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult,
    policy: ReconciliationPolicy | None = None,
) -> ReconciliationResult:
    """Run reconciliation with the prepared part evidence production supplies."""

    rows = list(statements)
    carried = _pre_reconciliation_locations(
        rows,
        statement_source_scopes={
            row.index: _part(markdown_text, document_markdown=markdown_text)
            for row in rows
        },
        document_markdown=markdown_text,
        search_context=PreparedStatementSearchContext(),
    )
    return _reconcile_admitted_statements(
        rows,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations={
            index: result.canonical_location for index, result in carried.items()
        },
        llm_location_results=carried,
        policy=policy,
    )


def test_carried_complete_exact_proof_keeps_real_method_and_authority() -> None:
    proof_text = "The complete proof follows from sequential compactness."
    location = LocatedSpan(
        source_span=(0, len(proof_text)),
        document_span=(0, len(proof_text)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )

    decision = proof_reconciliation_module._proof_location_decision(
        location,
        proof_text=proof_text,
        markdown_text=proof_text,
    )

    assert decision.evidence_grade == "complete"
    assert decision.accepted is not None
    assert decision.accepted.candidate.method == "exact_raw"


def test_carried_complete_near_equivalent_proof_keeps_alignment_method() -> None:
    tokens = [f"t{chr(0x400 + index)}" for index in range(90)]
    proof_text = " ".join(tokens)
    markdown = " ".join([*tokens[:45], "ocr", "heading", "noise", *tokens[45:]])
    location = LocatedSpan(
        source_span=(0, len(markdown)),
        document_span=(0, len(markdown)),
        location_method="aligned_two_sided",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
    )

    decision = proof_reconciliation_module._proof_location_decision(
        location,
        proof_text=proof_text,
        markdown_text=markdown,
    )

    assert decision.evidence_grade == "complete"
    assert decision.accepted is not None
    assert decision.accepted.candidate.method == "aligned_two_sided"


def test_carried_proof_fragment_remains_partial_and_nonaccepted() -> None:
    fragment = "middle calculation supplies all required stable identities"
    proof_text = f"Omitted opening. {fragment}. Omitted conclusion."
    location = LocatedSpan(
        source_span=(0, len(fragment)),
        document_span=(0, len(fragment)),
        location_method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
    )

    decision = proof_reconciliation_module._proof_location_decision(
        location,
        proof_text=proof_text,
        markdown_text=fragment,
    )

    assert decision.evidence_grade == "partial"
    assert decision.accepted is None
    assert decision.best is not None
    assert decision.best.candidate.method == "weak_interval"


def test_recovered_statement_boundary_retains_unique_carried_proof() -> None:
    first = "Every compact metric space is complete."
    recovered = "Every finite metric space is compact."
    proof_text = "The conclusion follows from sequential compactness."
    markdown = f"{first}\n\n{recovered}\n\n{proof_text}"
    llm = _llm(first, 0, proof=proof_text)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={0: _part(markdown, document_markdown=markdown)},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )[0]
    assert carried.proof_location is not None
    assert carried.proof_location.document_span is not None

    result = _reconcile_admitted_statements(
        [llm],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, first), _statement(1, recovered)),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        llm_locations={0: carried.canonical_location},
        llm_location_results={0: carried},
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert len(result.statements) == 2
    assert result.proof_decisions[0].decision == "already_complete"
    proof_start = markdown.index(proof_text)
    assert result.proof_decisions[0].markdown_start_offset == proof_start
    assert result.proof_decisions[0].markdown_end_offset == proof_start + len(
        proof_text
    )


def test_tex_proof_ocr_search_is_bounded_to_owner_part() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = "The external-part proof uses sequential compactness."
    markdown = f"{owner_text}\n{proof_text}"
    llm = _llm(owner_text, 0)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={0: _part(owner_text, document_markdown=markdown)},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )[0]

    result = _reconcile_admitted_statements(
        [llm],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        llm_locations={0: carried.canonical_location},
        llm_location_results={0: carried},
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "unmatched"
    assert decision.markdown_start_offset is None
    assert "no_boundary_candidate" in (decision.reason or "")


def test_tex_proof_ocr_search_uses_owner_part_scope() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = "The local proof uses sequential compactness."
    markdown = f"{owner_text}\n{proof_text}"
    llm = _llm(owner_text, 0)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={0: _part(markdown, document_markdown=markdown)},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )[0]

    result = _reconcile_admitted_statements(
        [llm],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        llm_locations={0: carried.canonical_location},
        llm_location_results={0: carried},
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "attached"
    assert decision.proof_text_origin == "ocr"
    assert decision.markdown_start_offset == markdown.index(proof_text)


def test_preserved_llm_proof_uses_its_own_exact_carried_location() -> None:
    owner_text = "Every compact metric space is complete."
    tex_proof = (
        "Choose a Cauchy sequence and use sequential compactness to obtain a "
        "convergent subsequence, proving the asserted completeness."
    )
    llm_proof = (
        "Choose a Cauchy sequence and use sequential compactness to obtain one "
        "convergent subsequence, proving the asserted completeness."
    )
    markdown = f"{owner_text}\n{tex_proof}\n{llm_proof}"
    llm = _llm(owner_text, 0, proof=llm_proof)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={0: _part(markdown, document_markdown=markdown)},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )[0]

    result = _reconcile_admitted_statements(
        [llm],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, tex_proof, owner_id="s0"),),
        ),
        llm_locations={0: carried.canonical_location},
        llm_location_results={0: carried},
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "already_complete"
    assert decision.proof_text_origin == "llm"
    assert decision.markdown_start_offset == markdown.rindex(llm_proof)
    assert result.statements[0]["proof"] == llm_proof


def test_empty_carried_proof_evidence_skips_reconciliation_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement = "Every compact metric space is complete."
    proof_text = "This extracted proof is absent from unchanged OCR text."
    llm = _llm(statement, 0, proof=proof_text)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={0: _part(statement, document_markdown=statement)},
        document_markdown=statement,
        search_context=PreparedStatementSearchContext(),
    )[0]
    assert carried.proof_candidate_result.candidates == ()

    calls = 0

    def counted_search(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original_search(*args, **kwargs)

    original_search = proof_reconciliation_module.locate_ocr_content
    monkeypatch.setattr(
        proof_reconciliation_module,
        "locate_ocr_content",
        counted_search,
    )
    _reconcile_admitted_statements(
        [llm],
        markdown_text=statement,
        tex_result=_tex(
            (_statement(0, statement),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        llm_locations={0: carried.canonical_location},
        llm_location_results={0: carried},
    )

    assert calls == 0


def test_mixed_profile_ambiguity_preserves_every_carried_hazard() -> None:
    statement = "Every compact metric space is complete."
    proof_text = r"Proof. x \in A."
    unicode_proof = "Proof. x ∈ A."
    markdown = f"{statement}\n{proof_text}\n{unicode_proof}"
    llm = _llm(statement, 0, proof=proof_text)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={0: _part(markdown, document_markdown=markdown)},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )[0]
    assert carried.proof_location is not None
    assert carried.proof_location.document_span is None
    assert carried.proof_location.tie_count == 2
    assert carried.proof_location.anomalies == ("proof_candidate_ambiguous",)
    llm_rows = proof_reconciliation_module._LlmRow(
        position=0,
        payload=llm,
        normalized=proof_reconciliation_module.PreparedStatementContent.from_text(
            statement
        ),
        canonical_type="theorem",
        location=carried.canonical_location,
        location_result=carried,
    )

    hazards = proof_reconciliation_module.repair_proof_hazards(
        tex_proof_locations={},
        llm_rows=[llm_rows],
        markdown_text=markdown,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert hazards == tuple(
        TextSpan(*span)
        for span in proof_candidate_hazard_spans(carried.proof_candidate_result)
    )


def test_document_scope_lazy_ambiguity_preserves_every_carried_hazard() -> None:
    statement = "Every compact metric space is complete."
    proof_text = "The complete local proof uses sequential compactness."
    markdown = f"{statement}\n{proof_text}\n{proof_text}"
    llm = _llm(statement, 0, proof=proof_text)
    carried = _pre_reconciliation_locations(
        [llm],
        statement_source_scopes={},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )[0]
    assert carried.proof_location is not None
    assert carried.proof_location.document_span is None
    assert carried.proof_location.anomalies == ("proof_candidate_ambiguous",)
    assert len(proof_candidate_hazard_spans(carried.proof_candidate_result)) == 2
    llm_row = proof_reconciliation_module._LlmRow(
        position=0,
        payload=llm,
        normalized=proof_reconciliation_module.PreparedStatementContent.from_text(
            statement
        ),
        canonical_type="theorem",
        location=carried.canonical_location,
        location_result=carried,
    )

    hazards = proof_reconciliation_module.repair_proof_hazards(
        tex_proof_locations={},
        llm_rows=[llm_row],
        markdown_text=markdown,
        policy=ReconciliationPolicy(),
        location_index=build_ocr_location_index(markdown),
    )

    assert hazards == tuple(
        TextSpan(*span)
        for span in proof_candidate_hazard_spans(carried.proof_candidate_result)
    )


def test_headingless_proof_without_proven_owner_is_dropped() -> None:
    first = _statement(0, "Every compact metric space is complete.")
    second = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        "The assertion follows immediately from the definitions and finiteness."
    )
    markdown = f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}\n# Proof\n{proof_text}"
    proof = _proof(1, proof_text, owner_id=None, status="unassociated")
    result = _reconcile_with_part_scope(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
    )
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].decision == "unmatched"
    assert result.statements[1]["proof"] is None


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_headingless_proof_stays_unmatched_across_recovery_toggle(
    recovery_enabled: bool,
) -> None:
    represented = _statement(0, "Every compact metric space is complete.")
    recoverable = _statement(1, "Every finite metric space has a discrete topology.")
    proof_text = (
        "The assertion follows from the completeness criterion and compactness."
    )
    markdown = (
        f"{represented.raw_tex}\n# Theorem 2\n{recoverable.raw_tex}"
        f"\n# Proof\n{proof_text}"
    )
    proof = _proof(1, proof_text, owner_id=None, status="unassociated")
    result = reconcile_statements(
        [_llm(represented.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((represented, recoverable), (proof,)),
        llm_spans={0: (0, len(represented.raw_tex))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].decision == "unmatched"


def test_proof_before_typed_owner_is_attached_from_bounded_ocr_interval() -> None:
    owner = _statement(0, "Every compact metric space is complete.", display_number="1")
    proof_text = "The conclusion follows from sequential compactness."
    proof = replace(
        _proof(0, proof_text, owner_id=owner.tex_id, title="Theorem 1"),
        source_order=-1,
        document_position=TexDocumentPosition(0, 0),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            method="structural",
            owner_statement_id=owner.tex_id,
        ),
    )
    markdown = f"# Proof\n{proof_text}\n# Theorem 1\n{owner.raw_tex}"
    owner_start = markdown.index(owner.raw_tex)
    result = _reconcile_with_part_scope(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner,), (proof,)),
    )
    decision = result.proof_decisions[0]
    assert decision.decision == "attached"
    assert decision.ownership.failure is None
    assert decision.owner_tex_index == 0
    assert decision.markdown_end_offset is not None
    assert decision.markdown_end_offset < owner_start
    assert result.statements[0]["proof"] == proof_text


def test_proof_span_may_contain_llm_only_statement() -> None:
    owner_text = "Every compact metric space is complete."
    embedded = "Every finite metric space is compact."
    proof_text = f"First observe that {embedded} This completes the requested argument."
    markdown = f"{owner_text}\n{proof_text}"
    proof = _proof(0, proof_text, owner_id="s0")
    result = _reconcile_with_part_scope(
        [_llm(owner_text, 0), _llm(embedded, 1, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, owner_text),), (proof,)),
    )
    assert result.proof_decisions[0].decision == "attached"
    assert result.proof_decisions[0].markdown_start_offset == markdown.index(proof_text)


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_proof_heading_content_is_not_recovered_as_a_statement(
    recovery_enabled: bool,
) -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    recoverable = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        f"First observe that {recoverable.raw_tex} "
        "This completes the requested argument."
    )
    proof = replace(
        _proof(2, proof_text, owner_id=owner.tex_id, title=r"Theorem \ref{thm:0}"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            method="exact_source_label",
            owner_statement_id=owner.tex_id,
            raw_claim=r"\ref{thm:0}",
            claim_labels=(SourceLabelKey("thm:0"),),
        ),
    )
    markdown = f"{owner.raw_tex}\n# Proof\n{proof_text}"

    result = _reconcile_with_part_scope(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner, recoverable), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    assert result.link_decisions[1].outcome == "unlinked"
    assert result.tex_to_final_index == (
        ((0, 0), (1, 1)) if recovery_enabled else ((0, 0),)
    )
    assert len(result.statements) == (2 if recovery_enabled else 1)
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"
    assert result.statements[0]["proof"] == proof_text


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_unrepresented_owner_still_runs_recovery_span_overlap_safety(
    recovery_enabled: bool,
) -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    embedded = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        f"First observe that {embedded.raw_tex} This completes the requested argument."
    )
    proof = replace(
        _proof(2, proof_text, owner_id=owner.tex_id, title=r"Theorem \ref{thm:0}"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            method="exact_source_label",
            owner_statement_id=owner.tex_id,
            raw_claim=r"\ref{thm:0}",
            claim_labels=(SourceLabelKey("thm:0"),),
        ),
    )
    markdown = f"# Theorem 1\n{owner.raw_tex}\n# Proof\n{proof_text}"

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((owner, embedded), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    assert [decision.outcome for decision in result.link_decisions] == [
        "unlinked",
        "unlinked",
    ]
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "unmatched"
    assert len(result.statements) == (2 if recovery_enabled else 0)
    assert result.tex_to_final_index == (((0, 0), (1, 1)) if recovery_enabled else ())
    assert len(result.statement_locations) == (2 if recovery_enabled else 0)


def test_conflicting_existing_llm_proof_is_not_overwritten() -> None:
    owner_text = "Every compact metric space is complete."
    tex_proof = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )
    existing = "A different short argument was emitted by the language model."
    markdown = owner_text
    result = _reconcile_with_part_scope(
        [_llm(owner_text, 0, proof=existing)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),), (_proof(0, tex_proof, owner_id="s0"),)
        ),
    )
    assert result.proof_decisions[0].decision == "attachment_conflict"
    assert result.proof_decisions[0].location_method is None
    assert result.proof_decisions[0].markdown_start_offset is None
    assert result.statements[0]["proof"] == existing


def test_complete_existing_llm_proof_is_retained_without_duplication() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )
    markdown = f"{owner_text}\n# Proof\n{proof_text}"

    result = _reconcile_with_part_scope(
        [_llm(owner_text, 0, proof=proof_text)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
    )

    assert result.proof_decisions[0].decision == "already_complete"
    proof_start = markdown.index(proof_text)
    assert result.proof_decisions[0].location_method == "exact_raw"
    assert result.proof_decisions[0].markdown_start_offset == proof_start
    assert result.proof_decisions[0].markdown_end_offset == len(markdown)
    assert result.statements[0]["proof"] == proof_text


def test_complete_existing_llm_proof_keeps_location_overlapping_a_statement() -> None:
    owner_text = "Every compact metric space is complete."
    embedded = "Every finite metric space is compact."
    proof_text = f"First observe that {embedded} This completes the argument."
    markdown = f"{owner_text}\n# Proof\n{proof_text}"
    result = _reconcile_with_part_scope(
        [
            _llm(owner_text, 0, proof=proof_text),
            _llm(embedded, 1, statement_type="Lemma"),
        ],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "already_complete"
    assert decision.location_method == "exact_raw"
    assert decision.markdown_start_offset == markdown.index(proof_text)
    assert decision.markdown_end_offset == len(markdown)
    assert result.statements[0]["proof"] == proof_text


def test_existing_proof_compatibility_uses_the_proof_content_gate() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )

    result = _reconcile_with_part_scope(
        [_llm(owner_text, 0, proof=proof_text)],
        markdown_text=owner_text,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        policy=replace(
            ReconciliationPolicy(),
            proof_gate=ContentGateThresholds(100, 0.0, 0.0, 0.0),
        ),
    )

    assert result.proof_decisions[0].decision == "attachment_conflict"
    assert result.statements[0]["proof"] == proof_text


def test_only_one_tex_proof_is_accepted_per_final_owner() -> None:
    owner_text = "Every compact metric space is complete."
    first_proof = "The first complete argument follows from sequential compactness."
    second_proof = "A second independent argument follows from the Cauchy criterion."
    markdown = f"{owner_text}\n{first_proof}\n{second_proof}"

    result = _reconcile_with_part_scope(
        [_llm(owner_text, 0)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (
                _proof(0, first_proof, owner_id="s0"),
                _proof(1, second_proof, owner_id="s0"),
            ),
        ),
    )

    assert [decision.decision for decision in result.proof_decisions] == [
        "attached",
        "attachment_conflict",
    ]
    assert sum(decision.accepted for decision in result.proof_decisions) == 1
    assert result.statements[0]["proof"] == first_proof


def test_visible_claim_does_not_create_an_owner() -> None:
    earlier = _statement(0, "An earlier lemma.", statement_type="lemma")
    later = _statement(1, "A later theorem.")
    proof = replace(
        _proof(0, "A proof body long enough to locate.", owner_id=None),
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
    )
    markdown = f"{earlier.raw_tex}\n{proof.raw_tex}\n{later.raw_tex}"

    result = reconcile_statements(
        [
            _llm(
                earlier.raw_tex,
                0,
                statement_type="Lemma",
                author_label="3",
            ),
            _llm(later.raw_tex, 1, author_label="3"),
        ],
        markdown_text=markdown,
        tex_result=_tex((earlier, later), (proof,)),
        llm_spans={
            0: (0, len(earlier.raw_tex)),
            1: (
                markdown.index(later.raw_tex),
                markdown.index(later.raw_tex) + len(later.raw_tex),
            ),
        },
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "unmatched"
    assert decision.owner_tex_index is None


def test_visible_claim_does_not_consult_final_author_labels() -> None:
    first = _statement(0, "The first represented theorem.")
    second = _statement(1, "The second represented theorem.")
    proof = replace(
        _proof(2, "A proof body long enough to locate.", owner_id=None),
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
    )
    markdown = f"{first.raw_tex}\n{second.raw_tex}\n{proof.raw_tex}"
    second_start = markdown.index(second.raw_tex)

    result = reconcile_statements(
        [
            _llm(first.raw_tex, 0, author_label="3"),
            _llm(second.raw_tex, 1, author_label="3"),
        ],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )

    assert result.proof_decisions[0].decision == "unmatched"
    assert result.proof_decisions[0].ownership.status == "none"


def test_explicit_numbered_proof_crosses_intervening_statement() -> None:
    first = _statement(0, "Every compact metric space is complete.", display_number="1")
    second = _statement(1, "Every finite metric space is compact.", display_number="2")
    proof_text = "Sequential compactness supplies the required Cauchy subsequence."
    markdown = (
        f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"
        f"\n# Proof of Theorem 1\n{proof_text}"
    )
    proof = replace(
        _proof(2, proof_text, owner_id=first.tex_id, title="Theorem 1"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            method="structural",
            owner_statement_id=first.tex_id,
        ),
    )
    result = _reconcile_with_part_scope(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
    )
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"
    proof_start = markdown.index(proof_text)
    assert result.proof_decisions[0].markdown_start_offset == proof_start
    assert result.proof_decisions[0].markdown_end_offset == proof_start + len(
        proof_text
    )


def test_preceding_ocr_proof_reference_projects_from_decided_owner() -> None:
    first = _statement(0, "Every compact metric space is complete.", display_number="1")
    second = _statement(1, "Every finite metric space is compact.", display_number="2")
    proof_text = "By the second theorem, the required compactness implication follows."
    proof = replace(
        _proof(2, proof_text, owner_id=first.tex_id, title="Theorem 1"),
        proof_id="p0",
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            method="structural",
            owner_statement_id=first.tex_id,
        ),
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
    base_tex_result = _tex((first, second), (proof,))
    tex_result = replace(
        base_tex_result,
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = (
        f"# Proof of Theorem 1\n{proof_text}\n# Theorem 1\n{first.raw_tex}"
        f"\n# Theorem 2\n{second.raw_tex}"
    )
    first_start = markdown.index(first.raw_tex)
    reconciliation = _reconcile_with_part_scope(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=tex_result,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
    )
    decision = projection.decisions[0]
    assert reconciliation.proof_decisions[0].owner_tex_index == 0
    assert reconciliation.proof_decisions[0].markdown_end_offset < first_start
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
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            method="exact_source_label",
            owner_statement_id=first.tex_id,
            raw_claim=r"\ref{thm:1}",
            claim_labels=(SourceLabelKey("thm:1"),),
        ),
    )
    markdown = f"{first.raw_tex}\n{second.raw_tex}\n# Proof\n{proof_text}"
    result = _reconcile_with_part_scope(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
    )
    assert result.proof_decisions[0].owner_tex_id == first.tex_id
    assert result.proof_decisions[0].owner_tex_index == 0


def test_generic_proof_title_uses_structural_rule() -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    proof_text = "The result follows from the sequential compactness criterion."
    proof = replace(
        _proof(0, proof_text, owner_id=owner.tex_id, title="Sketch"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            method="structural",
            owner_statement_id=owner.tex_id,
        ),
    )
    markdown = f"{owner.raw_tex}\n# Sketch\n{proof_text}"

    result = _reconcile_with_part_scope(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner,), (proof,)),
    )

    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"


def test_unowned_proof_abstains_without_ocr_owner_inference() -> None:
    first = _statement(0, "Every compact metric space is complete.")
    second = _statement(1, "Every finite metric space is compact.")
    proof = replace(
        _proof(2, "A proof body long enough to locate safely.", owner_id=None),
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
    )

    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=f"{first.raw_tex}\n{second.raw_tex}",
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (
                len(first.raw_tex) + 1,
                len(first.raw_tex) + 1 + len(second.raw_tex),
            ),
        },
    )

    assert result.proof_decisions[0].decision == "unmatched"
    assert "no proven owner" in (result.proof_decisions[0].reason or "")


def test_missing_ocr_proof_uses_safe_rendered_tex_projection() -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    proof = _proof(0, r"Use \emph{compactness}.", owner_id=owner.tex_id)
    tex_result = replace(
        _tex((owner,), (proof,)),
        proof_display_projections={
            proof.proof_id: TexStatementDisplayProjection(
                status="rendered",
                markdown="Use *compactness*.",
            )
        },
    )

    result = reconcile_statements(
        [_llm(owner.raw_tex, 0)],
        markdown_text=owner.raw_tex,
        tex_result=tex_result,
        llm_spans={0: (0, len(owner.raw_tex))},
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "attached"
    assert decision.proof_text_origin == "tex"
    assert decision.markdown_start_offset is None
    assert decision.markdown_end_offset is None
    assert decision.location_method is None
    assert "OCR location abstained" in (decision.reason or "")
    assert result.statements[0]["proof"] == "Use *compactness*."


def test_missing_ocr_proof_rejects_best_effort_tex_projection() -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    proof = _proof(0, r"Use \unknowncommand.", owner_id=owner.tex_id)
    tex_result = replace(
        _tex((owner,), (proof,)),
        proof_display_projections={
            proof.proof_id: TexStatementDisplayProjection(
                status="best_effort",
                markdown=r"Use \unknowncommand.",
                diagnostics=(
                    TexDisplayDiagnostic("unsupported_command", "unsafe command"),
                ),
            )
        },
    )

    result = reconcile_statements(
        [_llm(owner.raw_tex, 0)],
        markdown_text=owner.raw_tex,
        tex_result=tex_result,
        llm_spans={0: (0, len(owner.raw_tex))},
    )

    assert result.proof_decisions[0].decision == "unmatched"
    assert result.proof_decisions[0].proof_text_origin is None
    assert result.statements[0]["proof"] is None
