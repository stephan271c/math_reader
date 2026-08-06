from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchSourceScope,
    extraction_part_source_scope,
)
from doc_processing.extraction.region_enrichment import _pre_reconciliation_locations
from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.statement_identity import collect_statement_pair_evidence
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.reconciliation import ReconciliationPolicy, reconcile_statements
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements
from doc_processing.reconciliation.statement_linker import (
    MAX_LINK_COMMAND_OBSERVATIONS,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    TexReferenceMention,
    TexReferenceTarget,
    TexStatementDisplayProjection,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement as _llm,
    reconcile_with_part_scope as _reconcile_part,
    source_span as _span,
    tex_proof as _proof,
    tex_result as _tex,
    tex_result_with_statement_reference as _tex_with_statement_reference,
    tex_statement as _statement,
)


def _part(markdown: str) -> StatementSearchSourceScope:
    return extraction_part_source_scope(
        part_name="part.json",
        source_chunk_id="part",
        raw_text=markdown,
        document_start=0,
        document_end=len(markdown),
        document_markdown=markdown,
    )


def test_statement_reference_scenario_derives_evidence_from_target_label() -> None:
    source = _statement(0, "Every finite metric space is compact.")
    target = _statement(2, "Every compact metric space is complete.")

    result = _tex_with_statement_reference(source, target)

    [mention] = result.reference_mentions
    [reference_target] = result.reference_targets
    assert mention.raw_tex == r"\ref{thm:2}"
    assert mention.labels == ("thm:2",)
    assert reference_target.latex_label == "thm:2"


def test_statement_reference_scenario_rejects_unlabeled_target() -> None:
    source = _statement(0, "Every finite metric space is compact.")
    target = replace(
        _statement(1, "Every compact metric space is complete."),
        latex_label=None,
    )

    with pytest.raises(ValueError, match="requires a LaTeX label"):
        _tex_with_statement_reference(source, target)


def test_reference_backed_pass_aliases_strong_unclaimed_llm_statement() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} and this explanatory paragraph records the useful "
        "consequence for later applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{llm_target_body}"
    source_start = markdown.index(source_body)
    target_start = markdown.index(llm_target_body)
    tex_result = _tex_with_statement_reference(source, target)
    inputs = [
        _llm(source_body, 0, author_label="1"),
        _llm(llm_target_body, 1, author_label="2"),
    ]
    spans = {
        0: (source_start, source_start + len(source_body)),
        1: (target_start, target_start + len(llm_target_body)),
    }

    disabled = reconcile_statements(
        inputs,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=spans,
        policy=ReconciliationPolicy(reference_backed_recovery_enabled=False),
    )

    reconciliation = reconcile_statements(
        inputs,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=spans,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
    )

    assert [row["statement"] for row in reconciliation.statements] == [
        source_body,
        llm_target_body,
    ]
    assert reconciliation.statement_text_origins == ("llm", "llm")
    assert disabled.tex_to_final_index == ((0, 0),)
    assert disabled.reference_recovery_decisions == ()
    assert reconciliation.tex_to_final_index == ((0, 0), (1, 1))
    [decision] = reconciliation.reference_recovery_decisions
    assert decision.action == "aliased"
    assert decision.llm_index == 1
    assert decision.final_index == 1
    target_identity = reconciliation.statement_identity_decisions[1]
    assert target_identity.ocr_heading_type == "theorem"
    assert target_identity.ocr_heading_label == "2"
    assert target_identity.correction_eligibility is (
        reconciliation.link_decisions[1].correction_eligibility
    )
    assert projection.decisions[0].decision == "projected"
    assert projection.statements[0]["references"][0]["resolved_index"] == 1


def test_reference_alias_bounds_many_commands_without_changing_admission() -> None:
    source_body = "Every finite metric space is compact."
    command_names = tuple(
        f"unknown{chr(97 + index // 26)}{chr(97 + index % 26)}" for index in range(24)
    )
    markers = tuple(f"marker{index}" for index in range(len(command_names)))
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta " + " ".join(
        f"\\{command}{{{marker}}}"
        for command, marker in zip(command_names, markers, strict=True)
    )
    llm_target_body = (
        "alpha beta gamma delta epsilon zeta eta theta "
        + " ".join(markers)
        + " "
        + " ".join(f"explanation{index}" for index in range(40))
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{llm_target_body}"

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_target_body, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            ),
            1: (
                markdown.index(llm_target_body),
                markdown.index(llm_target_body) + len(llm_target_body),
            ),
        },
    )

    [recovery] = result.reference_recovery_decisions
    link = result.link_decisions[1]
    expected = collect_statement_pair_evidence(
        PreparedStatementContent.from_text(tex_target_body),
        PreparedStatementContent.from_text(llm_target_body),
        raw_command_source=PreparedStatementContent.from_text(tex_target_body),
    )
    assert expected.command_evidence.source_signature is not None
    assert expected.command_evidence.raw_source_signature is not None
    assert len(expected.command_evidence.source_signature.unknown_commands) == 24
    assert len(expected.command_evidence.raw_source_signature.unknown_commands) == 24
    assert recovery.action == "aliased"
    assert link.link_method == "reference_recovery"
    assert link.exact_safe == expected.exact_safe_equal
    assert link.scores == expected.scores
    assert link.command_evidence is not None
    assert link.command_evidence.category == expected.command_evidence.category
    assert link.command_evidence.source_signature is not None
    assert link.command_evidence.raw_source_signature is not None
    assert (
        len(link.command_evidence.source_signature.unknown_commands)
        == MAX_LINK_COMMAND_OBSERVATIONS
    )
    assert (
        len(link.command_evidence.raw_source_signature.unknown_commands)
        == MAX_LINK_COMMAND_OBSERVATIONS
    )


def test_reference_alias_repairs_a_truncated_llm_body_from_display_projection() -> None:
    source_body = "Every finite metric space is compact."
    target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    target_fragment = "alpha beta gamma delta epsilon zeta"
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_fragment}"
    tex_result = replace(
        _tex_with_statement_reference(source, target),
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection("rendered", source_body),
            target.tex_id: TexStatementDisplayProjection("rendered", target_body),
        },
    )

    result = _reconcile_part(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(target_fragment, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=tex_result,
    )

    assert [row["statement"] for row in result.statements] == [source_body, target_body]
    assert result.statement_text_origins == ("llm", "tex")
    assert result.reference_recovery_decisions[0].action == "aliased"
    assert result.body_repair_decisions[1].action == "replace_from_tex"


def test_accepted_proof_reference_can_support_a_strict_target_alias() -> None:
    source_body = "Every finite metric space is compact."
    proof_body = (
        "List every point and choose finitely many balls, which cover the space "
        "and establish compactness directly."
    )
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} with an explanatory consequence and several unrelated "
        "observations about spaces and maps"
    )
    source = _statement(0, source_body, display_number="1")
    target_statement = _statement(1, tex_target_body, display_number="2")
    proof = _proof(0, proof_body, owner_id=source.tex_id)
    target = TexReferenceTarget(
        target_id="proof-target-recovery",
        target_kind="statement",
        latex_label=target_statement.latex_label,
        display_number=target_statement.display_number,
        statement_id=target_statement.tex_id,
    )
    mention = TexReferenceMention(
        mention_id="proof-mention-recovery",
        owner_kind="proof",
        owner_id=proof.proof_id,
        raw_tex=r"\ref{thm:1}",
        command="ref",
        labels=("thm:1",),
        span=_span(40),
        resolution_status="linked",
        target_ids=(target.target_id,),
    )
    tex_result = replace(
        _tex((source, target_statement), (proof,)),
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = (
        f"# Theorem 1\n{source_body}\n# Proof\n{proof_body}\n"
        f"# Theorem 2\n{llm_target_body}"
    )
    source_start = markdown.index(source_body)
    target_start = markdown.index(llm_target_body)

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1", proof=proof_body),
            _llm(llm_target_body, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (source_start, source_start + len(source_body)),
            1: (target_start, target_start + len(llm_target_body)),
        },
    )

    assert result.reference_recovery_decisions[0].action == "aliased"
    assert result.tex_to_final_index == ((0, 0), (1, 1))
    proof_decision = next(
        row for row in result.proof_decisions if row.proof_id == proof.proof_id
    )
    assert proof_decision.accepted


def test_exact_proof_reference_support_ignores_fragment_location() -> None:
    source_body = "Every finite metric space is compact."
    proof_fragment = "choose finitely many balls which cover the space"
    proof_body = (
        "Omitted opening argument. "
        f"{proof_fragment}. "
        "Omitted conclusion establishing compactness directly."
    )
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} with an explanatory consequence and several unrelated "
        "observations about spaces and maps"
    )
    source = _statement(0, source_body, display_number="1")
    target_statement = _statement(1, tex_target_body, display_number="2")
    proof = _proof(0, proof_body, owner_id=source.tex_id)
    target = TexReferenceTarget(
        target_id="fragment-proof-target",
        target_kind="statement",
        latex_label=target_statement.latex_label,
        display_number=target_statement.display_number,
        statement_id=target_statement.tex_id,
    )
    mention = TexReferenceMention(
        mention_id="fragment-proof-mention",
        owner_kind="proof",
        owner_id=proof.proof_id,
        raw_tex=r"\ref{thm:1}",
        command="ref",
        labels=("thm:1",),
        span=_span(40),
        resolution_status="linked",
        target_ids=(target.target_id,),
    )
    tex_result = replace(
        _tex((source, target_statement), (proof,)),
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = (
        f"# Theorem 1\n{source_body}\n# Proof\n{proof_fragment}\n"
        f"# Theorem 2\n{llm_target_body}"
    )
    inputs = [
        _llm(source_body, 0, author_label="1", proof=proof_body),
        _llm(llm_target_body, 1, author_label="2"),
    ]
    carried = _pre_reconciliation_locations(
        inputs,
        statement_source_scopes={0: _part(markdown), 1: _part(markdown)},
        document_markdown=markdown,
        search_context=PreparedStatementSearchContext(),
    )

    result = _reconcile_admitted_statements(
        inputs,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_locations={
            index: location.canonical_location for index, location in carried.items()
        },
        llm_location_results=carried,
    )

    assert carried[0].proof_location is not None
    assert carried[0].proof_location.location_method == "weak_interval"
    [reference_decision] = result.reference_recovery_decisions
    assert reference_decision.action == "aliased"
    assert reference_decision.supporting_mention_ids == (mention.mention_id,)
    proof_decision = next(
        row for row in result.proof_decisions if row.proof_id == proof.proof_id
    )
    assert proof_decision.semantic_owner_resolved
    assert proof_decision.markdown_start_offset is None
    assert proof_decision.markdown_end_offset is None


def test_reference_alias_does_not_require_reconciliation_geometry() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} with an explanatory consequence and several unrelated "
        "observations about spaces maps sequences bounds and applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}"
    source_start = markdown.index(source_body)

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_target_body, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={0: (source_start, source_start + len(source_body))},
    )

    assert [row["statement"] for row in result.statements] == [
        source_body,
        llm_target_body,
    ]
    assert result.statement_text_origins == ("llm", "llm")
    assert result.tex_to_final_index == ((0, 0), (1, 1))
    [decision] = result.reference_recovery_decisions
    assert decision.action == "aliased"
    assert decision.llm_index == 1
    assert decision.final_index == 1
    assert "downstream region enrichment will locate geometry" in decision.reason
    assert 1 not in result.statement_locations


def test_unlocated_reference_alias_clears_rejected_ocr_heading_identity() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} and this explanatory paragraph records the useful "
        "consequence for later applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Lemma 99\n{tex_target_body}"
    source_start = markdown.index(source_body)

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_target_body, 1, author_label=None),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={0: (source_start, source_start + len(source_body))},
    )

    [decision] = result.reference_recovery_decisions
    assert decision.action == "aliased"
    assert decision.llm_index == 1
    assert 1 not in result.statement_locations
    target_identity = result.statement_identity_decisions[1]
    assert target_identity.ocr_heading_type is None
    assert target_identity.ocr_heading_label is None
    eligibility = result.link_decisions[1].correction_eligibility
    assert eligibility is target_identity.correction_eligibility
    assert eligibility is not None
    assert eligibility.ocr_type_contradiction is False
    assert eligibility.ocr_label_contradiction is False


def test_located_reference_alias_rejects_heading_outside_prepared_scope() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} and this explanatory paragraph records the useful "
        "consequence for later applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Lemma 99\n{llm_target_body}"
    target_start = markdown.index(llm_target_body)

    result = _reconcile_part(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_target_body, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        part_start=target_start,
    )

    [recovery] = result.reference_recovery_decisions
    link = result.link_decisions[1]
    identity = result.statement_identity_decisions[1]
    assert recovery.action == "aliased"
    assert 1 in dict(result.statement_locations)
    assert link.correction_eligibility is not None
    assert link.correction_eligibility.ocr_heading_type is None
    assert link.correction_eligibility.ocr_heading_label is None
    assert identity.ocr_heading_type is None
    assert identity.ocr_heading_label is None


def test_disabled_admission_cannot_supply_reference_support() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} with an explanatory consequence and several unrelated "
        "observations about spaces maps sequences bounds and applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{llm_target_body}"
    target_start = markdown.index(llm_target_body)

    result = reconcile_statements(
        [_llm(llm_target_body, 0, author_label="2")],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={0: (target_start, target_start + len(llm_target_body))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    assert result.tex_to_final_index == ()
    assert result.reference_recovery_decisions == ()


def test_template_target_cannot_use_reference_backed_alias() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    llm_target_body = (
        f"{tex_target_body} with an explanatory consequence and several unrelated "
        "observations about spaces maps sequences bounds and applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(
        1,
        tex_target_body,
        display_number="2",
        source_file="template/paper.tex",
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{llm_target_body}"
    source_start = markdown.index(source_body)
    target_start = markdown.index(llm_target_body)

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_target_body, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (source_start, source_start + len(source_body)),
            1: (target_start, target_start + len(llm_target_body)),
        },
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.reference_recovery_decisions == ()


def test_reference_pass_admits_exact_numbered_nonoverlapping_target() -> None:
    source_body = "Every finite metric space is compact."
    target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    target_fragment = "alpha beta gamma delta epsilon zeta"
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_fragment}"
    source_start = markdown.index(source_body)
    tex_result = replace(
        _tex_with_statement_reference(source, target),
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection("rendered", source_body),
            target.tex_id: TexStatementDisplayProjection("rendered", target_body),
        },
    )

    without_reference = reconcile_statements(
        [_llm(source_body, 0, author_label="1")],
        markdown_text=markdown,
        tex_result=replace(
            tex_result,
            reference_mentions=(),
            reference_targets=(),
        ),
        llm_spans={0: (source_start, source_start + len(source_body))},
    )

    result = reconcile_statements(
        [_llm(source_body, 0, author_label="1")],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: (source_start, source_start + len(source_body))},
    )

    assert [row["statement"] for row in without_reference.statements] == [source_body]
    assert [row["statement"] for row in result.statements] == [
        source_body,
        target_body,
    ]
    assert result.statement_text_origins == ("llm", "tex")
    [decision] = result.reference_recovery_decisions
    assert decision.action == "admitted"
    assert decision.final_index == 1
    target_location = dict(result.statement_locations)[1]
    assert target_location.span == TextSpan(
        markdown.index(target_fragment), len(markdown)
    )
    assert "reference_backed_recovery" in target_location.location.anomalies
    projection = project_reconciled_tex_statement_reference_edges(
        result.statements,
        tex_result=tex_result,
        reconciliation=result,
    )
    assert projection.decisions[0].decision == "projected"
    assert projection.statements[0]["references"][0]["resolved_index"] == 1
    assert projection.statements[1]["used_by"][0]["statement_index"] == 0


def test_reference_backed_pass_abstains_on_possible_mislabeled_llm_duplicate() -> None:
    source_body = "Every finite metric space is compact."
    tex_target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    llm_target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho and a substantially longer explanatory tail "
        "that introduces many unrelated observations about spaces maps sequences "
        "bounds neighborhoods compactness completeness and applications"
    )
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, tex_target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Lemma 2\n{llm_target_body}"
    source_start = markdown.index(source_body)
    target_start = markdown.index(llm_target_body)

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_target_body, 1, statement_type="Lemma", author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (source_start, source_start + len(source_body)),
            1: (target_start, target_start + len(llm_target_body)),
        },
    )

    assert len(result.statements) == 2
    assert result.tex_to_final_index == ((0, 0),)
    [decision] = result.reference_recovery_decisions
    assert decision.action == "abstained"
    assert "possible existing LLM duplicate" in decision.reason


def test_linked_ocr_type_contradiction_vetoes_source_type_correction() -> None:
    source_body = "Every finite metric space is compact."
    target_body = "Every closed subset of a compact space is compact."
    source = _statement(0, source_body, display_number="1")
    target = _statement(
        1,
        target_body,
        statement_type="corollary",
        display_number="2",
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_body}"
    source_start = markdown.index(source_body)
    target_start = markdown.index(target_body)

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(target_body, 1, statement_type="Theorem", author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (source_start, source_start + len(source_body)),
            1: (target_start, target_start + len(target_body)),
        },
    )

    assert result.statements[1]["type"] == "Theorem"
    identity = result.statement_identity_decisions[1]
    assert identity.reason == "ocr_contradiction"
    assert identity.correction_eligibility is not None
    assert identity.correction_eligibility.ocr_type_contradiction is True
    assert result.reference_recovery_decisions == ()
    assert result.statement_identity_decisions[1].action == "unchanged"
    projection = project_reconciled_tex_statement_reference_edges(
        result.statements,
        tex_result=_tex_with_statement_reference(source, target),
        reconciliation=result,
    )
    assert projection.decisions[0].decision == "target_identity_conflict"


def test_template_source_cannot_support_reference_backed_alias() -> None:
    source_body = "Every finite metric space is compact."
    target_tex_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    target_llm_body = f"{target_tex_body} with a long explanatory consequence"
    source = _statement(
        0,
        source_body,
        display_number="1",
        source_file="examples/template.tex",
    )
    target = _statement(1, target_tex_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_llm_body}"

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(target_llm_body, 1, author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            ),
            1: (
                markdown.index(target_llm_body),
                markdown.index(target_llm_body) + len(target_llm_body),
            ),
        },
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.reference_recovery_decisions == ()


def test_disabled_automatic_admission_records_reference_abstention() -> None:
    source_body = "Every finite metric space is compact."
    target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    target_fragment = "alpha beta gamma delta epsilon zeta"
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_fragment}"
    tex_result = replace(
        _tex_with_statement_reference(source, target),
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection("rendered", source_body),
            target.tex_id: TexStatementDisplayProjection("rendered", target_body),
        },
    )

    result = reconcile_statements(
        [_llm(source_body, 0, author_label="1")],
        markdown_text=markdown,
        tex_result=tex_result,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    [decision] = result.reference_recovery_decisions
    assert decision.action == "abstained"
    assert decision.reason == "automatic statement admission is disabled"
    assert result.tex_to_final_index == ((0, 0),)


@pytest.mark.parametrize(
    ("target_body", "llm_body", "author_label", "expected_type"),
    [
        (
            "Every closed subset of a compact space is compact.",
            "Every closed subset of a compact space is compact.",
            "99",
            "Theorem",
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "alpha beta gamma delta epsilon zeta eta theta",
            "2",
            "Theorem",
        ),
    ],
    ids=["ocr-type-contradiction", "not-near-identical"],
)
def test_reference_type_correction_requires_exact_number_and_near_identity(
    target_body: str,
    llm_body: str,
    author_label: str,
    expected_type: str,
) -> None:
    source_body = "Every finite metric space is compact."
    source = _statement(0, source_body, display_number="1")
    target = _statement(
        1,
        target_body,
        statement_type="corollary",
        display_number="2",
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{llm_body}"

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_body, 1, statement_type="Theorem", author_label=author_label),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            ),
            1: (markdown.index(llm_body), markdown.index(llm_body) + len(llm_body)),
        },
    )

    assert result.statements[1]["type"] == expected_type
    assert result.reference_recovery_decisions == ()
    if author_label == "99":
        assert result.statements[1]["author_label"] == "2"


def test_reference_type_correction_rejects_operator_conflict() -> None:
    source_body = "Every finite metric space is compact."
    target_body = r"Assume alpha beta and $x \in A$ then gamma delta epsilon follows."
    llm_body = r"Assume alpha beta and $x \notin A$ then gamma delta epsilon follows."
    source = _statement(0, source_body, display_number="1")
    target = _statement(
        1,
        target_body,
        statement_type="corollary",
        display_number="2",
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{llm_body}"

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(llm_body, 1, statement_type="Theorem", author_label="2"),
        ],
        markdown_text=markdown,
        tex_result=_tex_with_statement_reference(source, target),
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            ),
            1: (markdown.index(llm_body), markdown.index(llm_body) + len(llm_body)),
        },
    )

    assert result.statements[1]["type"] == "Theorem"
    assert result.reference_recovery_decisions == ()


def test_reference_support_is_sorted_and_deduplicated() -> None:
    first_body = "Every finite metric space is compact."
    second_body = "Every compact metric space is complete."
    target_tex_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    target_llm_body = f"{target_tex_body} with a long explanatory consequence"
    first = _statement(0, first_body, display_number="1")
    second = _statement(1, second_body, display_number="2")
    target_statement = _statement(2, target_tex_body, display_number="3")
    target = TexReferenceTarget(
        target_id="shared-target",
        target_kind="statement",
        latex_label=target_statement.latex_label,
        display_number=target_statement.display_number,
        statement_id=target_statement.tex_id,
    )
    mentions = tuple(
        TexReferenceMention(
            mention_id=mention_id,
            owner_kind="statement",
            owner_id=owner.tex_id,
            raw_tex=r"\ref{thm:2}",
            command="ref",
            labels=("thm:2",),
            span=_span(offset),
            resolution_status="linked",
            target_ids=(target.target_id,),
        )
        for mention_id, owner, offset in (
            ("z-mention", second, 60),
            ("a-mention", first, 40),
        )
    )
    tex_result = replace(
        _tex((first, second, target_statement)),
        reference_mentions=mentions,
        reference_targets=(target,),
    )
    markdown = (
        f"# Theorem 1\n{first_body}\n# Theorem 2\n{second_body}\n"
        f"# Theorem 3\n{target_llm_body}"
    )
    inputs = [
        _llm(first_body, 0, author_label="1"),
        _llm(second_body, 1, author_label="2"),
        _llm(target_llm_body, 2, author_label="3"),
    ]
    spans = {
        index: (markdown.index(body), markdown.index(body) + len(body))
        for index, body in enumerate((first_body, second_body, target_llm_body))
    }

    forward = reconcile_statements(
        inputs,
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans=spans,
    )
    permuted_mentions = reconcile_statements(
        inputs,
        markdown_text=markdown,
        tex_result=replace(tex_result, reference_mentions=tuple(reversed(mentions))),
        llm_spans=spans,
    )

    [decision] = forward.reference_recovery_decisions
    assert decision.action == "aliased"
    assert decision.supporting_mention_ids == ("a-mention", "z-mention")
    assert decision.source_tex_indices == (0, 1)
    assert permuted_mentions.reference_recovery_decisions == (
        forward.reference_recovery_decisions
    )


def test_overlapping_reference_candidates_all_abstain_in_target_order() -> None:
    source_body = "Every finite metric space is compact."
    target_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    source = _statement(0, source_body, display_number="1")
    targets = (
        _statement(1, target_body, display_number="2"),
        _statement(2, target_body, display_number="2"),
    )
    reference_targets = tuple(
        TexReferenceTarget(
            target_id=f"target-{index}",
            target_kind="statement",
            latex_label=statement.latex_label,
            display_number=statement.display_number,
            statement_id=statement.tex_id,
        )
        for index, statement in enumerate(targets)
    )
    mentions = tuple(
        TexReferenceMention(
            mention_id=mention_id,
            owner_kind="statement",
            owner_id=source.tex_id,
            raw_tex=r"\ref{target}",
            command="ref",
            labels=("target",),
            span=_span(40 + index),
            resolution_status="linked",
            target_ids=(reference_targets[index].target_id,),
        )
        for index, mention_id in enumerate(("z-mention", "a-mention"))
    )
    tex_result = replace(
        _tex((source, *targets)),
        reference_mentions=mentions,
        reference_targets=reference_targets,
        statement_display_projections={
            row.tex_id: TexStatementDisplayProjection("rendered", row.raw_tex)
            for row in (source, *targets)
        },
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_body}"

    result = _reconcile_part(
        [_llm(source_body, 0, author_label="1")],
        markdown_text=markdown,
        tex_result=tex_result,
    )

    assert [row.target_tex_index for row in result.reference_recovery_decisions] == [
        1,
        2,
    ]
    assert all(
        row.action == "abstained"
        and row.reason
        == "reference-backed candidates overlap each other; all claimants abstained"
        for row in result.reference_recovery_decisions
    )


def test_reference_admission_rejects_existing_statement_overlap() -> None:
    source_body = "Every finite metric space is compact."
    target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    target_fragment = "alpha beta gamma delta epsilon zeta"
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, target_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_fragment}"
    tex_result = replace(
        _tex_with_statement_reference(source, target),
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection("rendered", source_body),
            target.tex_id: TexStatementDisplayProjection("rendered", target_body),
        },
    )

    result = reconcile_statements(
        [
            _llm(source_body, 0, author_label="1"),
            _llm(target_fragment, 1, author_label="99"),
        ],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            ),
            1: (
                markdown.index(target_fragment),
                markdown.index(target_fragment) + len(target_fragment),
            ),
        },
    )

    [decision] = result.reference_recovery_decisions
    assert decision.action == "abstained"
    assert decision.reason == (
        "candidate overlaps an existing statement or proof; duplicate admission forbidden"
    )


def test_reference_admission_rejects_accepted_proof_overlap() -> None:
    source_body = "Every finite metric space is compact."
    target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    target_fragment = "alpha beta gamma delta epsilon zeta"
    source = _statement(0, source_body, display_number="1")
    target = _statement(1, target_body, display_number="2")
    proof = _proof(0, target_fragment, owner_id=source.tex_id)
    tex_result = replace(
        _tex_with_statement_reference(source, target),
        proof_candidates=(proof,),
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection("rendered", source_body),
            target.tex_id: TexStatementDisplayProjection("rendered", target_body),
        },
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_fragment}"

    result = _reconcile_part(
        [_llm(source_body, 0, author_label="1")],
        markdown_text=markdown,
        tex_result=tex_result,
    )

    [decision] = result.reference_recovery_decisions
    assert decision.action == "abstained"
    assert decision.reason == (
        "candidate overlaps an existing statement or proof; duplicate admission forbidden"
    )
