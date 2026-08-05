from copy import deepcopy
from dataclasses import replace

import pytest

from doc_processing.reconciliation import reconcile_statements
from doc_processing.references import tex_overlay
from doc_processing.references.prepared_tex_references import prepare_tex_reference_view
from doc_processing.references.resolver import resolve_reference_graph
from doc_processing.references.tex_overlay import (
    build_tex_edges,
    project_reconciled_tex_equation_evidence,
)
from tests.doc_processing.references.test_tex_overlay import (
    _final_statement,
    _mention,
    _project,
    _reconciliation,
    _target,
    _tex_result,
    _tex_statement,
)
from tests.doc_processing.reconciliation.scenarios import llm_statement


def test_exact_construction_target_projects_source_identity_and_inverse_edge() -> None:
    target = _target(0)
    statements = (
        replace(
            _tex_statement(0),
            canonical_type="construction",
            environment_name="construction",
            source_environment="construction",
            source_title="Construction",
            display_type="Construction",
            type_mapping="exact",
        ),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target),
        targets=(target,),
        statements=statements,
    )
    final = (
        _final_statement(0, statement_type="Construction"),
        _final_statement(1),
        _final_statement(2),
    )

    result = _project(
        tex_result,
        statements=list(final),
        reconciliation=_reconciliation(tex_result, final_statements=final),
    )

    decision = result.decisions[0]
    assert decision.decision == "projected"
    assert decision.target_canonical_type == "construction"
    assert decision.target_display_type == "Construction"
    reference = result.statements[1]["references"][0]
    assert reference["resolved_type"] == "construction"
    assert reference["tex_canonical_type"] == "construction"
    assert reference["tex_display_type"] == "Construction"
    assert result.statements[0]["used_by"][0]["statement_index"] == 1
    assert (
        result.statements[0]["used_by"][0]["references"][0]["tex_edge_identity"]
        == reference["tex_edge_identity"]
    )


def test_inverse_tex_edge_identity_is_shared_and_bounded() -> None:
    target = _target(0)
    mention_id = "mention-" + "x" * 256
    result = _project(
        _tex_result(
            _mention(source=1, target=target, mention_id=mention_id),
            targets=(target,),
        )
    )

    forward = result.statements[1]["references"][0]
    inverse = result.statements[0]["used_by"][0]["references"][0]
    assert forward["tex_mention_id"] == mention_id
    assert forward["tex_edge_identity"] == inverse["tex_edge_identity"]
    assert len(forward["tex_edge_identity"]) <= 128


def test_unrepresented_neutral_custom_target_is_bounded_and_nonfatal() -> None:
    target = _target(0)
    statements = (
        replace(
            _tex_statement(0),
            canonical_type="other",
            environment_name="widget",
            source_environment="widget",
            source_title="Widget",
            display_type="Widget",
            type_mapping="neutral",
        ),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target), targets=(target,), statements=statements
    )

    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, mapping={1: 1}),
    )

    decision = result.decisions[0]
    assert decision.decision == "custom_target_unrepresented"
    assert decision.target_source_environment == "widget"
    assert decision.target_display_type == "Widget"
    assert decision.target_canonical_type == "other"
    assert decision.target_type_mapping == "neutral"
    assert decision.target_final_index is None
    assert result.statements[1]["references"] == []
    assert result.totals.unrepresented_custom_targets == 1
    assert result.totals.custom_references_skipped == 1


def test_neutral_custom_target_cannot_bypass_final_identity_mismatch() -> None:
    target = _target(0)
    target_body = "The custom algorithm chooses the canonical cells in order."
    source_body = "The proposition applies the custom algorithm to the filtration."
    statements = (
        replace(
            _tex_statement(0),
            canonical_type="other",
            environment_name="widget",
            raw_tex=target_body,
            source_environment="widget",
            source_title="Widget",
            display_type="Widget",
            type_mapping="neutral",
        ),
        replace(_tex_statement(1), raw_tex=source_body),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target), targets=(target,), statements=statements
    )
    markdown = f"# Algorithm 1\n{target_body}\n\n# Proposition 2\n{source_body}"
    target_start = markdown.index(target_body)
    source_start = markdown.index(source_body)
    reconciliation = reconcile_statements(
        [
            llm_statement(target_body, 0, statement_type="Algorithm", author_label="1"),
            llm_statement(
                source_body, 1, statement_type="Proposition", author_label="2"
            ),
        ],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (target_start, target_start + len(target_body)),
            1: (source_start, source_start + len(source_body)),
        },
    )

    assert reconciliation.statement_identity_decisions[0].canonical_type == "algorithm"
    result = _project(
        tex_result,
        statements=[dict(statement) for statement in reconciliation.statements],
        reconciliation=reconciliation,
    )

    assert result.decisions[0].decision == "custom_target_unrepresented"
    assert result.statements[1]["references"] == []


def test_custom_target_totals_dedupe_targets_and_keep_mentions_independent() -> None:
    totals = tex_overlay.TexReferenceProjectionTotals.from_decisions(
        (
            tex_overlay.TexEdgeDecision(
                mention_id="represented",
                owner_kind="statement",
                decision="projected",
                target_tex_index=3,
                target_final_index=7,
                target_type_mapping="neutral",
            ),
            tex_overlay.TexEdgeDecision(
                mention_id="same-target-unrepresented-mention",
                owner_kind="statement",
                decision="custom_target_unrepresented",
                target_tex_index=3,
                target_type_mapping="neutral",
            ),
            tex_overlay.TexEdgeDecision(
                mention_id="unrepresented-first",
                owner_kind="statement",
                decision="custom_target_unrepresented",
                target_tex_index=4,
                target_type_mapping="neutral",
            ),
            tex_overlay.TexEdgeDecision(
                mention_id="unrepresented-second",
                owner_kind="statement",
                decision="custom_target_unrepresented",
                target_tex_index=4,
                target_type_mapping="neutral",
            ),
        )
    )

    assert totals.custom_references_retained == 1
    assert totals.custom_references_skipped == 3
    assert totals.represented_custom_targets == 1
    assert totals.unrepresented_custom_targets == 1


def test_represented_neutral_custom_target_projects_other_without_llm_fallback() -> (
    None
):
    target = _target(0)
    statements = (
        replace(
            _tex_statement(0),
            canonical_type="other",
            environment_name="widget",
            source_environment="widget",
            source_title="Widget",
            display_type="Widget",
            type_mapping="neutral",
        ),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target), targets=(target,), statements=statements
    )
    final = (
        _final_statement(0, statement_type="Other"),
        _final_statement(1),
        _final_statement(2),
    )

    result = _project(
        tex_result,
        statements=list(final),
        reconciliation=_reconciliation(tex_result, final_statements=final),
    )

    decision = result.decisions[0]
    assert decision.decision == "projected"
    assert decision.target_canonical_type == "other"
    assert decision.target_display_type == "Widget"
    assert decision.target_type_mapping == "neutral"
    reference = result.statements[1]["references"][0]
    assert reference["resolved_type"] == "other"
    assert reference["tex_display_type"] == "Widget"
    assert result.totals.custom_references_retained == 1
    assert result.totals.neutral_type_projections == 1


def test_neutral_custom_target_preserves_source_label_conflict_behavior() -> None:
    target = replace(_target(0), latex_label="widget:other")
    statements = (
        replace(
            _tex_statement(0),
            canonical_type="other",
            environment_name="widget",
            latex_label="widget:one",
            source_environment="widget",
            source_title="Widget",
            display_type="Widget",
            type_mapping="neutral",
        ),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target), targets=(target,), statements=statements
    )
    final = (
        _final_statement(0, statement_type="Other"),
        _final_statement(1),
        _final_statement(2),
    )

    result = _project(
        tex_result,
        statements=list(final),
        reconciliation=_reconciliation(tex_result, final_statements=final),
    )

    decision = result.decisions[0]
    assert decision.decision == "target_identity_conflict"
    assert decision.identity_conflict_fields == ("source_label",)
    assert decision.target_display_type == "Widget"
    assert result.statements[1]["references"] == []


def test_prepared_tex_reference_view_is_shared_across_equation_and_edge_passes() -> (
    None
):
    theorem_target = _target(0)
    equation_target_4 = replace(
        _target(0, "equation"),
        target_id="equation-4",
        latex_label="eq:four",
        display_number="4",
        statement_id="tex-0",
    )
    equation_target_5 = replace(
        equation_target_4,
        target_id="equation-5",
        latex_label="eq:five",
        display_number="5",
    )
    mentions = (
        replace(
            _mention(source=1, target=equation_target_5),
            command="eqref",
            equation_labels=("5",),
        ),
        _mention(source=1, target=theorem_target),
        replace(
            _mention(source=1, target=equation_target_4),
            command="eqref",
            equation_labels=("4",),
        ),
    )
    tex_result = _tex_result(
        *mentions,
        targets=(theorem_target, equation_target_4, equation_target_5),
    )
    reconciliation = _reconciliation(tex_result)
    statements = [
        _final_statement(0, references=[]),
        _final_statement(
            1,
            references=[
                {"raw": "(4)", "kind": "absolute", "citation": None},
                {
                    "raw": "Equation (5)",
                    "kind": "absolute",
                    "citation": None,
                    "equation_reference": True,
                },
            ],
        ),
        _final_statement(2, references=[]),
    ]
    view = prepare_tex_reference_view(
        tex_result=tex_result,
        reconciliation=reconciliation,
    )

    equation_decisions = project_reconciled_tex_equation_evidence(
        statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
        prepared_view=view,
    )
    prepared_equation_source = view._equation_sources[1]
    repeated_equation_decisions = project_reconciled_tex_equation_evidence(
        statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
        prepared_view=view,
    )
    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=reconciliation,
        prepared_view=view,
    )

    assert len(equation_decisions) == 2
    assert repeated_equation_decisions == equation_decisions
    assert len(built) == 3
    assert view._equation_sources[1] is prepared_equation_source
    assert view._equation_statements is statements

    with pytest.raises(ValueError, match="different transaction"):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=replace(reconciliation),
            prepared_view=view,
        )
    with pytest.raises(ValueError, match="different payload"):
        project_reconciled_tex_equation_evidence(
            deepcopy(statements),
            tex_result=tex_result,
            reconciliation=reconciliation,
            prepared_view=view,
        )


def test_statement_owned_equation_target_is_retained_and_wins_semantically() -> None:
    target = replace(
        _target(0, "equation"),
        latex_label="eq:inside",
        display_number="4",
        statement_id="tex-0",
    )
    mention = replace(
        _mention(source=1, target=target),
        command="eqref",
        equation_labels=("4",),
    )
    tex_result = _tex_result(mention, targets=(target,))
    statements = [
        _final_statement(0, references=[]),
        _final_statement(
            1,
            references=[
                {
                    "raw": "(4)",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                }
            ],
        ),
        _final_statement(2, references=[]),
    ]

    decisions = project_reconciled_tex_equation_evidence(
        statements,  # type: ignore[arg-type]
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )
    resolved = resolve_reference_graph(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=5,
        bbox_global_fallback=True,
        bbox_anchor_topk=2,
    ).graph.publish()

    reference = resolved[1]["references"][0]
    assert len(resolved[1]["references"]) == 1
    assert decisions[0].decision == "equation_target_retained"
    assert reference["resolved_index"] == 0
    assert (
        reference["equation_link"]["semantic_resolution"]["method"]
        == "tex_aux_equation_owner"
    )


def test_ownerless_tex_equation_target_survives_without_theorem_edge() -> None:
    target = replace(
        _target(0, "equation"),
        latex_label="eq:standalone",
        display_number="4",
        statement_id=None,
    )
    mention = replace(
        _mention(source=1, target=target),
        command="eqref",
        equation_labels=("4",),
    )
    tex_result = _tex_result(mention, targets=(target,))
    statements = [_final_statement(index) for index in range(3)]

    project_reconciled_tex_equation_evidence(
        statements,  # type: ignore[arg-type]
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )
    resolved = resolve_reference_graph(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=5,
        bbox_global_fallback=True,
        bbox_anchor_topk=2,
    ).graph.publish()

    reference = resolved[1]["references"][0]
    assert reference["equation_link"]["status"] == "linked_equation"
    assert reference["resolved_index"] is None
    assert resolved[0]["used_by"] == []
