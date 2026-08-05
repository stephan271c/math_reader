from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.matching.content import PreparedStatementContent
from doc_processing.references import tex_overlay
from doc_processing.references import resolved_graph
from doc_processing.reconciliation.contracts import (
    ProofDecision,
    ProofDecisionKind,
    ReconciliationResult,
)
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairDecision,
)
from doc_processing.reconciliation.statement_linker import (
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)
from doc_processing.references.identity import AbsoluteReferenceIdentity
from doc_processing.references.prepared_tex_references import prepare_tex_reference_view
from doc_processing.references.resolver import resolve_reference_graph
from doc_processing.references.tex_overlay import (
    TexReferenceEdge,
    build_tex_edges,
    classify_tex_reference_projection_outcome,
    merge_reference_edges,
    project_reconciled_tex_equation_evidence,
    project_reconciled_tex_statement_reference_graph,
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.references.resolution_state import ReferenceResolutionState
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipResolution,
    ReferenceResolutionStatus,
    ReferenceTargetKind,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


def _span(start: int) -> TexSourceSpan:
    return TexSourceSpan("main.tex", start, start + 10, start + 1, start + 1)


def _tex_statement(index: int, statement_type: str | None = None) -> TexStatement:
    canonical_type = statement_type or ("theorem" if index == 0 else "proposition")
    return TexStatement(
        tex_id=f"tex-{index}",
        canonical_type=canonical_type,
        environment_name=canonical_type,
        latex_label=f"statement:{index}",
        display_number=str(index + 1),
        raw_tex=f"Statement {index}",
        span=_span(index * 20),
        source_order=index,
    )


def _target(index: int, kind: ReferenceTargetKind = "statement") -> TexReferenceTarget:
    return TexReferenceTarget(
        target_id=f"target-{index}-{kind}",
        target_kind=kind,
        latex_label=f"statement:{index}" if kind == "statement" else f"{kind}:{index}",
        display_number=str(index + 1),
        statement_id=f"tex-{index}" if kind == "statement" else None,
    )


def _mention(
    *,
    source: int,
    target: TexReferenceTarget,
    status: ReferenceResolutionStatus = "linked",
    owner_kind: str = "statement",
    owner_id: str | None = None,
    mention_id: str | None = None,
) -> TexReferenceMention:
    return TexReferenceMention(
        mention_id=mention_id or f"mention-{source}-{target.target_id}-{owner_kind}",
        owner_kind=owner_kind,  # type: ignore[arg-type]
        owner_id=owner_id or f"tex-{source}",
        raw_tex=rf"\ref{{{target.latex_label}}}",
        command="ref",
        labels=(target.latex_label or "",),
        span=_span(100 + source),
        resolution_status=status,
        target_ids=(target.target_id,) if status == "linked" else (),
    )


def _proof(proof_id: str = "proof-1") -> TexProofCandidate:
    return TexProofCandidate(
        proof_id=proof_id,
        raw_tex="Proof body",
        span=_span(80),
        source_order=3,
        title=None,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
    )


def _tex_result(
    *mentions: TexReferenceMention,
    targets: tuple[TexReferenceTarget, ...],
    proofs: tuple[TexProofCandidate, ...] = (),
    statements: tuple[TexStatement, ...] | None = None,
) -> TexExtractionResult:
    canonical_statements = statements or (
        _tex_statement(0),
        _tex_statement(1),
        _tex_statement(2),
    )
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="main.tex",
        reachable_files=("main.tex",),
        alternative_roots=(),
        source_tree_hash="source-hash",
        statements=canonical_statements,
        proof_candidates=proofs,
        reference_mentions=mentions,
        reference_targets=targets,
        aux=AuxCompilationResult(),
    )


def _final_statement(
    index: int,
    *,
    references: list[dict[str, object]] | None = None,
    statement_type: str | None = None,
    author_label: str | None = None,
) -> dict[str, object]:
    return {
        "type": statement_type or ("Theorem" if index == 0 else "Proposition"),
        "author_label": author_label or str(index + 1),
        "system_number": str(index + 1),
        "inferred": False,
        "statement": f"Statement {index}",
        "proof": None,
        "equations": [],
        "references": references or [],
        "index": index,
    }


def _reconciliation(
    tex_result: TexExtractionResult,
    *,
    mapping: dict[int, int] | None = None,
    proof_decisions: tuple[ProofDecision, ...] = (),
    final_statements: tuple[dict[str, object], ...] | None = None,
) -> ReconciliationResult:
    selected_mapping = mapping if mapping is not None else {0: 0, 1: 1, 2: 2}
    final = final_statements or tuple(_final_statement(i) for i in range(3))
    links_by_tex_id = {
        decision.tex_id: decision
        for decision in link_statements(
            tuple(
                StatementLinkTexRow(
                    tex_id=statement.tex_id,
                    content=PreparedStatementContent.from_text(statement.raw_tex),
                )
                for statement in tex_result.statements
            ),
            tuple(
                StatementLinkLlmRow(
                    llm_stable_id=f"llm-final-{final_index}",
                    content=PreparedStatementContent.from_text(
                        tex_result.statements[tex_index].raw_tex
                    ),
                )
                for tex_index, final_index in sorted(selected_mapping.items())
            ),
        ).decisions
    }
    link_decisions = tuple(
        links_by_tex_id[statement.tex_id] for statement in tex_result.statements
    )
    body_repair_decisions = tuple(
        StatementBodyRepairDecision(
            tex_id=decision.tex_id,
            llm_stable_id=decision.llm_stable_id,
            action="keep",
            reason="reference projection fixture retains linked LLM body",
        )
        for decision in link_decisions
        if decision.outcome == "linked" and decision.llm_stable_id is not None
    )
    return ReconciliationResult(
        statements=final,  # type: ignore[arg-type]
        statement_text_origins=("llm",) * len(final),
        tex_to_final_index=tuple(sorted(selected_mapping.items())),
        link_decisions=link_decisions,
        body_repair_decisions=body_repair_decisions,
        proof_decisions=proof_decisions,
    )


def _project(
    tex_result: TexExtractionResult,
    *,
    statements: list[dict[str, object]] | None = None,
    reconciliation: ReconciliationResult | None = None,
):
    final = statements or [_final_statement(i) for i in range(3)]
    return project_reconciled_tex_statement_reference_edges(
        final,
        tex_result=tex_result,
        reconciliation=reconciliation or _reconciliation(tex_result),
    )


def _entry_edge(target_index: int) -> TexReferenceEdge:
    return TexReferenceEdge(
        mention_id=f"mention-{target_index}",
        owner_kind="statement",
        source_tex_index=1,
        target_tex_index=target_index,
        source_final_index=1,
        target_final_index=target_index,
        raw_tex=rf"\ref{{statement:{target_index}}}",
        target_type="theorem",
        target_label=f"statement:{target_index}",
        target_display_number=str(target_index + 1),
    )


def _entry_decision() -> tex_overlay.TexEdgeDecision:
    return tex_overlay.TexEdgeDecision(
        mention_id="mention-decision",
        owner_kind="statement",
        decision="projected",
        source_tex_index=1,
        target_tex_index=0,
        source_final_index=1,
        target_final_index=0,
        target_kind="statement",
        reason="projected",
    )


def test_tex_reference_edge_rejects_noncanonical_or_unknown_target_type() -> None:
    with pytest.raises(ValueError, match="must be canonical"):
        replace(_entry_edge(0), target_type="Theorem")

    with pytest.raises(ValueError, match="unknown target statement type"):
        replace(_entry_edge(0), target_type="widget")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mention_id", "", "mention_id must be a non-empty string"),
        ("mention_id", 7, "mention_id must be a non-empty string"),
        ("owner_kind", "chapter", "owner_kind is unknown"),
        ("owner_kind", None, "owner_kind is unknown"),
        ("owner_kind", [], "owner_kind is unknown"),
        ("source_tex_index", True, "must be an integer"),
        ("source_tex_index", -1, "outside its valid range"),
        ("target_tex_index", "0", "must be an integer"),
        ("source_final_index", None, "must be an integer"),
        ("target_final_index", -1, "outside its valid range"),
        ("raw_tex", "", "raw_tex must be a non-empty string"),
        ("raw_tex", [], "raw_tex must be a non-empty string"),
        ("target_type", [], "target type must be a string"),
    ],
)
def test_tex_reference_edge_runtime_contract_rejects_malformed_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_entry_edge(0), **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mention_id", "", "mention_id must be a non-empty string"),
        ("mention_id", {}, "mention_id must be a non-empty string"),
        ("owner_kind", "chapter", "owner_kind is unknown"),
        ("owner_kind", None, "owner_kind is unknown"),
        ("owner_kind", [], "owner_kind is unknown"),
        ("decision", "ignored", "decision kind is unknown"),
        ("decision", None, "decision kind is unknown"),
        ("decision", [], "decision kind is unknown"),
        ("source_tex_index", True, "must be an integer"),
        ("target_tex_index", -1, "outside its valid range"),
        ("source_final_index", "1", "must be an integer"),
        ("target_final_index", [], "must be an integer"),
        ("target_kind", "chapter", "target_kind is unknown"),
        ("target_kind", 7, "target_kind is unknown"),
        ("target_kind", [], "target_kind is unknown"),
        ("reason", "", "reason must be a non-empty string"),
        ("reason", [], "reason must be a non-empty string"),
        ("identity_conflict_fields", [], "must be a tuple"),
        ("identity_conflict_fields", ("unknown",), "fields are invalid"),
        ("identity_conflict_fields", ([],), "fields are invalid"),
        ("expected_identity", {}, "expected_identity has an invalid type"),
        ("observed_identity", [], "observed_identity has an invalid type"),
    ],
)
def test_tex_edge_decision_runtime_contract_rejects_malformed_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_entry_decision(), **{field: value})  # type: ignore[arg-type]


def test_tex_edge_decision_runtime_contract_rejects_invalid_conflict_shapes() -> None:
    identity = resolved_graph.StatementTargetIdentity(statement_type="theorem")
    with pytest.raises(ValueError, match="require typed conflict fields"):
        replace(
            _entry_decision(),
            decision="target_identity_conflict",
            expected_identity=identity,
            observed_identity=identity,
        )
    with pytest.raises(ValueError, match="expected and observed identity"):
        replace(
            _entry_decision(),
            decision="target_identity_conflict",
            identity_conflict_fields=("statement_type",),
        )
    with pytest.raises(ValueError, match="target_presence conflict"):
        replace(
            _entry_decision(),
            decision="target_absent",
            identity_conflict_fields=("statement_type",),
            expected_identity=identity,
            observed_identity=resolved_graph.StatementTargetIdentity(),
        )


def test_projection_outcome_classifier_covers_every_decision_category() -> None:
    accepted_kinds = (
        "corroborated",
        "corrected",
        "projected",
        "ambiguous_locator_appended",
    )
    neutral_kinds = (
        "self_target",
        "non_statement_target",
        "equation_target_retained",
        "source_absent",
        "orphaned",
        "ambiguous",
        "proof_not_accepted",
    )
    identity = resolved_graph.StatementTargetIdentity(statement_type="theorem")
    identity_conflict = replace(
        _entry_decision(),
        decision="target_identity_conflict",
        identity_conflict_fields=("statement_type",),
        expected_identity=identity,
        observed_identity=resolved_graph.StatementTargetIdentity(
            statement_type="remark"
        ),
    )
    target_absent = replace(
        _entry_decision(),
        decision="target_absent",
        identity_conflict_fields=("target_presence",),
        expected_identity=identity,
        observed_identity=resolved_graph.StatementTargetIdentity(),
    )

    assert classify_tex_reference_projection_outcome(None) == "no_tex"
    assert classify_tex_reference_projection_outcome(()) == "full_tex_projection"
    for kind in accepted_kinds:
        accepted = replace(_entry_decision(), decision=kind)
        assert (
            classify_tex_reference_projection_outcome((accepted,))
            == "full_tex_projection"
        )
    for kind in neutral_kinds:
        neutral = replace(_entry_decision(), decision=kind)
        assert (
            classify_tex_reference_projection_outcome((neutral,))
            == "full_tex_projection"
        )
    for conflict in (identity_conflict, target_absent):
        assert (
            classify_tex_reference_projection_outcome((conflict,))
            == "base_graph_fallback"
        )
        assert (
            classify_tex_reference_projection_outcome((_entry_decision(), conflict))
            == "degraded_tex_projection"
        )


def test_tex_reference_edge_requires_a_usable_target_locator() -> None:
    with pytest.raises(ValueError, match="requires a usable locator"):
        replace(
            _entry_edge(0),
            target_label="  ",
            target_display_number=None,
        )


@pytest.mark.parametrize("value", [[], {}, 7, True, (), object()])
@pytest.mark.parametrize("field", ["target_label", "target_display_number"])
def test_tex_reference_edge_rejects_non_string_locator_values(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=rf"{field} must be a string or null"):
        replace(_entry_edge(0), **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("target_label", "target_display_number"),
    [(None, None), (" ", "\t")],
)
def test_tex_reference_edge_rejects_missing_usable_locator_values(
    target_label: str | None,
    target_display_number: str | None,
) -> None:
    with pytest.raises(ValueError, match="requires a usable locator"):
        replace(
            _entry_edge(0),
            target_label=target_label,
            target_display_number=target_display_number,
        )


def test_builds_one_typed_edge_from_reconciliation_mapping() -> None:
    target = _target(0)
    tex_result = _tex_result(_mention(source=1, target=target), targets=(target,))

    built = build_tex_edges(
        tex_result=tex_result, reconciliation=_reconciliation(tex_result)
    )

    assert built == (
        TexReferenceEdge(
            mention_id=f"mention-1-{target.target_id}-statement",
            owner_kind="statement",
            source_tex_index=1,
            target_tex_index=0,
            source_final_index=1,
            target_final_index=0,
            raw_tex=r"\ref{statement:0}",
            target_type="theorem",
            target_label="statement:0",
            target_display_number="1",
            target_source_environment="theorem",
            target_display_type="theorem",
            target_type_mapping="legacy_unknown",
        ),
    )


def test_edge_builder_fills_omitted_locator_facts_from_linked_statement() -> None:
    target = replace(_target(0), latex_label=None, display_number=None)
    tex_result = _tex_result(_mention(source=1, target=target), targets=(target,))

    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    assert len(built) == 1
    edge = built[0]
    assert isinstance(edge, TexReferenceEdge)
    assert edge.target_label == "statement:0"
    assert edge.target_display_number == "1"


@pytest.mark.parametrize("omitted_label", [None, "", " \t"])
def test_edge_builder_treats_whitespace_only_target_label_as_omitted(
    omitted_label: str | None,
) -> None:
    target = replace(_target(0), latex_label=omitted_label)
    tex_result = _tex_result(_mention(source=1, target=target), targets=(target,))

    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    edge = built[0]
    assert isinstance(edge, TexReferenceEdge)
    assert edge.target_label == "statement:0"


@pytest.mark.parametrize(
    ("target_changes", "conflict_field"),
    [
        ({"latex_label": "statement:other"}, "source_label"),
        ({"display_number": "99"}, "display_number"),
    ],
)
def test_edge_builder_records_duplicate_locator_disagreement(
    target_changes: dict[str, str],
    conflict_field: str,
) -> None:
    target = replace(_target(0), **target_changes)  # type: ignore[arg-type]
    tex_result = _tex_result(_mention(source=1, target=target), targets=(target,))

    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    decision = built[0]
    assert isinstance(decision, tex_overlay.TexEdgeDecision)
    assert decision.decision == "target_identity_conflict"
    assert decision.identity_conflict_fields == (conflict_field,)
    assert decision.expected_identity is not None
    assert decision.observed_identity is not None


@pytest.mark.parametrize(
    ("target_label", "statement_label"),
    [
        ("Thm:A", "thm:a"),
        ("{thm:a}", "thm:a"),
        ("thm: a", "thm:a"),
        ("thm:a(a)(i)", "thm:a(b)(ii)"),
    ],
)
def test_edge_builder_records_authoritative_source_label_conflicts_exactly(
    target_label: str,
    statement_label: str,
) -> None:
    target = replace(_target(0), latex_label=target_label)
    statements = (
        replace(_tex_statement(0), latex_label=statement_label),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target),
        targets=(target,),
        statements=statements,
    )

    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    decision = built[0]
    assert isinstance(decision, tex_overlay.TexEdgeDecision)
    assert decision.decision == "target_identity_conflict"
    assert decision.identity_conflict_fields == ("source_label",)


@pytest.mark.parametrize(
    ("target_display", "statement_display"),
    [("1(a)", "1(b)"), ("1(a)(i)", "1(b)(ii)")],
)
def test_edge_builder_records_display_subitem_conflicts(
    target_display: str,
    statement_display: str,
) -> None:
    target = replace(_target(0), display_number=target_display)
    statements = (
        replace(_tex_statement(0), display_number=statement_display),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target),
        targets=(target,),
        statements=statements,
    )

    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    decision = built[0]
    assert isinstance(decision, tex_overlay.TexEdgeDecision)
    assert decision.decision == "target_identity_conflict"
    assert decision.identity_conflict_fields == ("display_number",)


def test_edge_builder_accepts_equal_authoritative_facts() -> None:
    target = replace(
        _target(0),
        latex_label="Thm:{A}(i)",
        display_number=" 1 (A) ",
    )
    statements = (
        replace(
            _tex_statement(0),
            latex_label="Thm:{A}(i)",
            display_number="1(a)",
        ),
        _tex_statement(1),
        _tex_statement(2),
    )
    tex_result = _tex_result(
        _mention(source=1, target=target),
        targets=(target,),
        statements=statements,
    )

    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    edge = built[0]
    assert isinstance(edge, TexReferenceEdge)
    assert edge.target_label == "Thm:{A}(i)"
    assert edge.target_display_number == " 1 (A) "


def test_authoritative_locator_conflict_leaves_caller_payload_unchanged() -> None:
    target = replace(_target(0), latex_label="Thm:A")
    tex_result = _tex_result(
        _mention(source=1, target=target),
        targets=(target,),
        statements=(
            replace(_tex_statement(0), latex_label="thm:a"),
            _tex_statement(1),
            _tex_statement(2),
        ),
    )
    statements = [
        _final_statement(0),
        _final_statement(
            1,
            references=[
                {
                    "raw": "Theorem 3",
                    "kind": "absolute",
                    "resolved_index": 2,
                    "candidate_resolutions": [
                        {"index": 2, "evidence": {"labels": ["3"]}}
                    ],
                }
            ],
        ),
        _final_statement(2),
    ]
    original_statements = deepcopy(statements)

    result = project_reconciled_tex_statement_reference_edges(
        statements,
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    assert statements == original_statements
    assert result.decisions[0].decision == "target_identity_conflict"
    assert result.totals.skipped_conflicts == 1


@pytest.mark.parametrize("malformed_locator", [[], {}, 7, True, (), object()])
@pytest.mark.parametrize(
    ("owner", "field", "message"),
    [
        ("target", "latex_label", "target label must be a string or null"),
        (
            "target",
            "display_number",
            "target display number must be a string or null",
        ),
        (
            "statement",
            "latex_label",
            "linked statement label must be a string or null",
        ),
        (
            "statement",
            "display_number",
            "linked statement display number must be a string or null",
        ),
    ],
)
def test_edge_builder_rejects_malformed_locator_facts_before_normalization(
    owner: str,
    field: str,
    message: str,
    malformed_locator: object,
) -> None:
    target = _target(0)
    statements = None
    if owner == "target":
        target = replace(  # type: ignore[arg-type]
            target, **{field: malformed_locator}
        )
    else:
        statements = (
            replace(  # type: ignore[arg-type]
                _tex_statement(0), **{field: malformed_locator}
            ),
            _tex_statement(1),
            _tex_statement(2),
        )
    tex_result = _tex_result(
        _mention(source=1, target=target),
        targets=(target,),
        statements=statements,
    )

    with pytest.raises(ValueError, match=message):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result),
        )


def test_projects_edge_writes_mention_identity_and_rebuilds_used_by() -> None:
    target = _target(0)
    result = _project(_tex_result(_mention(source=1, target=target), targets=(target,)))

    reference = result.statements[1]["references"][0]
    assert reference["tex_mention_id"] == f"mention-1-{target.target_id}-statement"
    assert reference["resolved_index"] == 0
    assert reference["resolved_type"] == "theorem"
    assert reference["resolution_method"] == "tex_source_graph"
    assert reference["analysis_status"] == "success"
    assert result.statements[0]["used_by"][0]["statement_index"] == 1
    assert result.decisions[0].decision == "projected"
    AppResolvedStatements.from_pipeline_payload({"statements": list(result.statements)})


def test_multiple_edges_from_one_source_parse_existing_references_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_target = _target(0)
    second_target = _target(2)
    state_calls: list[str] = []
    identity_calls: list[str] = []
    original_state = ReferenceResolutionState.from_payload
    original_identity = AbsoluteReferenceIdentity.from_reference_payload

    def spy_state_from_payload(
        cls: type[ReferenceResolutionState], reference: dict[str, object]
    ) -> ReferenceResolutionState:
        del cls
        state_calls.append(str(reference.get("raw")))
        return original_state(reference)

    def spy_identity_from_payload(
        cls: type[AbsoluteReferenceIdentity], reference: dict[str, object]
    ) -> AbsoluteReferenceIdentity:
        del cls
        identity_calls.append(str(reference.get("raw")))
        return original_identity(reference)

    monkeypatch.setattr(
        ReferenceResolutionState,
        "from_payload",
        classmethod(spy_state_from_payload),
    )
    monkeypatch.setattr(
        AbsoluteReferenceIdentity,
        "from_reference_payload",
        classmethod(spy_identity_from_payload),
    )
    tex_result = _tex_result(
        _mention(
            source=1,
            target=first_target,
            mention_id="mention-first",
        ),
        _mention(
            source=1,
            target=second_target,
            mention_id="mention-second",
        ),
        targets=(first_target, second_target),
    )

    result = _project(
        tex_result,
        statements=[
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "kind": "absolute",
                        "_parsed_type": "theorem",
                        "_parsed_label": "statement:0",
                    }
                ],
            ),
            _final_statement(2),
        ],
    )

    assert state_calls == ["Theorem 1"]
    assert identity_calls == ["Theorem 1"]
    assert [decision.decision for decision in result.decisions] == [
        "corrected",
        "projected",
    ]


def test_live_resolver_overlay_reuses_parsed_entries_and_publishes_reverse_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    mention = _mention(source=1, target=target)
    raw = "Proposition 3"
    state_calls: list[str] = []
    identity_calls: list[str] = []
    reverse_calls = 0
    original_state = ReferenceResolutionState.from_payload
    original_identity = AbsoluteReferenceIdentity.from_reference_payload
    original_reverse = resolved_graph.attach_used_by_resolved_links

    def spy_state(
        cls: type[ReferenceResolutionState], reference: dict[str, object]
    ) -> ReferenceResolutionState:
        del cls
        state_calls.append(str(reference.get("raw")))
        return original_state(reference)

    def spy_identity(
        cls: type[AbsoluteReferenceIdentity], reference: dict[str, object]
    ) -> AbsoluteReferenceIdentity:
        del cls
        identity_calls.append(str(reference.get("raw")))
        return original_identity(reference)

    def spy_reverse(statements: object, references: object) -> None:
        nonlocal reverse_calls
        reverse_calls += 1
        original_reverse(statements, references)  # type: ignore[arg-type]

    monkeypatch.setattr(
        ReferenceResolutionState,
        "from_payload",
        classmethod(spy_state),
    )
    monkeypatch.setattr(
        AbsoluteReferenceIdentity,
        "from_reference_payload",
        classmethod(spy_identity),
    )
    monkeypatch.setattr(resolved_graph, "attach_used_by_resolved_links", spy_reverse)
    statements = [
        _final_statement(0),
        _final_statement(
            1,
            references=[
                {
                    "raw": raw,
                    "target": "3",
                    "kind": "absolute",
                    "tex_mention_id": mention.mention_id,
                }
            ],
        ),
        _final_statement(2),
    ]
    resolution = resolve_reference_graph(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )
    projection = project_reconciled_tex_statement_reference_graph(
        resolution.graph,
        tex_result=_tex_result(mention, targets=(target,)),
        reconciliation=_reconciliation(_tex_result(mention, targets=(target,))),
    )
    published = resolution.graph.publish()

    assert state_calls.count(raw) <= 1
    assert identity_calls == [raw]
    assert reverse_calls == 1
    assert projection.decisions[0].decision == "corrected"
    assert published[0]["used_by"][0]["statement_index"] == 1
    assert published[2]["used_by"] == []


def test_overlay_internals_do_not_read_detached_public_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_public_state_read(
        _entry: tex_overlay._ReferenceEntry,
    ) -> ReferenceResolutionState | None:
        raise AssertionError("overlay orchestration read detached public state")

    monkeypatch.setattr(
        tex_overlay._ReferenceEntry,
        "state",
        property(reject_public_state_read),
    )
    target = _target(0)

    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorems 1 and 3",
                        "kind": "absolute",
                        "resolved_indices": [0, 2],
                    }
                ],
            ),
            _final_statement(2),
        ],
    )

    assert result.decisions[0].decision == "corroborated"
    assert result.statements[1]["references"][0]["resolved_indices"] == [0, 2]


def test_exact_mention_match_skips_locator_scans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    mention = _mention(source=1, target=target)

    def unexpected_locator_scan(
        *args: object, **kwargs: object
    ) -> tuple[tex_overlay._ReferenceEntry, ...]:
        del args, kwargs
        raise AssertionError("mention match must skip locator scans")

    monkeypatch.setattr(
        resolved_graph.SourceReferenceEntries,
        "identity_matches",
        unexpected_locator_scan,
    )
    result = _project(
        _tex_result(mention, targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorem 99",
                        "target": "99",
                        "kind": "absolute",
                        "tex_mention_id": mention.mention_id,
                        "resolved_index": 2,
                    }
                ],
            ),
            _final_statement(2),
        ],
    )

    assert result.decisions[0].decision == "corrected"
    assert result.statements[1]["references"][0]["resolved_index"] == 0


def test_existing_target_is_corroborated_and_duplicate_forward_edges_are_removed() -> (
    None
):
    target = _target(0)
    existing = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "resolved_index": 0,
        "resolution_method": "semantic_number",
    }
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(1, references=[existing, {**existing, "raw": "again"}]),
            _final_statement(2),
        ],
    )

    assert result.decisions[0].decision == "corroborated"
    assert result.statements[1]["references"] == [existing]
    assert result.totals.corroborated_existing_edges == 1


def test_list_only_multi_target_is_corroborated_without_appending_duplicate() -> None:
    target = _target(0)
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "kind": "absolute",
                        "resolved_indices": [0, 2],
                    }
                ],
            ),
            _final_statement(2),
        ],
    )

    assert result.decisions[0].decision == "corroborated"
    assert len(result.statements[1]["references"]) == 1
    assert result.statements[1]["references"][0]["resolved_index"] == 0
    assert result.statements[1]["references"][0]["resolved_indices"] == [0, 2]
    assert result.statements[0]["used_by"][0]["statement_index"] == 1
    assert result.statements[2]["used_by"][0]["statement_index"] == 1


def test_proof_origin_requires_compatible_reconciliation_decision() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))

    with pytest.raises(ValueError, match="missing proof decision"):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result, proof_decisions=()),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_final_index", True),
        ("target_final_index", "0"),
    ],
)
def test_merge_rejects_non_integer_edge_indices(field: str, value: object) -> None:
    edge = TexReferenceEdge(
        mention_id="mention",
        owner_kind="statement",
        source_tex_index=1,
        target_tex_index=0,
        source_final_index=1,
        target_final_index=0,
        raw_tex=r"\ref{statement:0}",
        target_type="theorem",
        target_label="statement:0",
        target_display_number="1",
    )

    with pytest.raises(ValueError, match="must be an integer"):
        merge_reference_edges(
            [_final_statement(0), _final_statement(1)],
            [replace(edge, **{field: value})],  # type: ignore[arg-type]
        )


def test_weil_moore_target_type_conflict_skips_only_conflicting_edge() -> None:
    conflicting_target = replace(
        _target(0),
        latex_label="wmex",
        display_number="7.8",
    )
    valid_target = replace(
        _target(2),
        latex_label="valid-target",
        display_number="7.9",
    )
    tex_statements = (
        replace(
            _tex_statement(0, "example"),
            latex_label="wmex",
            display_number="7.8",
        ),
        replace(_tex_statement(1, "example"), display_number="7.12"),
        replace(
            _tex_statement(2, "theorem"),
            latex_label="valid-target",
            display_number="7.9",
        ),
    )
    conflicting_mention = replace(
        _mention(
            source=1,
            target=conflicting_target,
            mention_id="tex-mention-226",
        ),
        raw_tex=r"\ref{wmex}",
    )
    valid_mention = _mention(
        source=1,
        target=valid_target,
        mention_id="tex-mention-valid",
    )
    tex_result = _tex_result(
        conflicting_mention,
        valid_mention,
        targets=(conflicting_target, valid_target),
        statements=tex_statements,
    )
    final_statements = (
        _final_statement(0, statement_type="Remark", author_label="7.7"),
        _final_statement(1, statement_type="Example", author_label="7.12"),
        _final_statement(2, statement_type="Theorem", author_label="7.9"),
    )

    result = _project(
        tex_result,
        statements=list(final_statements),
        reconciliation=_reconciliation(
            tex_result,
            final_statements=final_statements,
        ),
    )

    assert [decision.mention_id for decision in result.decisions] == [
        "tex-mention-226",
        "tex-mention-valid",
    ]
    conflict = result.decisions[0]
    assert conflict.decision == "target_identity_conflict"
    assert conflict.identity_conflict_fields == ("statement_type",)
    assert conflict.expected_identity is not None
    assert conflict.expected_identity.statement_type == "example"
    assert conflict.observed_identity is not None
    assert conflict.observed_identity.statement_type == "Remark"
    assert result.decisions[1].decision == "projected"
    assert [
        reference["resolved_index"] for reference in result.statements[1]["references"]
    ] == [2]
    assert result.statements[0]["used_by"] == []
    assert result.statements[2]["used_by"][0]["statement_index"] == 1
    assert result.totals.mentions_considered == 2
    assert result.totals.valid_statement_edges == 1
    assert result.totals.skipped_conflicts == 1


def test_all_identity_conflicts_leave_live_base_graph_unchanged() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _final_statement(0, statement_type="Remark"),
            _final_statement(
                1,
                statement_type="Example",
                references=[
                    {
                        "raw": "Remark 1",
                        "kind": "absolute",
                        "resolved_index": 0,
                    }
                ],
            ),
        ]
    )
    baseline = graph.publish()
    edge = replace(
        _entry_edge(0),
        target_type="example",
        source_final_index=1,
    )

    projection = tex_overlay.merge_reference_graph_edges(graph, [edge])

    assert projection.decisions[0].decision == "target_identity_conflict"
    assert projection.totals.valid_statement_edges == 0
    assert projection.totals.skipped_conflicts == 1
    assert graph.publish() == baseline


def test_owned_projection_uses_one_graph_copy_and_retains_base_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    mention = _mention(source=1, target=target)
    tex_result = _tex_result(mention, targets=(target,))
    base_graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1), _final_statement(2)]
    )
    baseline = base_graph.publish()
    copy_calls = 0
    original_owned_copy = resolved_graph.ResolvedReferenceGraph.owned_copy

    def counted_owned_copy(
        graph: resolved_graph.ResolvedReferenceGraph,
    ) -> resolved_graph.ResolvedReferenceGraph:
        nonlocal copy_calls
        copy_calls += 1
        return original_owned_copy(graph)

    monkeypatch.setattr(
        resolved_graph.ResolvedReferenceGraph,
        "owned_copy",
        counted_owned_copy,
    )

    working_graph = base_graph.owned_copy()
    projection = project_reconciled_tex_statement_reference_graph(
        working_graph,
        tex_result=tex_result,
        reconciliation=_reconciliation(tex_result),
    )

    assert copy_calls == 1
    assert projection.decisions[0].decision == "projected"
    assert base_graph.publish() == baseline
    assert working_graph.publish()[1]["references"][0]["resolved_index"] == 0


def test_overlay_cleanup_is_scoped_to_sources_with_valid_tex_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1), _final_statement(2)]
    )
    cleaned_sources: list[tuple[int, ...] | None] = []
    original_cleanup = (
        resolved_graph.ResolvedReferenceGraph.retain_unique_forward_targets
    )

    def tracked_cleanup(
        owned_graph: resolved_graph.ResolvedReferenceGraph,
        source_indices: tuple[int, ...] | None = None,
    ) -> None:
        cleaned_sources.append(source_indices)
        original_cleanup(owned_graph, source_indices)

    monkeypatch.setattr(
        resolved_graph.ResolvedReferenceGraph,
        "retain_unique_forward_targets",
        tracked_cleanup,
    )

    tex_overlay.apply_reference_graph_edges(graph, [_entry_edge(0)])

    assert cleaned_sources == [(1,)]


def test_fatal_preflight_failure_does_not_mutate_live_base_graph() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1), _final_statement(2)]
    )
    baseline = graph.publish()

    with pytest.raises(ValueError, match="outside its valid range"):
        tex_overlay.merge_reference_graph_edges(
            graph,
            [_entry_edge(0), replace(_entry_edge(2), target_final_index=99)],
        )

    assert graph.publish() == baseline


def test_fatal_application_failure_does_not_mutate_live_base_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _final_statement(0, statement_type="Theorem"),
            _final_statement(1, statement_type="Theorem"),
            _final_statement(2, statement_type="Theorem"),
        ]
    )
    baseline = graph.publish()
    append_calls = 0
    original_append = resolved_graph.SourceReferenceEntries.append

    def fail_second_append(
        source: resolved_graph.SourceReferenceEntries,
        entry: tex_overlay._ReferenceEntry,
    ) -> None:
        nonlocal append_calls
        append_calls += 1
        if append_calls == 2:
            raise RuntimeError("injected apply failure")
        original_append(source, entry)

    monkeypatch.setattr(
        resolved_graph.SourceReferenceEntries,
        "append",
        fail_second_append,
    )

    with pytest.raises(RuntimeError, match="injected apply failure"):
        tex_overlay.merge_reference_graph_edges(
            graph,
            [_entry_edge(0), _entry_edge(2)],
        )

    assert append_calls == 2
    assert graph.publish() == baseline


@pytest.mark.parametrize("failure_point", ["totals", "projection"])
def test_result_construction_failure_precedes_live_graph_replacement(
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1)]
    )
    baseline = graph.publish()

    if failure_point == "totals":

        def fail_totals(
            cls: type[tex_overlay.TexReferenceProjectionTotals],
            decisions: object,
        ) -> tex_overlay.TexReferenceProjectionTotals:
            del cls, decisions
            raise RuntimeError("injected totals failure")

        monkeypatch.setattr(
            tex_overlay.TexReferenceProjectionTotals,
            "from_decisions",
            classmethod(fail_totals),
        )
    else:

        def fail_projection(**kwargs: object) -> object:
            del kwargs
            raise RuntimeError("injected projection failure")

        monkeypatch.setattr(
            tex_overlay,
            "_TexReferenceGraphProjection",
            fail_projection,
        )

    with pytest.raises(RuntimeError, match=f"injected {failure_point} failure"):
        tex_overlay.merge_reference_graph_edges(graph, [_entry_edge(0)])

    assert graph.publish() == baseline


def test_duplicate_built_mention_identity_is_a_fatal_invariant() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1)]
    )
    baseline = graph.publish()
    edge = _entry_edge(0)

    with pytest.raises(ValueError, match="appears twice"):
        tex_overlay.merge_reference_graph_edges(graph, [edge, edge])

    assert graph.publish() == baseline


@pytest.mark.parametrize(
    "decision_kind",
    [
        "projected",
        "corrected",
        "corroborated",
        "ambiguous_locator_appended",
    ],
)
def test_merge_rejects_application_decisions_as_build_items_before_mutation(
    decision_kind: tex_overlay.TexEdgeDecisionKind,
) -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1)]
    )
    baseline = graph.publish()
    decision = replace(_entry_decision(), decision=decision_kind)

    with pytest.raises(
        ValueError,
        match=rf"decision kind {decision_kind!r} is invalid during the build phase",
    ):
        tex_overlay.merge_reference_graph_edges(graph, [decision])

    assert graph.publish() == baseline


def test_build_decisions_keep_zero_edge_totals_truthful() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1)]
    )
    decisions = [
        replace(
            _entry_decision(),
            decision="source_absent",
            target_tex_index=None,
            target_final_index=None,
            target_kind=None,
            reason="source statement is absent from the final union",
        ),
        replace(
            _entry_decision(),
            mention_id="mention-conflict",
            decision="target_identity_conflict",
            identity_conflict_fields=("statement_type",),
            expected_identity=resolved_graph.StatementTargetIdentity(
                statement_type="theorem"
            ),
            observed_identity=resolved_graph.StatementTargetIdentity(
                statement_type="remark"
            ),
            reason="target_identity_conflict",
        ),
    ]

    projection = tex_overlay.merge_reference_graph_edges(graph, decisions)

    assert [decision.decision for decision in projection.decisions] == [
        "source_absent",
        "target_identity_conflict",
    ]
    assert projection.totals.mentions_considered == 2
    assert projection.totals.valid_statement_edges == 0
    assert projection.totals.skipped_conflicts == 1
    assert all(not statement["references"] for statement in graph.publish())


def test_valid_edge_applies_alongside_settled_build_conflict() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_final_statement(0), _final_statement(1)]
    )
    conflict = replace(
        _entry_decision(),
        mention_id="mention-conflict",
        decision="target_identity_conflict",
        identity_conflict_fields=("statement_type",),
        expected_identity=resolved_graph.StatementTargetIdentity(
            statement_type="theorem"
        ),
        observed_identity=resolved_graph.StatementTargetIdentity(
            statement_type="remark"
        ),
        reason="target_identity_conflict",
    )

    projection = tex_overlay.merge_reference_graph_edges(
        graph,
        [_entry_edge(0), conflict],
    )

    assert [decision.decision for decision in projection.decisions] == [
        "projected",
        "target_identity_conflict",
    ]
    assert projection.totals.valid_statement_edges == 1
    assert projection.totals.skipped_conflicts == 1
    assert graph.publish()[1]["references"][0]["resolved_index"] == 0


def test_unique_stable_locator_is_corrected_atomically() -> None:
    target = _target(0)
    conflicting = {
        "raw": r"\ref{statement:0}",
        "target": "statement:0",
        "kind": "absolute",
        "_parsed_type": "Theorem",
        "_parsed_label": "statement:0",
        "resolved_index": 2,
        "resolved_indices": [1, 2],
        "resolved_type": "Definition",
        "resolved_author_label": "old",
        "resolved_system_number": "old",
        "resolution_method": "ambiguous",
        "resolution_confidence": "low",
        "candidate_resolutions": [{"index": 2}],
        "sub_locator": "(a)",
        "analysis_status": "failure",
    }
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(1, references=[conflicting]),
            _final_statement(2),
        ],
    )

    reference = result.statements[1]["references"][0]
    assert result.decisions[0].decision == "corrected"
    assert reference["resolved_index"] == 0
    assert reference["resolved_type"] == "theorem"
    assert reference["resolved_author_label"] == "1"
    assert reference["resolved_system_number"] == "1"
    assert reference["resolution_method"] == "tex_source_graph_override"
    assert reference["tex_mention_id"] == result.decisions[0].mention_id
    assert reference["analysis_status"] == "success"
    for stale in ("resolved_indices", "candidate_resolutions", "sub_locator"):
        assert stale not in reference


def test_multiple_fallback_locator_matches_are_not_rewritten() -> None:
    target = _target(0)
    unresolved = {"raw": "Theorem 1", "target": "1", "kind": "absolute"}
    wrong = {
        "raw": "Theorem 1",
        "target": "1",
        "kind": "absolute",
        "resolved_index": 2,
    }
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(1, references=[unresolved, wrong]),
            _final_statement(2),
        ],
    )

    references = result.statements[1]["references"]
    assert result.decisions[0].decision == "ambiguous_locator_appended"
    assert references[0] == unresolved
    assert references[1] == wrong
    assert [reference.get("resolved_index") for reference in references] == [None, 2, 0]


def test_strong_tex_label_corrects_only_its_unique_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    locator_scans: list[tuple[str | None, ...]] = []
    original_locator_matches = resolved_graph.SourceReferenceEntries.identity_matches

    def spy_locator_matches(
        entries: resolved_graph.SourceReferenceEntries,
        *,
        target_type: str,
        locator_values: tuple[str | None, ...],
    ) -> tuple[tex_overlay._ReferenceEntry, ...]:
        locator_scans.append(locator_values)
        return original_locator_matches(
            entries,
            target_type=target_type,
            locator_values=locator_values,
        )

    monkeypatch.setattr(
        resolved_graph.SourceReferenceEntries,
        "identity_matches",
        spy_locator_matches,
    )
    strong = {
        "raw": r"\ref{statement:0}",
        "target": "statement:0",
        "kind": "absolute",
        "_parsed_type": "Theorem",
        "_parsed_label": "statement:0",
        "resolved_index": 2,
    }
    fallback = {"raw": "Theorem 1", "target": "1", "kind": "absolute"}
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(1, references=[strong, fallback]),
            _final_statement(2),
        ],
    )

    assert result.decisions[0].decision == "corrected"
    assert locator_scans == [("statement:0",)]
    assert result.statements[1]["references"][0]["resolved_index"] == 0
    assert result.statements[1]["references"][1] == fallback


def test_ambiguous_strong_matches_append_without_fallback_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    locator_scans: list[tuple[str | None, ...]] = []
    original_locator_matches = resolved_graph.SourceReferenceEntries.identity_matches

    def spy_locator_matches(
        entries: resolved_graph.SourceReferenceEntries,
        *,
        target_type: str,
        locator_values: tuple[str | None, ...],
    ) -> tuple[tex_overlay._ReferenceEntry, ...]:
        locator_scans.append(locator_values)
        return original_locator_matches(
            entries,
            target_type=target_type,
            locator_values=locator_values,
        )

    monkeypatch.setattr(
        resolved_graph.SourceReferenceEntries,
        "identity_matches",
        spy_locator_matches,
    )
    strong = {
        "raw": r"\ref{statement:0}",
        "target": "statement:0",
        "kind": "absolute",
        "_parsed_type": "Theorem",
        "_parsed_label": "statement:0",
    }
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(1, references=[strong, {**strong, "raw": "again"}]),
            _final_statement(2),
        ],
    )

    assert result.decisions[0].decision == "ambiguous_locator_appended"
    assert locator_scans == [("statement:0",)]
    assert [
        ref.get("resolved_index") for ref in result.statements[1]["references"]
    ] == [
        None,
        None,
        0,
    ]


def test_citations_are_preserved_and_do_not_create_reverse_edges() -> None:
    target = _target(0)
    citation = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation": None,
        "citation_reference": True,
        "citation_items": ["AB12"],
        "citation_statement_type": "Theorem",
        "citation_statement_number": "1",
        "resolved_indices": [0],
    }
    result = _project(
        _tex_result(_mention(source=1, target=target), targets=(target,)),
        statements=[
            _final_statement(0),
            _final_statement(1, references=[citation]),
            _final_statement(2),
        ],
    )

    references = result.statements[1]["references"]
    assert references[0] == citation
    assert len(references) == 2
    assert references[1]["resolved_index"] == 0
    assert len(result.statements[0]["used_by"][0]["references"]) == 1


@pytest.mark.parametrize(
    "kind",
    [
        "bibliography",
        "label",
        "non_math",
        "figure",
        "table",
        "section",
        "item",
    ],
)
def test_non_statement_targets_do_not_enter_theorem_graph(
    kind: ReferenceTargetKind,
) -> None:
    target = _target(0, kind)
    result = _project(_tex_result(_mention(source=1, target=target), targets=(target,)))

    assert result.decisions[0].decision == "non_statement_target"
    assert result.statements[1]["references"] == []


def test_non_statement_target_totals_remain_distinct_by_kind() -> None:
    kinds: tuple[ReferenceTargetKind, ...] = (
        "bibliography",
        "label",
        "non_math",
        "figure",
        "table",
        "section",
        "item",
    )
    targets = tuple(_target(index, kind) for index, kind in enumerate(kinds))
    mentions = tuple(
        _mention(source=1, target=target, mention_id=f"mention-{index}")
        for index, target in enumerate(targets)
    )

    result = _project(_tex_result(*mentions, targets=targets))

    assert result.totals.genuine_non_statement_targets == len(kinds)
    assert result.totals.bibliography_targets == 1
    assert result.totals.label_targets == 1
    assert result.totals.non_math_targets == 1
    assert result.totals.figure_targets == 1
    assert result.totals.table_targets == 1
    assert result.totals.section_targets == 1
    assert result.totals.item_targets == 1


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
    built = build_tex_edges(
        tex_result=tex_result,
        reconciliation=reconciliation,
        prepared_view=view,
    )

    assert len(equation_decisions) == 2
    assert len(built) == 3
    assert view.work.mention_sorts == 1
    assert view.work.statement_map_builds == 1
    assert view.work.proof_map_builds == 1
    assert view.work.reconciliation_map_builds == 1
    assert view.work.target_map_builds == 1
    assert view.work.equation_reference_sources_prepared == 1
    assert view.work.equation_references_normalized == 2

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


@pytest.mark.parametrize(
    ("mapping", "expected"),
    [({0: 0}, "source_absent"), ({1: 1}, "target_absent")],
)
def test_excluded_source_or_target_produces_no_edge(
    mapping: dict[int, int], expected: str
) -> None:
    target = _target(0)
    tex_result = _tex_result(_mention(source=1, target=target), targets=(target,))
    result = _project(
        tex_result, reconciliation=_reconciliation(tex_result, mapping=mapping)
    )

    assert result.decisions[0].decision == expected
    assert all(not statement["references"] for statement in result.statements)


def test_proof_edge_uses_reconciliation_owner_not_extraction_owner() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = ProofDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="tex-1",
            method="structural",
        ),
        owner_tex_index=1,
        decision="attached",
        owner_final_index=1,
        location_method="exact_tokens",
        proof_text_origin="ocr",
        markdown_start_offset=10,
        markdown_end_offset=20,
    )
    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_decisions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "projected"
    assert result.decisions[0].source_final_index == 1


@pytest.mark.parametrize(
    "decision_kind",
    [
        "ambiguous",
        "unmatched",
        "before_owner",
        "statement_overlap",
        "attachment_conflict",
        "owner_not_represented",
    ],
)
def test_proof_location_decisions_do_not_control_semantic_edge(
    decision_kind: ProofDecisionKind,
) -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = ProofDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="tex-1",
            method="structural",
        ),
        owner_tex_index=1,
        decision=decision_kind,
        owner_final_index=1,
        location_method=None,
    )
    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_decisions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "projected"
    assert result.statements[1]["references"][0]["resolved_index"] == 0


def test_unresolved_proof_ownership_contributes_no_edge() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = ProofDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
        owner_tex_index=None,
        decision="unmatched",
        owner_final_index=None,
        location_method=None,
    )

    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_decisions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "proof_not_accepted"
    assert all(not statement["references"] for statement in result.statements)


@pytest.mark.parametrize("status", ["unlinked", "ambiguous", "out_of_scope"])
def test_unresolved_tex_mentions_contribute_no_edge(
    status: ReferenceResolutionStatus,
) -> None:
    target = _target(0)
    result = _project(
        _tex_result(_mention(source=1, target=target, status=status), targets=(target,))
    )

    assert result.decisions[0].decision == (
        "ambiguous" if status == "ambiguous" else "orphaned"
    )


def test_self_edges_and_duplicate_mentions_are_dropped_deterministically() -> None:
    self_target = _target(1)
    target = _target(0)
    tex_result = _tex_result(
        _mention(source=1, target=self_target),
        _mention(source=1, target=target),
        _mention(source=1, target=target, mention_id="duplicate"),
        targets=(self_target, target),
    )
    result = _project(tex_result)

    assert [decision.decision for decision in result.decisions] == [
        "projected",
        "corroborated",
        "self_target",
    ]
    assert [
        reference["resolved_index"] for reference in result.statements[1]["references"]
    ] == [0]
    assert result.statements[0]["used_by"][0]["statement_index"] == 1
