from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.references import tex_overlay
from doc_processing.references import resolved_graph
from doc_processing.reconciliation.contracts import (
    ProofDecision,
    ProofDecisionKind,
    ReconciliationResult,
    StatementDecision,
)
from doc_processing.references.identity import AbsoluteReferenceIdentity
from doc_processing.references.resolver import resolve_reference_graph
from doc_processing.references.tex_overlay import (
    TexReferenceEdge,
    build_tex_edges,
    merge_reference_edges,
    merge_reference_graph_edges,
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
    decisions = tuple(
        StatementDecision(
            tex_index=index,
            tex_id=statement.tex_id,
            decision="matched" if index in selected_mapping else "unmatched",
            final_index=selected_mapping.get(index),
            llm_index=selected_mapping.get(index),
            method="exact" if index in selected_mapping else None,
            canonical_type=statement.canonical_type,
        )
        for index, statement in enumerate(tex_result.statements)
    )
    return ReconciliationResult(
        statements=final,  # type: ignore[arg-type]
        tex_to_final_index=tuple(sorted(selected_mapping.items())),
        statement_decisions=decisions,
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


def _correct_entry(
    source: resolved_graph.SourceReferenceEntries,
    entry: tex_overlay._ReferenceEntry,
    *,
    edge: TexReferenceEdge,
    target_statement: dict[str, object],
) -> None:
    target_fact = resolved_graph.CanonicalStatementTarget.from_edge_and_statement(
        edge,
        target_statement,  # type: ignore[arg-type]
    )
    source.correct_to_statement(
        entry,
        edge=edge,
        target_fact=target_fact,
        method="tex_source_graph_override",
    )


def test_tex_reference_edge_rejects_noncanonical_or_unknown_target_type() -> None:
    with pytest.raises(ValueError, match="must be canonical"):
        replace(_entry_edge(0), target_type="Theorem")

    with pytest.raises(ValueError, match="unknown target statement type"):
        replace(_entry_edge(0), target_type="widget")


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
    ("target_changes", "message"),
    [
        ({"latex_label": "statement:other"}, "target label disagrees"),
        ({"display_number": "99"}, "display number disagrees"),
    ],
)
def test_edge_builder_rejects_duplicate_locator_disagreement(
    target_changes: dict[str, str],
    message: str,
) -> None:
    target = replace(_target(0), **target_changes)  # type: ignore[arg-type]
    tex_result = _tex_result(_mention(source=1, target=target), targets=(target,))

    with pytest.raises(ValueError, match=message):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result),
        )


@pytest.mark.parametrize(
    ("target_label", "statement_label"),
    [
        ("Thm:A", "thm:a"),
        ("{thm:a}", "thm:a"),
        ("thm: a", "thm:a"),
        ("thm:a(a)(i)", "thm:a(b)(ii)"),
    ],
)
def test_edge_builder_compares_authoritative_source_labels_exactly(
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

    with pytest.raises(ValueError, match="target label disagrees"):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result),
        )


@pytest.mark.parametrize(
    ("target_display", "statement_display"),
    [("1(a)", "1(b)"), ("1(a)(i)", "1(b)(ii)")],
)
def test_edge_builder_preserves_display_subitems_when_comparing_facts(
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

    with pytest.raises(ValueError, match="display number disagrees"):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result),
        )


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


def test_authoritative_locator_failure_leaves_caller_payload_unchanged() -> None:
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

    with pytest.raises(ValueError, match="target label disagrees"):
        project_reconciled_tex_statement_reference_edges(
            statements,
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result),
        )

    assert statements == original_statements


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


def test_indexed_edge_lookup_does_not_inspect_unrelated_entry_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unrelated = [
        {
            "raw": f"Lemma unrelated-{index}",
            "target": f"unrelated-{index}",
            "kind": "absolute",
            "_parsed_type": "lemma",
            "_parsed_label": f"unrelated-{index}",
        }
        for index in range(100)
    ]
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _final_statement(0),
            _final_statement(1, references=unrelated),
            _final_statement(2),
        ]
    )
    inspected_after_index_build: list[str] = []
    original_identity = resolved_graph.ResolvedReferenceEntry.identity.fget
    assert original_identity is not None

    def spy_identity(
        entry: resolved_graph.ResolvedReferenceEntry,
    ) -> AbsoluteReferenceIdentity | None:
        inspected_after_index_build.append(str(entry._owned_payload.get("raw")))
        return original_identity(entry)

    monkeypatch.setattr(
        resolved_graph.ResolvedReferenceEntry,
        "identity",
        property(spy_identity),
    )
    edge = _entry_edge(0)

    projection = merge_reference_graph_edges(graph, [edge])

    assert projection.decisions[0].decision == "projected"
    assert all("unrelated" not in raw for raw in inspected_after_index_build)


def test_reference_entry_has_no_independent_lifecycle_constructor() -> None:
    state = ReferenceResolutionState.from_payload({"resolved_index": 0})
    identity = AbsoluteReferenceIdentity("theorem", "1", "1")

    with pytest.raises(TypeError):
        tex_overlay._ReferenceEntry(  # type: ignore[call-arg]
            {"raw": "Equation (1)", "equation_reference": True},
            "merge_eligible",
            state,
            identity,
        )


def test_reference_entry_lifecycle_properties_cannot_be_reassigned() -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {"raw": "Theorem 1", "kind": "absolute", "target": "1"}
    )

    with pytest.raises(AttributeError):
        entry.classification = "equation"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        entry.state = None  # type: ignore[misc]
    with pytest.raises(AttributeError):
        entry.identity = None  # type: ignore[misc]


def test_payload_only_construction_derives_coherent_variants() -> None:
    citation = tex_overlay._ReferenceEntry.from_payload(
        {"raw": "[AB12]", "citation_items": ["AB12"], "resolved_index": 1}
    )
    equation = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Equation (1)",
            "equation_reference": True,
            "resolved_index": 1,
            "_parsed_type": "theorem",
            "_parsed_label": "1",
        }
    )
    eligible = tex_overlay._ReferenceEntry.from_payload(
        {"raw": "Theorem 1", "target": "1", "resolved_index": 1}
    )

    assert (citation.classification, citation.state, citation.identity) == (
        "citation",
        None,
        None,
    )
    assert equation.classification == "equation"
    assert equation.state is not None
    assert equation.identity is None
    assert eligible.classification == "merge_eligible"
    assert eligible.state is not None
    assert eligible.identity is not None


def test_overlay_entry_classifications_parse_only_their_owned_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_calls: list[str] = []
    identity_calls: list[str] = []
    original_state = ReferenceResolutionState.from_payload
    original_identity = AbsoluteReferenceIdentity.from_reference_payload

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
    citation = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "citation_items": ["AB12"],
    }
    equation = {
        "raw": "Equation (1)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["1"],
    }
    eligible = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "target": "1",
    }

    result = merge_reference_edges(
        [_final_statement(0, references=[citation, equation, eligible])], []
    )

    assert state_calls == ["Equation (1)", "Theorem 1"]
    assert identity_calls == ["Theorem 1"]
    assert result.statements[0]["references"][0] == citation


def test_equation_entry_rejects_statement_correction_before_mutation() -> None:
    payload = {
        "raw": "Equation (1)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["1"],
        "resolved_index": 2,
    }
    entry = tex_overlay._ReferenceEntry.from_payload(payload)
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = dict(payload)
    original_state = entry.state

    with pytest.raises(ValueError, match="only merge-eligible"):
        _correct_entry(
            source,
            entry,
            edge=_entry_edge(0),
            target_statement=_final_statement(0),
        )

    assert entry.payload == original_payload
    assert entry.classification == "equation"
    assert entry.state == original_state
    assert entry.identity is None


def test_merge_eligible_entry_corrects_and_retains_coupled_state() -> None:
    payload = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "target": "1",
        "resolved_index": 2,
    }
    entry = tex_overlay._ReferenceEntry.from_payload(payload)
    source = resolved_graph.SourceReferenceEntries([entry])

    _correct_entry(
        source,
        entry,
        edge=_entry_edge(3),
        target_statement=_final_statement(
            3,
            statement_type="Theorem",
        ),
    )

    assert entry.classification == "merge_eligible"
    assert entry.payload["resolved_index"] == 3
    assert entry.payload["target"] == "4"
    assert entry.payload["_parsed_type"] == "theorem"
    assert entry.payload["_parsed_label"] == "statement:3"
    assert entry.state == ReferenceResolutionState.from_payload(entry.payload)
    assert entry.identity == AbsoluteReferenceIdentity.from_reference_payload(
        entry.payload
    )

    multi_payload = {
        "raw": "Theorem 3 or 4",
        "kind": "absolute",
        "target": "3",
        "resolved_index": 3,
        "resolved_indices": [3, 4],
    }
    retained_entry = tex_overlay._ReferenceEntry.from_payload(multi_payload)
    retained_source = resolved_graph.SourceReferenceEntries([retained_entry])
    retained_identity = retained_entry.identity

    retained_source.retain_indices(retained_entry, (4,))

    assert retained_entry.payload["resolved_index"] == 4
    assert "resolved_indices" not in retained_entry.payload
    assert retained_entry.state is not None
    assert retained_entry.state.indices == (4,)
    assert retained_entry.identity is retained_identity


def test_statement_target_disagreement_rejects_correction_atomically() -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Theorem 1",
            "kind": "absolute",
            "target": "1",
            "resolved_index": 2,
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = entry.payload
    original_state = entry.state
    original_identity = entry.identity
    assert source.target_matches(2) == (entry,)

    with pytest.raises(ValueError, match="target type disagrees"):
        _correct_entry(
            source,
            entry,
            edge=_entry_edge(0),
            target_statement=_final_statement(
                0,
                statement_type="Proposition",
            ),
        )

    assert entry.payload == original_payload
    assert entry.state == original_state
    assert entry.identity is original_identity
    assert source.target_matches(2) == (entry,)
    assert source.target_matches(0) == ()


def test_statement_target_index_disagreement_rejects_correction_atomically() -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {"raw": "Theorem 1", "kind": "absolute", "target": "1"}
    )
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = entry.payload

    with pytest.raises(ValueError, match="target index disagrees"):
        _correct_entry(
            source,
            entry,
            edge=_entry_edge(0),
            target_statement=_final_statement(
                1,
                statement_type="Theorem",
            ),
        )

    assert entry.payload == original_payload


def test_nested_state_and_payload_views_are_detached_from_entry() -> None:
    input_payload = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "target": "1",
        "resolved_index": 2,
        "candidate_resolutions": [{"index": 2, "evidence": {"labels": ["1"]}}],
    }
    entry = tex_overlay._ReferenceEntry.from_payload(input_payload)

    input_payload["candidate_resolutions"][0]["index"] = 99
    state_view = entry.state
    assert state_view is not None
    state_view.candidate_resolutions[0]["evidence"]["labels"].append("changed")
    payload_view = entry.payload
    payload_view["candidate_resolutions"][0]["index"] = 88

    fresh_state = entry.state
    assert fresh_state is not None
    assert fresh_state.candidate_resolutions == (
        {"index": 2, "evidence": {"labels": ["1"]}},
    )
    assert entry.payload["candidate_resolutions"] == [
        {"index": 2, "evidence": {"labels": ["1"]}}
    ]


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


def test_retain_indices_does_not_alias_candidate_state_and_payload() -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Theorems 1 and 2",
            "kind": "absolute",
            "resolved_indices": [1, 2],
            "candidate_resolutions": [{"index": 2, "labels": ["2"]}],
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])

    source.retain_indices(entry, (2,))
    state_view = entry.state
    assert state_view is not None
    state_view.candidate_resolutions[0]["labels"].append("changed")

    assert entry.payload["candidate_resolutions"] == [{"index": 2, "labels": ["2"]}]


def test_exposed_payload_cannot_change_entry_classification() -> None:
    equation = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Equation (1)",
            "equation_reference": True,
            "equation_labels": ["1"],
        }
    )
    citation = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "[AB12]",
            "citation_items": ["AB12"],
        }
    )

    equation_payload = equation.payload
    equation_payload["equation_reference"] = False
    citation_payload = citation.payload
    citation_payload["citation_items"].clear()

    assert equation.classification == "equation"
    assert equation.payload["equation_reference"] is True
    assert citation.classification == "citation"
    assert citation.payload["citation_items"] == ["AB12"]


def test_retaining_equation_indices_never_adds_statement_identity() -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Equations (1) and (2)",
            "equation_reference": True,
            "resolved_indices": [1, 2],
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])

    source.retain_indices(entry, (2,))

    assert entry.classification == "equation"
    assert entry.state is not None
    assert entry.state.indices == (2,)
    assert entry.identity is None
    assert entry.payload["resolved_index"] == 2


def test_failed_statement_correction_keeps_original_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Theorem 1",
            "kind": "absolute",
            "target": "1",
            "resolved_index": 2,
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = entry.payload
    original_state = entry.state
    original_identity = entry.identity
    assert source.target_matches(2) == (entry,)

    def fail_payload_application(
        state: ReferenceResolutionState,
        payload: dict[str, object],
    ) -> None:
        del state
        payload["resolved_index"] = 999
        raise RuntimeError("simulated construction failure")

    monkeypatch.setattr(
        ReferenceResolutionState,
        "apply_to_payload",
        fail_payload_application,
    )

    with pytest.raises(RuntimeError, match="simulated construction failure"):
        _correct_entry(
            source,
            entry,
            edge=_entry_edge(0),
            target_statement=_final_statement(0),
        )

    assert entry.payload == original_payload
    assert entry.state == original_state
    assert entry.identity is original_identity
    assert source.target_matches(2) == (entry,)
    assert source.target_matches(0) == ()


def test_canonical_correction_does_not_reparse_absolute_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tex_overlay._ReferenceEntry.from_payload(
        {
            "raw": "Theorem 1",
            "kind": "absolute",
            "target": "1",
            "resolved_index": 2,
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])

    def unexpected_identity_reparse(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("canonical target facts already own the new identity")

    monkeypatch.setattr(
        AbsoluteReferenceIdentity,
        "from_parsed_payload",
        classmethod(unexpected_identity_reparse),
    )

    _correct_entry(
        source,
        entry,
        edge=_entry_edge(0),
        target_statement=_final_statement(0),
    )

    assert entry.payload["resolved_index"] == 0
    assert entry.identity == AbsoluteReferenceIdentity("theorem", "statement:0", "1")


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


def test_correction_replaces_stale_identity_before_later_edge_matching() -> None:
    first_target = _target(0)
    stale_target = _target(2)
    result = _project(
        _tex_result(
            _mention(
                source=1,
                target=first_target,
                mention_id="mention-first",
            ),
            _mention(
                source=1,
                target=stale_target,
                mention_id="mention-second",
            ),
            targets=(first_target, stale_target),
        ),
        statements=[
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": r"\ref{statement:2}",
                        "target": "statement:2",
                        "kind": "absolute",
                        "_parsed_type": "proposition",
                        "_parsed_label": "statement:2",
                        "tex_mention_id": "mention-first",
                        "resolved_index": 2,
                    }
                ],
            ),
            _final_statement(2),
        ],
    )

    assert [decision.decision for decision in result.decisions] == [
        "corrected",
        "projected",
    ]
    assert [
        reference["resolved_index"] for reference in result.statements[1]["references"]
    ] == [0, 2]


def test_source_indexes_follow_retain_correction_and_append_mutations() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorems 1 and 3",
                        "target": "1",
                        "kind": "absolute",
                        "_parsed_type": "theorem",
                        "_parsed_label": "1",
                        "resolved_indices": [0, 2],
                    }
                ],
            ),
            _final_statement(2),
        ]
    )
    source = graph.source(1)
    entry = source.entries[0]

    assert source.target_matches(0) == (entry,)
    assert source.target_matches(2) == (entry,)
    source.retain_indices(entry, (2,))
    assert source.target_matches(0) == ()
    assert source.target_matches(2) == (entry,)

    correction = _entry_edge(0)
    _correct_entry(
        source,
        entry,
        edge=correction,
        target_statement=graph.statement(0),
    )
    assert source.target_matches(2) == ()
    assert source.target_matches(0) == (entry,)
    assert source.mention_matches(correction.mention_id) == (entry,)

    appended_edge = replace(_entry_edge(2), target_type="proposition")
    appended = tex_overlay._ReferenceEntry.for_statement_target(
        edge=appended_edge,
        target_statement=graph.statement(2),
        method="tex_source_graph",
    )
    source.append(appended)
    assert source.target_matches(2) == (appended,)
    assert source.mention_matches(appended_edge.mention_id) == (appended,)


def test_unique_forward_cleanup_is_a_noop_for_canonical_owned_state() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "target": "1",
                        "kind": "absolute",
                        "resolved_index": 0,
                        "candidate_resolutions": [
                            {"index": 0, "evidence": {"labels": ["1"]}}
                        ],
                    }
                ],
            ),
            _final_statement(2),
        ]
    )
    entry = graph.source(1).entries[0]
    owned_payload = entry._owned_payload
    owned_state = entry._owned_state
    before = graph.publish()

    graph.retain_unique_forward_targets()

    assert entry._owned_payload is owned_payload
    assert entry._owned_state is owned_state
    assert graph.publish() == before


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


def test_duplicate_list_only_targets_are_deduplicated() -> None:
    first = {"raw": "Theorem 1", "kind": "absolute", "resolved_indices": [0]}
    second = {"raw": "again", "kind": "absolute", "resolved_indices": [0]}

    result = merge_reference_edges(
        [
            _final_statement(0),
            _final_statement(1, references=[first, second]),
        ],
        [],
    )

    assert len(result.statements[1]["references"]) == 1
    assert result.statements[1]["references"][0]["resolved_index"] == 0


def test_mixed_scalar_and_list_only_targets_are_deduplicated() -> None:
    scalar = {"raw": "Theorem 1", "kind": "absolute", "resolved_index": 0}
    list_only = {"raw": "again", "kind": "absolute", "resolved_indices": [0]}

    result = merge_reference_edges(
        [
            _final_statement(0),
            _final_statement(1, references=[scalar, list_only]),
        ],
        [],
    )

    assert result.statements[1]["references"] == [scalar]


def test_final_cleanup_drops_noncitation_self_edge_but_preserves_citation() -> None:
    self_edge = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "resolved_indices": [0],
    }
    citation_self_edge = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "resolved_indices": [0],
    }

    result = merge_reference_edges(
        [_final_statement(0, references=[self_edge, citation_self_edge])], []
    )

    assert result.statements[0]["references"] == [citation_self_edge]
    assert result.statements[0]["used_by"] == []


def test_multi_target_cleanup_removes_only_self_and_rebuilds_remaining_reverse_link() -> (
    None
):
    reference = {
        "raw": "Theorems 1 and 2",
        "kind": "absolute",
        "resolved_indices": [0, 1],
    }

    result = merge_reference_edges(
        [_final_statement(0, references=[reference]), _final_statement(1)], []
    )

    references = result.statements[0]["references"]
    assert len(references) == 1
    assert references[0]["resolved_index"] == 1
    assert "resolved_indices" not in references[0]
    assert result.statements[1]["used_by"][0]["statement_index"] == 0


def test_overlapping_multi_target_references_dedupe_each_forward_target_once() -> None:
    multi = {
        "raw": "Theorems 2 and 3",
        "kind": "absolute",
        "resolved_indices": [1, 2],
    }
    duplicate = {
        "raw": "Theorem 3 again",
        "kind": "absolute",
        "resolved_indices": [2],
    }

    result = merge_reference_edges(
        [
            _final_statement(0),
            _final_statement(1),
            _final_statement(2),
            _final_statement(3, references=[multi, duplicate]),
        ],
        [],
    )

    references = result.statements[3]["references"]
    assert len(references) == 1
    assert references[0]["resolved_index"] == 1
    assert references[0]["resolved_indices"] == [1, 2]
    assert result.statements[1]["used_by"][0]["statement_index"] == 3
    assert result.statements[2]["used_by"][0]["statement_index"] == 3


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


def test_overlay_rebuilds_reverse_links_once_from_final_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    calls = 0
    original_attach = resolved_graph.attach_used_by_resolved_links

    def spy_attach(
        statements: object,
        entries_by_source: object,
    ) -> None:
        nonlocal calls
        calls += 1
        original_attach(statements, entries_by_source)  # type: ignore[arg-type]

    monkeypatch.setattr(resolved_graph, "attach_used_by_resolved_links", spy_attach)
    result = _project(_tex_result(_mention(source=1, target=target), targets=(target,)))

    assert calls == 1
    assert result.statements[0]["used_by"][0]["statement_index"] == 1


def test_final_publication_detaches_each_retained_payload_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload_reads: dict[int, int] = {}
    original_payload_getter = tex_overlay._ReferenceEntry.payload.fget
    assert original_payload_getter is not None

    def spy_payload(entry: tex_overlay._ReferenceEntry) -> dict[str, object]:
        entry_id = id(entry)
        payload_reads[entry_id] = payload_reads.get(entry_id, 0) + 1
        return original_payload_getter(entry)

    monkeypatch.setattr(
        tex_overlay._ReferenceEntry,
        "payload",
        property(spy_payload),
    )
    caller_owned_candidate = {"index": 1, "evidence": {"labels": ["2"]}}
    retained_multi = {
        "raw": "Theorems 1, 2, and 3",
        "kind": "absolute",
        "resolved_indices": [0, 1, 2],
        "candidate_resolutions": [caller_owned_candidate],
    }
    duplicate = {
        "raw": "Theorem 2 again",
        "kind": "absolute",
        "resolved_index": 1,
    }
    self_only = {
        "raw": "Theorem 3",
        "kind": "absolute",
        "resolved_index": 2,
    }
    citation = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "citation_items": ["AB12"],
        "resolved_index": 0,
    }
    equation = {
        "raw": "Equation (4)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["4"],
    }

    result = merge_reference_edges(
        [
            _final_statement(0),
            _final_statement(1),
            _final_statement(
                2,
                references=[
                    retained_multi,
                    duplicate,
                    self_only,
                    citation,
                    equation,
                ],
            ),
        ],
        [],
    )

    published = result.statements[2]["references"]
    assert len(published) == 3
    assert sum(payload_reads.values()) == len(published)
    assert set(payload_reads.values()) == {1}
    assert published[0]["resolved_indices"] == [0, 1]
    assert published[0]["candidate_resolutions"] == [
        {"index": 1, "evidence": {"labels": ["2"]}}
    ]
    assert result.statements[0]["used_by"][0]["statement_index"] == 2
    assert result.statements[1]["used_by"][0]["statement_index"] == 2

    caller_owned_candidate["evidence"]["labels"].append("changed")
    assert published[0]["candidate_resolutions"] == [
        {"index": 1, "evidence": {"labels": ["2"]}}
    ]


def test_mutating_published_payload_cannot_change_retained_graph() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _final_statement(0),
            _final_statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "target": "1",
                        "kind": "absolute",
                        "resolved_index": 0,
                        "candidate_resolutions": [
                            {"index": 0, "evidence": {"labels": ["1"]}}
                        ],
                    }
                ],
            ),
            _final_statement(2),
        ]
    )

    first = graph.publish()
    first_reference = first[1]["references"][0]
    first_reference["raw"] = "changed"
    first_reference["candidate_resolutions"][0]["evidence"]["labels"].append(  # type: ignore[index, union-attr]
        "changed"
    )
    first[0]["used_by"].clear()

    second = graph.publish()

    assert second[1]["references"][0]["raw"] == "Theorem 1"
    assert second[1]["references"][0]["candidate_resolutions"] == [
        {"index": 0, "evidence": {"labels": ["1"]}}
    ]
    assert second[0]["used_by"][0]["statement_index"] == 1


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
        "equation",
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
        location_method="heading",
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
def test_rejected_proof_decisions_contribute_no_edge(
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

    assert result.decisions[0].decision == "proof_not_accepted"
    assert result.statements[1]["references"] == []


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
