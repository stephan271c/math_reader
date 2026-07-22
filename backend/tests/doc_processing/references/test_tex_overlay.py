from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.references.tex_overlay import (
    TEX_REFERENCE_PROJECTION_POLICY_VERSION,
    TEX_REFERENCE_PROJECTION_SCHEMA_VERSION,
    project_tex_statement_reference_edges,
)
from doc_processing.tex_source.extraction import extract_tex_directory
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


def _span(start: int) -> TexSourceSpan:
    return TexSourceSpan(
        source_file="main.tex",
        char_start=start,
        char_end=start + 10,
        line_start=start + 1,
        line_end=start + 1,
    )


def _tex_statement(index: int, *, statement_type: str | None = None) -> TexStatement:
    return TexStatement(
        tex_id=f"tex-{index}",
        canonical_type=statement_type or ("theorem" if index == 0 else "proposition"),
        environment_name="theorem",
        latex_label=f"statement:{index}",
        display_number=str(index + 1),
        raw_tex=f"Statement {index}",
        span=_span(index * 20),
        source_order=index,
    )


def _target(
    index: int,
    *,
    kind: str = "statement",
    owner_statement_id: str | None = None,
) -> TexReferenceTarget:
    return TexReferenceTarget(
        target_id=f"target-{index}-{kind}",
        target_kind=kind,  # type: ignore[arg-type]
        latex_label=f"statement:{index}" if kind == "statement" else f"eq:{index}",
        display_number=str(index + 1),
        statement_id=(f"tex-{index}" if kind == "statement" else owner_statement_id),
    )


def _mention(
    *,
    source: int,
    target: TexReferenceTarget,
    status: str = "linked",
    owner_kind: str = "statement",
    owner_id: str | None = None,
) -> TexReferenceMention:
    return TexReferenceMention(
        mention_id=f"mention-{source}-{target.target_id}-{owner_kind}",
        owner_kind=owner_kind,  # type: ignore[arg-type]
        owner_id=owner_id or f"tex-{source}",
        raw_tex=rf"\ref{{{target.latex_label}}}",
        command="ref",
        labels=(target.latex_label or "",),
        span=_span(100 + source),
        resolution_status=status,  # type: ignore[arg-type]
        target_ids=(target.target_id,) if status == "linked" else (),
    )


def _tex_result(
    *mentions: TexReferenceMention,
    targets: tuple[TexReferenceTarget, ...],
    proofs: tuple[TexProofCandidate, ...] = (),
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="main.tex",
        reachable_files=("main.tex",),
        alternative_roots=(),
        source_tree_hash="source-hash",
        statements=(_tex_statement(0), _tex_statement(1), _tex_statement(2)),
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
        "type": statement_type or ("theorem" if index == 0 else "proposition"),
        "author_label": author_label or str(index + 1),
        "system_number": None,
        "inferred": False,
        "statement": f"Statement {index}",
        "proof": None,
        "equations": [],
        "references": references or [],
        "index": index,
    }


def test_projects_edge_recomputes_used_by_and_sanitizes_for_app() -> None:
    target = _target(0)
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(_mention(source=1, target=target), targets=(target,)),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    reference = result.statements[1]["references"][0]
    assert reference["resolved_index"] == 0
    assert reference["resolved_type"] == "theorem"
    assert reference["resolved_author_label"] == "1"
    assert reference["resolution_method"] == "tex_source_graph"
    assert reference["resolution_confidence"] == "high"
    assert result.statements[0]["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": r"\ref{statement:0}",
                    "kind": "absolute",
                    "resolved_type": "theorem",
                    "resolved_author_label": "1",
                    "resolution_method": "tex_source_graph",
                    "resolution_confidence": "high",
                }
            ],
        }
    ]
    assert result.totals.newly_projected_edges == 1
    assert result.schema_version == TEX_REFERENCE_PROJECTION_SCHEMA_VERSION
    assert result.policy_version == TEX_REFERENCE_PROJECTION_POLICY_VERSION
    app_payload = AppResolvedStatements.from_pipeline_payload(
        {"statements": list(result.statements)}
    )
    assert app_payload.statement_rows()[1].references == (0,)


def test_corroborates_and_deduplicates_existing_edge() -> None:
    target = _target(0)
    existing = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "resolved_index": 0,
        "resolution_method": "semantic_number",
    }
    duplicate = {**existing, "raw": "the preceding theorem"}
    result = project_tex_statement_reference_edges(
        [
            _final_statement(0),
            _final_statement(1, references=[existing, duplicate]),
            _final_statement(2),
        ],
        tex_result=_tex_result(_mention(source=1, target=target), targets=(target,)),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    assert result.statements[1]["references"] == [existing]
    assert result.totals.corroborated_existing_edges == 1
    assert result.totals.newly_projected_edges == 0


def test_tex_locator_overrides_conflicting_llm_target() -> None:
    target = _target(0)
    conflicting = {
        "raw": "Theorem 1",
        "target": "1",
        "kind": "absolute",
        "resolved_index": 2,
        "resolved_indices": [1, 2],
        "resolved_type": "Proposition",
        "resolved_author_label": "3",
        "resolved_system_number": "3",
        "resolution_method": "semantic_number",
        "resolution_confidence": "low",
        "candidate_resolutions": [{"index": 2}],
        "sub_locator": "(a)",
    }
    result = project_tex_statement_reference_edges(
        [
            _final_statement(0),
            _final_statement(1, references=[conflicting]),
            _final_statement(2),
        ],
        tex_result=_tex_result(_mention(source=1, target=target), targets=(target,)),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    reference = result.statements[1]["references"][0]
    assert reference["raw"] == "Theorem 1"
    assert reference["resolved_index"] == 0
    assert "resolved_indices" not in reference
    assert reference["resolved_type"] == "theorem"
    assert reference["resolved_author_label"] == "1"
    assert "resolved_system_number" not in reference
    assert reference["resolution_method"] == "tex_source_graph_override"
    assert reference["resolution_confidence"] == "high"
    assert "candidate_resolutions" not in reference
    assert "sub_locator" not in reference
    assert result.decisions[0].replaced_final_indices == (2,)
    assert result.totals.conflicts == 1


def test_visible_number_collision_with_different_type_never_rewrites_llm_edge() -> None:
    theorem_target = _target(0)
    definition_edge = {
        "raw": "Definition 1",
        "target": "1",
        "kind": "absolute",
        "resolved_index": 2,
        "resolved_type": "definition",
        "resolution_method": "absolute_target_registry",
        "resolution_confidence": "high",
    }
    result = project_tex_statement_reference_edges(
        [
            _final_statement(0),
            _final_statement(1, references=[definition_edge]),
            _final_statement(2, statement_type="definition", author_label="1"),
        ],
        tex_result=_tex_result(
            _mention(source=1, target=theorem_target), targets=(theorem_target,)
        ),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    references = result.statements[1]["references"]
    assert references[0] == definition_edge
    assert [reference["resolved_index"] for reference in references] == [2, 0]
    assert result.decisions[0].decision == "identity_collision_retained"
    assert result.totals.conflicts == 0
    assert result.totals.newly_projected_edges == 1


@pytest.mark.parametrize(
    ("source_mapping", "target_mapping", "expected"),
    [
        ({0: 0}, True, "source_absent"),
        ({1: 1}, False, "target_absent"),
    ],
)
def test_excludes_missing_source_or_target(
    source_mapping: dict[int, int], target_mapping: bool, expected: str
) -> None:
    target = _target(0)
    mapping = dict(source_mapping)
    if target_mapping:
        mapping[0] = 0
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(_mention(source=1, target=target), targets=(target,)),
        tex_index_to_final_index=mapping,
    )

    assert result.decisions[0].decision == expected
    assert all(not statement["references"] for statement in result.statements)


def test_drops_self_target_and_statement_local_equation() -> None:
    self_target = _target(1)
    equation_target = _target(
        1,
        kind="equation",
        owner_statement_id="tex-0",
    )
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(
            _mention(source=1, target=self_target),
            _mention(source=1, target=equation_target),
            targets=(self_target, equation_target),
        ),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    assert {decision.decision for decision in result.decisions} == {
        "self_target",
        "non_statement_target",
    }
    assert result.totals.self_targets_dropped == 1
    assert result.totals.non_statement_targets_dropped == 1
    assert result.statements[1]["references"] == []
    equation_decision = next(
        decision
        for decision in result.decisions
        if decision.decision == "non_statement_target"
    )
    assert equation_decision.target_kind == "equation"


@pytest.mark.parametrize("status", ["unlinked", "ambiguous"])
def test_drops_unresolved_tex_mentions(status: str) -> None:
    target = _target(0)
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(
            _mention(source=1, target=target, status=status), targets=(target,)
        ),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    assert result.decisions[0].decision == (
        "ambiguous" if status == "ambiguous" else "orphaned"
    )


def test_projects_only_reconciled_owned_proof_edges() -> None:
    target = _target(0)
    proof = TexProofCandidate(
        proof_id="proof-1",
        raw_tex="Proof body",
        span=_span(80),
        source_order=3,
        title="Proof of Proposition 2",
        ownership=ProofOwnershipEvidence(
            association_status="associated",
            association_method="explicit_title_reference",
            owner_statement_id="tex-1",
        ),
    )
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))

    rejected = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=tex_result,
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )
    accepted = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=tex_result,
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
        accepted_proof_ids={proof.proof_id},
    )

    assert rejected.decisions[0].decision == "proof_not_accepted"
    assert accepted.decisions[0].decision == "projected"
    assert accepted.statements[1]["references"][0]["resolved_index"] == 0


def test_rejects_accepted_but_unowned_proof_edge() -> None:
    target = _target(0)
    proof = TexProofCandidate(
        proof_id="proof-unknown",
        raw_tex="Proof body",
        span=_span(80),
        source_order=3,
        title=None,
        ownership=ProofOwnershipEvidence(association_status="unassociated"),
    )
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(
            _mention(
                source=1,
                target=target,
                owner_kind="proof",
                owner_id=proof.proof_id,
            ),
            targets=(target,),
            proofs=(proof,),
        ),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
        accepted_proof_ids={proof.proof_id},
    )

    assert result.decisions[0].decision == "proof_unowned"
    assert result.statements[1]["references"] == []


def test_reindexing_uses_final_union_indices() -> None:
    target = _target(0)
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(_mention(source=1, target=target), targets=(target,)),
        tex_index_to_final_index={0: 1, 1: 2},
    )

    assert result.statements[2]["references"][0]["resolved_index"] == 1
    assert result.statements[1]["used_by"][0]["statement_index"] == 2


def test_multiple_edges_cycles_and_duplicate_mentions_are_deterministic() -> None:
    target_zero = _target(0)
    target_one = _target(1)
    duplicate = replace(
        _mention(source=1, target=target_zero),
        mention_id="mention-duplicate",
        span=_span(130),
    )
    result = project_tex_statement_reference_edges(
        [_final_statement(0), _final_statement(1), _final_statement(2)],
        tex_result=_tex_result(
            _mention(source=1, target=target_zero),
            duplicate,
            _mention(source=0, target=target_one),
            targets=(target_zero, target_one),
        ),
        tex_index_to_final_index={0: 0, 1: 1, 2: 2},
    )

    assert [row.decision for row in result.decisions] == [
        "projected",
        "projected",
        "corroborated",
    ]
    assert [ref["resolved_index"] for ref in result.statements[0]["references"]] == [1]
    assert [ref["resolved_index"] for ref in result.statements[1]["references"]] == [0]
    assert result.statements[0]["used_by"][0]["statement_index"] == 1
    assert result.statements[1]["used_by"][0]["statement_index"] == 0


@pytest.mark.parametrize(
    "mapping",
    [
        {0: 3},
        {3: 0},
        {0: True},
        {0: 0, 1: 0},
    ],
)
def test_invalid_mapping_fails_loudly(mapping: dict[int, int]) -> None:
    with pytest.raises(ValueError):
        project_tex_statement_reference_edges(
            [_final_statement(0), _final_statement(1), _final_statement(2)],
            tex_result=_tex_result(targets=()),
            tex_index_to_final_index=mapping,
        )


def test_unknown_linked_target_fails_loudly() -> None:
    target = _target(0)
    mention = replace(
        _mention(source=1, target=target),
        target_ids=("missing-target",),
    )
    with pytest.raises(ValueError, match="unknown target"):
        project_tex_statement_reference_edges(
            [_final_statement(0), _final_statement(1), _final_statement(2)],
            tex_result=_tex_result(mention, targets=(target,)),
            tex_index_to_final_index={0: 0, 1: 1, 2: 2},
        )


def test_unknown_target_and_proof_owner_fail_before_admission_filters() -> None:
    target = _target(0)
    unknown_target = replace(
        _mention(source=1, target=target, status="unlinked"),
        target_ids=("missing-target",),
    )
    with pytest.raises(ValueError, match="unknown targets"):
        project_tex_statement_reference_edges(
            [_final_statement(0), _final_statement(1), _final_statement(2)],
            tex_result=_tex_result(unknown_target, targets=(target,)),
            tex_index_to_final_index={0: 0, 1: 1, 2: 2},
        )

    unknown_proof = replace(
        _mention(source=1, target=target),
        owner_kind="proof",
        owner_id="missing-proof",
    )
    with pytest.raises(ValueError, match="unknown owner"):
        project_tex_statement_reference_edges(
            [_final_statement(0), _final_statement(1), _final_statement(2)],
            tex_result=_tex_result(unknown_proof, targets=(target,)),
            tex_index_to_final_index={0: 0, 1: 1, 2: 2},
        )


def test_1607_proposition_proof_projects_theorem_edge_to_final_union_indices() -> None:
    source_root = (
        Path(__file__).resolve().parents[4]
        / "data"
        / "101-200"
        / "2012.40012"
        / "2012.40012_source"
    )
    tex_result = extract_tex_directory(source_root)
    statement_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    proof_by_id = {proof.proof_id: proof for proof in tex_result.proof_candidates}
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    regression_mention = next(
        mention
        for mention in tex_result.reference_mentions
        if mention.owner_kind == "proof"
        and mention.raw_tex == r"\ref{asc}"
        and proof_by_id[mention.owner_id].ownership.owner_statement_id is not None
    )
    owner_id = proof_by_id[regression_mention.owner_id].ownership.owner_statement_id
    assert owner_id is not None
    source_tex_index = statement_index_by_id[owner_id]
    target = target_by_id[regression_mention.target_ids[0]]
    assert target.statement_id is not None
    target_tex_index = statement_index_by_id[target.statement_id]
    assert tex_result.statements[source_tex_index].canonical_type == "proposition"
    assert tex_result.statements[target_tex_index].canonical_type == "theorem"

    final_statements = [_final_statement(0, statement_type="remark")]
    for final_index, statement in enumerate(tex_result.statements, start=1):
        final_statements.append(
            {
                "type": statement.canonical_type,
                "author_label": statement.display_number,
                "system_number": str(final_index + 1),
                "inferred": False,
                "statement": statement.raw_tex,
                "proof": None,
                "equations": [],
                "references": [],
                "index": final_index,
            }
        )
    mapping = {
        tex_index: tex_index + 1 for tex_index in range(len(tex_result.statements))
    }
    result = project_tex_statement_reference_edges(
        final_statements,
        tex_result=tex_result,
        tex_index_to_final_index=mapping,
        accepted_proof_ids={regression_mention.owner_id},
    )

    decision = next(
        row
        for row in result.decisions
        if row.mention_id == regression_mention.mention_id
    )
    assert decision.decision == "projected"
    assert decision.source_final_index == source_tex_index + 1
    assert decision.target_final_index == target_tex_index + 1
    assert (
        result.statements[source_tex_index + 1]["references"][0]["resolved_index"]
        == target_tex_index + 1
    )
