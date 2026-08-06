from __future__ import annotations

from dataclasses import replace
from inspect import Parameter, signature
import math

import pytest

import doc_processing.reconciliation.reconciler as reconciler_module
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.matching.content import (
    ContentGateThresholds,
    ContentMatchScores,
    PreparedStatementContent,
)
from doc_processing.references.resolver import resolve_references
from doc_processing.reconciliation import (
    MergedRowRecoveryDecision,
    MergedRowSegmentEvidence,
    ReconciliationPolicy,
    ReconciliationResult,
    reconcile_statements,
)
from doc_processing.reconciliation._state import (
    _StatementState,
    _TexRow,
    _require_link_decision,
)
from doc_processing.tex_source import TexSourceDiagnostic
from doc_processing.tex_source.rendered_text import (
    build_rendered_tex_matching_projection,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement as _llm,
    tex_proof as _proof,
    tex_result as _tex,
    tex_statement as _statement,
)


def _merged_segment(
    tex_id: str,
    start: int,
    end: int,
    role: str,
) -> MergedRowSegmentEvidence:
    return MergedRowSegmentEvidence(
        tex_id=tex_id,
        tex_label="7.7",
        tex_type="remark",
        start_offset=start,
        end_offset=end,
        role=role,  # type: ignore[arg-type]
    )


def _merged_decision(
    segments: tuple[MergedRowSegmentEvidence, ...],
    *,
    action: str = "split_recovered",
    owner_offsets: tuple[int, int] | None = None,
) -> MergedRowRecoveryDecision:
    return MergedRowRecoveryDecision(
        llm_stable_id="part.json#0",
        llm_label="7.7",
        llm_type="remark",
        llm_start_offset=0,
        llm_end_offset=100,
        action=action,  # type: ignore[arg-type]
        evidence="fixture",
        reason="fixture",
        segments=segments,
        owner_start_offset=owner_offsets[0] if owner_offsets else None,
        owner_end_offset=owner_offsets[1] if owner_offsets else None,
    )


def test_reconciliation_reuses_extraction_rendered_matching_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Every compact metric space is complete."
    markdown = f"# Theorem 1\n{statement_text}"
    tex_result = _tex((_statement(0, statement_text, display_number="1"),))
    tex_result = replace(
        tex_result,
        rendered_matching_projection=build_rendered_tex_matching_projection(tex_result),
    )

    def reject_rebuild(_tex_result: object) -> object:
        raise AssertionError("reconciliation rebuilt prepared TeX matching text")

    monkeypatch.setattr(
        reconciler_module,
        "build_rendered_tex_matching_projection",
        reject_rebuild,
    )

    result = reconcile_statements(
        [_llm(statement_text, 0, author_label="1")],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (
                markdown.index(statement_text),
                markdown.index(statement_text) + len(statement_text),
            )
        },
    )

    assert result.tex_to_final_index == ((0, 0),)


def test_recovery_insertion_renumbers_and_maps_every_final_row() -> None:
    first = "Every compact metric space is complete."
    middle = "Every continuous function on a compact set is uniformly continuous."
    last = "Every finite metric space is compact."
    markdown = f"# Theorem 1\n{first}\n# Theorem 2\n{middle}\n# Theorem 3\n{last}"
    first_start = markdown.index(first)
    last_start = markdown.index(last)
    result = reconcile_statements(
        [
            _llm(
                first,
                0,
                references=[
                    {
                        "raw": "the later result",
                        "kind": "absolute",
                        "citation": None,
                        "target": "2",
                    }
                ],
            ),
            _llm(last, 1),
        ],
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
    assert result.statements[0]["references"][0]["target_identity"] == {
        "namespace": "chunk_system_number",
        "source_part": "part.json",
        "source_statement_index": 0,
        "source_system_number": "2",
        "status": "resolved",
        "statement_index": 2,
    }
    resolved = resolve_references(
        result.statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )
    reference = resolved.statements[0]["references"][0]
    assert reference["resolved_index"] == 2
    assert reference["resolution_method"] == "exact_remapped_target"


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
    assert result.link_decisions[0].outcome == "unlinked"
    assert result.body_repair_decisions == ()
    assert result.tex_to_final_index == ()
    assert result.statement_locations == ()


def test_no_tex_reconciliation_does_not_build_ocr_location_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Every compact metric space is complete."
    index_builds = 0

    def count_index_build(_markdown_text: str) -> None:
        nonlocal index_builds
        index_builds += 1

    monkeypatch.setattr(
        "doc_processing.reconciliation.reconciler.build_ocr_location_index",
        count_index_build,
    )

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=None,
        llm_spans={0: (0, len(text))},
    )

    assert index_builds == 0
    assert [statement["statement"] for statement in result.statements] == [text]


def test_post_link_phase_rejects_a_row_without_its_link_decision() -> None:
    statement = _statement(0, "Every compact metric space is complete.")
    normalized = PreparedStatementContent.from_text(statement.raw_tex)
    row = _TexRow(
        position=0,
        statement=statement,
        matching_text=statement.raw_tex,
        display_text=None,
        display_status=None,
        normalized=normalized,
        decision=_StatementState(
            tex_index=0,
            tex_id=statement.tex_id,
            decision="unmatched",
            final_index=None,
            llm_index=None,
            method=None,
            canonical_type=statement.canonical_type,
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="statement body repair requires a link decision.*s0",
    ):
        _require_link_decision(row, phase="statement body repair")


def test_reconciliation_defaults_matcher_diagnostics_to_disabled() -> None:
    text = "Every compact metric space has a finite epsilon net."

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
    )
    enabled = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        collect_matcher_diagnostics=True,
    )

    assert result.statement_link_diagnostics is None
    assert enabled.statement_link_diagnostics is not None
    assert result == enabled
    assert result.link_decisions == enabled.link_decisions
    assert result.statements == enabled.statements


def test_reconciliation_routes_positioned_tex_to_trusted_assignment() -> None:
    text = "Every compact metric space has a finite epsilon net."

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        collect_matcher_diagnostics=True,
    )

    assert result.statement_link_diagnostics is not None
    assert result.statement_link_diagnostics.order_disposition == "trusted_monotonic"


def test_reconciliation_routes_positionless_tex_to_order_independent_assignment() -> (
    None
):
    text = "Every compact metric space has a finite epsilon net."
    statement = replace(_statement(0, text), document_position=None)

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((statement,)),
        collect_matcher_diagnostics=True,
    )

    assert result.statement_link_diagnostics is not None
    assert result.statement_link_diagnostics.order_disposition == (
        "untrusted_order_independent"
    )


def test_reconciliation_routes_order_breaking_source_diagnostic_independently() -> None:
    text = "Every compact metric space has a finite epsilon net."
    tex_result = replace(
        _tex((_statement(0, text),)),
        diagnostics=(
            TexSourceDiagnostic(
                code="root_fallback",
                message="Fixture used a fallback root.",
            ),
        ),
    )

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=tex_result,
        collect_matcher_diagnostics=True,
    )

    assert result.statement_link_diagnostics is not None
    assert result.statement_link_diagnostics.order_disposition == (
        "untrusted_order_independent"
    )


def test_typed_llm_input_is_preserved_when_tex_is_missing() -> None:
    text = "Every compact metric space has a finite epsilon net."
    source = FlattenedStatement.from_payload(
        {
            "type": "Theorem",
            "author_label": "Author 1",
            "system_number": "1",
            "inferred": True,
            "statement": text,
            "proof": "A retained proof.",
            "equations": ["x = y"],
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": "L1",
                    "target": "1",
                }
            ],
            "index": 0,
            "part_file": "part-7.json",
            "part_statement_index": 3,
        }
    )

    result = reconcile_statements([source], markdown_text=text, tex_result=None)

    assert result.statements == (source.to_payload(),)


def test_nullable_source_system_number_is_finalized_without_tex() -> None:
    text = "Every compact metric space has a finite epsilon net."
    source = FlattenedStatement.from_payload(
        {
            "type": "Theorem",
            "author_label": None,
            "system_number": None,
            "inferred": False,
            "statement": text,
            "proof": None,
            "equations": [],
            "references": [],
            "index": 0,
            "part_file": "part.json",
            "part_statement_index": 0,
        }
    )

    assert source.system_number is None
    result = reconcile_statements([source], markdown_text=text, tex_result=None)
    assert result.statements[0]["system_number"] == "1"


def test_nullable_source_numbers_are_finalized_when_tex_recovery_inserts_a_row() -> (
    None
):
    first = "Every compact metric space is complete."
    middle = "Every continuous function on a compact set is uniformly continuous."
    last = "Every finite metric space is compact."
    markdown = f"# Theorem 1\n{first}\n# Theorem 2\n{middle}\n# Theorem 3\n{last}"

    def source(text: str, index: int) -> FlattenedStatement:
        return FlattenedStatement.from_payload(
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": None,
                "inferred": False,
                "statement": text,
                "proof": None,
                "equations": [],
                "references": [],
                "index": index,
                "part_file": "part.json",
                "part_statement_index": index,
            }
        )

    result = reconcile_statements(
        [source(first, 0), source(last, 1)],
        markdown_text=markdown,
        tex_result=_tex(
            (
                _statement(0, first, display_number="1"),
                _statement(1, middle, display_number="2"),
                _statement(2, last, display_number="3"),
            )
        ),
        llm_spans={
            0: (markdown.index(first), markdown.index(first) + len(first)),
            1: (markdown.index(last), markdown.index(last) + len(last)),
        },
    )

    assert [item["system_number"] for item in result.statements] == ["1", "2", "3"]


def test_result_rejects_nullable_final_system_number() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements([_llm(text, 0)], markdown_text=text, tex_result=None)
    malformed = dict(result.statements[0])
    malformed["system_number"] = None

    with pytest.raises(ValueError, match="inconsistent system numbers"):
        replace(result, statements=(malformed,))  # type: ignore[arg-type]


def test_result_requires_identity_decisions_as_a_structural_field() -> None:
    parameters = signature(ReconciliationResult).parameters
    identity_parameter = parameters["statement_identity_decisions"]

    assert identity_parameter.default is Parameter.empty
    assert "tex_to_final_index" not in parameters


def test_result_rejects_missing_or_extra_identity_coverage() -> None:
    first = "Every compact metric space has a finite epsilon net."
    second = "Every finite metric space is compact."
    result = reconcile_statements(
        [_llm(first, 0), _llm(second, 1)],
        markdown_text=f"{first}\n{second}",
        tex_result=None,
    )

    with pytest.raises(ValueError, match="cover the union exactly once"):
        replace(result, statement_identity_decisions=())
    with pytest.raises(ValueError, match="cover the union exactly once"):
        replace(
            result,
            statement_identity_decisions=(result.statement_identity_decisions[0],),
        )
    with pytest.raises(ValueError, match="cover the union exactly once"):
        replace(
            result,
            statement_identity_decisions=(
                *result.statement_identity_decisions,
                result.statement_identity_decisions[-1],
            ),
        )


def test_result_rejects_mistyped_reordered_or_duplicate_identities() -> None:
    first = "Every compact metric space has a finite epsilon net."
    second = "Every finite metric space is compact."
    result = reconcile_statements(
        [_llm(first, 0), _llm(second, 1)],
        markdown_text=f"{first}\n{second}",
        tex_result=None,
    )
    identities = result.statement_identity_decisions

    with pytest.raises(ValueError, match="cover the union exactly once"):
        replace(result, statement_identity_decisions=(object(), identities[1]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of final statement order"):
        replace(result, statement_identity_decisions=tuple(reversed(identities)))
    with pytest.raises(ValueError, match="LLM identities must be unique"):
        replace(
            result,
            statement_identity_decisions=(
                identities[0],
                replace(identities[1], llm_stable_id=identities[0].llm_stable_id),
            ),
        )


def test_result_rejects_published_type_or_label_disagreement() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0, statement_type="Theorem", author_label="4.5")],
        markdown_text=text,
        tex_result=None,
    )
    statement = dict(result.statements[0])

    with pytest.raises(ValueError, match="published statement identity disagrees"):
        replace(result, statements=({**statement, "type": "Lemma"},))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="published statement identity disagrees"):
        replace(result, statements=({**statement, "author_label": "4.6"},))  # type: ignore[arg-type]


def test_empty_result_with_empty_identity_coverage_remains_valid() -> None:
    result = ReconciliationResult(
        statements=(),
        statement_text_origins=(),
        link_decisions=(),
        body_repair_decisions=(),
        proof_decisions=(),
        statement_identity_decisions=(),
    )

    assert result.statements == ()
    assert result.statement_identity_decisions == ()


def test_production_result_paths_publish_complete_identity_coverage() -> None:
    text = "Every compact metric space has a finite epsilon net."
    source = _llm(text, 0, statement_type="Theorem", author_label="4.5")
    without_tex = reconcile_statements([source], markdown_text=text, tex_result=None)
    with_tex = reconcile_statements(
        [source],
        markdown_text=text,
        tex_result=_tex((_statement(0, text, display_number="4.5"),)),
    )

    for result in (without_tex, with_tex):
        assert len(result.statement_identity_decisions) == len(result.statements) == 1
        identity = result.statement_identity_decisions[0]
        assert identity.canonical_type == "theorem"
        assert identity.canonical_author_label == result.statements[0]["author_label"]


def test_result_rejects_tex_identity_absent_from_link_decisions() -> None:
    text = "Every compact metric space has a finite epsilon net."
    markdown = f"# Theorem 1\n{text}"
    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, text, display_number="1"),)),
    )
    identity = result.statement_identity_decisions[0]

    with pytest.raises(
        ValueError,
        match="reconciled TeX identity is absent from statement decisions",
    ):
        replace(
            result,
            statement_identity_decisions=(replace(identity, tex_id="missing-tex"),),
        )


def test_result_rejects_linked_identity_llm_disagreement() -> None:
    first = "Every compact metric space has a finite epsilon net."
    second = "Every finite metric space is compact."
    markdown = f"{first}\n{second}"
    result = reconcile_statements(
        [_llm(first, 0), _llm(second, 1)],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, first), _statement(1, second))),
        llm_spans={
            0: (0, len(first)),
            1: (len(first) + 1, len(markdown)),
        },
    )
    first_identity, second_identity = result.statement_identity_decisions
    first_eligibility = first_identity.correction_eligibility
    second_eligibility = second_identity.correction_eligibility
    assert first_eligibility is not None
    assert second_eligibility is not None

    with pytest.raises(
        ValueError,
        match="reconciled linked identity disagrees with statement decision",
    ):
        replace(
            result,
            statement_identity_decisions=(
                replace(
                    first_identity,
                    tex_id=second_identity.tex_id,
                    correction_eligibility=replace(
                        first_eligibility,
                        tex_id=second_identity.tex_id,
                    ),
                ),
                replace(
                    second_identity,
                    tex_id=first_identity.tex_id,
                    correction_eligibility=replace(
                        second_eligibility,
                        tex_id=first_identity.tex_id,
                    ),
                ),
            ),
        )


@pytest.mark.parametrize(
    "span",
    [
        (-1, 4),
        (4, 3),
        (3, 3),
        (0, 10_000),
        (False, 4),
        (0, True),
        [0, 4],
    ],
)
def test_reconciliation_rejects_invalid_span_transport(span: object) -> None:
    text = "Every compact metric space has a finite epsilon net."

    with pytest.raises(ValueError, match="invalid LLM statement span"):
        reconcile_statements(
            [_llm(text, 0)],
            markdown_text=text,
            tex_result=None,
            llm_spans={0: span},  # type: ignore[dict-item]
        )


def test_reconciliation_rejects_unknown_span_identity() -> None:
    text = "Every compact metric space has a finite epsilon net."

    with pytest.raises(ValueError, match="unknown indices"):
        reconcile_statements(
            [_llm(text, 0)],
            markdown_text=text,
            tex_result=None,
            llm_spans={1: (0, len(text))},
        )


def test_reconciliation_rejects_noncontiguous_llm_indices_at_admission() -> None:
    text = "Every compact metric space has a finite epsilon net."

    with pytest.raises(ValueError, match="contiguous and zero-based"):
        reconcile_statements(
            [_llm(text, 1)],
            markdown_text=text,
            tex_result=None,
        )


def test_policy_default_content_gates_preserve_current_thresholds() -> None:
    policy = ReconciliationPolicy()

    assert policy.statement_location_gate == ContentGateThresholds(1, 0.94, 0.90, 0.84)
    assert policy.proof_gate == ContentGateThresholds(1, 0.92, 0.88, 0.80)


def test_content_gate_accepts_only_scores_meeting_every_threshold() -> None:
    gate = ContentGateThresholds(8, 0.80, 0.70, 0.70)
    passing = ContentMatchScores(8, 0.80, 0.70, 0.70)

    assert gate.accepts(passing) is True
    assert gate.accepts(replace(passing, overlap_count=7)) is False
    assert gate.accepts(replace(passing, multiset_recall=0.79)) is False
    assert gate.accepts(replace(passing, multiset_precision=0.69)) is False
    assert gate.accepts(replace(passing, ordered_similarity=0.69)) is False


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("location_max_length_ratio", math.inf, "length ratios"),
        ("proof_min_length_ratio", -1.0, "length ratios"),
    ],
)
def test_policy_rejects_invalid_length_ratio_boundaries(
    field: str, value: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ReconciliationPolicy(**{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        ("location_min_length_ratio", "location_max_length_ratio"),
        ("proof_min_length_ratio", "proof_max_length_ratio"),
    ],
)
def test_policy_rejects_inverted_length_bounds(minimum: str, maximum: str) -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        ReconciliationPolicy(**{minimum: 2.0, maximum: 1.0})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("min_overlap", 0, "overlap"),
        ("min_overlap", -1, "overlap"),
        ("min_overlap", True, "overlap"),
        ("min_overlap", 2.5, "overlap"),
        ("min_recall", -0.01, "similarities"),
        ("min_precision", 1.01, "similarities"),
        ("min_order", math.nan, "similarities"),
        ("min_order", math.inf, "similarities"),
    ],
)
def test_content_gate_rejects_invalid_thresholds_once(
    field: str, value: object, message: str
) -> None:
    values: dict[str, object] = {
        "min_overlap": 1,
        "min_recall": 0.8,
        "min_precision": 0.7,
        "min_order": 0.6,
    }
    values[field] = value

    with pytest.raises(ValueError, match=message):
        ContentGateThresholds(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("sizes", [(), (2,), (4, True), (4, 3.5)])
def test_policy_rejects_invalid_edge_ngrams(sizes: tuple[object, ...]) -> None:
    with pytest.raises(ValueError, match="n-gram"):
        ReconciliationPolicy(edge_ngram_sizes=sizes)  # type: ignore[arg-type]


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
    with pytest.raises(ValueError, match="incomplete evidence"):
        replace(
            result,
            link_decisions=(replace(result.link_decisions[0], llm_stable_id=None),),
        )
    with pytest.raises(ValueError, match="incomplete evidence"):
        replace(
            result,
            link_decisions=(
                replace(result.link_decisions[0], correction_eligibility=None),
            ),
        )
    with pytest.raises(ValueError, match="cover every linked pair"):
        replace(result, body_repair_decisions=())
    with pytest.raises(ValueError, match="owner identity"):
        replace(
            result,
            proof_decisions=(
                replace(
                    result.proof_decisions[0],
                    ownership=replace(
                        result.proof_decisions[0].ownership,
                        owner_statement_id="wrong",
                    ),
                ),
            ),
        )
    with pytest.raises(ValueError, match="owner final index"):
        replace(
            result,
            proof_decisions=(
                replace(result.proof_decisions[0], owner_final_index=None),
            ),
        )


def test_merged_row_decision_accepts_typed_multi_and_single_partitions() -> None:
    multi = _merged_decision(
        (
            _merged_segment("owner", 10, 30, "owner"),
            _merged_segment("recovered", 40, 70, "recovered"),
        )
    )
    single = _merged_decision(
        (_merged_segment("recovered", 40, 70, "recovered"),),
        owner_offsets=(5, 35),
    )

    assert multi.action == "split_recovered"
    assert single.owner_start_offset == 5


@pytest.mark.parametrize(
    ("segments", "action", "owner_offsets", "message"),
    [
        (
            (
                _merged_segment("recovered", 40, 70, "recovered"),
                _merged_segment("owner", 10, 30, "owner"),
            ),
            "split_recovered",
            None,
            "ordered and disjoint",
        ),
        (
            (
                _merged_segment("owner", 10, 50, "owner"),
                _merged_segment("recovered", 40, 70, "recovered"),
            ),
            "split_recovered",
            None,
            "ordered and disjoint",
        ),
        (
            (
                _merged_segment("first", 10, 30, "recovered"),
                _merged_segment("second", 40, 70, "recovered"),
            ),
            "split_recovered",
            None,
            "exactly one typed owner",
        ),
        (
            (
                _merged_segment("first", 10, 30, "owner"),
                _merged_segment("second", 40, 70, "owner"),
            ),
            "split_recovered",
            None,
            "exactly one typed owner",
        ),
        (
            (_merged_segment("only", 40, 70, "owner"),),
            "split_recovered",
            (5, 35),
            "external owner",
        ),
        (
            (_merged_segment("candidate", 40, 70, "recovered"),),
            "abstained",
            None,
            "invalid roles",
        ),
    ],
)
def test_merged_row_decision_rejects_invalid_partition_contracts(
    segments: tuple[MergedRowSegmentEvidence, ...],
    action: str,
    owner_offsets: tuple[int, int] | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _merged_decision(
            segments,
            action=action,
            owner_offsets=owner_offsets,
        )
