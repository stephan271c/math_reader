from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

import doc_processing.extraction.region_enrichment as region_enrichment_module
from doc_processing.extraction.contracts import (
    ExtractionStageResult,
    StatementPipelineConfig,
)
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
)
from doc_processing.extraction.region_enrichment import (
    BaseReferenceGraphStageResult,
    GeometryEnrichmentStageResult,
    StatementPublicationStageResult,
    StructuralReconciliationStageResult,
    TexReferenceProjectionStageResult,
    run_base_reference_graph_stage,
    run_geometry_enrichment_stage,
    run_statement_publication_stage,
    run_structural_reconciliation_stage,
    run_tex_reference_projection_stage,
)
from doc_processing.extraction.statement_pipeline import (
    run_post_extraction_pipeline_async,
)
from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.references.resolved_graph import ResolvedReferenceGraph
from doc_processing.references.stats import ResolutionStats
from doc_processing.tex_source.contracts import TexStatementDisplayProjection
from tests.app.ingestion.tex_source.scenarios import (
    _reconciliation_summary,
    _tex_result,
)
from tests.doc_processing.references.tex_overlay_scenarios import (
    final_statement as _final_statement,
    reconciliation_result as _reconciliation,
    reference_mention as _mention,
    reference_target as _target,
    tex_extraction_result as _overlay_tex_result,
)
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _normalized_payload,
    _ocr_block,
    _pdf_backed_layout_context,
    _statement_payload,
    build_test_extraction_stage_result,
)
from tests.doc_processing.reconciliation.scenarios import (
    tex_result as reconciliation_tex_result,
    tex_statement as reconciliation_tex_statement,
)


_STAGES = (
    "structural_reconciliation",
    "geometry_enrichment",
    "base_reference_graph",
    "tex_reference_projection",
    "statement_publication",
)


class _Observer:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, record: StatementPipelineTelemetryRecord) -> None:
        self.events.append(asdict(record))


def _base_stage(
    *,
    tex_result: object,
    final_statements: tuple[dict[str, object], ...],
) -> BaseReferenceGraphStageResult:
    geometry = _geometry_stage(
        tex_result=tex_result,
        final_statements=final_statements,
    )
    return BaseReferenceGraphStageResult(
        geometry=geometry,
        graph=ResolvedReferenceGraph.from_payloads(final_statements),
        stats=ResolutionStats(),
        location_evidence_by_index={
            statement["index"]: (None, None) for statement in final_statements
        },
        bbox_index_loaded=False,
    )


def _geometry_stage(
    *,
    tex_result: object,
    final_statements: tuple[dict[str, object], ...],
) -> GeometryEnrichmentStageResult:
    reconciliation = _reconciliation(
        tex_result,  # type: ignore[arg-type]
        final_statements=final_statements,
    )
    structural = StructuralReconciliationStageResult(
        extraction=ExtractionStageResult(
            summary={
                "provider": "fixture",
                "model": "test",
                "prompt_file": "test",
                "processed": 0,
                "skipped": 0,
                "errors": 0,
            },
            parts=(),
        ),
        reconciliation=reconciliation,
        statements=reconciliation.statements,
        statement_source_scopes={},
        parts_processed=1,
        parts_skipped=0,
    )
    return GeometryEnrichmentStageResult(
        structural=structural,
        statements=cast(Any, reconciliation.statements),
        highlighted_statements=0,
        statement_span_counts={},
        proof_span_counts={},
    )


def _install_stage_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: str = "no_tex",
    fail_stage: str | None = None,
) -> dict[str, int]:
    counts = dict.fromkeys(_STAGES, 0)

    def stage_result(stage: str, value: object) -> object:
        counts[stage] += 1
        if stage == fail_stage:
            raise RuntimeError(f"injected {stage} failure")
        return value

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline."
        "run_structural_reconciliation_stage",
        lambda extraction, *args, **kwargs: stage_result(
            "structural_reconciliation",
            SimpleNamespace(extraction=extraction, statements=()),
        ),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_geometry_enrichment_stage",
        lambda *args, **kwargs: stage_result(
            "geometry_enrichment",
            SimpleNamespace(statements=()),
        ),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_base_reference_graph_stage",
        lambda *args, **kwargs: stage_result(
            "base_reference_graph",
            SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline."
        "run_tex_reference_projection_stage",
        lambda *args, **kwargs: stage_result(
            "tex_reference_projection",
            SimpleNamespace(outcome=outcome),
        ),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_statement_publication_stage",
        lambda *args, **kwargs: stage_result(
            "statement_publication",
            SimpleNamespace(
                enrichment={"publication_outcome": outcome},
                resolved_statements={"statements": [], "summary": {}},
                reconciliation_summary=_reconciliation_summary(
                    projection=outcome != "no_tex"
                ),
            ),
        ),
    )
    return counts


@pytest.mark.parametrize("fail_stage", _STAGES)
async def test_stage_failure_is_precise_and_does_not_repeat_prior_work(
    monkeypatch: pytest.MonkeyPatch,
    fail_stage: str,
) -> None:
    observer = _Observer()
    counts = _install_stage_fakes(monkeypatch, fail_stage=fail_stage)
    extraction = build_test_extraction_stage_result(
        "One statement.",
        [_normalized_payload(source_file="chunk_001.md", response=[])],
    )

    with pytest.raises(RuntimeError, match=f"injected {fail_stage} failure"):
        await run_post_extraction_pipeline_async(
            document_id="doc",
            markdown_text="One statement.",
            layout_context=cast(PdfBackedDocumentLayoutContext, object()),
            config=StatementPipelineConfig(),
            extraction=extraction,
            observer=observer,
        )

    failed_position = _STAGES.index(fail_stage)
    assert [counts[stage] for stage in _STAGES] == [
        1 if position <= failed_position else 0
        for position, _stage in enumerate(_STAGES)
    ]
    precise_failures = [
        event
        for event in observer.events
        if event["status"] == "failed" and event["stage"] != "extraction_pipeline"
    ]
    assert [(event["stage"], event["status"]) for event in precise_failures] == [
        (fail_stage, "failed")
    ]
    assert counts["statement_publication"] == (
        1 if fail_stage == "statement_publication" else 0
    )


@pytest.mark.parametrize(
    "outcome",
    [
        "full_tex_projection",
        "degraded_tex_projection",
        "base_graph_fallback",
        "no_tex",
    ],
)
async def test_publication_mode_is_carried_once_through_the_typed_stages(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    observer = _Observer()
    counts = _install_stage_fakes(monkeypatch, outcome=outcome)
    extraction = build_test_extraction_stage_result(
        "One statement.",
        [_normalized_payload(source_file="chunk_001.md", response=[])],
    )

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text="One statement.",
        layout_context=cast(PdfBackedDocumentLayoutContext, object()),
        config=StatementPipelineConfig(),
        extraction=extraction,
        observer=observer,
        tex_result=_tex_result() if outcome != "no_tex" else None,
    )

    assert counts == dict.fromkeys(_STAGES, 1)
    assert result.to_payload()["enrichment"]["publication_outcome"] == outcome
    pipeline_projection_events = [
        event
        for event in observer.events
        if event["stage"] == StatementTelemetryStage.TEX_REFERENCE_PROJECTION
    ]
    assert [event["status"] for event in pipeline_projection_events] == ["started"]
    assert (
        len(
            [
                event
                for event in observer.events
                if event["stage"] == StatementTelemetryStage.STATEMENT_PUBLICATION
                and event["status"] == "completed"
            ]
        )
        == 1
    )


def test_all_conflicts_publish_untouched_base_graph_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(0)
    tex_result = _overlay_tex_result(
        _mention(source=1, target=target),
        targets=(target,),
    )
    final_statements = (
        _final_statement(0, statement_type="Remark"),
        _final_statement(1),
        _final_statement(2),
    )
    base = _base_stage(tex_result=tex_result, final_statements=final_statements)
    baseline = base.graph.publish()

    projection = run_tex_reference_projection_stage(base, tex_result=tex_result)

    assert isinstance(projection, TexReferenceProjectionStageResult)
    assert projection.outcome == "base_graph_fallback"
    assert projection.publication_graph is base.graph
    assert projection.decisions[0].decision == "target_identity_conflict"
    assert base.graph.publish() == baseline

    publish_calls = 0
    original_publish = ResolvedReferenceGraph.publish

    def spy_publish(graph: ResolvedReferenceGraph):
        nonlocal publish_calls
        publish_calls += 1
        return original_publish(graph)

    monkeypatch.setattr(ResolvedReferenceGraph, "publish", spy_publish)
    publication = run_statement_publication_stage(projection, document_id="doc")

    assert publish_calls == 1
    assert publication.outcome == "base_graph_fallback"
    assert publication.reconciliation_summary.reference_projection_outcome == (
        "base_graph_fallback"
    )
    assert [
        statement["references"]
        for statement in publication.resolved_statements["statements"]
    ] == [statement["references"] for statement in baseline]


def test_mixed_valid_and_conflicting_edges_use_one_degraded_projection_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conflicting_target = _target(0)
    valid_target = _target(2)
    tex_result = _overlay_tex_result(
        _mention(
            source=1,
            target=conflicting_target,
            mention_id="conflicting",
        ),
        _mention(source=1, target=valid_target, mention_id="valid"),
        targets=(conflicting_target, valid_target),
    )
    final_statements = (
        _final_statement(0, statement_type="Remark"),
        _final_statement(1),
        _final_statement(2),
    )
    base = _base_stage(tex_result=tex_result, final_statements=final_statements)
    baseline = base.graph.publish()
    copy_calls = 0
    original_owned_copy = ResolvedReferenceGraph.owned_copy

    def counted_owned_copy(graph: ResolvedReferenceGraph) -> ResolvedReferenceGraph:
        nonlocal copy_calls
        copy_calls += 1
        return original_owned_copy(graph)

    monkeypatch.setattr(ResolvedReferenceGraph, "owned_copy", counted_owned_copy)

    projection = run_tex_reference_projection_stage(base, tex_result=tex_result)

    assert copy_calls == 1
    assert projection.outcome == "degraded_tex_projection"
    assert projection.publication_graph is not base.graph
    assert [decision.decision for decision in projection.decisions] == [
        "target_identity_conflict",
        "projected",
    ]
    assert base.graph.publish() == baseline
    projected = projection.publication_graph.publish()
    assert [
        reference["resolved_index"] for reference in projected[1]["references"]
    ] == [2]


def test_base_graph_then_tex_overlay_enriches_c_with_a_and_b_without_duplicates() -> (
    None
):
    target_a = _target(0)
    target_b = _target(1)
    tex_result = _overlay_tex_result(
        _mention(source=2, target=target_a, mention_id="c-to-a"),
        _mention(source=2, target=target_b, mention_id="c-to-b"),
        targets=(target_a, target_b),
    )
    llm_reference_to_b = {
        "raw": "Proposition 2",
        "kind": "absolute",
        "citation": None,
        "target": "2",
    }
    final_statements = (
        _final_statement(0),
        _final_statement(1),
        _final_statement(2, references=[llm_reference_to_b]),
    )
    baseline_identity_and_geometry = tuple(
        (
            statement["type"],
            statement["author_label"],
            statement["statement"],
            statement.get("statement_location"),
            statement.get("proof_location"),
        )
        for statement in final_statements
    )
    geometry = _geometry_stage(
        tex_result=tex_result,
        final_statements=final_statements,
    )
    layout = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text="Statement 0\nStatement 1\nStatement 2",
        ocr_blocks=[[]],
    )
    base = run_base_reference_graph_stage(
        geometry,
        layout_context=layout,
        config=StatementPipelineConfig().enrichment,
        tex_result=tex_result,
    )
    base_references = base.graph.publish()[2]["references"]
    assert len(base_references) == 1
    assert base_references[0]["resolved_index"] == 1

    projection = run_tex_reference_projection_stage(base, tex_result=tex_result)
    publication = run_statement_publication_stage(projection, document_id="doc")
    published = publication.resolved_statements["statements"]

    assert [decision.decision for decision in projection.decisions] == [
        "projected",
        "corroborated",
    ]
    assert projection.totals.newly_projected_edges == 1
    assert projection.totals.corroborated_existing_edges == 1
    assert [
        reference["resolved_index"] for reference in published[2]["references"]
    ] == [
        1,
        0,
    ]
    assert len(published[2]["references"]) == 2
    assert [row["statement_index"] for row in published[0]["used_by"]] == [2]
    assert [row["statement_index"] for row in published[1]["used_by"]] == [2]
    assert (
        tuple(
            (
                statement["type"],
                statement["author_label"],
                statement["statement"],
                statement.get("statement_location"),
                statement.get("proof_location"),
            )
            for statement in published
        )
        == baseline_identity_and_geometry
    )


def test_real_stage_functions_return_declared_types_and_restore_locations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "Theorem 1. Every compact metric space is complete."
    proof = "Proof. This follows from compactness."
    second = "Lemma 2. Every finite metric space is compact."
    markdown = f"{first}\n{proof}\n\n{second}"
    extraction = build_test_extraction_stage_result(
        markdown,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=first, proof=proof),
                    _statement_payload(statement=second, statement_type="Lemma"),
                ],
            ),
        ],
    )
    layout = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=[[_ocr_block(0, markdown)]],
    )

    structural = run_structural_reconciliation_stage(
        extraction,
        markdown_text=markdown,
    )

    def reject_repeated_proof_search(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("geometry repeated an already prepared proof search")

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_rows_joint",
        reject_repeated_proof_search,
    )
    geometry = run_geometry_enrichment_stage(
        structural,
        markdown_text=markdown,
        layout_context=layout,
        config=StatementPipelineConfig().enrichment,
    )
    base = run_base_reference_graph_stage(
        geometry,
        layout_context=layout,
        config=StatementPipelineConfig().enrichment,
        tex_result=None,
    )
    projection = run_tex_reference_projection_stage(base, tex_result=None)
    publication = run_statement_publication_stage(projection, document_id="doc")

    assert isinstance(extraction, ExtractionStageResult)
    assert isinstance(extraction.parts, tuple)
    assert isinstance(structural, StructuralReconciliationStageResult)
    assert structural.extraction is extraction
    assert set(structural.statement_location_results) == {0, 1}
    assert isinstance(geometry, GeometryEnrichmentStageResult)
    assert geometry.structural is structural
    assert isinstance(base, BaseReferenceGraphStageResult)
    assert isinstance(projection, TexReferenceProjectionStageResult)
    assert isinstance(publication, StatementPublicationStageResult)
    assert base.location_evidence_by_index[0][0] is not None
    assert base.location_evidence_by_index[0][1] is not None
    assert base.location_evidence_by_index[1][0] is not None
    assert base.location_evidence_by_index[1][1] is None
    published = publication.resolved_statements["statements"]
    assert "statement_location" in published[0]
    assert "proof_location" in published[0]
    assert "statement_location" in published[1]
    assert "proof_location" not in published[1]


def test_structural_stage_publishes_one_final_fragment_and_explicit_tex_mapping() -> (
    None
):
    complete = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    partial = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    extraction = build_test_extraction_stage_result(
        complete,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=partial)],
            )
        ],
    )
    tex_statement = reconciliation_tex_statement(
        0,
        complete,
        display_number="1",
    )
    tex_result = replace(
        reconciliation_tex_result((tex_statement,)),
        statement_display_projections={
            tex_statement.tex_id: TexStatementDisplayProjection(
                status="rendered",
                markdown=complete,
            )
        },
    )

    structural = run_structural_reconciliation_stage(
        extraction,
        markdown_text=complete,
        tex_result=tex_result,
    )

    [fragment] = structural.reconciliation.fragment_decisions
    assert fragment.kind == "paired_containment"
    assert structural.reconciliation.tex_to_final_index == ((0, 0),)
    assert structural.statements[0]["statement"] == complete


def test_publication_fails_when_location_evidence_entry_is_missing() -> None:
    tex_result = _overlay_tex_result(targets=())
    final_statements = tuple(_final_statement(index) for index in range(3))
    base = _base_stage(tex_result=tex_result, final_statements=final_statements)
    projection = run_tex_reference_projection_stage(
        replace(base, location_evidence_by_index={}),
        tex_result=None,
    )

    with pytest.raises(KeyError, match="0"):
        run_statement_publication_stage(projection, document_id="doc")
