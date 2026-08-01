from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, cast

import pytest

from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
)
from doc_processing.extraction.region_enrichment import (
    BaseReferenceGraphStageResult,
    GeometryEnrichmentStageResult,
    StructuralReconciliationStageResult,
    TexReferenceProjectionStageResult,
    run_statement_publication_stage,
    run_tex_reference_projection_stage,
)
from doc_processing.extraction.statement_pipeline import run_statement_pipeline_async
from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.references.resolved_graph import ResolvedReferenceGraph
from doc_processing.references.stats import ResolutionStats
from tests.app.ingestion.tex_source.scenarios import (
    _reconciliation_summary,
    _tex_result,
)
from tests.doc_processing.references.test_tex_overlay import (
    _final_statement,
    _mention,
    _reconciliation,
    _target,
    _tex_result as _overlay_tex_result,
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
    reconciliation = _reconciliation(
        tex_result,  # type: ignore[arg-type]
        final_statements=final_statements,
    )
    structural = StructuralReconciliationStageResult(
        reconciliation=reconciliation,
        statements=reconciliation.statements,
        statement_part_contexts={},
        parts_processed=1,
        parts_skipped=0,
        provenance_by_final_index={},
    )
    geometry = GeometryEnrichmentStageResult(
        structural=structural,
        statements=cast(Any, reconciliation.statements),
        highlighted_statements=0,
        statement_span_counts={},
    )
    return BaseReferenceGraphStageResult(
        geometry=geometry,
        graph=ResolvedReferenceGraph.from_payloads(final_statements),
        stats=ResolutionStats(),
        location_evidence_by_index={},
        bbox_index_loaded=False,
    )


def _install_stage_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: str = "no_tex",
    fail_stage: str | None = None,
) -> dict[str, int]:
    counts = {"extraction_parts": 0, **dict.fromkeys(_STAGES, 0)}

    async def fake_extraction(*args: object, **kwargs: object):
        del args, kwargs
        counts["extraction_parts"] += 1
        return {"processed": 1}, []

    def stage_result(stage: str, value: object) -> object:
        counts[stage] += 1
        if stage == fail_stage:
            raise RuntimeError(f"injected {stage} failure")
        return value

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline._run_extraction_async",
        fake_extraction,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline."
        "run_structural_reconciliation_stage",
        lambda **kwargs: stage_result(
            "structural_reconciliation",
            SimpleNamespace(statements=()),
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

    with pytest.raises(RuntimeError, match=f"injected {fail_stage} failure"):
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text="One statement.",
            layout_context=cast(PdfBackedDocumentLayoutContext, object()),
            config=StatementPipelineConfig(),
            observer=observer,
        )

    assert counts["extraction_parts"] == 1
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

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text="One statement.",
        layout_context=cast(PdfBackedDocumentLayoutContext, object()),
        config=StatementPipelineConfig(),
        observer=observer,
        tex_result=_tex_result() if outcome != "no_tex" else None,
    )

    assert counts == {"extraction_parts": 1, **dict.fromkeys(_STAGES, 1)}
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


def test_mixed_valid_and_conflicting_edges_use_degraded_projection_copy() -> None:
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

    projection = run_tex_reference_projection_stage(base, tex_result=tex_result)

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
