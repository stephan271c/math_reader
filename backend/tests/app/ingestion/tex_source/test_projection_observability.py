from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

from app.ingestion.tex_observability import (
    record_tex_pipeline_failure,
    record_tex_resolution_outcomes,
)
from app.ingestion.tex_source import OptionalTexSourceFailure
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.references.resolved_graph import StatementTargetIdentity
from doc_processing.references.tex_overlay import (
    TexEdgeDecision,
    TexReferenceProjectionConflictExample,
    TexReferenceProjectionTotals,
)
from tests.app.ingestion.tex_source.scenarios import (
    _reconciliation_summary,
    _tex_result,
)


class _RecordingStageRecorder:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    async def record(self, **kwargs: Any) -> None:
        self.records.append(kwargs)


def _degraded_summary() -> ReconciliationObservabilitySummary:
    decision = TexEdgeDecision(
        mention_id="tex-mention-226",
        owner_kind="statement",
        decision="target_identity_conflict",
        source_final_index=147,
        target_final_index=142,
        target_kind="statement",
        reason="target_identity_conflict",
        identity_conflict_fields=("statement_type",),
        expected_identity=StatementTargetIdentity(statement_type="example"),
        observed_identity=StatementTargetIdentity(statement_type="remark"),
    )
    accepted = TexEdgeDecision(
        mention_id="tex-mention-valid",
        owner_kind="statement",
        decision="projected",
        source_final_index=147,
        target_final_index=143,
        target_kind="statement",
    )
    return replace(
        _reconciliation_summary(),
        reference_projection_totals=TexReferenceProjectionTotals.from_decisions(
            (decision, accepted)
        ),
        reference_projection_outcome="degraded_tex_projection",
        reference_projection_conflict_examples=(
            TexReferenceProjectionConflictExample.from_decision(decision),
        ),
    )


async def test_degraded_projection_records_completed_warning_with_bounded_examples() -> (
    None
):
    recorder = _RecordingStageRecorder()

    await record_tex_resolution_outcomes(
        cast(PipelineStageRecorder, recorder),
        tex_result=_tex_result(),
        reconciliation=_degraded_summary(),
        verbose=True,
    )

    projection = recorder.records[-1]
    assert projection["stage"] == "tex_reference_projection"
    assert projection["status"] == "completed"
    assert projection["level"] == "warning"
    assert "skipped conflicts" in projection["message"]
    assert projection["fields"]["projection_outcome"] == "degraded_tex_projection"
    assert projection["fields"]["reference_skipped_conflicts_count"] == 1
    assert projection["fields"]["reference_custom_references_retained_count"] == 0
    assert projection["fields"]["reference_custom_references_skipped_count"] == 0
    assert projection["fields"]["reference_genuine_non_statement_targets_count"] == 0
    assert projection["fields"]["reference_conflict_examples"] == [
        {
            "reason_code": "target_identity_conflict",
            "conflict_fields": ["statement_type"],
            "source_final_index": 147,
            "target_final_index": 142,
        }
    ]


async def test_standard_projection_keeps_counts_without_conflict_examples() -> None:
    recorder = _RecordingStageRecorder()

    await record_tex_resolution_outcomes(
        cast(PipelineStageRecorder, recorder),
        tex_result=_tex_result(),
        reconciliation=_degraded_summary(),
        verbose=False,
    )

    projection = recorder.records[-1]
    assert projection["fields"]["reference_skipped_conflicts_count"] == 1
    assert "reference_conflict_examples" not in projection["fields"]


async def test_fatal_projection_is_failed_error_and_never_degraded() -> None:
    recorder = _RecordingStageRecorder()

    await record_tex_pipeline_failure(
        cast(PipelineStageRecorder, recorder),
        stage="tex_reference_projection",
        exc=RuntimeError("internal invariant"),
    )

    assert recorder.records == [
        {
            "stage": "tex_reference_projection",
            "status": "failed",
            "message": "Tex Reference Projection failed.",
            "level": "error",
            "error_type": "RuntimeError",
            "error_message": None,
        }
    ]
    assert "degraded" not in str(recorder.records)


async def test_optional_source_failure_is_bounded_degradation() -> None:
    recorder = _RecordingStageRecorder()

    await record_tex_pipeline_failure(
        cast(PipelineStageRecorder, recorder),
        stage="tex_extract",
        exc=OptionalTexSourceFailure(
            "invalid_source",
            source_status="invalid",
            diagnostic_codes=("archive_invalid",),
        ),
    )

    assert recorder.records == [
        {
            "stage": "tex_extract",
            "status": "degraded",
            "message": "TeX extraction degraded to OCR/LLM-only processing.",
            "level": "warning",
            "fields": {
                "tex_degraded_to_ocr_llm_only_count": 1,
                "tex_optional_failure_reason": "invalid_source",
                "tex_source_status": "invalid",
                "tex_source_diagnostic_codes": ["archive_invalid"],
            },
        }
    ]


async def test_no_tex_projection_records_explicit_no_tex_outcome() -> None:
    recorder = _RecordingStageRecorder()

    await record_tex_resolution_outcomes(
        cast(PipelineStageRecorder, recorder),
        tex_result=None,
        reconciliation=_reconciliation_summary(projection=False),
        verbose=True,
    )

    projection = recorder.records[-1]
    assert projection["stage"] == "tex_reference_projection"
    assert projection["status"] == "skipped"
    assert projection["fields"] == {"projection_outcome": "no_tex"}
