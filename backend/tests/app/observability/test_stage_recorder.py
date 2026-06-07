from __future__ import annotations

import logging
from uuid import uuid4

from app.core.config import Settings
from app.observability.context import bind_correlation_context
from app.observability.stage_recorder import PipelineStageRecorder, StageRecorderConfig


async def test_stage_recorder_builds_event_type_correlation_and_log_extra(
    session_factory,
    monkeypatch,
    caplog,
) -> None:
    calls: list[dict] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event(self, **kwargs) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    logger = logging.getLogger("tests.stage_recorder")
    document_id = uuid4()
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        logger=logger,
        logger_name="tests.stage_recorder",
        config=StageRecorderConfig(
            pipeline_phase="rag",
            event_type_prefix="document_pipeline.rag",
            stage_log_extra_key="rag_stage",
            db_failure_message="Failed to record RAG observability event.",
        ),
    )

    with bind_correlation_context(request_id="request-1", project_id=uuid4()):
        with caplog.at_level(logging.INFO, logger="tests.stage_recorder"):
            await recorder.record(
                stage="chunking",
                status="completed",
                message="RAG chunking completed.",
                duration_ms=12,
            )

    assert calls[0]["event_type"] == "document_pipeline.rag.chunking.completed"
    assert calls[0]["correlation"]["request_id"] == "request-1"
    assert calls[0]["correlation"]["document_id"] == document_id
    assert calls[0]["correlation"]["pipeline_phase"] == "rag"
    assert calls[0]["payload_json"] == {"stage": "chunking", "status": "completed"}
    assert caplog.records[0].rag_stage == "chunking"
    assert caplog.records[0].pipeline_status == "completed"
    assert caplog.records[0].duration_ms == 12


async def test_stage_recorder_uses_supplied_session(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[dict] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_in_session(self, **kwargs) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=uuid4(),
        logger=logging.getLogger("tests.stage_recorder"),
        logger_name="tests.stage_recorder",
        config=StageRecorderConfig(
            pipeline_phase="ocr",
            event_type_prefix="document_pipeline.ocr",
            stage_log_extra_key="ocr_stage",
            db_failure_message="Failed to record OCR observability event.",
        ),
    )
    supplied_session = object()

    await recorder.record(
        stage="alignment_rebuild",
        status="completed",
        message="OCR alignment rebuild completed.",
        session=supplied_session,
    )

    assert calls[0]["session"] is supplied_session
    assert calls[0]["event_type"] == "document_pipeline.ocr.alignment_rebuild.completed"


async def test_stage_recorder_swallow_db_failures(
    session_factory,
    monkeypatch,
    caplog,
) -> None:
    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event(self, **kwargs) -> None:
            raise RuntimeError("db unavailable")

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=uuid4(),
        logger=logging.getLogger("tests.stage_recorder"),
        logger_name="tests.stage_recorder",
        config=StageRecorderConfig(
            pipeline_phase="statement_extraction",
            event_type_prefix="document_pipeline.statement_extraction",
            stage_log_extra_key="statement_stage",
            db_failure_message="Failed to record statement extraction observability event.",
        ),
    )

    with caplog.at_level(logging.WARNING, logger="tests.stage_recorder"):
        await recorder.record(
            stage="source_ocr",
            status="loaded",
            message="Statement extraction source OCR loaded.",
        )

    assert "Failed to record statement extraction observability event." in caplog.text


async def test_stage_recorder_rag_payload_duration_and_error_copy_is_configured(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[dict] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event(self, **kwargs) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    base_config = StageRecorderConfig(
        pipeline_phase="ocr",
        event_type_prefix="document_pipeline.ocr",
        stage_log_extra_key="ocr_stage",
        db_failure_message="failed",
    )
    rag_config = StageRecorderConfig(
        pipeline_phase="rag",
        event_type_prefix="document_pipeline.rag",
        stage_log_extra_key="rag_stage",
        db_failure_message="failed",
        include_duration_and_error_in_payload=True,
    )

    for config in (base_config, rag_config):
        recorder = PipelineStageRecorder(
            session_factory,
            Settings(_env_file=None),
            document_id=uuid4(),
            logger=logging.getLogger("tests.stage_recorder"),
            logger_name="tests.stage_recorder",
            config=config,
        )
        await recorder.record(
            stage="input_load",
            status="failed",
            message="failed",
            duration_ms=4,
            error_type="ValueError",
            error_message="bad input",
        )

    assert "duration_ms" not in calls[0]["payload_json"]
    assert calls[1]["payload_json"]["duration_ms"] == 4
    assert calls[1]["payload_json"]["error_type"] == "ValueError"
    assert calls[1]["payload_json"]["error_message"] == "bad input"
