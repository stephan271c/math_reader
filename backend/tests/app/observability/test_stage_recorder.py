from __future__ import annotations

import logging
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    StageRecorderConfig,
    run_observed_stage,
)
from tests.app.observability.logging_helpers import capture_app_logger
from tests.app.observability.persistence_fakes import BrokenSessionFactory


class _StageCallRecorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.logger = logging.getLogger("tests.stage_recorder")

    async def record(self, **kwargs) -> None:
        self.calls.append(kwargs)


def _make_pipeline_stage_recorder(session_factory, *, logger: logging.Logger):
    document_id = uuid4()
    return PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        correlation=CorrelationSnapshot(document_id=document_id),
        logger=logger,
        logger_name=logger.name,
        config=StageRecorderConfig(
            pipeline_phase="ocr",
            event_type_prefix="document_pipeline.ocr",
            stage_log_extra_key="ocr_stage",
        ),
    )


async def test_stage_recorder_preserves_stage_identity_in_record_and_log(
    session_factory,
    monkeypatch,
    caplog,
) -> None:
    calls: list[dict] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    logger = logging.getLogger("tests.stage_recorder")
    document_id = uuid4()
    project_id = uuid4()
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        correlation=CorrelationSnapshot(
            request_id="request-1",
            project_id=project_id,
        ),
        logger=logger,
        logger_name="tests.stage_recorder",
        config=StageRecorderConfig(
            pipeline_phase="rag",
            event_type_prefix="document_pipeline.rag",
            stage_log_extra_key="rag_stage",
        ),
    )

    with caplog.at_level(logging.INFO, logger="tests.stage_recorder"):
        await recorder.record(
            stage="chunking",
            status="completed",
            message="RAG chunking completed.",
            duration_ms=12,
        )

    persisted_record = calls[0]
    log_record = caplog.records[0]
    assert persisted_record.event_type == "document_pipeline.rag.chunking.completed"
    assert persisted_record.correlation.request_id == "request-1"
    assert persisted_record.correlation.document_id == document_id
    assert persisted_record.correlation.pipeline_phase == "rag"
    assert persisted_record.payload_json == {
        "stage": log_record.rag_stage,
        "status": log_record.pipeline_status,
    }
    assert persisted_record.status == log_record.pipeline_status == "completed"
    assert log_record.rag_stage == "chunking"
    assert log_record.duration_ms == 12


async def test_stage_recorder_adds_static_log_and_payload_fields(
    session_factory,
    monkeypatch,
    caplog,
) -> None:
    calls: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    logger = logging.getLogger("tests.stage_recorder.static_fields")
    document_id = uuid4()
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        correlation=CorrelationSnapshot(document_id=document_id),
        logger=logger,
        logger_name=logger.name,
        config=StageRecorderConfig(
            pipeline_phase="ocr",
            event_type_prefix="document_pipeline.ocr",
            stage_log_extra_key="ocr_stage",
        ),
        static_log_extra={"ocr_provider": "fake-ocr"},
        static_payload_json={"ocr_provider": "fake-ocr"},
    )

    with caplog.at_level(logging.INFO, logger=logger.name):
        await recorder.record(
            stage="parse",
            status="completed",
            message="OCR parse completed.",
            payload_json={"page_count": 2},
        )

    assert calls[0].payload_json == {
        "stage": "parse",
        "status": "completed",
        "ocr_provider": "fake-ocr",
        "page_count": 2,
    }
    assert caplog.records[0].ocr_provider == "fake-ocr"


async def test_stage_recorder_rejects_static_payload_override(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    document_id = uuid4()
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        correlation=CorrelationSnapshot(document_id=document_id),
        logger=logging.getLogger("tests.stage_recorder.static_collision"),
        logger_name="tests.stage_recorder.static_collision",
        config=StageRecorderConfig(
            pipeline_phase="ocr",
            event_type_prefix="document_pipeline.ocr",
            stage_log_extra_key="ocr_stage",
        ),
        static_payload_json={"ocr_provider": "fake-ocr"},
    )

    with pytest.raises(ValueError, match="cannot override static field"):
        await recorder.record(
            stage="parse",
            status="completed",
            message="OCR parse completed.",
            payload_json={"ocr_provider": "other"},
        )

    assert calls == []


async def test_stage_recorder_rejects_unknown_level_before_persistence(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    recorder = _make_pipeline_stage_recorder(
        session_factory,
        logger=logging.getLogger("tests.stage_recorder.invalid_level"),
    )

    with pytest.raises(ValueError, match="Unsupported stage log level 'warn'"):
        await recorder.record(
            stage="source_ocr",
            status="loaded",
            message="Statement extraction source OCR loaded.",
            level="warn",
        )

    assert calls == []


@pytest.mark.parametrize(
    "payload_json",
    [
        {"stage": "different"},
        {"status": "different"},
        {"duration_ms": 99},
        {"error_type": "DifferentError"},
        {"error_message": "different"},
    ],
)
async def test_stage_recorder_rejects_reserved_payload_key_collisions(
    session_factory,
    monkeypatch,
    caplog,
    payload_json,
) -> None:
    calls: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    logger = logging.getLogger("tests.stage_recorder.reserved_payload")
    recorder = _make_pipeline_stage_recorder(session_factory, logger=logger)

    with caplog.at_level(logging.INFO, logger=logger.name):
        with pytest.raises(ValueError, match="reserved field"):
            await recorder.record(
                stage="source_ocr",
                status="loaded",
                message="Statement extraction source OCR loaded.",
                payload_json=payload_json,
            )

    assert calls == []
    assert not any(
        record.message == "Statement extraction source OCR loaded."
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("stage", ""),
        ("stage", "bad stage"),
        ("status", ""),
        ("status", "bad status"),
    ],
)
async def test_stage_recorder_rejects_blank_or_unsafe_stage_identity(
    session_factory,
    monkeypatch,
    field_name,
    value,
) -> None:
    calls: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    recorder = _make_pipeline_stage_recorder(
        session_factory,
        logger=logging.getLogger("tests.stage_recorder.invalid_identity"),
    )
    kwargs = {
        "stage": "source_ocr",
        "status": "loaded",
        "message": "Statement extraction source OCR loaded.",
    }
    kwargs[field_name] = value

    with pytest.raises(ValueError, match=f"stage event {field_name}"):
        await recorder.record(**kwargs)

    assert calls == []


@pytest.mark.parametrize(
    ("level", "expected_log_level"),
    [
        ("debug", logging.DEBUG),
        ("info", logging.INFO),
        ("warning", logging.WARNING),
        ("error", logging.ERROR),
    ],
)
async def test_stage_recorder_valid_levels_emit_matching_python_log_level(
    session_factory,
    monkeypatch,
    caplog,
    level: str,
    expected_log_level: int,
) -> None:
    calls: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    logger = logging.getLogger(f"tests.stage_recorder.valid_level.{level}")
    recorder = _make_pipeline_stage_recorder(session_factory, logger=logger)
    message = f"{level} stage event"

    with caplog.at_level(logging.DEBUG, logger=logger.name):
        await recorder.record(
            stage="source_ocr",
            status="loaded",
            message=message,
            level=level,
        )

    record = next(record for record in caplog.records if record.message == message)
    assert record.levelno == expected_log_level
    assert calls[0].level == level


async def test_stage_recorder_uses_supplied_session(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[dict] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record_in_session(self, **kwargs) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    document_id = uuid4()
    recorder = PipelineStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        correlation=CorrelationSnapshot(document_id=document_id),
        logger=logging.getLogger("tests.stage_recorder"),
        logger_name="tests.stage_recorder",
        config=StageRecorderConfig(
            pipeline_phase="ocr",
            event_type_prefix="document_pipeline.ocr",
            stage_log_extra_key="ocr_stage",
        ),
    )
    supplied_session = object()

    await recorder.record(
        stage="alignment_build_or_replace",
        status="completed",
        message="OCR alignment build-or-replace completed.",
        session=supplied_session,
    )

    assert calls[0]["session"] is supplied_session
    assert (
        calls[0]["record"].event_type
        == "document_pipeline.ocr.alignment_build_or_replace.completed"
    )


async def test_stage_recorder_swallow_db_failures(
    caplog,
) -> None:
    document_id = uuid4()
    recorder = PipelineStageRecorder(
        BrokenSessionFactory(),
        Settings(_env_file=None),
        document_id=document_id,
        correlation=CorrelationSnapshot(document_id=document_id),
        logger=logging.getLogger("tests.stage_recorder"),
        logger_name="tests.stage_recorder",
        config=StageRecorderConfig(
            pipeline_phase="statement_extraction",
            event_type_prefix="document_pipeline.statement_extraction",
            stage_log_extra_key="statement_stage",
        ),
    )

    with capture_app_logger(caplog, logging.WARNING, "app.observability.service"):
        await recorder.record(
            stage="source_ocr",
            status="loaded",
            message="Statement extraction source OCR loaded.",
        )

    assert "Failed to record observability event." in caplog.text


async def test_stage_recorder_propagates_mapping_errors(
    session_factory,
    monkeypatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("stage mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_event_db_kwargs",
        fail_event_mapping,
    )
    recorder = _make_pipeline_stage_recorder(
        session_factory,
        logger=logging.getLogger("tests.stage_recorder.mapping"),
    )

    with pytest.raises(SentinelMappingError, match="stage mapping bug"):
        await recorder.record(
            stage="source_ocr",
            status="loaded",
            message="Statement extraction source OCR loaded.",
        )


async def test_stage_recorder_rag_payload_duration_and_error_copy_is_configured(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[dict] = []

    class _ObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event_record(self, record) -> None:
            calls.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    base_config = StageRecorderConfig(
        pipeline_phase="ocr",
        event_type_prefix="document_pipeline.ocr",
        stage_log_extra_key="ocr_stage",
    )
    rag_config = StageRecorderConfig(
        pipeline_phase="rag",
        event_type_prefix="document_pipeline.rag",
        stage_log_extra_key="rag_stage",
        include_duration_and_error_in_payload=True,
    )

    for config in (base_config, rag_config):
        document_id = uuid4()
        recorder = PipelineStageRecorder(
            session_factory,
            Settings(_env_file=None),
            document_id=document_id,
            correlation=CorrelationSnapshot(document_id=document_id),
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

    assert "duration_ms" not in calls[0].payload_json
    assert calls[1].payload_json["duration_ms"] == 4
    assert calls[1].payload_json["error_type"] == "ValueError"
    assert calls[1].payload_json["error_message"] == "bad input"


async def test_run_observed_stage_records_success_and_copies_payload_mappings() -> None:
    recorder = _StageCallRecorder()
    started_payload = {"attempt": 1}
    completed_payload = {"count": 2}
    statuses_seen_by_operation: list[str] = []

    def operation() -> str:
        statuses_seen_by_operation.extend(call["status"] for call in recorder.calls)
        return "ok"

    result = await run_observed_stage(
        recorder=recorder,
        stage="sample",
        started_message="Sample started.",
        completed_message="Sample completed.",
        operation=operation,
        started_payload=started_payload,
        completed_payload=completed_payload,
    )

    started_payload["attempt"] = 99
    completed_payload["count"] = 99

    assert result == "ok"
    assert statuses_seen_by_operation == ["started"]
    assert [call["status"] for call in recorder.calls] == ["started", "completed"]
    assert recorder.calls[0]["payload_json"] == {"attempt": 1}
    assert recorder.calls[0]["payload_json"] is not started_payload
    assert recorder.calls[1]["payload_json"] == {"count": 2}
    assert recorder.calls[1]["payload_json"] is not completed_payload
    assert isinstance(recorder.calls[1]["duration_ms"], int)


async def test_run_observed_stage_records_failed_and_copies_failed_payload() -> None:
    recorder = _StageCallRecorder()
    failed_payload = {"chunk_count": 2}

    with pytest.raises(RuntimeError, match="boom"):
        await run_observed_stage(
            recorder=recorder,
            stage="sample",
            started_message="Sample started.",
            completed_message="Sample completed.",
            operation=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            failed_message="Sample failed.",
            failed_payload=failed_payload,
        )

    failed_payload["chunk_count"] = 99

    assert [call["status"] for call in recorder.calls] == ["started", "failed"]
    failed = recorder.calls[1]
    assert failed["message"] == "Sample failed."
    assert failed["level"] == "error"
    assert failed["error_type"] == "RuntimeError"
    assert failed["error_message"] == "boom"
    assert failed["payload_json"] == {"chunk_count": 2}
    assert failed["payload_json"] is not failed_payload
    assert isinstance(failed["duration_ms"], int)


async def test_run_observed_stage_uses_first_matching_exception_policy() -> None:
    recorder = _StageCallRecorder()

    with pytest.raises(RuntimeError, match="boom"):
        await run_observed_stage(
            recorder=recorder,
            stage="sample",
            started_message="Sample started.",
            completed_message="Sample completed.",
            operation=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=Exception,
                    status="broad",
                    message="Broad policy matched.",
                    level="warning",
                ),
                ObservedStageExceptionStatus(
                    exception_type=RuntimeError,
                    status="specific",
                    message="Specific policy matched.",
                ),
            ),
        )

    assert [call["status"] for call in recorder.calls] == ["started", "broad"]
    policy_event = recorder.calls[1]
    assert policy_event["message"] == "Broad policy matched."
    assert policy_event["level"] == "warning"
    assert "error_type" not in policy_event
    assert "error_message" not in policy_event


async def test_run_observed_stage_policy_invalid_level_propagates_before_callbacks(
    caplog,
) -> None:
    class _OriginalError(Exception):
        pass

    recorder = _StageCallRecorder()
    message_called = False
    payload_called = False

    def message_callback(_exc: Exception) -> str:
        nonlocal message_called
        message_called = True
        return "Should not be called."

    def payload_callback(_exc: Exception) -> dict[str, bool]:
        nonlocal payload_called
        payload_called = True
        return {"called": True}

    with caplog.at_level(logging.WARNING, logger="tests.stage_recorder"):
        with pytest.raises(ValueError, match="Unsupported stage log level 'warn'"):
            await run_observed_stage(
                recorder=recorder,
                stage="input_load",
                started_message="Input load started.",
                completed_message="Input load completed.",
                operation=lambda: (_ for _ in ()).throw(_OriginalError("original")),
                exception_statuses=(
                    ObservedStageExceptionStatus(
                        exception_type=_OriginalError,
                        status="skipped",
                        message=message_callback,
                        level="warn",
                        payload=payload_callback,
                    ),
                ),
            )

    assert [call["status"] for call in recorder.calls] == ["started"]
    assert message_called is False
    assert payload_called is False
    assert "Failed to record observed stage exception policy event." not in caplog.text


async def test_run_observed_stage_policy_payload_callback_is_copied() -> None:
    class _MissingDocument(Exception):
        pass

    recorder = _StageCallRecorder()
    policy_payload = {"missing_document": True}

    def payload_callback(exc: Exception) -> dict[str, bool]:
        assert isinstance(exc, _MissingDocument)
        return policy_payload

    with pytest.raises(_MissingDocument, match="gone"):
        await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="Input load started.",
            completed_message="Input load completed.",
            operation=lambda: (_ for _ in ()).throw(_MissingDocument("gone")),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=_MissingDocument,
                    status="skipped",
                    message=lambda exc: f"Skipped: {exc}",
                    payload=payload_callback,
                ),
            ),
        )

    policy_payload["missing_document"] = False

    skipped = recorder.calls[1]
    assert skipped["status"] == "skipped"
    assert skipped["level"] == "info"
    assert skipped["message"] == "Skipped: gone"
    assert skipped["payload_json"] == {"missing_document": True}
    assert skipped["payload_json"] is not policy_payload
    assert "error_type" not in skipped
    assert "error_message" not in skipped
    assert isinstance(skipped["duration_ms"], int)


async def test_run_observed_stage_policy_message_callback_error_propagates() -> None:
    class _OriginalError(Exception):
        pass

    class _PolicyMessageError(Exception):
        pass

    recorder = _StageCallRecorder()

    def message_callback(exc: Exception) -> str:
        assert isinstance(exc, _OriginalError)
        raise _PolicyMessageError("message failed")

    with pytest.raises(_PolicyMessageError, match="message failed"):
        await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="Input load started.",
            completed_message="Input load completed.",
            operation=lambda: (_ for _ in ()).throw(_OriginalError("original")),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=_OriginalError,
                    status="skipped",
                    message=message_callback,
                ),
            ),
        )

    assert [call["status"] for call in recorder.calls] == ["started"]


async def test_run_observed_stage_policy_payload_callback_error_propagates() -> None:
    class _OriginalError(Exception):
        pass

    class _PolicyPayloadError(Exception):
        pass

    recorder = _StageCallRecorder()

    def payload_callback(exc: Exception) -> dict[str, bool]:
        assert isinstance(exc, _OriginalError)
        raise _PolicyPayloadError("payload failed")

    with pytest.raises(_PolicyPayloadError, match="payload failed"):
        await run_observed_stage(
            recorder=recorder,
            stage="vector_write",
            started_message="Vector write started.",
            completed_message="Vector write completed.",
            operation=lambda: (_ for _ in ()).throw(_OriginalError("original")),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=_OriginalError,
                    status="skipped",
                    message="Vector write skipped.",
                    payload=payload_callback,
                ),
            ),
        )

    assert [call["status"] for call in recorder.calls] == ["started"]


async def test_run_observed_stage_policy_record_failure_propagates() -> None:
    class _OriginalError(Exception):
        pass

    class _FailingPolicyRecorder(_StageCallRecorder):
        async def record(self, **kwargs) -> None:
            if kwargs["status"] == "skipped":
                raise RuntimeError("record failed")
            await super().record(**kwargs)

    recorder = _FailingPolicyRecorder()

    with pytest.raises(RuntimeError, match="record failed"):
        await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="Input load started.",
            completed_message="Input load completed.",
            operation=lambda: (_ for _ in ()).throw(_OriginalError("original")),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=_OriginalError,
                    status="skipped",
                    message="Input load skipped.",
                ),
            ),
        )

    assert [call["status"] for call in recorder.calls] == ["started"]


async def test_run_observed_stage_policy_mapping_error_propagates(
    session_factory,
    monkeypatch,
) -> None:
    class _OriginalError(Exception):
        pass

    class SentinelMappingError(RuntimeError):
        pass

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("observed stage policy mapping bug")

    def operation() -> None:
        monkeypatch.setattr(
            CorrelationSnapshot,
            "to_event_db_kwargs",
            fail_event_mapping,
        )
        raise _OriginalError("original")

    recorder = _make_pipeline_stage_recorder(
        session_factory,
        logger=logging.getLogger("tests.stage_recorder.policy_mapping"),
    )

    with pytest.raises(
        SentinelMappingError,
        match="observed stage policy mapping bug",
    ):
        await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="Input load started.",
            completed_message="Input load completed.",
            operation=operation,
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=_OriginalError,
                    status="skipped",
                    message="Input load skipped.",
                ),
            ),
        )


async def test_run_observed_stage_supports_configurable_initial_status() -> None:
    recorder = _StageCallRecorder()

    await run_observed_stage(
        recorder=recorder,
        stage="rag_enqueue",
        started_status="attempted",
        started_message="RAG enqueue attempted.",
        completed_status="succeeded",
        completed_message="RAG enqueue succeeded.",
        operation=lambda: None,
    )

    assert [call["status"] for call in recorder.calls] == ["attempted", "succeeded"]
    assert recorder.calls[0]["message"] == "RAG enqueue attempted."
    assert recorder.calls[1]["message"] == "RAG enqueue succeeded."
