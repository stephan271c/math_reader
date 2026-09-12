from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict
import json
import logging

import pymupdf
import pytest
from langchain_core.messages import AIMessage

import doc_processing.extraction.observability as statement_observability
from doc_processing.llm_io.telemetry import LlmUsageTelemetry
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    ExtractionPart,
    StatementPipelineConfig,
)
from doc_processing.extraction.extraction_runner import (
    ExtractionCheckpointContext,
    _run_llm_extraction,
)
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    notify_statement_observer,
)
from doc_processing.extraction.normalization import ExtractionOutputContractError
from doc_processing.extraction.statement_pipeline import (
    run_statement_pipeline_async,
)
from doc_processing.llm_io.jobs import LLMJobResult
from doc_processing.llm_io.text_generation import TextGenerationResponseError
from doc_processing.layout.artifacts.ocr_blocks import OcrTextBlock
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from tests.app.statement_pipeline_fakes import (
    deterministic_extraction_config,
    install_statement_litellm_transport,
)


def _statement_payload(
    *,
    statement: str,
    proof: str | None = None,
    statement_type: str = "Theorem",
) -> dict:
    return {
        "type": statement_type,
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": statement,
        "proof": proof,
        "references": [],
        "equations": [],
    }


def _normalized_payload(*, source_file: str, response: list[object]) -> dict:
    return {
        "source_file": source_file,
        "model": "fixture-model",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": response,
    }


def _provider_completion(response: object) -> dict[str, object]:
    return {
        "model": "provider-model",
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps(response)},
            }
        ],
    }


def _ocr_block(
    index: int,
    content: str,
    *,
    bbox_2d: list[float] | None = None,
) -> OcrTextBlock:
    bbox = (
        [int(round(coord)) for coord in bbox_2d]
        if bbox_2d
        else [
            10,
            20 * index,
            200,
            20 * index + 12,
        ]
    )
    x0, y0, x1, y1 = bbox
    return {
        "index": index,
        "label": "text",
        "native_label": "plain_text",
        "bbox_2d": bbox,
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "content": content,
    }


def _build_pdf(lines: list[str]) -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=360, height=400)
        y = 72.0
        for line in lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
        return document.tobytes()
    finally:
        document.close()


def _pdf_backed_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks,
):
    return build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        pdf_line_index=build_pdf_line_index(_build_pdf([markdown_text])),
    )


class _RecordingObserver:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, record: StatementPipelineTelemetryRecord):
        self.events.append(asdict(record))


class _UsageObserver:
    operation = "statement_extraction"

    def __init__(self) -> None:
        self.records: list[LlmUsageTelemetry] = []

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
        self.records.append(telemetry)


async def _run_one_chunk_output_attempt_scenario(
    monkeypatch: pytest.MonkeyPatch,
    send_behavior: Callable[..., Awaitable[dict[str, object]]],
    *,
    include_diagnostic_details: bool,
    observer: _RecordingObserver | None = None,
) -> tuple[list[ExtractionPart], _RecordingObserver]:
    observer = observer or _RecordingObserver()

    class _FakeClient:
        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        send_behavior,
    )

    parts = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
        ExtractionConfig(
            api_key="key",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Extract statements.",
        checkpointed_payloads={},
        observer=observer,
        include_diagnostic_details=include_diagnostic_details,
    )
    return parts, observer


class _FailingObserver:
    async def record(self, _record: StatementPipelineTelemetryRecord) -> None:
        raise TypeError("bad telemetry contract")


def _terminal_chunk_events(events: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        event
        for event in events
        if event["stage"] == "chunk_completed" and event["status"] == "completed"
    ]


def _single_terminal_chunk_event(
    events: list[dict[str, object]],
) -> dict[str, object]:
    terminal_events = _terminal_chunk_events(events)
    assert len(terminal_events) == 1
    return terminal_events[0]


def _telemetry_record() -> StatementPipelineTelemetryRecord:
    return StatementPipelineTelemetryRecord(
        stage=StatementTelemetryStage.PROGRESS,
        status=StatementTelemetryStatus.UPDATED,
    )


async def test_observe_statement_stage_failed_duration_contract_failure_propagates(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()

    def reject_duration(_started_at: float, _finished_at: float) -> int:
        raise ValueError("Impossible negative duration_ms from perf_counter().")

    monkeypatch.setattr(
        statement_observability,
        "calculate_duration_ms",
        reject_duration,
    )

    with pytest.raises(ValueError, match="Impossible negative duration_ms"):
        await statement_observability.observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.PROGRESS,
            operation=lambda: (_ for _ in ()).throw(RuntimeError("operation failed")),
        )

    assert [(event["stage"], event["status"]) for event in observer.events] == [
        ("progress", "started")
    ]


async def test_notify_statement_observer_missing_observer_is_noop() -> None:
    await notify_statement_observer(None, _telemetry_record())


async def test_observe_statement_stage_without_observer_skips_optional_work(
    monkeypatch,
) -> None:
    calls = 0

    def forbidden_timer() -> float:
        raise AssertionError("off statement stage called perf_counter")

    def operation() -> str:
        nonlocal calls
        calls += 1
        return "result"

    monkeypatch.setattr(statement_observability, "perf_counter", forbidden_timer)

    result = await statement_observability.observe_statement_stage(
        None,
        stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
        operation=operation,
    )

    assert result == "result"
    assert calls == 1


async def test_notify_statement_observer_swallows_observer_failure() -> None:
    await notify_statement_observer(_FailingObserver(), _telemetry_record())


async def test_llm_extraction_without_observer_skips_per_chunk_observability(
    monkeypatch,
) -> None:
    request_kwargs: list[dict[str, object]] = []

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        del client, content, system_prompt, model
        request_kwargs.append(kwargs)
        return _provider_completion([])

    def forbidden_observability_work() -> float:
        raise AssertionError("off statement extraction started diagnostic timing")

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.perf_counter",
        forbidden_observability_work,
    )

    parts = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "First chunk.", 0, 12, {})],
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Test extraction prompt.",
        checkpointed_payloads={},
        observer=None,
    )

    assert len(parts) == 1
    assert "observability_metadata" not in request_kwargs[0]


async def test_llm_extraction_emits_safe_standard_attempt_without_chunk_details(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()
    request_kwargs: list[dict[str, object]] = []
    stored_chunks: list[str] = []
    progress_calls: list[tuple[int, int]] = []

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {
                "chunk_001": _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement="cached")],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            stored_chunks.append(chunk.chunk_id)

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        del client, system_prompt, model
        request_kwargs.append(kwargs)
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]
    cached_payload = _normalized_payload(
        source_file="chunk_001.md",
        response=[_statement_payload(statement="cached")],
    )
    checkpoint = _FakeCheckpoint()
    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Test extraction prompt.",
        checkpointed_payloads={"chunk_001": cached_payload},
        checkpoint_context=ExtractionCheckpointContext(
            checkpoint=checkpoint, run_key="test-run-key"
        ),
        progress_callback=lambda completed, total: progress_calls.append(
            (completed, total)
        ),
        observer=observer,
        include_diagnostic_details=False,
    )

    output_attempts = [
        event for event in observer.events if event["stage"] == "output_attempt"
    ]
    assert len(output_attempts) == 1
    attempt = output_attempts[0]
    assert attempt["status"] == "completed"
    assert _terminal_chunk_events(observer.events) == []
    assert "observability_metadata" not in request_kwargs[0]
    assert stored_chunks == ["chunk_002"]
    assert progress_calls == [(1, 2), (2, 2)]
    assert [part.source_chunk_id for part in parts] == ["chunk_001", "chunk_002"]


async def test_llm_extraction_observer_records_one_completed_event_per_new_chunk(
    monkeypatch,
) -> None:
    events: list[dict[str, object]] = []
    request_kwargs: list[dict[str, object]] = []

    class _Observer:
        async def record(self, record: StatementPipelineTelemetryRecord):
            events.append(asdict(record))

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {
                "chunk_001": _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement="cached")],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            return None

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        request_kwargs.append(kwargs)
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]
    cached_payload = _normalized_payload(
        source_file="chunk_001.md",
        response=[_statement_payload(statement="cached")],
    )
    checkpoint = _FakeCheckpoint()
    await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            custom_llm_provider="openrouter",
            model="test-model",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Test extraction prompt.",
        checkpointed_payloads={"chunk_001": cached_payload},
        checkpoint_context=ExtractionCheckpointContext(
            checkpoint=checkpoint, run_key="test-run-key"
        ),
        observer=_Observer(),
    )

    checkpoint_event = next(
        event for event in events if event["stage"] == "checkpoint_summary"
    )
    assert checkpoint_event["status"] == "completed"

    chunk_events = [event for event in events if event["stage"] == "chunk_completed"]
    assert len(chunk_events) == 1
    completed_event = chunk_events[0]
    assert completed_event["status"] == "completed"
    assert {
        event["stage"]
        for event in events
        if event["stage"]
        in {
            "llm_chunk_request",
            "llm_chunk_normalization",
            "extraction_checkpoint_write",
        }
    } == set()
    assert "observability_metadata" not in request_kwargs[0]


async def test_optional_field_repair_is_observable_without_output_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_calls = 0
    statement = _statement_payload(statement="Theorem 1. Optional repair.")
    statement.update(
        {
            "author_label": {"unexpected": True},
            "equations": ["x = 1", 2],
            "references": [{"kind": "unsupported"}],
        }
    )

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal provider_calls
        del args, kwargs
        provider_calls += 1
        return _provider_completion([statement])

    [part], observer = await _run_one_chunk_output_attempt_scenario(
        monkeypatch,
        fake_send,
        include_diagnostic_details=True,
    )

    assert provider_calls == 1
    assert part.payload["response"][0]["author_label"] is None
    output_attempts = [
        event for event in observer.events if event["stage"] == "output_attempt"
    ]
    assert len(output_attempts) == 1
    assert output_attempts[0]["status"] == "completed"


async def test_malformed_output_has_one_failed_attempt_and_one_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_call_ids: list[str] = []

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args
        request_call_ids.append(kwargs["llm_call_id"])
        completion = _provider_completion([])
        completion["choices"][0]["message"]["content"] = "not-json"
        return completion

    observer = _RecordingObserver()
    with pytest.raises(ExtractionOutputContractError):
        await _run_one_chunk_output_attempt_scenario(
            monkeypatch,
            fake_send,
            include_diagnostic_details=False,
            observer=observer,
        )

    attempts = [
        event for event in observer.events if event["stage"] == "output_attempt"
    ]
    assert [event["status"] for event in attempts] == ["failed"]
    assert len(request_call_ids) == 1
    assert _terminal_chunk_events(observer.events) == []


async def test_terminal_rejected_content_emits_failed_output_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observer = _RecordingObserver()

    async def reject_content(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args, kwargs
        raise TextGenerationResponseError("Responses extraction was refused.")

    with pytest.raises(TextGenerationResponseError, match="refused"):
        await _run_one_chunk_output_attempt_scenario(
            monkeypatch,
            reject_content,
            include_diagnostic_details=False,
            observer=observer,
        )

    attempts = [
        event for event in observer.events if event["stage"] == "output_attempt"
    ]
    assert [event["status"] for event in attempts] == ["failed"]


@pytest.mark.parametrize("api_protocol", ["chat_completions", "responses"])
async def test_valid_rejected_provider_message_has_two_stage_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    api_protocol: str,
) -> None:
    if api_protocol == "chat_completions":

        async def rejected_completion(**_kwargs: object) -> dict[str, object]:
            return {
                "model": "provider-model",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": None,
                            "refusal": "cannot comply",
                        },
                    }
                ],
            }

        monkeypatch.setattr(
            "doc_processing.llm_io.litellm_client._load_litellm_runtime",
            lambda: rejected_completion,
        )
        monkeypatch.setattr(
            "doc_processing.llm_io.litellm_client.litellm_completion_cost",
            lambda *_args, **_kwargs: None,
        )
    else:
        provider_message = AIMessage(
            content=[{"type": "refusal", "refusal": "cannot comply"}],
            response_metadata={
                "status": "completed",
                "model_name": "provider-model",
            },
            usage_metadata={
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
            },
        )

        class _ResponsesModel:
            async def ainvoke(self, _messages):
                return provider_message

        monkeypatch.setattr(
            "doc_processing.llm_io.text_generation._create_responses_model",
            lambda *_args: _ResponsesModel(),
        )

    statement_observer = _RecordingObserver()
    usage_observer = _UsageObserver()
    with pytest.raises(TextGenerationResponseError, match="refused"):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                base_url="https://provider.example/v1",
                custom_llm_provider="custom_openai",
                adapter_family="openai_compatible",
                api_protocol=api_protocol,
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            observer=statement_observer,
            usage_observer=usage_observer,
        )

    assert [record.success for record in usage_observer.records] == [True]
    output_attempts = [
        event
        for event in statement_observer.events
        if event["stage"] == "output_attempt"
    ]
    assert [event["status"] for event in output_attempts] == ["failed"]


async def test_unsupported_responses_sdk_object_is_only_usage_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ResponsesModel:
        async def ainvoke(self, _messages):
            return object()

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._create_responses_model",
        lambda *_args: _ResponsesModel(),
    )
    statement_observer = _RecordingObserver()
    usage_observer = _UsageObserver()

    with pytest.raises(TypeError, match="unsupported message object"):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                base_url="https://provider.example/v1",
                custom_llm_provider="custom_openai",
                adapter_family="openai_compatible",
                api_protocol="responses",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            observer=statement_observer,
            usage_observer=usage_observer,
        )

    assert [record.success for record in usage_observer.records] == [False]
    assert [record.error_type for record in usage_observer.records] == ["TypeError"]
    assert not any(
        event["stage"] == "output_attempt" for event in statement_observer.events
    )


@pytest.mark.parametrize(
    ("first_response", "finish_reason", "expected_classification"),
    [
        pytest.param(
            [
                _statement_payload(statement="Incomplete repaired candidate")
                | {"author_label": {"unexpected": True}}
            ],
            "length",
            "incomplete_finish_reason",
            id="incomplete-finish",
        ),
        pytest.param(
            _statement_payload(statement="Singleton repaired candidate")
            | {"author_label": {"unexpected": True}},
            "stop",
            "unsupported_top_level",
            id="singleton",
        ),
        pytest.param(
            [
                _statement_payload(statement="Valid repaired candidate")
                | {"author_label": {"unexpected": True}},
                _statement_payload(
                    statement="Invalid required field candidate",
                    statement_type="Invalid",
                ),
            ],
            "stop",
            "invalid_candidates",
            id="invalid-candidates",
        ),
    ],
)
async def test_failed_output_attempt_records_available_repaired_candidate_count(
    monkeypatch: pytest.MonkeyPatch,
    first_response: object,
    finish_reason: str,
    expected_classification: str,
) -> None:
    provider_calls = 0

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal provider_calls
        del args, kwargs
        provider_calls += 1
        completion = _provider_completion(first_response if provider_calls == 1 else [])
        if provider_calls == 1:
            completion["choices"][0]["finish_reason"] = finish_reason
        return completion

    observer = _RecordingObserver()
    with pytest.raises(ExtractionOutputContractError) as exc_info:
        await _run_one_chunk_output_attempt_scenario(
            monkeypatch,
            fake_send,
            include_diagnostic_details=False,
            observer=observer,
        )

    attempts = [
        event for event in observer.events if event["stage"] == "output_attempt"
    ]
    assert provider_calls == 1
    assert [event["status"] for event in attempts] == ["failed"]
    assert exc_info.value.reason.value == expected_classification
    assert exc_info.value.repaired_optional_candidate_count == 1


async def test_llm_extraction_chunk_events_share_usage_llm_call_metadata(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()
    request_kwargs: list[dict[str, object]] = []

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        request_kwargs.append(kwargs)
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    chunk = MarkdownChunk(
        "chunk_001",
        "Forbidden source chunk text.",
        7,
        35,
        {},
    )
    await _run_llm_extraction(
        [chunk],
        ExtractionConfig(
            api_key="api-key-should-not-persist",
            base_url="https://example.test",
            custom_llm_provider="openrouter",
            model="test-model",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Test extraction prompt.",
        checkpointed_payloads={},
        observer=observer,
    )

    assert _single_terminal_chunk_event(observer.events)["status"] == "completed"
    assert [
        event["status"]
        for event in observer.events
        if event["stage"] == "output_attempt"
    ] == ["completed"]
    assert request_kwargs[0]["llm_call_id"]
    assert "observability_metadata" not in request_kwargs[0]
    assert "Forbidden source chunk text." not in str(observer.events)
    assert "api-key-should-not-persist" not in str(observer.events)


async def test_completed_chunk_survives_diagnostic_event_failure(
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stored_chunks: list[str] = []

    class _FailingChunkObserver:
        async def record(self, record: StatementPipelineTelemetryRecord) -> None:
            if record.stage == StatementTelemetryStage.CHUNK_COMPLETED:
                raise RuntimeError("diagnostic-observer-secret")

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            stored_chunks.append(chunk.chunk_id)

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    checkpoint = _FakeCheckpoint()
    caplog.set_level(
        logging.WARNING, logger="doc_processing.extraction.extraction_runner"
    )
    parts = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "First chunk.", 0, 12, {})],
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Test extraction prompt.",
        checkpointed_payloads={},
        checkpoint_context=ExtractionCheckpointContext(
            checkpoint=checkpoint, run_key="test-run-key"
        ),
        observer=_FailingChunkObserver(),
    )

    assert stored_chunks == ["chunk_001"]
    assert len(parts) == 1
    assert "diagnostic-observer-secret" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


async def test_output_attempt_telemetry_failure_does_not_mask_contract_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_calls = 0
    stored_chunks: list[str] = []
    progress_calls: list[tuple[int, int]] = []

    class _FailingAttemptObserver:
        async def record(self, record: StatementPipelineTelemetryRecord) -> None:
            if record.stage is StatementTelemetryStage.OUTPUT_ATTEMPT:
                raise RuntimeError("diagnostic database unavailable")

    class _FakeCheckpoint:
        async def store_raw_response(self, *, run_key, chunk, completion):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            del run_key, payload
            stored_chunks.append(chunk.chunk_id)

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal provider_calls
        del args, kwargs
        provider_calls += 1
        return {"choices": [{"message": {"content": "not-json"}}]}

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send,
    )

    with pytest.raises(ExtractionOutputContractError):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=_FakeCheckpoint(),
                run_key="test-run-key",
            ),
            progress_callback=lambda completed, total: progress_calls.append(
                (completed, total)
            ),
            observer=_FailingAttemptObserver(),
            include_diagnostic_details=False,
        )

    assert provider_calls == 1
    assert stored_chunks == []
    assert progress_calls == []


async def test_llm_extraction_serializes_concurrent_per_chunk_progress(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()
    request_count = 0
    both_requests_started = asyncio.Event()
    progress_calls: list[tuple[int, int]] = []
    active_progress_callbacks = 0
    max_active_progress_callbacks = 0
    first_progress_entered = asyncio.Event()
    release_first_progress = asyncio.Event()

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        nonlocal request_count
        request_count += 1
        if request_count == 2:
            both_requests_started.set()
        await both_requests_started.wait()
        return _provider_completion([])

    async def progress_callback(completed: int, total: int) -> None:
        nonlocal active_progress_callbacks, max_active_progress_callbacks
        active_progress_callbacks += 1
        max_active_progress_callbacks = max(
            max_active_progress_callbacks,
            active_progress_callbacks,
        )
        progress_calls.append((completed, total))
        try:
            if len(progress_calls) == 1:
                first_progress_entered.set()
                await release_first_progress.wait()
        finally:
            active_progress_callbacks -= 1

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]
    extraction_task = asyncio.create_task(
        _run_llm_extraction(
            chunks,
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=2,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Test extraction prompt.",
            checkpointed_payloads={},
            progress_callback=progress_callback,
            observer=observer,
        )
    )
    try:
        await asyncio.wait_for(first_progress_entered.wait(), timeout=1)
        await asyncio.sleep(0)
        assert progress_calls == [(1, 2)]
    finally:
        release_first_progress.set()

    await extraction_task

    assert progress_calls == [(1, 2), (2, 2)]
    assert len(set(progress_calls)) == 2
    assert max_active_progress_callbacks == 1


async def test_llm_extraction_reports_each_large_job_completion(
    monkeypatch,
) -> None:
    progress_calls: list[tuple[int, int]] = []

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    chunks = [
        MarkdownChunk(
            f"chunk_{index:03d}",
            f"Chunk {index}.",
            index * 10,
            index * 10 + 8,
            {},
        )
        for index in range(1, 21)
    ]

    await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Test extraction prompt.",
        checkpointed_payloads={},
        progress_callback=lambda completed, total: progress_calls.append(
            (completed, total)
        ),
    )

    assert progress_calls == [(completed, 20) for completed in range(1, 21)]


async def test_llm_extraction_per_chunk_progress_failure_aborts_extraction(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        return _provider_completion([])

    async def progress_callback(completed: int, total: int) -> None:
        assert (completed, total) == (1, 1)
        raise RuntimeError("progress backend unavailable")

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "First chunk.", 0, 12, {})],
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Test extraction prompt.",
            checkpointed_payloads={},
            progress_callback=progress_callback,
            observer=observer,
        )

    progress_failures = [
        event for event in observer.events if event["stage"] == "progress"
    ]
    assert [(event["status"], event["level"]) for event in progress_failures] == [
        ("failed", "error")
    ]


async def test_llm_extraction_terminal_progress_failure_blocks_waiting_callbacks(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()
    original_error = RuntimeError("progress backend unavailable")
    progress_calls: list[tuple[int, int]] = []
    first_progress_entered = asyncio.Event()
    release_first_progress = asyncio.Event()

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def progress_callback(completed: int, total: int) -> None:
        progress_calls.append((completed, total))
        if len(progress_calls) == 1:
            first_progress_entered.set()
            await release_first_progress.wait()
            raise original_error

    async def fake_run_llm_jobs(
        items,
        worker,
        *,
        concurrency,
        delay_between_starts=0,
        success_cooldown_seconds=0,
        stop_requested=None,
        stop_error="Shutdown requested",
        required_on_result=None,
    ):
        assert required_on_result is not None
        first_result = LLMJobResult(
            item=items[0],
            value=_normalized_payload(source_file="chunk_001.md", response=[]),
            error=None,
        )
        second_result = LLMJobResult(
            item=items[1],
            value=_normalized_payload(source_file="chunk_002.md", response=[]),
            error=None,
        )
        first_callback = asyncio.create_task(required_on_result(first_result))
        await asyncio.wait_for(first_progress_entered.wait(), timeout=1)
        second_callback = asyncio.create_task(required_on_result(second_result))
        await asyncio.sleep(0)
        release_first_progress.set()
        try:
            await first_callback
        except Exception:
            await asyncio.gather(second_callback, return_exceptions=True)
            raise
        await second_callback
        return [first_result, second_result]

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.run_llm_jobs",
        fake_run_llm_jobs,
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]
    with pytest.raises(RuntimeError) as exc_info:
        await _run_llm_extraction(
            chunks,
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=2,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Test extraction prompt.",
            checkpointed_payloads={},
            progress_callback=progress_callback,
            observer=observer,
        )

    assert exc_info.value is original_error
    assert progress_calls == [(1, 2)]
    progress_failures = [
        event for event in observer.events if event["stage"] == "progress"
    ]
    assert [(event["status"], event["level"]) for event in progress_failures] == [
        ("failed", "error")
    ]


async def test_llm_extraction_checkpointd_progress_failure_aborts_extraction(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()

    async def progress_callback(completed: int, total: int) -> None:
        assert (completed, total) == (1, 1)
        raise RuntimeError("progress backend unavailable")

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: pytest.fail("cached chunks should not construct a client"),
    )

    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "First chunk.", 0, 12, {})],
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Test extraction prompt.",
            checkpointed_payloads={
                "chunk_001": _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement="cached")],
                )
            },
            progress_callback=progress_callback,
            observer=observer,
        )

    progress_failure = next(
        event for event in observer.events if event["stage"] == "progress"
    )
    assert progress_failure["status"] == "failed"
    assert progress_failure["level"] == "error"


async def test_statement_pipeline_initial_progress_callback_failure_aborts() -> None:
    statement_text = "Theorem 1. Every compact group is bounded."
    markdown = "\n\n".join(["# Section", statement_text])
    observer = _RecordingObserver()

    async def progress_callback(_completed: int, _total: int) -> None:
        raise RuntimeError("progress backend unavailable")

    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        ocr_blocks = [[_ocr_block(1, statement_text)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(),
            progress_callback=progress_callback,
            observer=observer,
        )

    progress_failures = [
        event for event in observer.events if event["stage"] == "progress"
    ]
    assert progress_failures
    assert progress_failures[0]["status"] == "failed"
    assert progress_failures[0]["level"] == "error"


async def test_statement_pipeline_live_extraction_progress_failure_aborts(
    monkeypatch,
) -> None:
    statement_text = "Theorem 1. Every compact group is bounded."
    markdown = "\n\n".join(["# Section", statement_text])
    observer = _RecordingObserver()

    async def progress_callback(completed: int, total: int) -> None:
        if completed == total:
            raise RuntimeError("progress backend unavailable")

    transport_calls = install_statement_litellm_transport(
        monkeypatch,
        statements=[_statement_payload(statement=statement_text)],
    )

    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        ocr_blocks = [[_ocr_block(1, statement_text)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(
                extraction=deterministic_extraction_config()
            ),
            progress_callback=progress_callback,
            observer=observer,
        )

    progress_failures = [
        event for event in observer.events if event["stage"] == "progress"
    ]
    assert progress_failures
    assert progress_failures[-1]["status"] == "failed"
    assert progress_failures[-1]["level"] == "error"
    assert len(transport_calls) == 1


async def test_statement_pipeline_records_chunks_planned_failed_without_pipeline_overlap(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()

    def fail_build_markdown_chunks(*args, **kwargs):
        raise RuntimeError("chunk planner failed")

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.build_markdown_chunks",
        fail_build_markdown_chunks,
    )

    with pytest.raises(RuntimeError, match="chunk planner failed"):
        markdown = "Theorem 1. Test."
        ocr_blocks = [[_ocr_block(1, markdown)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(),
            observer=observer,
        )

    event_types = [f"{event['stage']}.{event['status']}" for event in observer.events]
    assert event_types == ["chunks_planned.failed"]


async def test_statement_pipeline_records_live_extraction_failure_after_planning() -> (
    None
):
    observer = _RecordingObserver()

    with pytest.raises(ValueError, match="API key must be dynamically provided"):
        markdown = "\n\n".join(["Theorem 1. Test.", "Theorem 2. Test."])
        ocr_blocks = [[_ocr_block(1, "Theorem 1. Test.")]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(extraction_chunk_limit=20),
            observer=observer,
            include_diagnostic_details=False,
        )

    event_types = [f"{event['stage']}.{event['status']}" for event in observer.events]
    assert "chunks_planned.completed" in event_types
    assert "extraction_pipeline.failed" in event_types


async def test_normalization_failure_emits_only_aggregate_failure(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()

    def fail_normalize(*args, **kwargs):
        raise ValueError("normalization failed")

    transport_calls = install_statement_litellm_transport(monkeypatch)
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.classify_extraction_completion",
        fail_normalize,
    )

    with pytest.raises(ValueError, match="normalization failed"):
        markdown = "Theorem 1. Test."
        ocr_blocks = [[_ocr_block(1, markdown)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(
                extraction=deterministic_extraction_config()
            ),
            observer=observer,
        )

    assert len(transport_calls) == 1
    event_types = [f"{event['stage']}.{event['status']}" for event in observer.events]
    assert not _terminal_chunk_events(observer.events)
    assert "extraction_pipeline.failed" in event_types
    assert all(
        event["stage"]
        not in {
            "llm_chunk_request",
            "llm_chunk_normalization",
            "extraction_checkpoint_write",
        }
        for event in observer.events
    )


async def test_cache_failure_records_accepted_attempt_before_aggregate_failure(
    monkeypatch,
) -> None:
    observer = _RecordingObserver()

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            raise RuntimeError("checkpoint store failed")

    transport_calls = install_statement_litellm_transport(monkeypatch)

    with pytest.raises(RuntimeError, match="checkpoint store failed"):
        markdown = "Theorem 1. Test."
        ocr_blocks = [[_ocr_block(1, markdown)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(
                extraction=deterministic_extraction_config()
            ),
            extraction_checkpoint=_FakeCheckpoint(),
            observer=observer,
            include_diagnostic_details=False,
        )

    assert len(transport_calls) == 1
    event_types = [f"{event['stage']}.{event['status']}" for event in observer.events]
    assert not _terminal_chunk_events(observer.events)
    attempts = [
        event for event in observer.events if event["stage"] == "output_attempt"
    ]
    assert attempts == []
    assert "extraction_pipeline.failed" in event_types


async def test_provider_failure_emits_only_aggregate_failure(
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    observer = _RecordingObserver()
    transport_calls: list[dict[str, object]] = []

    class _ProviderFailure(RuntimeError):
        status_code = None

    class _ConnectionFailure(RuntimeError):
        pass

    class _RateLimitFailure(RuntimeError):
        pass

    async def fail_acompletion(**kwargs):
        transport_calls.append(kwargs)
        raise _ProviderFailure("provider-secret-payload")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fail_acompletion,
    )

    caplog.set_level(
        logging.ERROR, logger="doc_processing.extraction.extraction_runner"
    )
    with pytest.raises(RuntimeError, match="provider-secret-payload"):
        markdown = "Theorem 1. Test."
        ocr_blocks = [[_ocr_block(1, markdown)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(
                extraction=deterministic_extraction_config()
            ),
            observer=observer,
        )

    assert len(transport_calls) == 1
    event_types = [f"{event['stage']}.{event['status']}" for event in observer.events]
    assert not _terminal_chunk_events(observer.events)
    assert "extraction_pipeline.failed" in event_types
    assert "provider-secret-payload" not in caplog.text
    chunk_failure = next(
        record
        for record in caplog.records
        if record.message == "Statement extraction chunk failed."
    )
    assert chunk_failure.exc_info is None
    assert getattr(chunk_failure, "error_code") == "_ProviderFailure"
