from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
import json
from uuid import uuid4

from app.observability.models import LlmUsageEvent, ObservabilityEvent


async def test_observability_events_trace_request_id_across_parent_and_child(
    client,
    session_factory,
) -> None:
    document_id = uuid4()
    project_id = uuid4()
    thread_id = uuid4()
    chat_message_id = uuid4()
    chat_turn_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
                    level="info",
                    event_type="http.request",
                    message="HTTP request completed.",
                    request_id="req_trace",
                    status="200",
                    payload_json={
                        "status": "started",
                        "api_key": "secret",
                        "prompt": "raw prompt",
                        "messages": [{"text": "raw prompt in innocuous list"}],
                        "value": "Bearer raw-token",
                        "stage": "completion text leaked via allowed key",
                        "nested": {"safe": 1, "bearer_token": "secret"},
                    },
                ),
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 1, tzinfo=UTC),
                    level="info",
                    event_type="document_pipeline.ocr.started",
                    message="OCR started.",
                    parent_request_id="req_trace",
                    celery_task_id="celery-1",
                    document_id=document_id,
                    project_id=project_id,
                    pipeline_phase="ocr",
                    status="started",
                    duration_ms=10,
                    payload_json={"status": "started"},
                ),
                LlmUsageEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 2, tzinfo=UTC),
                    parent_request_id="req_trace",
                    celery_task_id="celery-2",
                    document_id=document_id,
                    project_id=project_id,
                    thread_id=thread_id,
                    chat_message_id=chat_message_id,
                    chat_turn_id=chat_turn_id,
                    pipeline_phase="statement_extraction",
                    llm_call_id="llm_1",
                    operation="statement_extraction",
                    provider="openrouter",
                    model="glm-4.5",
                    input_tokens=100,
                    cached_input_tokens=10,
                    output_tokens=40,
                    reasoning_tokens=5,
                    total_tokens=145,
                    cost=Decimal("0.00012345"),
                    cost_source="litellm",
                    duration_ms=1200,
                    success=True,
                    raw_usage_json={"total_tokens": 145},
                    raw_response_metadata_json={"completion": "raw"},
                    observability_metadata_json={"prompt": "raw"},
                ),
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 3, tzinfo=UTC),
                    level="info",
                    event_type="unrelated",
                    message="Unrelated.",
                    request_id="req_other",
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/events",
        params={"request_id": "req_trace"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert [item["kind"] for item in payload["items"]] == [
        "event",
        "event",
        "llm_usage",
    ]
    assert payload["summary"] == {
        "event_count": 2,
        "llm_usage_count": 1,
        "llm_success_count": 1,
        "llm_failure_count": 0,
        "total_tokens": 145,
        "total_cost": "0.00012345",
    }

    request_item = payload["items"][0]
    assert request_item["request_id"] == "req_trace"
    assert request_item["safe_payload"] == {"status": "started"}
    serialized_payload = json.dumps(payload)
    assert "raw prompt" not in serialized_payload
    assert "Bearer raw-token" not in serialized_payload
    assert "completion text leaked" not in serialized_payload

    child_item = payload["items"][1]
    assert child_item["parent_request_id"] == "req_trace"
    assert child_item["document_id"] == str(document_id)
    assert child_item["pipeline_phase"] == "ocr"

    usage_item = payload["items"][2]
    assert usage_item["parent_request_id"] == "req_trace"
    assert usage_item["llm_call_id"] == "llm_1"
    assert usage_item["cost"] == "0.00012345"
    assert "raw_usage_json" not in usage_item
    assert "raw_response_metadata_json" not in usage_item
    assert "observability_metadata_json" not in usage_item


async def test_observability_events_redacts_natural_language_allowlisted_payload_value(
    client,
    session_factory,
) -> None:
    unsafe_status = "Solve x^2 + 2x + 1 = 0 and explain each step."

    async with session_factory() as session:
        session.add(
            ObservabilityEvent(
                id=uuid4(),
                created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
                level="info",
                event_type="document_pipeline.ocr.started",
                message="OCR started.",
                request_id="req_natural_language_payload",
                payload_json={
                    "status": unsafe_status,
                    "stage": "ocr",
                    "duration_ms": 25,
                },
            )
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/events",
        params={"request_id": "req_natural_language_payload"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["items"][0]["safe_payload"] == {
        "stage": "ocr",
        "duration_ms": 25,
    }
    assert unsafe_status not in json.dumps(payload)


async def test_observability_events_filters_kind_and_limit(
    client,
    session_factory,
) -> None:
    document_id = uuid4()
    other_document_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
                    level="info",
                    event_type="document_pipeline.ocr.started",
                    message="OCR started.",
                    document_id=document_id,
                    pipeline_phase="ocr",
                    status="started",
                ),
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 1, tzinfo=UTC),
                    level="info",
                    event_type="document_pipeline.rag.started",
                    message="RAG started.",
                    document_id=other_document_id,
                    pipeline_phase="rag",
                    status="started",
                ),
                LlmUsageEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 2, tzinfo=UTC),
                    document_id=document_id,
                    pipeline_phase="ocr",
                    llm_call_id="llm_filter",
                    operation="statement_extraction",
                    provider="openrouter",
                    model="glm-4.5",
                    total_tokens=20,
                    cost=Decimal("0.01000000"),
                    cost_source="litellm",
                    success=False,
                ),
            ]
        )
        await session.commit()

    filtered = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
        },
    )
    assert filtered.status_code == 200
    assert [item["kind"] for item in filtered.json()["items"]] == [
        "event",
        "llm_usage",
    ]

    event_only = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "kind": "event",
        },
    )
    assert event_only.status_code == 200
    assert [item["kind"] for item in event_only.json()["items"]] == ["event"]

    llm_only = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "kind": "llm_usage",
        },
    )
    assert llm_only.status_code == 200
    assert [item["kind"] for item in llm_only.json()["items"]] == ["llm_usage"]

    limited = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "limit": 1,
        },
    )
    assert limited.status_code == 200
    assert len(limited.json()["items"]) == 1


async def test_observability_events_event_only_filters_exclude_llm_usage(
    client,
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
                    level="warning",
                    event_type="document_pipeline.ocr.failed",
                    message="OCR failed.",
                    document_id=document_id,
                    pipeline_phase="ocr",
                    status="failed",
                ),
                LlmUsageEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 6, 1, 12, 1, tzinfo=UTC),
                    document_id=document_id,
                    pipeline_phase="ocr",
                    llm_call_id="llm_event_only_filter",
                    operation="statement_extraction",
                    provider="openrouter",
                    model="glm-4.5",
                    total_tokens=20,
                    cost=Decimal("0.01000000"),
                    cost_source="litellm",
                    success=False,
                ),
            ]
        )
        await session.commit()

    for filter_name, value in (
        ("level", "warning"),
        ("status", "failed"),
        ("event_type", "document_pipeline.ocr.failed"),
    ):
        response = await client.get(
            "/api/v1/observability/events",
            params={
                "document_id": str(document_id),
                "pipeline_phase": "ocr",
                filter_name: value,
            },
        )

        assert response.status_code == 200
        payload = response.json()
        assert [item["kind"] for item in payload["items"]] == ["event"]
        assert payload["summary"]["event_count"] == 1
        assert payload["summary"]["llm_usage_count"] == 0
