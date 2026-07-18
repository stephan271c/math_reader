"""ORM storage shapes for persisted observability rows.

Application code should write these tables through ObservabilityService so text
and JSON payloads are redacted before they become durable diagnostics.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import Boolean, DateTime, Index, Integer, Numeric, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText


class CreatedAtMixin:
    created_at: Mapped[object] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class ObservabilityEvent(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Generic timeline event with correlation fields, not application state."""

    __tablename__ = "observability_events"
    __table_args__ = (
        Index("ix_observability_events_created_at", "created_at"),
        Index("ix_observability_events_event_type", "event_type"),
        Index("ix_observability_events_request_id", "request_id"),
        Index("ix_observability_events_parent_request_id", "parent_request_id"),
        Index("ix_observability_events_celery_task_id", "celery_task_id"),
        Index("ix_observability_events_document_id", "document_id"),
        Index("ix_observability_events_project_id", "project_id"),
        Index("ix_observability_events_thread_id", "thread_id"),
        Index("ix_observability_events_chat_message_id", "chat_message_id"),
        Index("ix_observability_events_chat_turn_id", "chat_turn_id"),
        Index("ix_observability_events_pipeline_phase", "pipeline_phase"),
    )

    level: Mapped[str] = mapped_column(NulStrippingString(16), nullable=False)
    event_type: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    message: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    logger_name: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    request_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    parent_request_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    celery_task_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    document_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    project_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    thread_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    chat_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    chat_turn_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    pipeline_phase: Mapped[str | None] = mapped_column(
        NulStrippingString(128), nullable=True
    )
    status: Mapped[str | None] = mapped_column(NulStrippingString(64), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_type: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    error_message: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    payload_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )


class LlmUsageEvent(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """LLM token, cost, and latency row correlated to requests or domain IDs."""

    __tablename__ = "llm_usage_events"
    __table_args__ = (
        Index("ix_llm_usage_events_created_at", "created_at"),
        Index("ix_llm_usage_events_request_id", "request_id"),
        Index("ix_llm_usage_events_parent_request_id", "parent_request_id"),
        Index("ix_llm_usage_events_celery_task_id", "celery_task_id"),
        Index("ix_llm_usage_events_document_id", "document_id"),
        Index("ix_llm_usage_events_project_id", "project_id"),
        Index("ix_llm_usage_events_thread_id", "thread_id"),
        Index("ix_llm_usage_events_chat_message_id", "chat_message_id"),
        Index("ix_llm_usage_events_chat_turn_id", "chat_turn_id"),
        Index("ix_llm_usage_events_pipeline_phase", "pipeline_phase"),
        Index("ix_llm_usage_events_llm_call_id", "llm_call_id"),
        Index("ix_llm_usage_events_model_created_at", "model", "created_at"),
    )

    request_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    parent_request_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    celery_task_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    document_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    project_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    thread_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    chat_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    chat_turn_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    pipeline_phase: Mapped[str | None] = mapped_column(
        NulStrippingString(128), nullable=True
    )
    llm_call_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    operation: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    provider: Mapped[str | None] = mapped_column(NulStrippingString(128), nullable=True)
    model: Mapped[str | None] = mapped_column(NulStrippingString(255), nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    cost_source: Mapped[str | None] = mapped_column(
        NulStrippingString(128), nullable=True
    )
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False)
    error_type: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    error_message: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    raw_usage_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    raw_response_metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    observability_metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
