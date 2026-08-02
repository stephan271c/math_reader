"""ORM storage shapes for diagnostic and normalized LLM-accounting rows.

Application code writes generic diagnostics through DiagnosticRecorder and LLM
accounting through NormalizedLlmUsageRecorder.
"""

from __future__ import annotations

from decimal import Decimal
from uuid import UUID

from sqlalchemy import Boolean, DateTime, Index, Integer, Numeric, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.observability.contracts import JsonScalar, JsonValue


class CreatedAtMixin:
    created_at: Mapped[object] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class ObservabilityEvent(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Ephemeral diagnostic event retained for optional local inspection."""

    __tablename__ = "observability_events"
    __table_args__ = (
        Index("ix_observability_events_created_at", "created_at"),
        Index(
            "ix_observability_events_event_type_created_at",
            "event_type",
            "created_at",
        ),
    )

    level: Mapped[str] = mapped_column(NulStrippingString(16), nullable=False)
    event_type: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    message: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    status: Mapped[str | None] = mapped_column(NulStrippingString(64), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_type: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    error_message: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    correlation_json: Mapped[dict[str, JsonScalar]] = mapped_column(
        NulStrippingJSON(), nullable=False, default=dict
    )
    payload_json: Mapped[dict[str, JsonValue]] = mapped_column(
        NulStrippingJSON(), nullable=False, default=dict
    )


class LlmUsageEvent(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """LLM token, cost, and latency row correlated to requests or domain IDs."""

    __tablename__ = "llm_usage_events"
    __table_args__ = (
        Index("ix_llm_usage_events_created_at", "created_at"),
        Index(
            "ix_llm_usage_events_provider_model_created_at",
            "provider",
            "model",
            "created_at",
        ),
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
