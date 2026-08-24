"""Durable current-state LLM registry ORM models."""

from __future__ import annotations

from sqlalchemy import Boolean, CheckConstraint, ForeignKey, Integer
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.llm_registry.reasoning_capabilities import ModelExecutionFactsV1
from doc_processing.llm_io.reasoning import ReasoningEffort


class LlmProvider(Base):
    __tablename__ = "llm_providers"

    slug: Mapped[str] = mapped_column(NulStrippingString(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    adapter_family: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    default_base_url: Mapped[str | None] = mapped_column(NulStrippingString(2048))
    discovery_capability: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    connection: Mapped["LlmProviderConnection | None"] = relationship(
        back_populates="provider", cascade="all, delete-orphan", single_parent=True
    )
    models: Mapped[list["LlmProviderModel"]] = relationship(
        back_populates="provider", cascade="all, delete-orphan"
    )


class LlmProviderConnection(Base):
    __tablename__ = "llm_provider_connections"

    provider_slug: Mapped[str] = mapped_column(
        ForeignKey("llm_providers.slug", ondelete="CASCADE"), primary_key=True
    )
    base_url_override: Mapped[str | None] = mapped_column(NulStrippingString(2048))
    api_key_ciphertext: Mapped[str] = mapped_column(
        NulStrippingText(), nullable=False, deferred=True
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="connection")


class LlmProviderModel(Base):
    """One mutable current catalog entry for a provider's remote model ID."""

    __tablename__ = "llm_provider_models"

    provider_slug: Mapped[str] = mapped_column(
        ForeignKey("llm_providers.slug", ondelete="CASCADE"), primary_key=True
    )
    remote_model_id: Mapped[str] = mapped_column(
        NulStrippingString(512), primary_key=True
    )
    display_name: Mapped[str] = mapped_column(NulStrippingString(512), nullable=False)
    capability_hints: Mapped[ModelExecutionFactsV1] = mapped_column(
        NulStrippingJSON(),
        default=lambda: {"schema_version": 1, "reasoning_control": None},
        nullable=False,
    )
    context_limit: Mapped[int | None] = mapped_column(Integer)
    output_limit: Mapped[int | None] = mapped_column(Integer)
    discovery_source: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    available: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="models")


class LlmTaskSelection(Base):
    """One symbolic default model reference for a closed execution task kind."""

    __tablename__ = "llm_task_selections"
    __table_args__ = (
        CheckConstraint(
            "task_kind IN ('agent_chat', 'statement_extraction', 'subagent_default')",
            name="ck_llm_task_selections_task_kind",
        ),
        CheckConstraint(
            "reasoning_effort IS NULL OR reasoning_effort IN "
            "('default', 'none', 'minimal', 'low', 'medium', 'high', "
            "'xhigh', 'max')",
            name="ck_llm_task_selections_reasoning_effort",
        ),
    )
    task_kind: Mapped[str] = mapped_column(NulStrippingString(64), primary_key=True)
    provider_slug: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    remote_model_id: Mapped[str] = mapped_column(
        NulStrippingString(512), nullable=False
    )
    reasoning_effort: Mapped[ReasoningEffort | None] = mapped_column(
        NulStrippingString(32)
    )
