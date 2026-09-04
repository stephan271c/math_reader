"""Durable current-state LLM registry ORM models."""

from __future__ import annotations

from sqlalchemy import Boolean, CheckConstraint, ForeignKey, Integer, text
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from app.db.base import Base
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.llm_registry.contracts import ApiProtocol, admit_api_protocol
from app.llm_registry.model_capabilities import StoredModelCapabilitiesV3
from app.llm_registry.model_context import validate_context_limit_tokens
from doc_processing.llm_io.reasoning import ReasoningEffort


class LlmProvider(Base):
    """Durable provider identity with legacy policy columns.

    Current configuration policy comes exclusively from ``ProviderDescriptor``.
    The adapter, URL, and discovery columns remain only to avoid a disproportionate
    migration of established relational seed data.
    """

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
    model_context_preferences: Mapped[list["LlmModelContextPreference"]] = relationship(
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
    discovery_overlay_json: Mapped[dict[str, object] | None] = mapped_column(
        NulStrippingJSON()
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="connection")


class LlmProviderModel(Base):
    """One sparse user-enabled, selected, manual, or discovered model identity."""

    __tablename__ = "llm_provider_models"
    __table_args__ = (
        CheckConstraint(
            "api_protocol IN ('chat_completions', 'responses')",
            name="ck_llm_provider_models_api_protocol",
        ),
    )

    provider_slug: Mapped[str] = mapped_column(
        ForeignKey("llm_providers.slug", ondelete="CASCADE"), primary_key=True
    )
    remote_model_id: Mapped[str] = mapped_column(
        NulStrippingString(512), primary_key=True
    )
    display_name: Mapped[str] = mapped_column(NulStrippingString(512), nullable=False)
    api_protocol: Mapped[ApiProtocol] = mapped_column(
        NulStrippingString(32),
        nullable=False,
        default="chat_completions",
        server_default=text("'chat_completions'"),
    )
    capability_hints: Mapped[StoredModelCapabilitiesV3 | dict[str, object]] = (
        mapped_column(
            NulStrippingJSON(),
            default=lambda: {"schema_version": 1, "reasoning_control": None},
            nullable=False,
        )
    )
    discovery_source: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false", nullable=False
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="models")

    @validates("api_protocol")
    def validate_api_protocol(self, _key: str, value: object) -> ApiProtocol:
        return admit_api_protocol(value)


class LlmModelContextPreference(Base):
    """Durable execution settings independent of the replaceable model catalog."""

    __tablename__ = "llm_model_context_preferences"
    __table_args__ = (
        CheckConstraint(
            "context_limit_tokens IS NULL OR "
            "(context_limit_tokens >= 2 AND context_limit_tokens <= 2147483647)",
            name="ck_llm_model_context_preferences_limit",
        ),
        CheckConstraint(
            "compaction_threshold_tokens_override IS NULL OR "
            "(context_limit_tokens IS NOT NULL AND "
            "compaction_threshold_tokens_override >= 1 AND "
            "compaction_threshold_tokens_override <= context_limit_tokens)",
            name="ck_llm_model_context_preferences_override",
        ),
    )

    provider_slug: Mapped[str] = mapped_column(
        ForeignKey("llm_providers.slug", ondelete="CASCADE"), primary_key=True
    )
    remote_model_id: Mapped[str] = mapped_column(
        NulStrippingString(512), primary_key=True
    )
    context_limit_tokens: Mapped[int | None] = mapped_column(Integer)
    compaction_threshold_tokens_override: Mapped[int | None] = mapped_column(Integer)
    provider: Mapped[LlmProvider] = relationship(
        back_populates="model_context_preferences"
    )

    @validates("context_limit_tokens")
    def validate_context_limit_tokens(self, _key: str, value: int | None) -> int | None:
        return None if value is None else validate_context_limit_tokens(value)


class LlmTaskSelection(Base):
    """One symbolic default model reference for a closed execution task kind."""

    __tablename__ = "llm_task_selections"
    __table_args__ = (
        CheckConstraint(
            "task_kind IN ('agent_chat', 'statement_extraction', "
            "'subagent_default', 'title_generation')",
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
