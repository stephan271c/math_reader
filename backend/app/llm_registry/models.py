"""Durable LLM registry ORM models."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.llm_registry.reasoning_capabilities import (
    ModelExecutionFactsV1,
    reasoning_control_from_execution_facts,
)
from doc_processing.llm_io.reasoning import ReasoningEffort


class LlmProvider(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "llm_providers"

    slug: Mapped[str] = mapped_column(
        NulStrippingString(64), unique=True, nullable=False
    )
    display_name: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    adapter_family: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    default_base_url: Mapped[str | None] = mapped_column(NulStrippingString(2048))
    discovery_capability: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    catalog_refreshed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    connection: Mapped["LlmProviderConnection | None"] = relationship(
        back_populates="provider", cascade="all, delete-orphan", single_parent=True
    )
    models: Mapped[list["LlmProviderModel"]] = relationship(back_populates="provider")


class LlmProviderConnection(Base):
    __tablename__ = "llm_provider_connections"

    provider_id: Mapped[UUID] = mapped_column(
        ForeignKey("llm_providers.id", ondelete="CASCADE"), primary_key=True
    )
    base_url_override: Mapped[str | None] = mapped_column(NulStrippingString(2048))
    api_key_ciphertext: Mapped[str] = mapped_column(
        NulStrippingText(), nullable=False, deferred=True
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="connection")


class LlmProviderModel(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "llm_provider_models"
    __table_args__ = (Index("ix_llm_provider_models_provider_id", "provider_id"),)

    provider_id: Mapped[UUID] = mapped_column(
        ForeignKey("llm_providers.id", ondelete="CASCADE"), nullable=False
    )
    route_fingerprint: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        default=lambda context: canonical_model_route_fingerprint(
            provider_slug=context.get_current_parameters()["provider_slug"],
            adapter_family=context.get_current_parameters()["adapter_family"],
            base_url=context.get_current_parameters()["base_url"],
            remote_model_id=context.get_current_parameters()["remote_model_id"],
            capability_hints=context.get_current_parameters()["capability_hints"],
            context_limit=context.get_current_parameters()["context_limit"],
            output_limit=context.get_current_parameters()["output_limit"],
        ),
    )
    remote_model_id: Mapped[str] = mapped_column(
        NulStrippingString(512), nullable=False
    )
    provider_slug: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    adapter_family: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    base_url: Mapped[str] = mapped_column(NulStrippingString(2048), nullable=False)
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
    """One backend-owned default route for a closed execution task kind."""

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
    model_id: Mapped[UUID] = mapped_column(
        ForeignKey("llm_provider_models.id", ondelete="RESTRICT"), nullable=False
    )
    reasoning_effort: Mapped[ReasoningEffort | None] = mapped_column(
        NulStrippingString(32)
    )


class LlmTaskAuthority(Base):
    """Explicit persisted authority mode for one execution task."""

    __tablename__ = "llm_task_authorities"
    __table_args__ = (
        CheckConstraint(
            "task_kind IN ('agent_chat', 'statement_extraction', 'subagent_default')",
            name="ck_llm_task_authorities_task_kind",
        ),
        CheckConstraint(
            "mode IN ('registry', 'environment')",
            name="ck_llm_task_authorities_mode",
        ),
    )

    task_kind: Mapped[str] = mapped_column(NulStrippingString(64), primary_key=True)
    mode: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)


def canonical_model_route_fingerprint(
    *,
    provider_slug: str,
    adapter_family: str,
    base_url: str,
    remote_model_id: str,
    capability_hints: object,
    context_limit: int | None,
    output_limit: int | None,
) -> str:
    """Canonical identity for one immutable execution/catalog revision."""

    reasoning_control_from_execution_facts(capability_hints)
    canonical = json.dumps(
        {
            "adapter_family": adapter_family,
            "base_url": base_url,
            "capability_hints": capability_hints,
            "context_limit": context_limit,
            "output_limit": output_limit,
            "provider_slug": provider_slug,
            "remote_model_id": remote_model_id,
        },
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
