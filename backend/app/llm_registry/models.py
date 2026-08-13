"""Durable LLM registry ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString


class LlmProvider(UUIDPrimaryKeyMixin, TimestampMixin, Base):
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
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    credentials: Mapped[list["LlmCredential"]] = relationship(back_populates="provider")
    models: Mapped[list["LlmProviderModel"]] = relationship(back_populates="provider")


class LlmCredential(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "llm_credentials"
    __table_args__ = (
        UniqueConstraint(
            "provider_id", "label", name="uq_llm_credentials_provider_label"
        ),
        UniqueConstraint("provider_id", "id", name="uq_llm_credentials_provider_id_id"),
        Index("ix_llm_credentials_provider_id", "provider_id"),
    )

    provider_id: Mapped[UUID] = mapped_column(
        ForeignKey("llm_providers.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    base_url_override: Mapped[str | None] = mapped_column(NulStrippingString(2048))
    authentication_kind: Mapped[str] = mapped_column(
        NulStrippingString(64), nullable=False
    )
    secret_json: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(), nullable=False, deferred=True
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="credentials")


class LlmProviderModel(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "llm_provider_models"
    __table_args__ = (
        UniqueConstraint(
            "provider_id", "remote_model_id", name="uq_llm_provider_models_remote_id"
        ),
        UniqueConstraint(
            "provider_id", "id", name="uq_llm_provider_models_provider_id_id"
        ),
        Index("ix_llm_provider_models_provider_id", "provider_id"),
    )

    provider_id: Mapped[UUID] = mapped_column(
        ForeignKey("llm_providers.id", ondelete="CASCADE"), nullable=False
    )
    remote_model_id: Mapped[str] = mapped_column(
        NulStrippingString(512), nullable=False
    )
    display_name: Mapped[str] = mapped_column(NulStrippingString(512), nullable=False)
    capability_hints: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(), default=dict, nullable=False
    )
    context_limit: Mapped[int | None] = mapped_column(Integer)
    output_limit: Mapped[int | None] = mapped_column(Integer)
    discovery_source: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    discovered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    provider: Mapped[LlmProvider] = relationship(back_populates="models")


class LlmCredentialModelAvailability(TimestampMixin, Base):
    __tablename__ = "llm_credential_model_availability"
    __table_args__ = (
        ForeignKeyConstraint(
            ["provider_id", "credential_id"],
            ["llm_credentials.provider_id", "llm_credentials.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["provider_id", "model_id"],
            ["llm_provider_models.provider_id", "llm_provider_models.id"],
            ondelete="CASCADE",
        ),
        Index("ix_llm_credential_model_availability_model_id", "model_id"),
    )

    provider_id: Mapped[UUID] = mapped_column(primary_key=True)
    credential_id: Mapped[UUID] = mapped_column(primary_key=True)
    model_id: Mapped[UUID] = mapped_column(primary_key=True)
    available: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LlmTaskSelection(TimestampMixin, Base):
    """One backend-owned default route for a closed execution task kind."""

    __tablename__ = "llm_task_selections"
    __table_args__ = (
        ForeignKeyConstraint(
            ["provider_id", "credential_id"],
            ["llm_credentials.provider_id", "llm_credentials.id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["provider_id", "model_id"],
            ["llm_provider_models.provider_id", "llm_provider_models.id"],
            ondelete="RESTRICT",
        ),
    )

    task_kind: Mapped[str] = mapped_column(NulStrippingString(64), primary_key=True)
    provider_id: Mapped[UUID] = mapped_column(nullable=False)
    credential_id: Mapped[UUID] = mapped_column(nullable=False)
    model_id: Mapped[UUID] = mapped_column(nullable=False)
    options_json: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(), default=dict, nullable=False
    )
