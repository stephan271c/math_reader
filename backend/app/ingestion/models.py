from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Index, Integer, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingString, NulStrippingText


class ExtractionPipelineConfigRecord(UUIDPrimaryKeyMixin, Base):
    """Transient extraction settings handed from request handling to workers."""

    __tablename__ = "extraction_pipeline_configs"
    __table_args__ = (
        Index("ix_extraction_pipeline_configs_document_id", "document_id"),
        Index("ix_extraction_pipeline_configs_expires_at", "expires_at"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    provider_id: Mapped[UUID | None] = mapped_column(nullable=True)
    credential_id: Mapped[UUID | None] = mapped_column(nullable=True)
    model_id: Mapped[UUID | None] = mapped_column(nullable=True)
    api_key: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    model: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    provider: Mapped[str] = mapped_column(NulStrippingString(128), nullable=False)
    base_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    chunk_limit: Mapped[int] = mapped_column(Integer, nullable=False)
    reasoning_effort: Mapped[str | None] = mapped_column(
        NulStrippingString(32),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    consumed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
