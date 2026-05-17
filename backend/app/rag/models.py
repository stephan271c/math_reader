from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import ForeignKey, Index, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingJSON,
    NulStrippingString,
    NulStrippingText,
    embedding_vector_type,
)

if TYPE_CHECKING:
    from app.documents.models import Document


class DocumentChunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_id", name="uq_document_chunk_id"),
        Index("ix_document_chunks_document_id", "document_id"),
    )

    document_id: Mapped[object] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_id: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    source_offsets: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    embedding: Mapped[object | None] = mapped_column(
        embedding_vector_type(), nullable=True
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")
