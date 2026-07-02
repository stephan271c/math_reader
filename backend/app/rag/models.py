"""SQLAlchemy models for persisted RAG chunks and vector search indexes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import Boolean, ForeignKey, Index, Integer, UniqueConstraint, text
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


class DocumentChunkContractError(ValueError):
    """Raised when a persisted document chunk violates the model boundary."""


class DocumentChunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Persisted chunk, citation metadata, search text, and embedding vector."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_id", name="uq_document_chunk_id"),
        # PostgreSQL owns production semantic and keyword search. Other
        # dialects keep the table shape but intentionally skip these indexes.
        Index(
            "ix_document_chunks_embedding_hnsw_ip",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_ip_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_where=text("embedding IS NOT NULL"),
        ).ddl_if(dialect="postgresql"),
        Index(
            "ix_document_chunks_search_text_gin",
            text("to_tsvector('simple', search_text)"),
            postgresql_using="gin",
        ).ddl_if(dialect="postgresql"),
    )

    document_id: Mapped[object] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )

    @property
    def document_uuid(self) -> UUID:
        value = self.document_id
        if not isinstance(value, UUID):
            raise DocumentChunkContractError(
                "DocumentChunk document_id must be a UUID "
                f"for chunk_id={self.chunk_id!r}; got {type(value).__name__}."
            )
        return value

    chunk_id: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    search_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    source_offsets: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    markdown_start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_start_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_end_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_start_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_indices_json: Mapped[list[int] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    pdf_regions_json: Mapped[list[dict[str, Any]] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    line_regions_json: Mapped[list[dict[str, Any]] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    statement_indices_json: Mapped[list[int] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    math_spans_json: Mapped[list[str] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    is_oversized: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    source_ocr_markdown_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64),
        nullable=True,
    )
    source_ocr_blocks_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64),
        nullable=True,
    )
    source_pdf_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64),
        nullable=True,
    )
    chunker_version: Mapped[str | None] = mapped_column(
        NulStrippingString(32),
        nullable=True,
    )
    chunker_config_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    embedding: Mapped[object | None] = mapped_column(
        embedding_vector_type(), nullable=True
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")
