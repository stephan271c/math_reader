"""SQLAlchemy models for persisted RAG chunks and production search indexes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingJSON,
    NulStrippingString,
    NulStrippingText,
    embedding_vector_type,
)
from app.rag.chunk_contracts import RagStatementPartMembershipPayload

if TYPE_CHECKING:
    from app.documents.models import Document


DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME = (
    "ix_document_chunks_search_text_english_bm25"
)


class DocumentChunk(UUIDPrimaryKeyMixin, Base):
    """Minimal final chunk and resumable embedding checkpoint row."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_id", name="uq_document_chunk_id"),
        CheckConstraint(
            "markdown_start_offset >= 0 AND "
            "markdown_start_offset < markdown_end_offset",
            name="ck_document_chunks_markdown_offsets",
        ),
        # PostgreSQL owns production semantic and BM25 keyword search. Other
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
            DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME,
            "search_text",
            postgresql_using="bm25",
            postgresql_with={"text_config": "'english'"},
        ).ddl_if(dialect="postgresql"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )

    chunk_id: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    search_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    markdown_start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    markdown_end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    statement_part_memberships_json: Mapped[list[RagStatementPartMembershipPayload]] = (
        mapped_column(
            NulStrippingJSON(),
            nullable=False,
        )
    )
    embedding: Mapped[object | None] = mapped_column(
        embedding_vector_type(), nullable=True
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")
