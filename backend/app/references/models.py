"""Persistence models for mutable external-reference corpora."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingString,
    NulStrippingStringList,
    NulStrippingText,
    embedding_vector_type,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


REFERENCE_CHUNK_BM25_INDEX_NAME = "ix_reference_chunks_search_text_english_bm25"


class ReferenceSource(StrEnum):
    """Supported locally synchronized reference sources."""

    NLAB = "nlab"
    STACKS = "stacks"


class ReferenceCorpusSyncState(TimestampMixin, Base):
    """The last upstream commit completely reflected in one mutable corpus."""

    __tablename__ = "reference_corpus_sync_states"
    __table_args__ = (
        CheckConstraint(
            "source IN ('nlab', 'stacks')", name="ck_reference_sync_states_source"
        ),
    )

    source: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    upstream_commit: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    last_synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class ReferenceDocument(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Canonical source and complete readable projection for one source item."""

    __tablename__ = "reference_documents"
    __table_args__ = (
        UniqueConstraint("source", "source_key", name="uq_reference_document_key"),
        UniqueConstraint("source", "public_id", name="uq_reference_document_public_id"),
        Index(
            "ix_reference_documents_source_normalized_title",
            "source",
            "normalized_title",
        ),
        CheckConstraint(
            "source IN ('nlab', 'stacks')", name="ck_reference_documents_source"
        ),
    )

    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    source_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    public_id: Mapped[str] = mapped_column(NulStrippingString(43), nullable=False)
    title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    normalized_title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    canonical_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    raw_source: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    markdown: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)

    sections: Mapped[list["ReferenceSection"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    chunks: Mapped[list["ReferenceSearchChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class ReferenceSection(UUIDPrimaryKeyMixin, Base):
    """Authoritative structural unit with exact offsets into document Markdown."""

    __tablename__ = "reference_sections"
    __table_args__ = (
        UniqueConstraint("document_id", "section_key", name="uq_reference_section_key"),
        CheckConstraint(
            "start_offset >= 0 AND end_offset >= start_offset",
            name="ck_reference_sections_offsets",
        ),
        Index("ix_reference_sections_source_tag", "source", "tag"),
        CheckConstraint(
            "source IN ('nlab', 'stacks')", name="ck_reference_sections_source"
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("reference_documents.id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    section_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    kind: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    title: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    heading_path: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    parent_key: Mapped[str | None] = mapped_column(
        NulStrippingString(1024), nullable=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    tag: Mapped[str | None] = mapped_column(NulStrippingString(32), nullable=True)
    linked_section_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )

    document: Mapped[ReferenceDocument] = relationship(back_populates="sections")


class ReferenceSearchChunk(UUIDPrimaryKeyMixin, Base):
    """Derived BM25 passage; never the authority for document structure."""

    __tablename__ = "reference_search_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_key", name="uq_reference_chunk_key"),
        Index("ix_reference_chunks_source", "source"),
        CheckConstraint(
            "source IN ('nlab', 'stacks')", name="ck_reference_chunks_source"
        ),
        Index(
            REFERENCE_CHUNK_BM25_INDEX_NAME,
            "search_text",
            postgresql_using="bm25",
            postgresql_with={"text_config": "'english'"},
        ).ddl_if(dialect="postgresql"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("reference_documents.id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    chunk_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    represented_section_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    kind: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    heading_path: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    canonical_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    search_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    is_oversized: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    diagnostics: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    # Reserved for a later explicitly scoped semantic-search migration. This
    # TODO never populates or queries it.
    embedding: Mapped[object | None] = mapped_column(
        embedding_vector_type(), nullable=True
    )

    document: Mapped[ReferenceDocument] = relationship(back_populates="chunks")


def normalize_reference_sources(
    sources: "Sequence[ReferenceSource | str] | None",
) -> tuple[ReferenceSource, ...]:
    """Validate and de-duplicate a caller's ordered source selection."""

    values = sources or tuple(ReferenceSource)
    return tuple(dict.fromkeys(ReferenceSource(value) for value in values))
